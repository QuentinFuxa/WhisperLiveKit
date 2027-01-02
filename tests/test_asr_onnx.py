"""The CPU engine of Nemotron Unified, without its weights."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from whisperlivekit import asr_onnx
from whisperlivekit.asr_capabilities import declared_capabilities
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.core import online_factory
from whisperlivekit.wyoming_server import supported_languages


def _write_safetensors(path, tensors):
    header, data = {}, b''
    for name, array in tensors.items():
        raw = array.astype(np.float16).tobytes()
        header[name] = {'dtype': 'F16', 'shape': list(array.shape), 'data_offsets': [len(data), len(data) + len(raw)]}
        data += raw
    encoded = json.dumps({'__metadata__': {'format': 'np'}, **header}).encode()
    path.write_bytes(len(encoded).to_bytes(8, 'little') + encoded + data)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """The engine over an encoder that hears nothing, and networks that say so."""
    import onnxruntime

    (tmp_path / 'onnx').mkdir()
    (tmp_path / asr_onnx.MODEL_FILES[0]).touch()
    size = {'decoder.prediction.embed.weight': (4096, 2), 'joint.enc.weight': (2, 1024), 'joint.enc.bias': (2,),
            'joint.pred.weight': (2, 2), 'joint.pred.bias': (2,), 'joint.joint_net.2.weight': (4096, 2),
            'joint.joint_net.2.bias': (4096,)}
    for layer in (0, 1):
        for source in ('ih', 'hh'):
            size[f'decoder.prediction.dec_rnn.lstm.weight_{source}_l{layer}'] = (8, 2)
            size[f'decoder.prediction.dec_rnn.lstm.bias_{source}_l{layer}'] = (8,)
    weights = {name: np.zeros(shape) for name, shape in size.items()}
    weights['joint.joint_net.2.bias'][4095] = 1.0
    _write_safetensors(tmp_path / 'transducer.safetensors', weights)
    (tmp_path / 'vocab.json').write_text(json.dumps({str(i): f'▁{i}' for i in range(4095)}))
    calls = []

    def session(path, options, providers):
        assert providers == ['CPUExecutionProvider']

        def run(outputs, inputs):
            calls.append(inputs)
            frames = inputs['attention_mask'].shape[1]
            return np.zeros((1, 1024, frames), np.float32), np.array([-(-inputs['mel_length'][0] // 8)])

        return SimpleNamespace(run=run)

    monkeypatch.setattr(onnxruntime, 'InferenceSession', session)
    return SimpleNamespace(asr=asr_onnx.OnnxNemotronASR('fr', model_dir=tmp_path), calls=calls)


def test_a_session_gives_the_encoder_what_it_was_exported_for(engine):
    args = SimpleNamespace(backend='nemotron-onnx', backend_policy='simulstreaming')
    session = online_factory(args, engine.asr, language='pt-BR')
    session.insert_audio_chunk(np.random.default_rng(0).normal(size=16_000), 1.0)
    assert session.process_iter()[0] == []
    session.finish()
    inputs = engine.calls[0]
    assert inputs['prompt_id'].tolist() == [asr_onnx.PROMPTS['pt-BR']]
    # 1.12 s: a chunk and its right context.
    assert inputs['mel'].shape == (1, 128, 113) and inputs['mel_length'].tolist() == [112]
    assert inputs['attention_mask'].shape == (1, 15, 15)
    assert {name: array.dtype.name for name, array in inputs.items()} == {
        'mel': 'float32', 'mel_length': 'int32', 'prompt_id': 'int32', 'attention_mask': 'int32'}
    automatic = online_factory(args, engine.asr, language='auto')
    automatic.insert_audio_chunk(np.zeros(16_000), 1.0)
    automatic.finish()
    assert engine.calls[-1]['prompt_id'].tolist() == [127]


def test_each_chunk_looks_at_its_own_context():
    mask = asr_onnx.attention_mask(12, 4, 2, 3)
    seen = [np.flatnonzero(row).tolist() for row in mask]
    assert seen[0] == seen[1] == list(range(0, 5))
    assert seen[6] == seen[7] == list(range(2, 11))
    assert seen[11] == list(range(6, 12))


def test_features_are_normalized_over_the_audio_alone():
    mel, heard = asr_onnx.features(np.random.default_rng(0).normal(size=1600).astype(np.float32))
    assert mel.shape == (128, 11) and heard == 10
    np.testing.assert_allclose(mel[:, :10].mean(1), 0, atol=1e-4)
    np.testing.assert_allclose(mel[:, :10].std(1, ddof=1), 1, atol=1e-3)
    assert not mel[:, 10].any()


def test_the_features_match_librosa_filters():
    librosa = pytest.importorskip('librosa')
    np.testing.assert_allclose(asr_onnx._FILTERS, librosa.filters.mel(sr=16_000, n_fft=512, n_mels=128), atol=1e-6)


def test_an_unknown_language_fails_before_the_download():
    with pytest.raises(ValueError, match="'zh' is not supported"):
        asr_onnx.OnnxNemotronASR('zh')


def test_a_model_folder_is_checked_before_it_is_opened(tmp_path):
    with pytest.raises(FileNotFoundError, match="takes a local folder.*vocab.json"):
        asr_onnx.OnnxNemotronASR(model_dir='nvidia/some-model')


def test_wyoming_announces_the_languages_of_the_model():
    languages = supported_languages(WhisperLiveKitConfig(backend='nemotron-onnx'))
    assert len(languages) == 25 and {'en', 'fr', 'uk'} <= set(languages) and 'ar' not in languages


def test_the_backend_takes_a_vocabulary(tmp_path):
    (tmp_path / 'names.txt').write_text('Tsunakawa\n')
    WhisperLiveKitConfig(backend='nemotron-onnx', vocabulary=str(tmp_path / 'names.txt'))
    assert declared_capabilities('nemotron-onnx').takes_vocabulary
