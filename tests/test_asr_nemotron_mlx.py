"""What the MLX engine gives the transducer session (``tests/test_transducer.py``)."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip('mlx.core')
pytest.importorskip('mlx_audio')

from whisperlivekit.asr_mlx_audio import (  # noqa: E402
    NEMOTRON_PROFILE,
    UNIFIED_PROFILE,
    MlxAudioASR,
    _open_encoder,
    _rnnt_context,
    _transducer,
    profile_for,
)


@pytest.fixture(autouse=True)
def on_the_cpu():
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous_device)


def test_the_loaded_model_decides_what_its_attention_context_means():
    cached, buffered = SimpleNamespace(buffered=False), SimpleNamespace(buffered=True)
    assert _rnnt_context(cached, None) == [56, 6]
    assert _rnnt_context(buffered, None) == [70, 7, 7]
    assert _rnnt_context(buffered, [70, 2, 5]) == [70, 2, 5]
    for model, context in ((cached, [70, 7, 7]), (buffered, [56, 6])):
        with pytest.raises(ValueError, match='attention context'):
            _rnnt_context(model, context)


def test_only_the_unified_model_shows_words_before_it_commits_them():
    for model, profile in (('mlx-community/nemotron-3.5-asr-streaming-0.6b', NEMOTRON_PROFILE),
                           ('mlx-community/nemotron-labs-unified-asr-0.6b-8bit', UNIFIED_PROFILE)):
        assert profile_for(model) is profile
    assert UNIFIED_PROFILE.capabilities().emits_provisionals
    assert not NEMOTRON_PROFILE.capabilities().emits_provisionals


def test_windows_of_any_length_are_encoded_at_one_size(monkeypatch):
    from mlx_audio.stt.models.nemotron_asr import audio

    # One value per 10 ms hop, then one per 80 ms frame.
    monkeypatch.setattr(audio, 'log_mel_spectrogram',
                        lambda samples, config: samples[::160].reshape(1, -1, 1))
    shapes = []

    def encoder(mel, lengths, att_context_size):
        shapes.append(mel.shape)
        return mel[:, ::8], (lengths + 7) // 8

    model = SimpleNamespace(
        buffered=True, compute_dtype=mx.float32, encoder=encoder,
        encoder_config=SimpleNamespace(subsampling_factor=8),
        preprocessor_config=SimpleNamespace(hop_length=160),
        apply_prompt=lambda encoded, language: encoded)
    stream = _open_encoder(model, [6, 2, 2], 'fr-FR')
    sounds = np.repeat(np.arange(1.0, 31.0), 1280)
    frames = stream.push(sounds[:1280 * 5 + 400]) + stream.push(sounds[1280 * 5 + 400:])
    assert stream.ahead[:, 0].tolist() == [27, 28]
    frames += stream.push(np.empty(0), final=True)
    assert np.concatenate(frames)[:, 0].tolist() == list(range(1, 31))
    assert {shape[1] for shape in shapes} == {81}


@pytest.mark.parametrize('bits', [None, 8])
def test_the_small_networks_are_those_of_the_model(bits):
    import mlx.nn as nn
    from mlx_audio.stt.models.nemotron_asr.config import JointArgs, PredictArgs
    from mlx_audio.stt.models.nemotron_asr.rnnt import JointNetwork, PredictNetwork

    mx.random.seed(0)

    class Model(nn.Module):
        vocabulary = [f'▁{i}' for i in range(63)]
        blank_id, max_symbols = 63, 10

        def __init__(self):
            super().__init__()
            self.decoder = PredictNetwork(PredictArgs(
                blank_as_pad=True, vocab_size=63, pred_hidden=64, pred_rnn_layers=2))
            self.joint = JointNetwork(JointArgs(
                num_classes=63, activation='relu', encoder_hidden=128, pred_hidden=64, joint_hidden=64))

    model = Model()
    if bits:
        nn.quantize(model, group_size=64, bits=bits)
    networks, state, hidden, last = _transducer(model), None, None, None
    frame = mx.random.normal((1, 1, 128))
    for token in (63, 5, 17):
        state = networks.start if state is None else networks.advance(state, token)
        last = None if token == 63 else mx.array([[token]])
        predicted, hidden = model.decoder(last, hidden)
        wanted = np.array(model.joint(frame, predicted)).reshape(-1)
        logits = networks.logits(networks.project(np.array(frame[0]))[0], state.prediction)
        np.testing.assert_allclose(logits, wanted, atol=1e-4)


def test_phrases_are_cut_by_the_tokenizer_of_the_model(tmp_path, monkeypatch):
    # Nemotron 3.5 has a unigram model: its vocabulary alone does not say how it cuts words.
    (tmp_path / 'tokenizer.model').touch()
    monkeypatch.setitem(sys.modules, 'sentencepiece', SimpleNamespace(
        SentencePieceProcessor=lambda model_file: SimpleNamespace(encode=lambda text: (model_file, text))))
    asr = MlxAudioASR.__new__(MlxAudioASR)
    asr.model_id, asr._sentencepiece = str(tmp_path), None
    assert asr.encode_text('Tsunakawa') == (str(tmp_path / 'tokenizer.model'), 'Tsunakawa')
