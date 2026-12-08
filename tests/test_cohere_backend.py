"""Cohere model selection and timestamped LocalAgreement transcription."""

import sys
from fnmatch import fnmatch
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.parse_args import parse_args


@pytest.mark.parametrize(
    ("spec", "repo"),
    [
        ("cohere", "CohereLabs/cohere-transcribe-2.0"),
        ("cohere:nano", "CohereLabs/cohere-transcribe-2.0-nano"),
    ],
)
def test_run_and_pull_select_the_same_checkpoint(spec, repo):
    from whisperlivekit.cli import _resolve_pull_target, _resolve_run_spec

    backend, model = _resolve_run_spec(spec)
    argv = ["--backend", backend, "--language", "pl"]
    if model is not None:
        argv.extend(["--model", model])
    config = parse_args(argv)
    assert config.backend_policy == "localagreement"
    assert config.model_size == repo
    assert [(backend, target) for backend, target, _ in _resolve_pull_target(spec)] == [("cohere", repo)]


@pytest.mark.parametrize(
    "options",
    [
        {"lan": "ru"},
        {"direct_english_translation": True},
        {"lan": "auto", "buffer_trimming": "sentence"},
    ],
)
def test_server_rejects_unsupported_cohere_options(options):
    with pytest.raises(ValueError, match="(?i)(cohere|language)"):
        WhisperLiveKitConfig(backend="cohere", **options)


@pytest.fixture
def cohere_loaders(monkeypatch):
    import torch

    class Inputs(dict):
        def to(self, *args, **kwargs):
            return self

    processor = Mock()
    processor.word_start_token = "▁"
    processor.alignment_tokenizer.convert_tokens_to_ids.return_value = 3
    processor.apply_transcription_request.return_value = Inputs(
        attention_mask=torch.ones(1, 100),
        audio_chunk_index=[(0, None)],
        input_features=torch.zeros(1, 100, 128),
    )
    model = Mock(device=torch.device("cpu"), dtype=torch.float32)
    model.config.alignment_head_config.vocab_size = 4
    model.to.return_value = model
    model.eval.return_value = model
    model.generate.return_value = SimpleNamespace(sequences=[[1, 2]], alignment_logits=object())
    model_loader = Mock()
    model_loader.from_pretrained.return_value = model
    processor_loader = Mock()
    processor_loader.from_pretrained.return_value = processor
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        CohereAsrV2ForConditionalGeneration=model_loader, CohereAsrV2Processor=processor_loader,
    ))
    return model_loader, processor_loader


@pytest.fixture
def cohere_engine(cohere_loaders, tmp_path):
    from whisperlivekit.core import TranscriptionEngine

    model_loader, processor_loader = cohere_loaders

    TranscriptionEngine.reset()
    try:
        engine = TranscriptionEngine(
            backend="cohere", model_dir=str(tmp_path), lan="en", vac=False, warmup_file="",
        )
        assert model_loader.from_pretrained.call_args.args[0] == str(tmp_path)
        assert processor_loader.from_pretrained.call_args.args[0] == str(tmp_path)
        yield engine, engine.asr.model, engine.asr.processor
    finally:
        TranscriptionEngine.reset()


def test_hub_checkpoint_loads_model_and_processor_from_one_snapshot(cohere_loaders, monkeypatch, tmp_path):
    from whisperlivekit.cli import cmd_pull
    from whisperlivekit.cohere_backend import CohereASR

    model_loader, processor_loader = cohere_loaders
    repo = "CohereLabs/cohere-transcribe-2.0-nano"
    snapshot = str(tmp_path / "snapshot")
    cache_dir = str(tmp_path / "custom-cache")
    download = Mock(return_value=snapshot)
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    assert cmd_pull("cohere:nano") == 0
    CohereASR(lan="pl", model_name_or_path=repo, cache_dir=cache_dir)

    assert len(download.call_args_list) == 2
    for call in download.call_args_list:
        assert call.args == (repo,)
        for required in ("model.safetensors", "tokenizer.json", "alignment_tokenizer/tokenizer.json"):
            assert any(fnmatch(required, pattern) for pattern in call.kwargs["allow_patterns"])
    assert download.call_args.kwargs["cache_dir"] == cache_dir
    for loader in (model_loader, processor_loader):
        assert loader.from_pretrained.call_args.args == (snapshot,)


@pytest.mark.parametrize("blank_id", [None, 42], ids=["missing-tokenizer", "wrong-vocabulary"])
def test_wrong_alignment_tokenizer_is_rejected_at_startup(cohere_loaders, tmp_path, blank_id):
    from whisperlivekit.cohere_backend import CohereASR

    _, processor_loader = cohere_loaders
    processor = processor_loader.from_pretrained.return_value
    if blank_id is None:
        processor.alignment_tokenizer = None
    else:
        processor.alignment_tokenizer.convert_tokens_to_ids.return_value = blank_id
    with pytest.raises(ValueError, match="alignment tokenizer"):
        CohereASR(lan="pl", model_name_or_path=str(tmp_path))


def test_streams_agreed_words_and_flushes_tail_with_native_times(cohere_engine):
    from whisperlivekit.core import online_factory

    engine, model, processor = cohere_engine
    polish = online_factory(engine.args, engine.asr, language="pl")
    auto = online_factory(engine.args, engine.asr, language="auto")
    audio = np.zeros(16000, dtype=np.float32)
    chunks = [
        {"text": "Dzień", "timestamp": (0.12, 0.35)},
        {"text": "dobry!", "timestamp": (0.42, 0.73)},
    ]
    processor.decode.return_value = ["Dzień dobry!"]
    processor.align_word_timestamps.return_value = [{"text": "Dzień dobry!", "chunks": chunks}]
    polish.insert_audio_chunk(audio)
    assert polish.process_iter()[0] == []
    assert polish.get_buffer().text.strip() == "Dzień dobry!"
    assert processor.apply_transcription_request.call_args.kwargs["language"] == "pl"
    assert model.generate.call_args.kwargs["return_alignment_logits"] is True

    processor.decode.return_value = ["你好！"]
    processor.align_word_timestamps.return_value = [{
        "text": "你好！",
        "chunks": [{"text": "你", "timestamp": (0.1, 0.3)}, {"text": "好", "timestamp": (0.3, 0.5)}],
    }]
    auto.insert_audio_chunk(audio)
    assert auto.process_iter()[0] == []
    tokens, end = auto.finish()
    assert "".join(token.text for token in tokens) == "你好！"
    assert end == 1
    assert processor.apply_transcription_request.call_args.kwargs["language"] is None

    text = "Dzień dobry! Cześć."
    processor.decode.return_value = [text]
    processor.align_word_timestamps.return_value = [{
        "text": text, "chunks": [*chunks, {"text": "Cześć.", "timestamp": (1.2, 1.5)}],
    }]
    polish.insert_audio_chunk(audio)
    committed, end = polish.process_iter()
    tail, final_end = polish.finish()
    assert end == final_end == 2
    assert [token.text.strip() for token in committed] == ["Dzień", "dobry!"]
    assert "".join(token.text for token in committed + tail).strip() == text
    assert [(token.start, token.end) for token in committed + tail] == [(0.12, 0.35), (0.42, 0.73), (1.2, 1.5)]
    assert {token.detected_language for token in committed + tail} == {"pl"}
    assert engine.asr.original_language == "en"

    with pytest.raises(ValueError):
        online_factory(engine.args, engine.asr, language="ru")


def test_unaligned_repeat_keeps_the_native_time_on_the_correct_occurrence(cohere_engine):
    engine, _, processor = cohere_engine
    text = "Raz, dwa dwa trzy."
    processor.decode.return_value = [text]
    processor.align_word_timestamps.return_value = [{
        "text": text,
        "chunks": [
            {"text": "Raz,", "timestamp": (0.1, 0.3)},
            {"text": "dwa", "timestamp": (0.62, 0.74)},
            {"text": "trzy.", "timestamp": (0.8, 1.0)},
        ],
        "unaligned_words": [{"text": "dwa", "index": 1}],
    }]
    result = engine.asr.transcribe(np.zeros(16000, dtype=np.float32))
    words = engine.asr.ts_words(result)
    assert "".join(token.text for token in words).strip() == text
    assert [token.text.strip() for token in words] == ["Raz,", "dwa", "dwa", "trzy."]
    assert (words[2].start, words[2].end) == (0.62, 0.74)
    assert 0.3 <= words[1].start <= words[1].end <= 0.62
    assert engine.asr.segments_end_ts(result) == [1.0]
