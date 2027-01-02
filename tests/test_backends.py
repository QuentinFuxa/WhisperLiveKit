"""Backend adapters: loading, timestamps, session state, and boundary regressions."""

import asyncio
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from whisperlivekit.caption_events import EventTap


def _base_simul_kwargs(**overrides):
    kwargs = {
        "warmup_file": "",
        "min_chunk_size": 0.1,
        "model_size": "tiny",
        "model_cache_dir": None,
        "model_dir": None,
        "model_path": None,
        "encoder_model_path": None,
        "decoder_model_path": None,
        "lora_path": None,
        "lan": "en",
        "direct_english_translation": False,
        "disable_fast_encoder": False,
        "custom_alignment_heads": None,
        "frame_threshold": 25,
        "beams": 1,
        "decoder_type": None,
        "audio_max_len": 30.0,
        "audio_min_len": 0.0,
        "cif_ckpt_path": None,
        "never_fire": False,
        "init_prompt": None,
        "static_init_prompt": None,
        "max_context_tokens": None,
        "backend": "faster-whisper",
    }
    kwargs.update(overrides)
    return kwargs


def _make_ct2_dir(tmp_path):
    model_dir = tmp_path / "ct2"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"ct2")
    (model_dir / "vocabulary.json").write_text("{}", encoding="utf-8")
    return model_dir


def _make_pytorch_dir(tmp_path):
    model_dir = tmp_path / "pytorch"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"torch")
    return model_dir


def _make_mlx_dir(tmp_path):
    model_dir = tmp_path / "mlx"
    model_dir.mkdir()
    (model_dir / "weights.npz").write_bytes(b"mlx")
    return model_dir


def _patch_simul_loaders(monkeypatch):
    import whisperlivekit.simul_whisper.backend as backend

    load_calls = []

    class FakeWhisperModel:
        def __init__(self, model_ref, **kwargs):
            self.model_ref = model_ref
            self.kwargs = kwargs

    def fake_load_model(name, **kwargs):
        load_calls.append((name, kwargs))
        return SimpleNamespace(model_ref=name)

    monkeypatch.setattr(backend, "HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(backend, "WhisperModel", FakeWhisperModel)
    monkeypatch.setattr(backend, "load_model", fake_load_model)
    return backend, load_calls


def test_simulstreaming_uses_explicit_ct2_encoder_path(tmp_path, monkeypatch):
    backend, load_calls = _patch_simul_loaders(monkeypatch)
    ct2_dir = _make_ct2_dir(tmp_path)

    asr = backend.SimulStreamingASR(
        **_base_simul_kwargs(encoder_model_path=str(ct2_dir))
    )

    assert asr.encoder_backend == "faster-whisper"
    assert asr.fw_encoder.model_ref == str(ct2_dir)
    assert load_calls[0][0] == "tiny"
    assert load_calls[0][1]["decoder_only"] is True
    assert asr.cfg.decoder_type == "greedy"


def test_simulstreaming_uses_separate_encoder_and_decoder_paths(tmp_path, monkeypatch):
    backend, load_calls = _patch_simul_loaders(monkeypatch)
    ct2_dir = _make_ct2_dir(tmp_path)
    pytorch_dir = _make_pytorch_dir(tmp_path)

    asr = backend.SimulStreamingASR(
        **_base_simul_kwargs(
            encoder_model_path=str(ct2_dir),
            decoder_model_path=str(pytorch_dir),
            decoder_type="beam",
            beams=3,
        )
    )

    assert asr.fw_encoder.model_ref == str(ct2_dir)
    assert load_calls[0][0] == str(pytorch_dir)
    assert load_calls[0][1]["decoder_only"] is True
    assert asr.cfg.decoder_type == "beam"
    assert asr.cfg.beam_size == 3
    with pytest.raises(ValueError, match="greedy decoder requires"):
        backend.SimulStreamingASR(**_base_simul_kwargs(decoder_type="greedy", beams=3))


def test_simulstreaming_legacy_model_path_rejects_ct2_only_dir(tmp_path, monkeypatch):
    backend, _ = _patch_simul_loaders(monkeypatch)
    ct2_dir = _make_ct2_dir(tmp_path)

    with pytest.raises(FileNotFoundError, match="--encoder-model-path"):
        backend.SimulStreamingASR(
            **_base_simul_kwargs(model_path=str(ct2_dir))
        )


def test_simulstreaming_uses_explicit_mlx_encoder_path(tmp_path, monkeypatch):
    import whisperlivekit.simul_whisper.backend as backend

    mlx_dir = _make_mlx_dir(tmp_path)
    pytorch_dir = _make_pytorch_dir(tmp_path)
    load_calls = []
    mlx_calls = []

    def fake_load_model(name, **kwargs):
        load_calls.append((name, kwargs))
        return SimpleNamespace(model_ref=name)

    def fake_load_mlx_encoder(path_or_hf_repo):
        mlx_calls.append(path_or_hf_repo)
        return SimpleNamespace(model_ref=path_or_hf_repo)

    monkeypatch.setattr(backend, "HAS_MLX_WHISPER", True)
    monkeypatch.setattr(backend, "load_mlx_encoder", fake_load_mlx_encoder, raising=False)
    monkeypatch.setattr(backend, "load_model", fake_load_model)

    asr = backend.SimulStreamingASR(
        **_base_simul_kwargs(
            backend="mlx-whisper",
            encoder_model_path=str(mlx_dir),
            decoder_model_path=str(pytorch_dir),
        )
    )

    assert asr.encoder_backend == "mlx-whisper"
    assert mlx_calls == [str(mlx_dir)]
    assert load_calls[0][0] == str(pytorch_dir)


class FakeSimulStreamingModel:
    def __init__(self, batches):
        self.batches = list(batches)
        self.cfg = SimpleNamespace(language="en")
        self.refresh_calls = []
        self.global_time_offset = 0.0
        self.audio = []
        self.state = SimpleNamespace(segments=self.audio)
        self.padded = []
        self.is_last = []
        self.forced_language = []
        self.languages_forgotten = 0
        self.restarts = 0

    def insert_audio(self, audio):
        self.audio.append(audio)
        if not np.any(np.asarray(audio)):
            self.padded.append(len(audio))

    def infer(self, is_last=False, force_language=False):
        self.is_last.append(is_last)
        self.forced_language.append(force_language)
        return self.batches.pop(0) if self.batches else []

    def forget_language(self):
        self.languages_forgotten += 1

    def restart_decoding(self):
        self.restarts += 1

    def refresh_segment(self, complete=False):
        self.refresh_calls.append(complete)


def _make_simul_processor(model, end=0.0):
    from whisperlivekit.simul_whisper.backend import SimulStreamingOnlineProcessor

    processor = object.__new__(SimulStreamingOnlineProcessor)
    processor.asr = SimpleNamespace()
    processor.model = model
    processor.end = end
    processor.buffer = []
    processor._last_committed_end = 0.0
    processor._last_word_end = 0.0
    processor._recent_words = []
    processor._audio_since_boundary = False
    processor._paused = False
    return processor


def test_simulstreaming_filters_rewound_words_after_committed_time():
    from whisperlivekit.timed_objects import ASRToken

    model = FakeSimulStreamingModel(
        [
            [
                ASRToken(10.00, 10.10, " hello"),
                ASRToken(10.20, 10.30, " world"),
            ],
            [
                ASRToken(9.50, 9.60, " stale"),
                ASRToken(10.35, 10.45, " again"),
                ASRToken(10.25, 10.35, " stale2"),
                ASRToken(10.50, 10.60, " now"),
            ],
        ]
    )
    processor = _make_simul_processor(model, end=11.0)

    first, _ = processor.process_iter()
    second, _ = processor.process_iter()

    assert [token.text for token in first] == [" hello", " world"]
    assert [token.text for token in second] == [" again", " now"]
    assert processor._last_committed_end == pytest.approx(10.60)
    assert model.refresh_calls == []


def test_simulstreaming_keeps_minor_intra_batch_timestamp_jitter():
    from whisperlivekit.timed_objects import ASRToken

    model = FakeSimulStreamingModel(
        [
            [
                ASRToken(1.00, 1.10, " concord"),
                ASRToken(1.60, 1.70, " returned"),
                ASRToken(2.20, 2.30, " its"),
                ASRToken(2.18, 2.28, " place"),
                ASRToken(2.50, 2.60, " amidst"),
            ]
        ]
    )
    processor = _make_simul_processor(model, end=3.0)

    tokens, _ = processor.process_iter()

    assert [token.text for token in tokens] == [
        " concord",
        " returned",
        " its",
        " place",
        " amidst",
    ]
    assert model.refresh_calls == []


def test_simulstreaming_resets_when_all_words_rewind_far_behind():
    from whisperlivekit.timed_objects import ASRToken

    model = FakeSimulStreamingModel(
        [[ASRToken(186.0, 186.1, " old"), ASRToken(187.0, 187.1, " text")]]
    )
    processor = _make_simul_processor(model, end=195.0)
    processor._last_committed_end = 191.2

    tokens, processed_upto = processor.process_iter()

    assert tokens == []
    assert processed_upto == 195.0
    assert model.refresh_calls == [True]
    assert model.global_time_offset == 195.0
    assert processor.buffer == []


def test_simulstreaming_pads_audio_cut_without_a_pause_before_the_last_decode():
    from whisperlivekit.timed_objects import ASRToken

    # The decoder holds back tokens that attend to the end of its buffer: the
    # last word of a stream that stops abruptly needs silence after it.
    model = FakeSimulStreamingModel([[ASRToken(6.9, 7.4, " think"), ASRToken(7.4, 7.5, "?")]])
    processor = _make_simul_processor(model)
    processor.insert_audio_chunk(np.ones(1600, dtype=np.float32), 7.16)

    tokens, processed_upto = processor.finish()

    assert model.padded == [4800]
    assert [len(chunk) for chunk in model.audio] == [1600]
    assert model.is_last == [True]
    assert [token.text for token in tokens] == [" think", "?"]
    # The padding is not stream time.
    assert processed_upto == 7.16
    assert max(token.end for token in tokens) == 7.16
    assert all(token.start <= token.end for token in tokens)


def test_simulstreaming_flush_keeps_the_audio_context():
    from whisperlivekit.timed_objects import ASRToken

    model = FakeSimulStreamingModel([[ASRToken(2.0, 2.4, " hello")], [ASRToken(3.1, 3.4, " again")]])
    processor = _make_simul_processor(model)
    processor.insert_audio_chunk(np.ones(1600, dtype=np.float32), 2.5)

    flushed, _ = processor.flush_utterance()

    # Only the padding leaves the buffer: a word cut by the flush is heard
    # whole when the stream goes on, instead of twice or in two halves.
    assert [token.text for token in flushed] == [" hello"]
    assert [len(chunk) for chunk in model.audio] == [1600]
    assert model.refresh_calls == []
    assert model.global_time_offset == 0.0

    processor.insert_audio_chunk(np.ones(1600, dtype=np.float32), 3.5)
    resumed, _ = processor.process_iter()
    assert [token.text for token in resumed] == [" again"]


def test_simulstreaming_flush_gives_the_words_that_wait_for_a_language():
    from whisperlivekit.timed_objects import ASRToken

    def words(language):
        return [ASRToken(1.0, 1.4, " bonjour", detected_language=language)]

    model = FakeSimulStreamingModel([words(None), words("fr")])
    model.cfg.language = "auto"
    model.state.detected_language = None
    processor = _make_simul_processor(model)
    processor.insert_audio_chunk(np.ones(1600, dtype=np.float32), 2.0)

    # A short turn: the pause comes before there is enough speech to tell the language.
    paused, _ = processor.start_silence()
    assert paused == []
    assert processor.buffer
    flushed, _ = processor.flush_utterance()

    assert [token.text for token in flushed] == [" bonjour"]
    assert model.forced_language == [False, True]
    # The guess does not hold for what follows, which starts a new segment.
    assert processor.buffer == []
    assert model.languages_forgotten == 1
    assert model.refresh_calls == [True]
    assert model.global_time_offset == 2.0


def test_simulstreaming_flush_does_not_keep_a_language_guessed_on_too_little_speech():
    from whisperlivekit.timed_objects import ASRToken

    held = ASRToken(0.2, 0.4, " bon", detected_language=None)
    # Half a second into the speech. In the middle of a sentence, nobody guesses. When the
    # speaker has finished, the guess finds no word, or there was none to begin with.
    for turn_over, batches, guesses in ((False, [[held]], 0), (True, [[held], []], 1), (True, [[]], 0)):
        model = FakeSimulStreamingModel(batches)
        model.cfg.language = "auto"
        model.state.detected_language = None
        processor = _make_simul_processor(model)
        processor.insert_audio_chunk(np.ones(1600, dtype=np.float32), 0.5)

        flush = processor.flush_turn if turn_over else processor.flush_utterance
        assert flush()[0] == []

        assert model.forced_language.count(True) == model.languages_forgotten == model.restarts == guesses
        # The start of the speech is still there for the next decode.
        assert [len(chunk) for chunk in model.audio] == [1600]
        assert model.refresh_calls == []


def test_simulstreaming_does_not_decode_again_after_a_pause():
    from whisperlivekit.timed_objects import ASRToken

    model = FakeSimulStreamingModel([[ASRToken(1.0, 1.4, " hello")], [ASRToken(1.5, 1.9, " thanks")]])
    processor = _make_simul_processor(model)
    processor.insert_audio_chunk(np.ones(1600, dtype=np.float32), 2.0)

    paused, _ = processor.start_silence()
    finished, _ = processor.finish()

    # The pause already ended in silence and was decoded; padding it again
    # would only ask the model to transcribe silence.
    assert [token.text for token in paused] == [" hello"]
    assert finished == []
    assert [len(chunk) for chunk in model.audio] == [1600]


def test_simulstreaming_decodes_a_token_held_back_at_a_short_pause():
    from whisperlivekit.timed_objects import ASRToken

    model = FakeSimulStreamingModel([[ASRToken(1.0, 1.4, " hello")], [ASRToken(1.4, 1.5, ".")]])
    processor = _make_simul_processor(model)
    processor.insert_audio_chunk(np.ones(1600, dtype=np.float32), 1.5)

    processor.start_silence()
    processor.end_silence(0.5, 1.5)
    finished, _ = processor.finish()

    # The pause is in the buffer now, so the stream end decodes once more.
    assert [token.text for token in finished] == ["."]
    assert model.is_last == [True, True]


def test_simulstreaming_detects_the_language_before_a_long_pause_drops_the_audio():
    from whisperlivekit.timed_objects import ASRToken

    model = FakeSimulStreamingModel([
        [ASRToken(0.5, 0.9, " (speaking in foreign language)")],
        [ASRToken(0.5, 0.9, " Bonjour", detected_language="fr")],
    ])
    model.cfg.language = "auto"
    processor = _make_simul_processor(model)
    processor.insert_audio_chunk(np.ones(1600, dtype=np.float32), 1.0)

    # Too little speech to detect the language: the words stay provisional.
    assert processor.start_silence() == ([], 1.0)
    assert processor.get_buffer().text == " (speaking in foreign language)"

    # A short pause keeps the audio, so they can still be decoded again.
    assert processor.end_silence(1.0, 1.0) == []
    assert model.forced_language == [False]

    # A long pause drops the audio: detect now, and commit words in that language.
    assert [token.text for token in processor.end_silence(6.0, 2.0)] == [" Bonjour"]
    assert model.forced_language == [False, True]
    assert model.refresh_calls == [True]
    assert processor.get_buffer().text == ""
    # Such a short phrase does not settle the language of the whole session.
    assert model.languages_forgotten == 1


def test_simulstreaming_resets_repetition_loop_before_emitting_words():
    from whisperlivekit.timed_objects import ASRToken

    phrase = [" Det", " ar", " en", " ny", " kriska", " klimat"]
    tokens = [
        ASRToken(idx * 0.2, idx * 0.2 + 0.1, word)
        for idx, word in enumerate(phrase * 3)
    ]
    model = FakeSimulStreamingModel([tokens])
    processor = _make_simul_processor(model, end=42.0)

    emitted, processed_upto = processor.process_iter()

    assert emitted == []
    assert processed_upto == 42.0
    assert model.refresh_calls == [True]
    assert model.global_time_offset == 42.0
    assert processor._last_committed_end == 0.0


def test_simulstreaming_detects_repetition_across_small_batches():
    from whisperlivekit.timed_objects import ASRToken

    batches = []
    phrase = [" Det", " ar", " en", " ny", " kriska", " klimat"]
    for repeat in range(3):
        batches.append(
            [
                ASRToken(repeat * 2.0 + idx * 0.2, repeat * 2.0 + idx * 0.2 + 0.1, word)
                for idx, word in enumerate(phrase)
            ]
        )
    model = FakeSimulStreamingModel(batches)
    processor = _make_simul_processor(model, end=10.0)

    first, _ = processor.process_iter()
    second, _ = processor.process_iter()
    third, _ = processor.process_iter()

    assert len(first) == 6
    assert len(second) == 6
    assert third == []
    assert model.refresh_calls == [True]


def test_simulstreaming_words_follow_one_another_while_checks_use_attended_times():
    from whisperlivekit.timed_objects import ASRToken

    model = FakeSimulStreamingModel(
        [
            [
                ASRToken(10.00, 10.30, " one", spoken=(9.80, 10.15)),
                ASRToken(10.30, 10.60, " two", spoken=(10.10, 10.40)),
            ],
            [
                ASRToken(10.40, 10.50, " two", spoken=(10.40, 10.50)),
                ASRToken(10.90, 11.00, " three", spoken=(10.35, 10.80)),
            ],
        ]
    )
    processor = _make_simul_processor(model, end=11.0)

    words = processor.process_iter()[0] + processor.process_iter()[0]

    assert [(word.text, word.start, word.end) for word in words] == [
        (" one", 9.80, 10.15),
        (" two", 10.15, 10.40),
        (" three", 10.40, 10.80),
    ]


def _make_alignatt_timestamp_tester(offset=0.0):
    from whisperlivekit.simul_whisper.align_att_base import AlignAttBase

    class TimestampAligner(AlignAttBase):
        pass

    TimestampAligner.__abstractmethods__ = frozenset()
    aligner = TimestampAligner()
    aligner.state = SimpleNamespace(
        speaker=2,
        detected_language="en",
        global_time_offset=offset,
        pending_incomplete_tokens=[],
        pending_incomplete_token_timestamps=[],
        pending_retries=0,
    )
    return aligner


def test_alignatt_word_end_uses_next_word_timestamp_with_offset():
    aligner = _make_alignatt_timestamp_tester(offset=10.0)

    tokens = aligner._build_timestamped_words(
        split_words=[" hello", " world"],
        split_tokens=[[101, 102], [103]],
        token_timestamps=[0.50, 0.70, 1.20],
    )

    assert tokens[0].start == pytest.approx(10.50)
    assert tokens[0].end == pytest.approx(11.20)
    assert tokens[1].start == pytest.approx(11.20)
    assert tokens[1].end == pytest.approx(11.30)
    assert tokens[0].end <= tokens[1].start


def test_alignatt_final_multitoken_word_uses_last_token_timestamp_fallback():
    aligner = _make_alignatt_timestamp_tester()

    tokens = aligner._build_timestamped_words(
        split_words=[" longer"],
        split_tokens=[[201, 202]],
        token_timestamps=[2.00, 2.34],
    )

    assert tokens[0].start == pytest.approx(2.00)
    assert tokens[0].end == pytest.approx(2.44)


def test_alignatt_single_token_word_keeps_short_numeric_end():
    aligner = _make_alignatt_timestamp_tester()

    tokens = aligner._build_timestamped_words(
        split_words=[" word"],
        split_tokens=[[301]],
        token_timestamps=[4.00],
    )

    assert tokens[0].start == pytest.approx(4.00)
    assert tokens[0].end == pytest.approx(4.10)


def test_alignatt_pending_utf8_tokens_preserve_original_timestamps():
    aligner = _make_alignatt_timestamp_tester()

    aligner._handle_pending_tokens(
        split_words=[" caf\ufffd"],
        split_tokens=[[401, 402]],
        token_timestamps=[3.20, 3.24],
        token_starts=[3.02, 3.10, 3.60],
    )
    assert aligner.state.pending_incomplete_tokens == [401, 402]
    assert aligner.state.pending_incomplete_token_timestamps == [3.20, 3.24]
    assert aligner.state.pending_incomplete_token_starts == [3.02, 3.10]

    merged_tokens, merged_timestamps = aligner._prepend_pending_tokens(
        tokens_to_split=[403, 404],
        token_timestamps=[4.00, 4.12],
    )
    assert merged_tokens == [401, 402, 403, 404]
    assert merged_timestamps == [3.20, 3.24, 4.00, 4.12]

    words = aligner._build_timestamped_words(
        split_words=[" cafe", " next"],
        split_tokens=[[401, 402, 403], [404]],
        token_timestamps=merged_timestamps,
    )

    assert words[0].start == pytest.approx(3.20)
    assert words[0].end == pytest.approx(4.12)


def test_alignatt_words_start_with_their_attention_and_end_before_a_pause():
    import torch

    aligner = _make_alignatt_timestamp_tester(offset=100.0)
    aligner.state.cumulative_time_offset = 2.0

    # The frames (20 ms) each token attends to, the last of them most. The
    # final entry is the step after the last word: it looks behind a pause.
    spans = [(10, 23), (24, 41), (42, 60), (150, 160)]
    starts = []
    for first, last in spans:
        attention = torch.zeros(200)
        attention[first:last + 1] = 0.5
        attention[last] = 1.0
        attention[195] = 0.9  # an unrelated place
        starts.append(aligner._token_start(attention, last))

    words = aligner._build_timestamped_words(
        split_words=[" hello", " world"],
        split_tokens=[[101, 102], [103]],
        token_timestamps=[2.0 + last * 0.02 for _, last in spans[:3]],
        token_starts=starts,
    )

    assert words[0].spoken == pytest.approx((102.20, 102.84), abs=0.1)
    assert words[1].spoken == pytest.approx((102.84, 103.70), abs=0.1)


def _make_alignatt_with_context():
    from whisperlivekit.simul_whisper.decoder_state import DecoderState as State
    from whisperlivekit.simul_whisper.simul_whisper import AlignAtt as Aligner
    from whisperlivekit.whisper.tokenizer import get_tokenizer

    aligner = object.__new__(Aligner)
    aligner.tokenizer = get_tokenizer(multilingual=True, language="pl", task="transcribe")
    aligner.cfg = SimpleNamespace(
        beam_size=1, nonspeech_prob=0.5,
        static_init_prompt=None, init_prompt="Poprzednie zdanie.",
    )
    aligner.model = SimpleNamespace(device="cpu")
    aligner.state = State()
    aligner.init_tokens()
    aligner.init_context()
    return aligner


def test_alignatt_no_speech_reads_sot_after_context_prompt():
    """Issue #467: once the context prompt precedes SOT, read no-speech at SOT."""
    import torch

    aligner = _make_alignatt_with_context()
    current_tokens = aligner._current_tokens()
    sot_position = aligner.state.context_token_length + aligner.state.sot_index
    assert sot_position > 0
    assert int(current_tokens[0, sot_position].item()) == aligner.tokenizer.sot

    no_speech = aligner.tokenizer.no_speech
    logits = np.zeros((1, current_tokens.shape[1], no_speech + 1), dtype=np.float32)
    # <|startofprev|> has only seen the prompt, so its no-speech score is noise.
    logits[0, 0, no_speech] = 20.0
    assert not aligner._check_no_speech(torch.from_numpy(logits))

    logits[0, sot_position, no_speech] = 20.0
    assert aligner._check_no_speech(torch.from_numpy(logits))


def test_attention_stats_equal_those_over_all_tokens_at_once():
    import torch

    from whisperlivekit.simul_whisper.align_att_base import AttentionStats

    # (beam, heads, tokens, frames): 20 tokens of context, then 40 steps
    attention = np.random.default_rng(0).dirichlet([0.1] * 50, (1, 2, 60)).astype(np.float32)
    stats = AttentionStats()
    stats.update(torch.from_numpy(attention[:, :, :20]))
    for step in range(20, 60):
        mean, std = stats.update(torch.from_numpy(attention[:, :, step:step + 1]))

    np.testing.assert_allclose(np.array(mean), attention.mean(-2, keepdims=True), rtol=1e-4)
    np.testing.assert_allclose(np.array(std), attention.std(-2, keepdims=True), rtol=1e-4)


def test_decoder_state_clean_cache_does_not_empty_cuda_cache(monkeypatch):
    import torch

    from whisperlivekit.simul_whisper.decoder_state import DecoderState

    calls = {"empty_cache": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "empty_cache",
        lambda: calls.__setitem__("empty_cache", calls["empty_cache"] + 1),
    )

    state = DecoderState()
    state.kv_cache["tensor"] = torch.zeros(1)

    state.clean_cache()

    assert state.kv_cache == {}
    assert calls["empty_cache"] == 0


def test_decoder_state_release_gpu_memory_empties_cuda_cache(monkeypatch):
    import torch

    from whisperlivekit.simul_whisper.decoder_state import DecoderState

    calls = {"empty_cache": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "empty_cache",
        lambda: calls.__setitem__("empty_cache", calls["empty_cache"] + 1),
    )

    DecoderState().release_gpu_memory()

    assert calls["empty_cache"] == 1


def test_load_cif_without_checkpoint_skips_unused_linear(caplog):
    from whisperlivekit.simul_whisper.eow_detection import load_cif

    cfg = SimpleNamespace(cif_ckpt_path=None, never_fire=False)

    cif_linear, always_fire, never_fire = load_cif(
        cfg, n_audio_state=16, device="cpu"
    )

    assert cif_linear is None
    assert always_fire is True
    assert never_fire is False
    assert "CIF end-of-word detection is disabled" in caplog.text


def test_load_cif_without_checkpoint_preserves_never_fire():
    from whisperlivekit.simul_whisper.eow_detection import load_cif

    cfg = SimpleNamespace(cif_ckpt_path="", never_fire=True)

    cif_linear, always_fire, never_fire = load_cif(
        cfg, n_audio_state=16, device="cpu"
    )

    assert cif_linear is None
    assert always_fire is False
    assert never_fire is True


def test_load_cif_accepts_a_weights_only_state_dict(tmp_path):
    import torch

    from whisperlivekit.simul_whisper.eow_detection import load_cif

    checkpoint_path = tmp_path / "cif.pt"
    expected = torch.nn.Linear(16, 1)
    torch.save(expected.state_dict(), checkpoint_path)
    cfg = SimpleNamespace(cif_ckpt_path=str(checkpoint_path), never_fire=False)

    loaded, always_fire, never_fire = load_cif(
        cfg, n_audio_state=16, device="cpu"
    )

    assert loaded is not None
    assert always_fire is False
    assert never_fire is False
    for parameter, expected_parameter in zip(
        loaded.parameters(), expected.parameters(), strict=True
    ):
        assert torch.equal(parameter, expected_parameter)


def test_nllw_language_code_maps_whisper_chinese_aliases():
    from whisperlivekit.core import _nllw_language_code

    assert _nllw_language_code("zh") == "zh-CN"
    assert _nllw_language_code("zh_Hans") == "zh-CN"
    assert _nllw_language_code("zh-Hant") == "zh-TW"
    assert _nllw_language_code("en") == "en"
    assert _nllw_language_code("eng_Latn") == "eng_Latn"
    assert _nllw_language_code("auto") == "auto"


def test_transcription_engine_uses_nllw_source_language_alias(monkeypatch):

    from whisperlivekit.config import WhisperLiveKitConfig
    from whisperlivekit.core import TranscriptionEngine

    load_calls = []

    def fake_load_model(src_langs, **kwargs):
        load_calls.append((src_langs, kwargs))
        return object()

    monkeypatch.setitem(
        sys.modules,
        "nllw",
        SimpleNamespace(load_model=fake_load_model),
    )

    TranscriptionEngine.reset()
    try:
        engine = TranscriptionEngine(
            config=WhisperLiveKitConfig(
                transcription=False,
                vac=False,
                lan="zh",
                target_language="eng_Latn",
            )
        )
    finally:
        TranscriptionEngine.reset()

    assert load_calls == [
        (["zh-CN"], {"nllb_backend": "transformers", "nllb_size": "600M"})
    ]
    assert engine.args.lan == "zh"


def test_online_translation_factory_uses_nllw_language_aliases(monkeypatch):

    from whisperlivekit.core import online_translation_factory

    calls = []

    class FakeOnlineTranslation:
        def __init__(self, translation_model, input_languages, output_languages):
            calls.append((translation_model, input_languages, output_languages))

    monkeypatch.setitem(
        sys.modules,
        "nllw",
        SimpleNamespace(OnlineTranslation=FakeOnlineTranslation),
    )

    translation_model = object()
    result = online_translation_factory(
        SimpleNamespace(lan="zh", target_language="zh"),
        translation_model,
    )

    assert isinstance(result, FakeOnlineTranslation)
    assert calls == [(translation_model, ["zh-CN"], ["zh-CN"])]


def test_ctranslate2_storage_view_converts_to_tensor():
    ctranslate2 = pytest.importorskip("ctranslate2")
    from whisperlivekit.simul_whisper.simul_whisper import _encoder_features_to_tensor

    data = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
    view = ctranslate2.StorageView.from_array(data)

    tensor = _encoder_features_to_tensor(view, "cpu")

    assert tuple(tensor.shape) == data.shape
    np.testing.assert_allclose(tensor.numpy(), data)


def test_ctranslate2_storage_view_list_converts_to_tensor():
    ctranslate2 = pytest.importorskip("ctranslate2")
    from whisperlivekit.simul_whisper.simul_whisper import _encoder_features_to_tensor

    first = np.arange(6, dtype=np.float32).reshape(2, 3)
    second = first + 10
    views = [
        ctranslate2.StorageView.from_array(first),
        ctranslate2.StorageView.from_array(second),
    ]

    tensor = _encoder_features_to_tensor(views, "cpu")

    assert tuple(tensor.shape) == (2, 2, 3)
    np.testing.assert_allclose(tensor.numpy(), np.stack([first, second]))


def test_ctranslate2_gpu_storage_view_converts_to_tensor():
    """CTranslate2 can run the encoder on a GPU that a CPU-only PyTorch cannot read."""
    import torch

    ctranslate2 = pytest.importorskip("ctranslate2")
    from whisperlivekit.simul_whisper.simul_whisper import _encoder_features_to_tensor

    # compute_type="auto" returns float16 on most GPUs.
    data = np.arange(6, dtype=np.float16).reshape(1, 2, 3)

    class GpuStorageView:
        """Unreadable for NumPy and PyTorch until the real binding copies it."""

        def to_device(self, device):
            return ctranslate2.StorageView.from_array(data).to_device(device)

    tensor = _encoder_features_to_tensor(GpuStorageView(), "cpu")

    assert tensor.dtype == torch.float32
    np.testing.assert_allclose(tensor.numpy(), data)


def test_openai_api_asr_initializes_transcribe_kwargs_and_routes_tasks(monkeypatch):
    from whisperlivekit.local_agreement.backends import OpenaiApiASR

    class FakeEndpoint:
        def __init__(self):
            self.calls = []

        def create(self, **params):
            self.calls.append(params)
            return SimpleNamespace(words=[], segments=[])

    transcriptions = FakeEndpoint()
    translations = FakeEndpoint()

    def fake_load_model(self):
        self.client = SimpleNamespace(
            audio=SimpleNamespace(
                transcriptions=transcriptions,
                translations=translations,
            )
        )
        self.transcribed_seconds = 0

    monkeypatch.setattr(OpenaiApiASR, "load_model", fake_load_model)

    asr = OpenaiApiASR(lan="en")
    audio = np.zeros(16_000, dtype=np.float32)

    asr.transcribe(audio)
    asr.transcribe_kargs["task"] = "translate"
    asr.transcribe(audio, init_prompt="previous context")

    assert len(transcriptions.calls) == 1
    assert len(translations.calls) == 1
    assert translations.calls[0]["prompt"] == "previous context"
    assert "timestamp_granularities" not in translations.calls[0]
    assert "language" not in translations.calls[0]
    assert transcriptions.calls[0]["timestamp_granularities"] == ["word", "segment"]
    assert transcriptions.calls[0]["language"] == "en"
    # The translation endpoint returns segments without a `words` field.
    response = SimpleNamespace(segments=[
        SimpleNamespace(start=0.0, end=1.2, text="hello", no_speech_prob=0.1),
        SimpleNamespace(start=1.2, end=2.5, text="noise", no_speech_prob=0.9),
    ])
    assert [t.text for t in asr.ts_words(response)] == ["hello", "noise"]
    assert asr.segments_end_ts(response) == [1.2, 2.5]
    asr.use_vad_opt = True
    assert [t.text for t in asr.ts_words(response)] == ["hello"]


@pytest.mark.parametrize(
    ("words", "transcript"),
    [
        (["The", "meeting", "starts"], "The meeting starts"),
        (["今日", "は", "AI", "です"], "今日はAIです"),
        ([" Send", " an", " e", "-mail"], "Send an e-mail"),
    ],
)
def test_openai_api_words_keep_their_spacing_in_transcript_lines(monkeypatch, words, transcript):
    """Lines concatenate token texts, and only some servers send the leading spaces."""
    from whisperlivekit.local_agreement.backends import OpenaiApiASR
    from whisperlivekit.timed_objects import Segment

    monkeypatch.setattr(OpenaiApiASR, "load_model", lambda self: None)
    asr = OpenaiApiASR(lan="auto")
    response = SimpleNamespace(
        words=[SimpleNamespace(word=word, start=i, end=i + 1) for i, word in enumerate(words)],
    )

    assert Segment.from_tokens(asr.ts_words(response)).text.strip() == transcript


def test_translation_pieces_are_joined_for_the_target_script():
    from whisperlivekit.timed_objects import ASRToken, State, TimedText, is_spaceless_language
    from whisperlivekit.tokens_alignment import TokensAlignment

    def translated_line(pieces, spaceless):
        state = State()
        alignment = TokensAlignment(state, SimpleNamespace(diarization=False), " ")
        if spaceless:
            alignment.translation_sep = ""
        state.new_tokens = [ASRToken(i, i + 1, f" w{i}") for i in range(len(pieces))]
        state.new_translation = [TimedText(start=i, end=i + 1, text=piece) for i, piece in enumerate(pieces)]
        alignment.update()
        lines, _, _ = alignment.get_lines(translation=True, audio_time=float(len(pieces)))
        return lines[0].translation

    # A Japanese or Chinese target has no spaces between words.
    assert translated_line(["今日は", "いい天気", "ですね。"], spaceless=True) == "今日はいい天気ですね。"
    assert translated_line(["Il fait", "beau."], spaceless=False).strip() == "Il fait beau."
    assert [is_spaceless_language(code) for code in ("ja", "zh-TW", "jpn_Jpan", "yue", "th")] == [True] * 5
    assert not any(is_spaceless_language(code) for code in ("fr", "en-US", "fra_Latn", "ko", None))


def test_tokens_alignment_prunes_long_running_history():
    from whisperlivekit.timed_objects import ASRToken, Segment, SpeakerSegment, State, TimedText
    from whisperlivekit.tokens_alignment import TokensAlignment

    state = State()
    alignment = TokensAlignment(state, SimpleNamespace(diarization=False), " ")
    alignment._retention_seconds = 10.0

    tokens = [ASRToken(i, i + 0.5, f" w{i}") for i in range(30)]
    state.new_tokens = tokens[:]
    state.new_diarization = [
        SpeakerSegment(start=i, end=i + 0.5, speaker=0)
        for i in range(30)
    ]
    state.new_translation = [
        TimedText(start=i, end=i + 0.5, text=f"t{i}")
        for i in range(30)
    ]
    alignment.validated_segments = [
        Segment(start=i, end=i + 0.5, text=f"s{i}", speaker=1)
        for i in range(30)
    ]
    alignment.unvalidated_tokens = tokens[:]

    alignment.update()
    alignment.get_lines(audio_time=30.0)

    assert alignment.all_tokens[0].end >= 19.5
    assert alignment.all_diarization_segments[0].end >= 19.5
    assert alignment.all_translation_segments[0].end >= 19.5
    assert alignment.validated_segments[0].end >= 19.5
    assert alignment.current_line_tokens[0].end >= 19.5
    assert alignment.unvalidated_tokens[0].end >= 19.5


def test_audio_processor_prunes_persistent_state_tokens():
    from whisperlivekit.audio_processor import AudioProcessor
    from whisperlivekit.timed_objects import ASRToken, State

    processor = object.__new__(AudioProcessor)
    processor.state = State()
    processor.tokens_alignment = SimpleNamespace(_retention_seconds=10.0)
    processor.state.end_buffer = 30.0
    processor.state.tokens = [
        ASRToken(i, i + 0.5, f" w{i}")
        for i in range(30)
    ]

    processor._prune_state_tokens()

    assert processor.state.tokens[0].end >= 20.0
    assert processor.state.tokens[-1].text == " w29"

def test_diff_protocol_preserves_split_transcription_lags():
    from whisperlivekit.diff_protocol import DiffTracker
    from whisperlivekit.timed_objects import FrontData

    tracker = DiffTracker()

    snapshot = tracker.to_message(
        FrontData(
            status="active_transcription",
            remaining_time_transcription=1.0,
            remaining_time_transcription_processing=0.6,
            remaining_time_transcription_policy=0.4,
        )
    )
    diff = tracker.to_message(
        FrontData(
            status="active_transcription",
            remaining_time_transcription=1.2,
            remaining_time_transcription_processing=0.7,
            remaining_time_transcription_policy=0.5,
        )
    )

    assert snapshot["remaining_time_transcription"] == 1.0
    assert snapshot["remaining_time_transcription_processing"] == 0.6
    assert snapshot["remaining_time_transcription_policy"] == 0.4
    assert diff["remaining_time_transcription"] == 1.2
    assert diff["remaining_time_transcription_processing"] == 0.7
    assert diff["remaining_time_transcription_policy"] == 0.5


def test_diff_client_preserves_transcription_error_after_snapshot():
    from whisperlivekit.diff_protocol import DiffTracker
    from whisperlivekit.test_client import reconstruct_state
    from whisperlivekit.timed_objects import FrontData

    tracker = DiffTracker()
    lines = []
    active = FrontData(status="active_transcription")
    reconstruct_state(tracker.to_message(active), lines)
    assert reconstruct_state(tracker.to_message(active), lines) == active.to_dict()

    failure = FrontData(status="error", error="FFmpeg error: invalid audio")
    assert reconstruct_state(tracker.to_message(failure), lines) == failure.to_dict()


@pytest.mark.asyncio
async def test_audio_processor_calculates_processing_and_policy_lag():
    from whisperlivekit.audio_processor import AudioProcessor
    from whisperlivekit.timed_objects import ASRToken, State

    processor = object.__new__(AudioProcessor)
    processor.lock = asyncio.Lock()
    processor.state = State()
    processor.sample_rate = 16000
    processor.total_pcm_samples = 48000
    processor.beg_loop = None
    processor.args = SimpleNamespace(transcription=True)
    processor.state.end_transcription_processed = 2.0
    processor.state.tokens = [ASRToken(1.0, 1.4, "hello")]

    state = await processor.get_current_state()

    assert state.remaining_time_transcription_processing == 1.0
    assert state.remaining_time_transcription_policy == 0.6


@pytest.mark.asyncio
async def test_audio_processor_split_lags_are_zero_when_timestamps_are_aligned():
    from whisperlivekit.audio_processor import AudioProcessor
    from whisperlivekit.timed_objects import ASRToken, State

    processor = object.__new__(AudioProcessor)
    processor.lock = asyncio.Lock()
    processor.state = State()
    processor.sample_rate = 16000
    processor.total_pcm_samples = 32000
    processor.beg_loop = None
    processor.args = SimpleNamespace(transcription=True)
    processor.state.end_transcription_processed = 2.0
    processor.state.tokens = [ASRToken(1.5, 2.0, "done")]

    state = await processor.get_current_state()

    assert state.remaining_time_transcription_processing == 0.0
    assert state.remaining_time_transcription_policy == 0.0


@pytest.mark.asyncio
async def test_audio_processor_finish_commits_pending_buffer_as_interpolated_words():
    from whisperlivekit.audio_processor import AudioProcessor
    from whisperlivekit.metrics_collector import SessionMetrics
    from whisperlivekit.timed_objects import State, Transcript

    class EmptyFinishBackend:
        def finish(self):
            return [], 3.5

        def get_buffer(self):
            return Transcript()

    processor = object.__new__(AudioProcessor)
    processor.transcription = EmptyFinishBackend()
    processor.state = State()
    pending_text = "Concord  returned to its place amidst the tents"
    processor.state.buffer_transcription = Transcript(
        start=0.55,
        end=3.05,
        text=pending_text,
    )
    processor.state.end_buffer = 3.5
    processor.lock = asyncio.Lock()
    processor.metrics = SessionMetrics()
    processor.sep = " "
    processor.event_tap = EventTap()  # no-op sink; emission must not fail
    processor._last_asr_prov = ""
    processor.processing_error = None
    processor.translation_queue = None
    processor._prune_state_tokens = lambda: None

    await processor._finish_transcription()

    expected_words = [
        "Concord",
        "returned",
        "to",
        "its",
        "place",
        "amidst",
        "the",
        "tents",
    ]
    tokens = processor.state.new_tokens

    assert [token.text.strip() for token in tokens] == expected_words
    assert "".join(token.text for token in tokens) == pending_text
    word_duration = (3.05 - 0.55) / len(expected_words)
    for index, token in enumerate(tokens):
        assert token.start == pytest.approx(0.55 + index * word_duration)
        assert token.end == pytest.approx(0.55 + (index + 1) * word_duration)
    assert processor.state.buffer_transcription.text == ""
    assert processor.metrics.n_transcription_calls == 1
    assert len(processor.metrics.transcription_durations) == 1
    assert processor.metrics.n_tokens_produced == len(expected_words)


def test_verbose_json_fallback_creates_segment_when_text_has_no_lines():
    from whisperlivekit.cli import _format_verbose_json_result
    from whisperlivekit.test_harness import TestState

    result = TestState(buffer_transcription="hello world")

    payload = _format_verbose_json_result(result, duration=12.5, language="en")

    assert payload["text"] == "hello world"
    assert payload["segments"] == [
        {
            "text": "hello world",
            "start": "0:00:00.00",
            "end": "0:00:12.50",
            "speaker": 1,
        }
    ]


@pytest.mark.parametrize(
    "requested, detected, reported",
    [("auto", "fr", "fr"), ("auto", None, "unknown"), ("de", "fr", "de")],
)
def test_cli_verbose_json_reports_the_language_used(requested, detected, reported):
    from whisperlivekit.cli import _format_verbose_json_result
    from whisperlivekit.test_harness import TestState
    from whisperlivekit.timed_objects import ASRToken, FrontData, Segment

    front = FrontData(lines=[Segment.from_tokens([ASRToken(0.0, 1.0, "bonjour", detected_language=detected)])])
    payload = _format_verbose_json_result(TestState.from_front_data(front), duration=1.0, language=requested)

    assert payload["language"] == reported


def test_cli_verbose_json_reports_the_language_used_by_an_english_model(monkeypatch, tmp_path):
    import json
    import wave
    from unittest.mock import MagicMock

    from whisperlivekit import test_harness
    from whisperlivekit.cli import cmd_transcribe
    from whisperlivekit.config import WhisperLiveKitConfig

    audio = tmp_path / "clip.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(32000))

    def harness(**kwargs):
        fake = MagicMock()
        session = fake.__aenter__.return_value
        session.engine.config = WhisperLiveKitConfig.from_kwargs(**kwargs)
        session.finish.return_value = test_harness.TestState(buffer_transcription="hello")
        return fake

    monkeypatch.setattr(test_harness, "TestHarness", harness)
    output = tmp_path / "result.json"
    cmd_transcribe(["--verbose", "--model", "base.en", "--format", "verbose_json", "-o", str(output), str(audio)])

    assert json.loads(output.read_text())["language"] == "en"


def test_cli_verbose_json_file_order(monkeypatch, tmp_path):
    import json
    import wave
    from unittest.mock import MagicMock

    from whisperlivekit import test_harness
    from whisperlivekit.cli import cmd_transcribe

    files = []
    for seconds in (2, 1):
        audio = tmp_path / f"{seconds}.wav"
        with wave.open(str(audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(32000 * seconds))
        files.append(str(audio))

    harness = MagicMock()
    harness.return_value.__aenter__.return_value.finish.return_value = test_harness.TestState(
        buffer_transcription="hello"
    )
    harness.return_value.__aenter__.return_value.engine.config.lan = "auto"
    monkeypatch.setattr(test_harness, "TestHarness", harness)
    output = tmp_path / "result.json"
    args = ["--verbose", "--format", "verbose_json", "-o", str(output)]
    cmd_transcribe([*args, files[0]])
    single = json.loads(output.read_text())
    assert single["duration"] == 2

    cmd_transcribe([*args, *files])
    batch = json.loads(output.read_text())
    assert [item["duration"] for item in batch] == [2, 1]
    assert batch[0] == single


@pytest.mark.parametrize("fmt, separator", [("srt", ","), ("vtt", ".")])
def test_cli_subtitles_keep_buffered_text_when_no_line_was_finalized(monkeypatch, tmp_path, fmt, separator):
    import wave
    from unittest.mock import MagicMock

    from whisperlivekit import test_harness
    from whisperlivekit.cli import cmd_transcribe

    audio = tmp_path / "clip.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(40000))  # 1.25 seconds

    harness = MagicMock()
    state = test_harness.TestState(buffer_transcription=" hello world ")
    harness.return_value.__aenter__.return_value.finish.return_value = state
    monkeypatch.setattr(test_harness, "TestHarness", harness)
    output = tmp_path / f"clip.{fmt}"
    cmd_transcribe(["--verbose", "--format", fmt, "-o", str(output), str(audio)])

    subtitle = output.read_text()
    assert f"00:00:00{separator}000 --> 00:00:01{separator}250\nhello world" in subtitle
    assert subtitle.startswith("1\n" if fmt == "srt" else "WEBVTT\n\n")


def test_cli_transcribe_keeps_words_after_the_last_diarized_audio(monkeypatch, tmp_path):
    """Committed words that never got a speaker must reach every format."""
    import json
    import wave
    from unittest.mock import MagicMock

    from whisperlivekit import test_harness
    from whisperlivekit.cli import cmd_transcribe
    from whisperlivekit.timed_objects import ASRToken, FrontData, SpeakerSegment, State
    from whisperlivekit.tokens_alignment import TokensAlignment

    audio = tmp_path / "clip.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(64000))  # 2 seconds

    pipeline_state = State(
        new_tokens=[
            ASRToken(start=0.0, end=0.5, text="Hello"),
            ASRToken(start=0.5, end=0.9, text=" there"),
            ASRToken(start=1.0, end=1.4, text=" and"),
            ASRToken(start=1.4, end=1.8, text=" goodbye"),
        ],
        new_diarization=[SpeakerSegment(start=0.0, end=0.95, speaker=0)],
    )
    alignment = TokensAlignment(pipeline_state, SimpleNamespace(diarization=True), "")
    alignment.update()
    lines, buffer_diarization, _ = alignment.get_lines(diarization=True, audio_time=2.0)
    # The unstable hypothesis stays out when there is committed text.
    front_data = FrontData(lines=lines, buffer_diarization=buffer_diarization, buffer_transcription=" draft")

    harness = MagicMock()
    finish = harness.return_value.__aenter__.return_value.finish
    finish.return_value = test_harness.TestState.from_front_data(front_data)
    harness.return_value.__aenter__.return_value.engine.config.lan = "auto"
    monkeypatch.setattr(test_harness, "TestHarness", harness)
    output = tmp_path / "result"

    def render(fmt):
        cmd_transcribe(["--verbose", "--diarization", "--format", fmt, "-o", str(output), str(audio)])
        return output.read_text()

    assert render("text") == "Hello there and goodbye"
    assert json.loads(render("json")) == {"text": "Hello there and goodbye"}
    verbose = json.loads(render("verbose_json"))
    assert verbose["text"] == "Hello there and goodbye"
    assert [(segment["text"], segment["speaker"]) for segment in verbose["segments"]] == [
        ("Hello there", 1), ("and goodbye", None),
    ]
    assert (verbose["segments"][1]["start"], verbose["segments"][1]["end"]) == ("0:00:00.90", "0:00:02.00")
    assert render("srt") == (
        "1\n00:00:00,000 --> 00:00:00,900\nHello there\n\n"
        "2\n00:00:00,900 --> 00:00:02,000\nand goodbye\n"
    )
    assert render("vtt").endswith("00:00:00.900 --> 00:00:02.000\nand goodbye\n")

    # The last line already runs to the end of the file: no zero-length cue.
    finish.return_value.lines[-1]["end"] = "0:00:02.00"
    assert render("srt") == "1\n00:00:00,000 --> 00:00:02,000\nHello there and goodbye\n"

    # Diarization covered nothing: the committed words still win over the draft.
    finish.return_value = test_harness.TestState(buffer_diarization=" and goodbye", buffer_transcription=" draft")
    assert render("text") == "and goodbye"
    assert render("srt") == "1\n00:00:00,000 --> 00:00:02,000\nand goodbye\n"
    assert len(json.loads(render("verbose_json"))["segments"]) == 1


def test_cli_subtitle_fallback_preserves_line_times_and_skips_silence():
    from whisperlivekit.cli import _format_subtitle
    from whisperlivekit.test_harness import TestState

    result = TestState(lines=[{"speaker": -2, "text": "", "start": "0", "end": "1"}])
    assert not _format_subtitle(result, "srt", duration=12.5)
    result.lines.append({"text": "spoken", "start": "1.25", "end": "2.5"})
    result.buffer_transcription = "draft"
    assert _format_subtitle(result, "srt", duration=12.5) == "1\n00:00:01,250 --> 00:00:02,500\nspoken\n"

    result.lines[-1]["text"] = "明天"
    result.buffer_diarization = "见"
    assert _format_subtitle(result, "vtt", duration=2.500375) == (
        "WEBVTT\n\n00:00:01.250 --> 00:00:02.500\n明天见\n"
    )


class FakeFFmpegManager:
    def __init__(self, chunks=None):
        from whisperlivekit.ffmpeg_manager import FFmpegState

        self.chunks = list(chunks or [])
        self.closed = False
        self.stopped = False
        self.state = FFmpegState.RUNNING

    async def get_state(self):
        return self.state

    async def read_data(self, size):
        await asyncio.sleep(0)
        return self.chunks.pop(0)

    async def close_stdin(self):
        self.closed = True

    async def stop(self):
        self.stopped = True




@pytest.mark.asyncio
async def test_encoded_input_drains_temporary_empty_reads_and_tail_before_eof():
    from whisperlivekit.audio_input import AudioInput

    seen, boundaries = [], []
    async def on_pcm(chunk):
        seen.append(chunk)
    async def on_eof():
        boundaries.append(sum(len(chunk) for chunk in seen))
    audio = AudioInput(pcm_input=False, sample_rate=16000, channels=1,
                       chunk_bytes=3200, max_chunk_bytes=16000,
                       on_pcm=on_pcm, on_eof=on_eof)
    audio.decoder = FakeFFmpegManager([b"aaaa", None, b"bbbb", b""])
    await audio.finish()
    assert audio.decoder.closed and not boundaries
    await audio.read()
    np.testing.assert_array_equal(np.concatenate(seen), np.frombuffer(b"aaaabbbb", dtype="<i2") / 32768.0)
    assert boundaries == [4] and audio.decoder.stopped
    await audio.finish()
    assert boundaries == [4]


def test_concatenate_diar_segments_does_not_mutate_stored_segments():
    """Merging same-speaker slices must work on copies: the merge runs on
    every get_lines refresh, and extending merged[-1].end in place used to
    corrupt the stored diarization spans a little more each call.
    Reported via the vonernue fork."""
    from whisperlivekit.timed_objects import SpeakerSegment, State
    from whisperlivekit.tokens_alignment import TokensAlignment

    state = State()
    alignment = TokensAlignment(state, SimpleNamespace(diarization=True), " ")
    alignment.all_diarization_segments = [
        SpeakerSegment(start=0.0, end=1.0, speaker=0),
        SpeakerSegment(start=1.0, end=2.0, speaker=0),
        SpeakerSegment(start=2.0, end=3.0, speaker=1),
        SpeakerSegment(start=3.0, end=4.0, speaker=1),
    ]

    first = alignment.concatenate_diar_segments()
    assert [(s.start, s.end, s.speaker) for s in first] == [(0.0, 2.0, 0), (2.0, 4.0, 1)]

    # stored segments must be untouched, and a second merge must be identical
    assert [(s.start, s.end) for s in alignment.all_diarization_segments] == [
        (0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0),
    ]
    second = alignment.concatenate_diar_segments()
    assert [(s.start, s.end, s.speaker) for s in second] == [(0.0, 2.0, 0), (2.0, 4.0, 1)]


def test_checkpoint_loaders_accept_tensors_and_reject_pickle_code(tmp_path):
    import pickle

    import torch

    from whisperlivekit.whisper import _load_checkpoint, _load_lora_state, _load_sharded_checkpoint

    path = tmp_path / "adapter_model.bin"
    weights = {"weight": torch.arange(4)}
    torch.save(weights, path)
    for loaded in (_load_checkpoint(path, "cpu"), _load_checkpoint(path, "cpu", in_memory=True),
                   _load_checkpoint(path, "cpu", checkpoint_bytes=path.read_bytes()),
                   _load_sharded_checkpoint([path], "cpu"), _load_lora_state(str(tmp_path))):
        torch.testing.assert_close(loaded["weight"], weights["weight"])

    class PickleCode:
        def __reduce__(self):
            return eval, ("{'unexpected_code_execution': True}",)

    torch.save(PickleCode(), path)
    loaders = [lambda: _load_checkpoint(path, "cpu"),
               lambda: _load_checkpoint(path, "cpu", in_memory=True),
               lambda: _load_checkpoint(path, "cpu", checkpoint_bytes=path.read_bytes()),
               lambda: _load_sharded_checkpoint([path], "cpu"),
               lambda: _load_lora_state(str(tmp_path))]
    for load in loaders:
        with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
            load()


def test_wlk_pull_requests_what_each_whisper_runtime_loads(tmp_path, monkeypatch):
    """`wlk pull` warms a cache only if it asks for what the backend asks for."""
    import huggingface_hub
    from faster_whisper.utils import download_model

    import whisperlivekit.whisper as whisper
    from whisperlivekit.cli import MLX_WHISPER_REPOS, WHISPER_SIZES, cmd_pull

    class CheckpointReached(Exception):
        pass

    def stop_before_loading(*args, **kwargs):
        raise CheckpointReached

    requests = []
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download",
        lambda repo_id, **kwargs: requests.append(repo_id) or str(tmp_path),
    )
    monkeypatch.setattr(
        whisper, "_download",
        lambda url, root, in_memory: requests.append((url, root)) or str(tmp_path / "model.pt"),
    )
    monkeypatch.setattr(whisper, "_load_checkpoint", stop_before_loading)

    for size in WHISPER_SIZES:
        requests.clear()
        download_model(size)
        with pytest.raises(CheckpointReached):
            whisper.load_model(size, device="cpu", decoder_only=True)
        runtime_repo, runtime_checkpoint = requests

        requests.clear()
        assert cmd_pull(f"faster-whisper:{size}") == 0
        assert requests == [runtime_repo, runtime_checkpoint], size

        if size in MLX_WHISPER_REPOS:
            requests.clear()
            assert cmd_pull(f"mlx-whisper:{size}") == 0
            assert requests == [MLX_WHISPER_REPOS[size], runtime_checkpoint], size

        requests.clear()
        with pytest.raises(CheckpointReached):
            whisper.load_model(size, device="cpu")
        assert cmd_pull(f"whisper:{size}") == 0
        assert requests == [runtime_checkpoint, runtime_checkpoint], size


# ---------------------------------------------------------------------------
# ASR backend names
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("command, args", [
    ("cmd_transcribe", ["audio.wav"]),
    ("cmd_listen", []),
    ("cmd_bench", []),
    ("cmd_diagnose", []),
])
def test_cli_rejects_an_unknown_asr_backend(command, args, capsys):
    """SimulStreaming used to load Whisper for a misspelled backend and exit 0."""
    from whisperlivekit import cli

    with pytest.raises(SystemExit) as exc_info:
        getattr(cli, command)([*args, "--backend", "nemotron-mlx"])

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "nemotron-mlx" in error
    assert "nemotron-mlx-asr" in error


def test_config_accepts_only_known_asr_backends():
    from whisperlivekit.cli import BACKENDS
    from whisperlivekit.config import ASR_BACKENDS, WhisperLiveKitConfig

    with pytest.raises(ValueError, match="'nemotron-mlx' is not one of: auto, "):
        WhisperLiveKitConfig.from_kwargs(backend="nemotron-mlx")
    for name in ASR_BACKENDS:
        WhisperLiveKitConfig(backend=name)
    assert WhisperLiveKitConfig(backend=None).backend == "auto"
    assert {entry["id"] for entry in BACKENDS} == set(ASR_BACKENDS) - {"auto"}
