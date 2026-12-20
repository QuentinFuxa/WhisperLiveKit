"""The Cohere profile of the mlx-audio backend (``whisperlivekit/asr_mlx_audio.py``).

No model is loaded: ``MlxAudioASR._load_model`` is replaced by a stub that hands
the backend a fake ``generate``, so what is under test is the seam the
LocalAgreement policy sees — ``transcribe`` -> ``ts_words`` -> ``ASRToken`` — and
the language handling around it. The real decode path is exercised by
``scripts/lc_terminal.py --asr-model mlx-community/cohere-transcribe-2.0-nano-8bit``
on real audio.
"""
from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from whisperlivekit.asr_mlx_audio import (
    MlxAudioASR,
    _is_cjk_majority,
    _resolve_language,
    _word_separator,
)
from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor

# The repository this file pins: a cohere leaf selects the windowed profile.
COHERE_MLX_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit"


class _FakeGenerate:
    """A stub ``Model``: each call returns the next scripted transcript.

    Responses are ``[(word, start, end), ...]`` per call; the call's language and
    the thread it ran on are recorded, because the adapter must decode on one MLX
    thread with the language the calling session asked for.
    """

    def __init__(self, responses, text=None):
        self.responses = list(responses)
        self.languages = []
        self.thread_ids = set()
        self.audio_lengths = []
        self._text = text

    def generate(self, audio, *, language="en", transcript_mode="clean",
                 sample_rate=None, word_timestamps=False, **kwargs):
        self.languages.append(language)
        self.audio_lengths.append(len(audio))
        self.thread_ids.add(threading.get_ident())
        assert word_timestamps is True, "the word times are the reason for this backend"
        assert transcript_mode == "clean"
        assert sample_rate == 16_000
        words = self.responses.pop(0) if self.responses else []
        text = self._text if self._text is not None else " ".join(w for w, _, _ in words)
        segment = {
            "start": 0.0,
            "end": max([end for _, _, end in words], default=0.0),
            "text": text,
        }
        if words:
            segment["words"] = [
                {"word": word, "text": word, "start": start, "end": end}
                for word, start, end in words
            ]
        return SimpleNamespace(text=text, segments=[segment], language=language)


def _stub_load(model):
    """``MlxAudioASR._load_model`` with the weights replaced: the model, and the
    prompt language resolved from it, are what loading establishes."""

    def _load(self, language):
        self.model = model
        self.original_language = self.profile.language_prompt(language, self.model)

    return _load


def _adapter(monkeypatch, model, lan="en"):
    """An ``MlxAudioASR`` whose model is the stub — the loading seam still runs.

    The cohere model id selects the windowed profile. The policy's own knobs are
    set the way ``TranscriptionEngine`` sets them; the generic LocalAgreement
    processor reads them off the ASR, and a backend built by hand has none of them
    yet.
    """
    monkeypatch.setattr(MlxAudioASR, "_load_model", _stub_load(model))
    asr = MlxAudioASR(lan=lan, model_id=COHERE_MLX_MODEL)
    asr.confidence_validation = False
    asr.tokenizer = None
    asr.buffer_trimming = "segment"
    asr.buffer_trimming_sec = 15.0
    return asr


def _segments(*word_specs, text=None):
    """One scripted call: tuples of ``(word, start, end)``."""
    return list(word_specs)


def test_each_word_becomes_a_token_with_the_timestamp_heads_times(monkeypatch):
    """The words are the tokens: LocalAgreement commits words, not segments, and
    the times are the model's own (no post-hoc aligner, which is what this
    backend adds to the qwen3-asr path)."""
    model = _FakeGenerate([_segments(("Hello", 0.92, 1.09), ("everyone,", 1.1, 1.49))])
    asr = _adapter(monkeypatch, model)

    tokens = asr.ts_words(asr.transcribe(np.ones(8000, dtype=np.float32)))

    assert [(t.text, t.start, t.end) for t in tokens] == [
        (" Hello", 0.92, 1.09),
        (" everyone,", 1.1, 1.49),
    ]
    assert all(token.detected_language == "en" for token in tokens)


def test_sep_is_empty_so_the_word_separator_rides_each_word(monkeypatch):
    """``asr.sep`` must be ``""`` for CJK, so a space-script transcript keeps its
    spaces by each word carrying one; joined the way LocalAgreement joins them,
    the text reads the way the decoder wrote it."""
    model = _FakeGenerate([_segments(("Hello", 0.9, 1.0), ("everyone,", 1.0, 1.4),
                                     ("my", 1.5, 1.6), ("name", 1.6, 1.8))])
    asr = _adapter(monkeypatch, model)

    tokens = asr.ts_words(asr.transcribe(np.ones(8000, dtype=np.float32)))

    assert asr.sep == ""
    assert "".join(token.text for token in tokens) == " Hello everyone, my name"
    assert "  " not in "".join(token.text for token in tokens)


def test_chinese_words_are_not_spaced(monkeypatch):
    """One model, one ``zh`` prompt: the words are characters and must join with
    nothing at all."""
    model = _FakeGenerate([_segments(("我", 0.0, 0.2), ("们", 0.2, 0.4), ("今天", 0.4, 0.8))])
    asr = _adapter(monkeypatch, model, lan="zh")

    tokens = asr.ts_words(asr.transcribe(np.ones(8000, dtype=np.float32)))

    assert model.languages == ["zh"]
    assert "".join(token.text for token in tokens) == "我们今天"


def test_auto_language_reads_the_script_it_decoded(monkeypatch):
    """``auto`` sends ``unklang`` and the prompt language is unknown, so the
    separator follows the decoded script instead."""
    model = _FakeGenerate([_segments(("我们", 0.0, 0.3), ("今天", 0.3, 0.6))])
    asr = _adapter(monkeypatch, model, lan="auto")

    joined = "".join(t.text for t in asr.ts_words(asr.transcribe(np.ones(8000, dtype=np.float32))))

    assert model.languages == ["auto"]
    assert joined == "我们今天"


def test_a_window_with_no_alignable_words_yields_nothing(monkeypatch):
    """The Viterbi alignment has no feasible path for some windows (silence does
    it every time). The window is skipped; the session must not fail."""

    class _Unalignable:
        def generate(self, audio, **kwargs):
            raise ValueError("No feasible word boundary alignment for this transcript")

    asr = _adapter(monkeypatch, _Unalignable())
    window = asr.transcribe(np.ones(8000, dtype=np.float32))
    assert asr.ts_words(window) == []
    assert asr.segments_end_ts(window) == []


def test_a_window_too_short_for_words_is_not_decoded(monkeypatch):
    """A pause can leave a fragment behind; it holds no words, and decoding it
    would be a wasted model call."""
    model = _FakeGenerate([])
    asr = _adapter(monkeypatch, model)

    window = asr.transcribe(np.ones(100, dtype=np.float32))

    assert asr.ts_words(window) == []
    assert model.audio_lengths == []


def test_a_segment_without_words_keeps_its_text_over_its_span(monkeypatch):
    """When the alignment produces no words but the decode produced text, the
    text is committed once over the segment rather than dropped."""
    model = _FakeGenerate([[]], text="Thank you.")
    asr = _adapter(monkeypatch, model)

    tokens = asr.ts_words(asr.transcribe(np.ones(8000, dtype=np.float32)))

    assert [t.text for t in tokens] == [" Thank you."]
    assert (tokens[0].start, tokens[0].end) == (0.0, 0.0)


def test_loading_names_the_mlx_audio_version_that_is_missing(monkeypatch):
    """Without ``mlx_audio.stt.models.cohere_asr_v2`` the failure has to say what
    to install and why the project does not pin it — otherwise the next person
    reads an ImportError out of a lazily imported module."""
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_audio")
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.models.cohere_asr_v2", None)

    with pytest.raises(RuntimeError, match="mlx-audio >= 0.6.10"):
        MlxAudioASR(lan="en", model_id=COHERE_MLX_MODEL)


def test_the_model_is_decoded_on_one_thread(monkeypatch):
    """MLX graphs retain the stream IDs of the thread that built them, so calls
    from several caller threads must land on the adapter's single MLX thread."""
    model = _FakeGenerate([_segments(("Hello", 0.9, 1.0))] * 4)
    asr = _adapter(monkeypatch, model)

    def decode(_):
        asr.transcribe(np.ones(8000, dtype=np.float32))

    threads = [threading.Thread(target=decode, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(model.thread_ids) == 1


# ---------------------------------------------------------------------------
# The policy and language seams around it
# ---------------------------------------------------------------------------

def test_localagreement_commits_the_prefix_both_hypotheses_agree_on(monkeypatch):
    """The policy is the one that commits: a word appears once two consecutive
    whole-window decodes agree on it, which is what makes re-decoding cheap."""
    first = _segments(("Hello", 0.5, 0.9), ("everyone,", 0.9, 1.4))
    second = _segments(("Hello", 0.5, 0.9), ("everyone,", 0.9, 1.4), ("my", 1.5, 1.7))
    model = _FakeGenerate([first, second])
    asr = _adapter(monkeypatch, model)

    online = OnlineASRProcessor(asr)
    online.insert_audio_chunk(np.ones(16000, dtype=np.float32))
    assert online.process_iter()[0] == []  # one hypothesis commits nothing
    online.insert_audio_chunk(np.ones(16000, dtype=np.float32))
    committed, _ = online.process_iter()

    assert "".join(token.text for token in committed) == " Hello everyone,"
    assert online.get_buffer().text == " my"


def test_a_session_language_overrides_the_shared_model(monkeypatch):
    """Two sessions share one model: each decode must ask the model for its own
    session's language, and the shared instance must be left as it was."""
    from whisperlivekit.core import online_factory

    model = _FakeGenerate([_segments(("Hello", 0.5, 0.9)), _segments(("我们", 0.0, 0.3))])
    asr = _adapter(monkeypatch, model, lan="en")
    args = SimpleNamespace(backend="cohere-mlx", backend_policy="localagreement")

    french = online_factory(args, asr, language="en")
    chinese = online_factory(args, asr, language="zh-tw")
    assert isinstance(french, OnlineASRProcessor)

    french.insert_audio_chunk(np.ones(16000, dtype=np.float32))
    french.process_iter()
    chinese.insert_audio_chunk(np.ones(16000, dtype=np.float32))
    chinese.process_iter()

    assert model.languages == ["en", "zh"]
    assert asr.original_language == "en"


def test_segment_ends_are_the_decodes_own_segment_ends(monkeypatch):
    """``segments_end_ts`` is the sentence-trimming seam; it reports the decode's
    own segment ends, not the last word's."""
    model = _FakeGenerate([_segments(("Hello", 0.5, 0.9))])
    asr = _adapter(monkeypatch, model)

    window = asr.transcribe(np.ones(8000, dtype=np.float32))

    assert asr.segments_end_ts(window) == [0.9]


# ---------------------------------------------------------------------------
# Language normalization and configuration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("language, expected", [
    ("en", "en"),
    ("EN-us", "en"),
    ("zh-tw", "zh"),
    ("zh_Hant", "zh"),
    ("zh-Hant-TW", "zh"),
    ("auto", None),
    (None, None),
])
def test_language_aliases_land_on_the_models_own_codes(language, expected):
    """There is one ``zh`` prompt token and no ``zh-Hant``: a Taiwan request is a
    Mandarin request, and the Traditional characters are the display's job."""
    assert _resolve_language(language) == expected


def test_an_unsupported_language_names_what_the_model_has():
    with pytest.raises(ValueError, match="does not support language 'yue'"):
        _resolve_language("yue")


def test_the_separator_follows_the_script_when_the_language_is_unknown():
    assert _word_separator("en", "Hello") == " "
    assert _word_separator("zh", "我们今天") == ""
    assert _word_separator(None, "我们今天来讨论") == ""
    assert _word_separator(None, "Hello everyone") == " "
    assert _is_cjk_majority("今天 2") is True
    assert _is_cjk_majority("today") is False
    assert _is_cjk_majority("") is False


def test_the_config_gives_the_cohere_profile_the_localagreement_policy(caplog):
    """A window commit has one policy: whole-window re-decodes that LocalAgreement
    commits. The model's declaration says so, so the config applies the policy
    without reporting a correction."""
    from whisperlivekit.config import WhisperLiveKitConfig

    with caplog.at_level("WARNING", logger="whisperlivekit.config"):
        config = WhisperLiveKitConfig(backend="cohere-mlx", backend_policy="simulstreaming",
                                      lan="en")

    assert config.backend == "mlx-audio-asr"
    assert config.backend_policy == "localagreement"
    assert config.asr_model == "mlx-community/cohere-transcribe-2.0-nano-8bit"
    assert "requires LocalAgreement" not in caplog.text


def test_the_engine_offers_the_backend_and_both_spellings_of_its_model_flag():
    from whisperlivekit.config import WhisperLiveKitConfig
    from whisperlivekit.parse_args import build_parser

    args = build_parser().parse_args(
        ["--backend", "cohere-mlx", "--cohere-mlx-model", "mlx-community/other-8bit"])
    assert args.backend == "cohere-mlx"
    assert args.cohere_mlx_model == "mlx-community/other-8bit"
    # The dataclass is the config surface: an unset flag still lands on the field,
    # and the alias selects the one backend with that model.
    assert WhisperLiveKitConfig(lan="en").cohere_mlx_model == COHERE_MLX_MODEL
    assert WhisperLiveKitConfig(backend="cohere-mlx", lan="en").asr_model == COHERE_MLX_MODEL
    assert WhisperLiveKitConfig(
        backend="mlx-audio-asr", asr_model="mlx-community/other-8bit", lan="en"
    ).asr_model == "mlx-community/other-8bit"


def test_session_context_is_not_claimed(monkeypatch):
    """The decoder prompt has no conditioning-text slot, so a session context must
    be refused rather than silently ignored."""
    from whisperlivekit.core import online_factory
    from whisperlivekit.session_asr_proxy import supports_session_context

    asr = _adapter(monkeypatch, _FakeGenerate([]))
    args = SimpleNamespace(backend="cohere-mlx", backend_policy="localagreement")

    assert supports_session_context(args, asr) is False
    with pytest.raises(ValueError, match="not supported"):
        online_factory(args, asr, context="Spacedock, WhisperLiveKit")
