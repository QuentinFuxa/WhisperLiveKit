"""Regression tests for coalescing drains at stream boundaries."""

import asyncio
import re
from time import time
from types import SimpleNamespace

import numpy as np
import pytest

from whisperlivekit.audio_processor import (
    SENTINEL,
    AudioProcessor,
    get_all_from_queue,
)
from whisperlivekit.caption_events import EventTap
from whisperlivekit.dictation import DictationProcessor
from whisperlivekit.metrics_collector import SessionMetrics
from whisperlivekit.timed_objects import (
    ASRToken,
    ChangeSpeaker,
    FlushRequest,
    Silence,
    State,
    Transcript,
)


class _SpeakerBoundaryBackend:
    """Two-pass backend matching LocalAgreement at a speaker boundary."""

    SAMPLING_RATE = 16_000

    def __init__(self):
        self.audio_buffer = np.array([], dtype=np.float32)
        self.end = 0.0
        self.n_passes = 0

    def insert_audio_chunk(self, audio, audio_stream_end_time):
        self.audio_buffer = np.append(self.audio_buffer, audio)
        self.end = audio_stream_end_time

    def process_iter(self):
        self.n_passes += 1
        if self.n_passes == 1:
            return [], self.end
        return [ASRToken(0.0, self.end, "speaker tail")], self.end

    def new_speaker(self, change_speaker):
        tokens, processed_upto = self.process_iter()
        self.audio_buffer = np.array([], dtype=np.float32)
        return tokens, processed_upto

    def start_silence(self):
        return self.process_iter()

    def finish(self):
        return [], self.end

    def get_buffer(self):
        return Transcript()


class _FlushBackend(_SpeakerBoundaryBackend):
    """Backend with a dedicated flush, as LocalAgreement provides."""

    def __init__(self):
        super().__init__()
        self.n_flushes = 0

    def flush_utterance(self):
        self.n_flushes += 1
        return [ASRToken(0.0, self.end, "flushed tail")], self.end


class _FinalDrainBackend:
    SAMPLING_RATE = 16_000

    def __init__(self):
        self.audio_buffer = np.array([], dtype=np.float32)
        self.end = 0.0

    def insert_audio_chunk(self, audio, audio_stream_end_time):
        self.audio_buffer = np.append(self.audio_buffer, audio)
        self.end = audio_stream_end_time

    def process_iter(self):
        return [ASRToken(0.0, self.end, "final tail")], self.end

    def finish(self):
        return [ASRToken(self.end, self.end, "finish tail")], self.end

    def get_buffer(self):
        return Transcript()


class _FinalStartSilenceBackend:
    """Backend without finish(), matching SimulStreaming's EOF fallback."""

    SAMPLING_RATE = 16_000

    def __init__(self):
        self.audio_buffer = np.array([], dtype=np.float32)
        self.end = 0.4

    def start_silence(self):
        return [ASRToken(0.0, self.end, "fallback tail")], self.end

    def get_buffer(self):
        return Transcript()


def _processor_for(backend, *, translation=False):
    processor = object.__new__(AudioProcessor)
    processor.args = SimpleNamespace(asr_coalesce_min_s=0.75)
    processor.transcription = backend
    processor.transcription_queue = asyncio.Queue()
    processor.translation_queue = asyncio.Queue() if translation else None
    processor.translation = None
    processor.translate_on_complete = False
    processor._pending_translation_tokens = []
    processor.diarization_queue = None
    processor.metrics = SessionMetrics()
    processor.state = State()
    processor.lock = asyncio.Lock()
    processor.sample_rate = 16_000
    processor.beg_loop = time()
    processor.sep = " "
    processor.is_stopping = False
    processor._any_asr_output = False
    processor._silent_backend_warned = False
    processor.event_tap = EventTap()  # no-op sink; emission must not fail
    processor._last_asr_prov = ""
    processor.processing_error = None
    processor.tokens_alignment = SimpleNamespace(_retention_seconds=300.0)
    return processor


def _assert_asr_metrics(processor, *, calls, tokens):
    """Every successful backend invocation has one latency and unique tokens."""
    assert processor.metrics.n_transcription_calls == calls
    assert len(processor.metrics.transcription_durations) == calls
    assert processor.metrics.total_processing_time_s == pytest.approx(
        sum(processor.metrics.transcription_durations)
    )
    assert all(duration >= 0.0 for duration in processor.metrics.transcription_durations)
    assert processor.metrics.n_tokens_produced == tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary",
    [ChangeSpeaker(speaker=2, start=1), FlushRequest(ref=1)],
    ids=["change-speaker", "flush-request"],
)
async def test_change_speaker_is_a_queue_boundary(boundary):
    queue = asyncio.Queue()
    before = np.ones(8, dtype=np.float32)
    after = np.zeros(8, dtype=np.float32)
    for item in (before, boundary, after):
        await queue.put(item)

    np.testing.assert_array_equal(await get_all_from_queue(queue), before)
    assert await get_all_from_queue(queue) is boundary
    np.testing.assert_array_equal(await get_all_from_queue(queue), after)


@pytest.mark.asyncio
async def test_change_speaker_emits_second_pass_tokens_and_processed_position():
    backend = _SpeakerBoundaryBackend()
    processor = _processor_for(backend, translation=True)
    await processor.transcription_queue.put(np.zeros(3_200, dtype=np.float32))
    await processor.transcription_queue.put(ChangeSpeaker(speaker=2, start=1))
    await processor.transcription_queue.put(SENTINEL)

    await processor.transcription_processor()

    assert backend.n_passes == 2
    assert [token.text for token in processor.state.tokens] == ["speaker tail"]
    assert processor.state.end_transcription_processed == pytest.approx(0.2)
    # Deferred process_iter + new_speaker + terminal finish.
    _assert_asr_metrics(processor, calls=3, tokens=1)
    translated = await processor.translation_queue.get()
    assert translated.text == "speaker tail"
    assert processor.translation_queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary",
    # A backend without flush_utterance() flushes through start_silence().
    [Silence(start=0.2, is_starting=True), FlushRequest(ref=1)],
    ids=["silence", "flush-request"],
)
async def test_silence_boundary_records_all_call_metrics_once(boundary):
    backend = _SpeakerBoundaryBackend()
    processor = _processor_for(backend)
    await processor.transcription_queue.put(np.zeros(3_200, dtype=np.float32))
    await processor.transcription_queue.put(boundary)
    await processor.transcription_queue.put(SENTINEL)

    await processor.transcription_processor()

    assert backend.n_passes == 2
    assert [token.text for token in processor.state.tokens] == ["speaker tail"]
    assert processor.state.end_transcription_processed == pytest.approx(0.2)
    # Deferred process_iter + start_silence + terminal finish.
    _assert_asr_metrics(processor, calls=3, tokens=1)


@pytest.mark.asyncio
async def test_flush_request_commits_once_and_later_audio_is_still_transcribed():
    backend = _FlushBackend()
    processor = _processor_for(backend)
    await processor.transcription_queue.put(np.zeros(3_200, dtype=np.float32))
    await processor.transcription_queue.put(FlushRequest(ref=1))
    # Nothing arrived since the first flush: the backend is not called again.
    await processor.transcription_queue.put(FlushRequest(ref=2))
    await processor.transcription_queue.put(np.zeros(12_800, dtype=np.float32))
    await processor.transcription_queue.put(SENTINEL)

    await processor.transcription_processor()

    assert backend.n_flushes == 1
    assert [token.text for token in processor.state.tokens] == [
        "flushed tail",
        "speaker tail",
    ]
    assert processor.state.end_transcription_processed == pytest.approx(1.0)
    # Deferred process_iter + flush + process_iter + terminal finish.
    _assert_asr_metrics(processor, calls=4, tokens=2)


class _ReadAheadBackend:
    """Shows what it reads ahead, and finds at the end that the last word was not one."""

    SAMPLING_RATE = 16_000
    exact_buffer = True

    def __init__(self):
        self.end, self.buffer = 0.0, Transcript()

    def insert_audio_chunk(self, audio, audio_stream_end_time):
        self.end = audio_stream_end_time

    def process_iter(self):
        self.buffer = Transcript(self.end, self.end, " and then")
        return [ASRToken(0.0, self.end, " a")], self.end

    def finish(self):
        return [], self.end

    def get_buffer(self):
        return self.buffer


@pytest.mark.asyncio
async def test_text_read_ahead_is_shown_whole_and_never_committed():
    processor = _processor_for(_ReadAheadBackend())
    processor.sep = ""
    processor.args.asr_coalesce_min_s = 0
    running = asyncio.create_task(processor.transcription_processor())
    await processor.transcription_queue.put(np.zeros(3_200, dtype=np.float32))
    while not processor.state.tokens:
        await asyncio.sleep(0)
    # " a" is the start of " and", not a repeat of it.
    assert processor.state.buffer_transcription.text == " and then"
    await processor.transcription_queue.put(SENTINEL)
    await running
    assert [token.text for token in processor.state.tokens] == [" a"]


@pytest.mark.asyncio
async def test_a_name_started_before_a_pause_is_committed_when_the_pause_lasts():
    class _Backend(_ReadAheadBackend):
        asr = SimpleNamespace(sep="")

        def set_vocabulary(self, phrases):
            pass

        def start_silence(self):
            return [ASRToken(0.1, 0.15, " slash"), ASRToken(0.15, self.end, " home")], self.end

        def process_iter(self):
            return [], self.end

    processor = _processor_for(DictationProcessor(_Backend()))
    processor.sep = ""
    processor.args.asr_coalesce_min_s = 0
    processor.transcription.set_vocabulary(["/home/user"])
    running = asyncio.create_task(processor.transcription_processor())
    await processor.transcription_queue.put(np.zeros(3_200, dtype=np.float32))
    await processor.transcription_queue.put(Silence(start=0.2, is_starting=True))
    await asyncio.sleep(0.1)
    assert processor.state.tokens == [] and processor.state.buffer_transcription.text == " slash home"
    await asyncio.sleep(0.7)
    assert [token.text for token in processor.state.tokens] == [" slash", " home"]
    assert processor.state.buffer_transcription.text == ""
    await processor.transcription_queue.put(SENTINEL)
    await running
    assert len(processor.state.tokens) == 2


@pytest.mark.asyncio
async def test_final_drain_and_finish_tokens_are_each_counted_once():
    processor = _processor_for(_FinalDrainBackend())
    await processor.transcription_queue.put(np.zeros(3_200, dtype=np.float32))
    await processor.transcription_queue.put(SENTINEL)

    await processor.transcription_processor()

    assert [token.text for token in processor.state.tokens] == [
        "final tail",
        "finish tail",
    ]
    # The pending drain and finish are distinct calls. Aggregating the already
    # counted drain token into final output must not increment it a second time.
    _assert_asr_metrics(processor, calls=2, tokens=2)


@pytest.mark.asyncio
async def test_eof_start_silence_fallback_records_one_call():
    processor = _processor_for(_FinalStartSilenceBackend())
    await processor.transcription_queue.put(SENTINEL)

    await processor.transcription_processor()

    assert [token.text for token in processor.state.tokens] == ["fallback tail"]
    _assert_asr_metrics(processor, calls=1, tokens=1)


def test_local_agreement_new_speaker_returns_tokens_and_position():
    from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor

    class FakeASR:
        sep = " "
        tokenizer = None
        confidence_validation = False
        buffer_trimming = "segment"
        buffer_trimming_sec = 15.0

        def transcribe(self, audio, init_prompt=""):
            return object()

        def ts_words(self, result):
            return [ASRToken(0.0, 0.2, "tail")]

        def segments_end_ts(self, result):
            return []

    processor = OnlineASRProcessor(FakeASR())
    processor.insert_audio_chunk(np.zeros(3_200, dtype=np.float32))
    first_pass, _ = processor.process_iter()
    tokens, processed_upto = processor.new_speaker(
        ChangeSpeaker(speaker=2, start=1)
    )

    assert first_pass == []
    assert [token.text for token in tokens] == ["tail"]
    assert processed_upto == pytest.approx(0.2)
    assert processor.get_buffer().text == ""


def _agreement_on_faster_whisper(temperatures=(0.0,)):
    """LocalAgreement on the real Faster-Whisper adapter with a scripted model."""
    from whisperlivekit.local_agreement.backends import FasterWhisperASR
    from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor

    class Model:
        n_decoded = 0

        def transcribe(self, audio, **kwargs):
            # One word per 0.2 s of audio, one segment per temperature.
            self.n_decoded += 1
            words = [
                SimpleNamespace(
                    start=i * 0.2, end=(i + 1) * 0.2, word=f" w{i}", probability=1.0
                )
                for i in range(len(audio) // 3_200)
            ]
            return iter(
                SimpleNamespace(
                    words=words if i == 0 else [],
                    end=words[-1].end,
                    no_speech_prob=0.0,
                    temperature=temperature,
                )
                for i, temperature in enumerate(temperatures)
            ), None

    asr = object.__new__(FasterWhisperASR)
    asr.model = Model()
    asr.original_language = "en"
    asr.transcribe_kargs = {}
    asr.tokenizer = None
    asr.confidence_validation = False
    asr.buffer_trimming = "segment"
    asr.buffer_trimming_sec = 15.0
    return OnlineASRProcessor(asr), asr.model


def test_local_agreement_pause_confirms_words_without_decoding_again():
    processor, model = _agreement_on_faster_whisper()

    # Two utterances, so that the second pause cannot use the first result.
    processor.insert_audio_chunk(np.zeros(3_200, dtype=np.float32))
    assert processor.process_iter()[0] == []
    first, processed_upto = processor.start_silence()
    assert [token.text for token in first] == [" w0"]
    assert processed_upto == pytest.approx(0.2)
    assert model.n_decoded == 1

    processor.insert_audio_chunk(np.zeros(3_200, dtype=np.float32))
    assert processor.process_iter()[0] == []
    second, processed_upto = processor.start_silence()
    assert [(token.text, token.start) for token in second] == [
        (" w1", pytest.approx(0.2))
    ]
    assert processed_upto == pytest.approx(0.4)
    assert model.n_decoded == 2


@pytest.mark.parametrize("change", ["audio", "prompt"])
def test_local_agreement_pause_decodes_a_changed_input(change):
    processor, model = _agreement_on_faster_whisper()
    processor.insert_audio_chunk(np.zeros(3_200, dtype=np.float32))
    processor.process_iter()

    if change == "audio":
        # As long as before, with the same prompt.
        processor.audio_buffer = np.ones(3_200, dtype=np.float32)
    else:
        # Words that ended before the buffer are its prompt.
        processor.committed = [ASRToken(-1.0, -0.5, " earlier")]
    processor.start_silence()

    assert model.n_decoded == 2


@pytest.mark.parametrize("temperatures", [(0.4,), (0.0, 0.4), ()])
def test_local_agreement_pause_decodes_an_unrepeatable_result_again(temperatures):
    processor, model = _agreement_on_faster_whisper(temperatures)

    processor.insert_audio_chunk(np.zeros(3_200, dtype=np.float32))
    processor.process_iter()
    processor.start_silence()

    assert model.n_decoded == 2


@pytest.mark.parametrize("passes", [1, 2])
def test_local_agreement_keeps_the_words_of_a_long_first_chunk(passes):
    # An uploaded file arrives at once: nothing was committed for 15 s, and nothing froze.
    processor, _ = _agreement_on_faster_whisper()
    words = []
    for _ in range(passes):
        processor.insert_audio_chunk(np.zeros(16_000 * 20 // passes + 1, dtype=np.float32))
        words += processor.process_iter()[0]
    words += processor.finish()[0]
    assert [word.text for word in words] == [f" w{i}" for i in range(100)]


def test_local_agreement_returns_what_it_heard_when_passes_never_agree():
    processor, model = _agreement_on_faster_whisper()
    transcribe, calls = model.transcribe, []

    def undecided(audio, **kwargs):
        calls.append(None)
        segments, info = transcribe(audio, **kwargs)
        segments = list(segments)
        for word in segments[0].words:
            word.word += "ab"[len(calls) % 2]
        return iter(segments), info

    model.transcribe = undecided
    processor.insert_audio_chunk(np.zeros(16_000 * 10, dtype=np.float32))
    assert processor.process_iter()[0] == []
    processor.insert_audio_chunk(np.zeros(16_000 * 10, dtype=np.float32))
    assert len(processor.process_iter()[0]) == 100
    assert len(processor.audio_buffer) == 0


def test_local_agreement_flush_commits_the_unagreed_tail_and_restarts():
    from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor

    class FakeASR:
        sep = " "
        tokenizer = None
        confidence_validation = False
        buffer_trimming = "segment"
        buffer_trimming_sec = 15.0
        n_transcribed = 0

        def transcribe(self, audio, init_prompt=""):
            self.n_transcribed += 1
            return object()

        def ts_words(self, result):
            return [ASRToken(0.0, 0.2, "tail")]

        def segments_end_ts(self, result):
            return []

    asr = FakeASR()
    processor = OnlineASRProcessor(asr)
    processor.insert_audio_chunk(np.zeros(3_200, dtype=np.float32))
    first_pass, _ = processor.process_iter()
    tokens, processed_upto = processor.flush_utterance()

    assert first_pass == []
    assert [token.text for token in tokens] == ["tail"]
    assert processed_upto == pytest.approx(0.2)
    assert asr.n_transcribed == 1
    assert processor.get_buffer().text == ""

    # The next utterance starts at the flush position and needs its own
    # two agreeing passes.
    processor.insert_audio_chunk(np.zeros(3_200, dtype=np.float32))
    assert processor.process_iter() == ([], pytest.approx(0.4))
    resumed, _ = processor.process_iter()
    assert [(token.text, token.start) for token in resumed] == [
        ("tail", pytest.approx(0.2))
    ]


@pytest.mark.asyncio
async def test_local_agreement_eof_consumes_published_buffer():
    from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor

    class FakeASR:
        sep = " "
        tokenizer = None
        confidence_validation = False
        buffer_trimming = "segment"
        buffer_trimming_sec = 15.0

    backend = OnlineASRProcessor(FakeASR())
    pending = ASRToken(0.0, 0.2, "tail")
    backend.transcript_buffer.buffer = [pending]
    backend.audio_buffer = np.zeros(3_200, dtype=np.float32)
    processor = _processor_for(backend)
    processor.state.buffer_transcription = backend.get_buffer()

    await processor._finish_transcription()

    assert processor.state.tokens == [pending]
    assert processor.state.end_transcription_processed == pytest.approx(0.2)
    assert processor.state.buffer_transcription.text == ""
    _assert_asr_metrics(processor, calls=1, tokens=1)


def test_simulstreaming_new_speaker_returns_tokens_and_position():
    from whisperlivekit.simul_whisper.backend import SimulStreamingOnlineProcessor

    class FakeModel:
        speaker = -1
        global_time_offset = 0.0

        def refresh_segment(self, complete=False):
            self.refreshed = complete

    token = ASRToken(0.0, 2.5, "tail")
    processor = object.__new__(SimulStreamingOnlineProcessor)
    processor.asr = SimpleNamespace()
    processor.process_iter = lambda is_last=False: ([token], 2.5)
    processor.model = FakeModel()
    processor._last_committed_end = 0.0
    processor._recent_words = ["old"]

    tokens, processed_upto = processor.new_speaker(
        ChangeSpeaker(speaker=3, start=3)
    )

    assert tokens == [token]
    assert processed_upto == 2.5
    assert processor.model.refreshed is True
    assert processor.model.speaker == 3
    assert processor.model.global_time_offset == 3
    assert processor._recent_words == []


def test_qwen_normalizer_preserves_speaker_boundary_tokens():
    from whisperlivekit.core import _ASRTokenNormalizer

    class FakeQwenProcessor:
        def __init__(self):
            self.n_silence_calls = 0

        def start_silence(self):
            self.n_silence_calls += 1
            return [ASRToken(0.0, 1.0, "tail")], 1.0

    inner = FakeQwenProcessor()
    processor = _ASRTokenNormalizer(inner)

    tokens, processed_upto = processor.new_speaker(
        ChangeSpeaker(speaker=2, start=1)
    )

    assert [token.text for token in tokens] == ["tail"]
    assert processed_upto == 1.0
    assert inner.n_silence_calls == 1


def test_qwen_normalizer_converts_real_third_party_token():
    qwen_types = pytest.importorskip("qwen3_asr_causal.types")

    from whisperlivekit.core import _ASRTokenNormalizer

    third_party_token = qwen_types.ASRToken(
        start=0.25,
        end=0.75,
        text=" third-party",
        speaker=4,
        detected_language="en",
        probability=0.9,
    )

    class FakeQwenProcessor:
        def start_silence(self):
            return [third_party_token], 0.75

    tokens, processed_upto = _ASRTokenNormalizer(
        FakeQwenProcessor()
    ).new_speaker(ChangeSpeaker(speaker=2, start=1))

    assert tokens == [
        ASRToken(
            start=0.25,
            end=0.75,
            text=" third-party",
            speaker=4,
            detected_language="en",
            probability=0.9,
        )
    ]
    assert processed_upto == 0.75


def test_voxtral_hf_new_speaker_returns_boundary_result():
    from whisperlivekit.voxtral_hf_streaming import (
        VoxtralHFStreamingOnlineProcessor,
    )

    token = ASRToken(0.0, 1.0, "tail")
    processor = object.__new__(VoxtralHFStreamingOnlineProcessor)
    processor.start_silence = lambda: ([token], 1.0)

    assert processor.new_speaker(ChangeSpeaker(speaker=2, start=1)) == (
        [token],
        1.0,
    )


def test_voxtral_mlx_new_speaker_returns_boundary_result():
    voxtral_mlx = pytest.importorskip("whisperlivekit.voxtral_mlx_asr")

    token = ASRToken(0.0, 1.0, "tail")
    processor = object.__new__(voxtral_mlx.VoxtralMLXOnlineProcessor)
    processor.start_silence = lambda: ([token], 1.0)

    assert processor.new_speaker(ChangeSpeaker(speaker=2, start=1)) == (
        [token],
        1.0,
    )


@pytest.mark.parametrize("language", ["uk", "ja", "ko", "lb"])
def test_sentence_trimming_with_the_wtp_splitter(monkeypatch, language):
    """These languages have no Moses splitter. Each pass splits only what is still buffered."""
    import sys

    from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor
    from whisperlivekit.local_agreement.whisper_online import create_tokenizer

    texts = []

    class WtP:
        def __init__(self, model):
            pass

        def split(self, text, lang_code=None):
            assert isinstance(text, str)
            assert lang_code == (None if language == "lb" else language)
            texts.append(text)
            return text.replace(". ", ".\n").splitlines()

    monkeypatch.setitem(sys.modules, "wtpsplit", SimpleNamespace(WtP=WtP))

    class ASR:
        """One word per second, five to a sentence; samples hold their stream time."""

        sep = " "
        confidence_validation = False
        buffer_trimming = "sentence"
        buffer_trimming_sec = 15
        tokenizer = staticmethod(create_tokenizer(language))

        def transcribe(self, audio, init_prompt=""):
            return audio

        def ts_words(self, audio):
            return [
                ASRToken(n + .1 - audio[0], n + .9 - audio[0], f"w{n}" + "." * (n % 5 == 4))
                for n in range(60)
                if audio[0] <= n + .1 and n + .9 <= audio[-1]
            ]

        def segments_end_ts(self, audio):
            return []

    processor = OnlineASRProcessor(ASR())
    words = []
    for n in range(60):
        processor.insert_audio_chunk(n + np.arange(16000, dtype=np.float32) / 16000)
        words += processor.process_iter()[0]
        assert processor.get_audio_buffer_end_time() == pytest.approx(n + 1, abs=.01)
    words += processor.finish()[0]

    assert [word.text.rstrip(".") for word in words] == [f"w{n}" for n in range(60)]
    assert texts and max(len(text.split()) for text in texts) <= 16


def test_a_filtered_gap_is_trimmed_before_it_can_reset_the_speech_after_it():
    """With --no-vac, the faster-whisper filter returns nothing for a pause. Without
    trimming, the 15 s without output end as speech resumes and drop its first word."""
    from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor
    from whisperlivekit.timed_objects import ASRToken

    class FilteredASR:
        """One word per second of speech, on the stream clock; nothing for silence."""

        sep, tokenizer = "", None
        buffer_trimming, buffer_trimming_sec, confidence_validation = "segment", 15, False

        transcribe_kargs = {"vad_filter": True}

        def transcribe(self, audio, init_prompt=""):
            return audio

        def ts_words(self, audio):
            seconds = audio[: len(audio) // 16000 * 16000].reshape(-1, 16000)
            # The value of a second of audio is its number in the stream.
            words = [(i, int(second[0])) for i, second in enumerate(seconds) if second[0]]
            return [ASRToken(i + .1, i + .9, f" w{number}") for i, number in words]

        def segments_end_ts(self, audio):
            return []

    processor = OnlineASRProcessor(FilteredASR())
    committed = []
    for number in range(1, 24):
        speech = number <= 3 or number >= 18
        processor.insert_audio_chunk(np.full(16000, number if speech else 0, dtype=np.float32))
        committed += processor.process_iter()[0]

    # The last word still waits for a second pass.
    assert [token.text.strip() for token in committed] == ["w1", "w2", "w3", "w18", "w19", "w20", "w21", "w22"]
    assert [token.start for token in committed[3:]] == pytest.approx([17.1, 18.1, 19.1, 20.1, 21.1])


class _ScriptedASR:
    """One scripted word per second, for audio whose samples hold their stream time."""

    confidence_validation = False
    buffer_trimming_sec = 15

    def __init__(self, script, *, sep="", buffer_trimming="sentence", tokenizer=None):
        self.script, self.sep = script, sep
        self.buffer_trimming, self.tokenizer = buffer_trimming, tokenizer
        self.passes = 0

    def transcribe(self, audio, init_prompt=""):
        self.passes += 1
        return audio

    def ts_words(self, audio):
        first, last = audio[0], audio[-1]
        lead = " " if self.sep == "" else ""
        return [
            ASRToken(number + .1 - first, number + .9 - first, lead + word.replace("?", str(self.passes)))
            for number, word in enumerate(self.script)
            if word and first <= number + .1 and number + .9 <= last
        ]

    def segments_end_ts(self, audio):
        return []


def _split_like_moses(text):
    """Moses collapses repeated spaces and splits after a final period."""
    if not isinstance(text, list):
        raise AssertionError("expects a list")
    return re.findall(r"[^.]+\.|[^.]+$", " ".join(text[0].split()))


def _stream_script(asr):
    """Feed the script a second at a time and return the words, checking the clock."""
    from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor

    processor = OnlineASRProcessor(asr)
    words = []
    for number in range(len(asr.script)):
        processor.insert_audio_chunk(number + np.arange(16000, dtype=np.float32) / 16000)
        words += processor.process_iter()[0]
        assert processor.get_audio_buffer_end_time() == pytest.approx(number + 1, abs=.01)
        assert len(processor.audio_buffer) <= 17 * 16000
    return words + processor.finish()[0]


@pytest.mark.parametrize("sep", ["", " "], ids=["spaces in tokens", "bare tokens"])
@pytest.mark.parametrize("sentence_lengths", [[12] * 10, [5, 60, 5, 5]], ids=["short", "one long"])
def test_sentence_trimming_keeps_every_word(sep, sentence_lengths):
    script = []
    for length in sentence_lengths:
        script += [f"w{len(script) + i}" for i in range(length)]
        script[-1] += "."

    words = _stream_script(_ScriptedASR(script, sep=sep, tokenizer=_split_like_moses))

    assert [word.text.strip() for word in words] == script
    assert [word.start for word in words] == pytest.approx([i + .1 for i in range(len(script))], abs=.01)


@pytest.mark.parametrize("lead", [" ", ""], ids=["spaces in tokens", "bare tokens"])
def test_sentences_end_at_their_own_last_token(lead):
    from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor

    processor = OnlineASRProcessor(_ScriptedASR([], tokenizer=_split_like_moses))
    words = "We waited by the old crane and counted the lights. Three of them were missing.".split()
    tokens = [ASRToken(i, i + 1, lead + word) for i, word in enumerate(words)]

    sentences = processor.words_to_sentences(tokens)

    assert [(sentence.start, sentence.end) for sentence in sentences] == [(0, 10), (10, 15)]


def test_segment_trimming_after_a_filtered_gap_does_not_go_back():
    """No hypothesis is confirmed for 15 s after a gap that was already trimmed.

    The reset that follows drops the unconfirmed text; the stream clock must hold.
    """
    script = ["one", "two", "three"] + [""] * 7 + ["noise?"] * 15 + ["four", "five", "six"]
    asr = _ScriptedASR(script, buffer_trimming="segment")
    asr.transcribe_kargs = {"vad_filter": True}

    words = [word.text.strip() for word in _stream_script(asr)]

    assert words[:3] == ["one", "two", "three"]
