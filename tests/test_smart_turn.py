"""End-of-turn detection, from the audio to the closed turn."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from whisperlivekit import AudioProcessor, TranscriptionEngine
from whisperlivekit.deepgram_compat import DeepgramOptions
from whisperlivekit.openai_realtime import (
    RealtimeTranscriptAdapter,
    _ClientError,
    _parse_turn_detection,
    _RealtimeSession,
    _Settings,
)
from whisperlivekit.smart_turn import WINDOW_SAMPLES, TurnDetector
from whisperlivekit.timed_objects import ASRToken, AudioStreamEvent, FrontData, Segment

SPEECH = Path(__file__).parent / "fixtures" / "sortformer_2spk" / "7902-96591-0000.flac"


class ScriptedModel:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.heard = []

    def probability(self, audio):
        self.heard.append(len(audio))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def engine():
    TranscriptionEngine.reset()
    yield TranscriptionEngine(transcription=False, pcm_input=True)
    TranscriptionEngine.reset()


async def _events(engine, audio, chunk):
    queue = asyncio.Queue()
    processor = AudioProcessor(transcription_engine=engine, stream_event_queue=queue, smart_turn_max_pause=1.0)
    await processor.create_tasks()
    pcm = (audio * 32767).astype("<i2")
    try:
        for offset in range(0, len(pcm), chunk):
            await processor.process_audio(pcm[offset:offset + chunk].tobytes())
    finally:
        await processor.cleanup()
    events = [queue.get_nowait() for _ in range(queue.qsize())]
    return [(event.kind, event.timestamp) for event in events]


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk", [640, 16000])
async def test_each_pause_is_judged_once_on_the_audio_of_its_turn(engine, chunk):
    speech, rate = sf.read(SPEECH, dtype="float32")
    assert rate == 16000
    gap = np.zeros(8000, dtype=np.float32)
    engine.smart_turn = ScriptedModel(0.1, 0.99, RuntimeError("model failure"))

    events = await _events(engine, np.concatenate([gap, speech, gap, speech, gap, speech, gap, gap]), chunk)

    pauses = [time for kind, time in events if kind == "silence_started"]
    assert [time for kind, time in events if kind == "pause_judged"] == pauses[:2]
    first, second, third = engine.smart_turn.heard
    # The second pause is still in the first turn; the third one is in a new turn.
    assert second > first + len(speech) * 0.8
    assert third < second


@pytest.mark.asyncio
async def test_a_long_pause_starts_a_new_turn_and_the_window_stays_bounded():
    model = ScriptedModel(0.1, 0.1, 0.1)
    detector = TurnDetector(model, max_pause_seconds=1.0)
    clock = 0
    for speech, pause in ((20, 2), (1, 0.5), (1, 0.5)):
        detector.speech_started(clock)
        for seconds, stopped in ((speech, False), (pause, True)):
            if stopped:
                detector.speech_stopped(clock)
            detector.append(np.zeros(int(seconds * 16000), dtype=np.float32))
            clock += int(seconds * 16000)
        assert await detector.judge_pause(clock) == 0.1
        assert await detector.judge_pause(clock) is None
    assert WINDOW_SAMPLES <= model.heard[0] < 10 * 16000
    assert model.heard[1:] == [int(1.4 * 16000), int(2.9 * 16000)]


@pytest.mark.asyncio
async def test_a_session_that_ends_its_turns_itself_decides_when_a_new_one_starts():
    model = ScriptedModel(0.99, 0.99, 0.99)
    detector = TurnDetector(model, max_pause_seconds=5.0, threshold=1.0)
    clock = 0
    for turn_ended in (False, True, False):
        detector.speech_started(clock)
        detector.append(np.zeros(16000, dtype=np.float32))
        clock += 16000
        detector.speech_stopped(clock)
        detector.append(np.zeros(8000, dtype=np.float32))
        clock += 8000
        assert await detector.judge_pause(clock) == 0.99
        if turn_ended:
            detector.turn_ended()
    assert model.heard == [int(1.2 * 16000), int(2.7 * 16000), int(1.4 * 16000)]


@pytest.mark.asyncio
@pytest.mark.parametrize("completed", [True, False])
async def test_a_finished_turn_closes_without_waiting_for_the_full_pause(completed):
    sent = []

    async def send(event_type, **fields):
        sent.append(event_type)

    adapter = RealtimeTranscriptAdapter(send, DeepgramOptions(
        language=None, interim_results=False, vad_events=True, endpointing_ms=1000, utterance_end_ms=None,
    ))
    token = ASRToken(start=0.2, end=0.9, text=" Hello.")
    line = Segment(start=0.2, end=0.9, text=token.text, tokens=[token], speaker=1)
    await adapter.process_stream_event(AudioStreamEvent("speech_started", 0.2))
    await adapter.process_update(FrontData(lines=[line]))
    await adapter.process_stream_event(AudioStreamEvent("silence_started", 1.0))
    if completed:
        await adapter.process_stream_event(AudioStreamEvent("pause_judged", 1.0, probability=0.99))
    await adapter.process_stream_event(AudioStreamEvent("audio_advanced", 1.2))
    # A turn never closes before its words are there.
    assert "input_audio_buffer.committed" not in sent
    await adapter.process_stream_event(AudioStreamEvent("silence_transcription_ready", 1.0))
    assert ("input_audio_buffer.committed" in sent) is completed
    await adapter.process_stream_event(AudioStreamEvent("audio_advanced", 2.0))
    assert sent.count("input_audio_buffer.committed") == 1


def test_only_semantic_vad_uses_the_model_and_eagerness_sets_its_longest_pause():
    def pauses(detection, smart_turn=True):
        settings = _Settings(turn_detection=_parse_turn_detection(detection, "turn_detection"), smart_turn=smart_turn)
        return settings.smart_turn_max_pause, settings.endpointing_ms

    assert pauses({"type": "semantic_vad"}) == (1.0, 1000)
    assert pauses({"type": "semantic_vad", "eagerness": "low"}) == (2.0, 2000)
    assert pauses({"type": "semantic_vad", "eagerness": None}) == (1.0, 1000)
    assert pauses({"type": "semantic_vad"}, smart_turn=False) == (None, 500)
    assert pauses({"type": "server_vad", "silence_duration_ms": 300}) == (None, 300)
    with pytest.raises(_ClientError):
        pauses({"type": "semantic_vad", "eagerness": "extreme"})
    with pytest.raises(_ClientError):
        pauses({"type": "semantic_vad", "eagerness": ["low"]})


@pytest.mark.asyncio
async def test_switching_detection_at_the_same_pause_length_is_refused_once_audio_flows():
    engine = SimpleNamespace(smart_turn=object())
    session = _RealtimeSession(SimpleNamespace(headers={}), engine, SimpleNamespace(vac=True))
    session.adapter = object()
    session.settings = _Settings(turn_detection={"type": "semantic_vad"}, smart_turn=True)
    fixed = {"type": "server_vad", "silence_duration_ms": 1000}
    with pytest.raises(_ClientError, match="cannot change"):
        await session._apply(_Settings(turn_detection=fixed, smart_turn=True))


@pytest.mark.asyncio
async def test_a_model_only_session_update_keeps_the_end_of_turn_model_available():
    engine = SimpleNamespace(smart_turn=object())
    session = _RealtimeSession(SimpleNamespace(headers={}), engine, SimpleNamespace(vac=True))
    await session.update_vllm_session({"model": "whisper-1"})
    assert session.settings.turn_detection is None
    assert session.settings.smart_turn


def test_smart_turn_needs_the_vac():
    TranscriptionEngine.reset()
    with pytest.raises(ValueError, match="no-vac"):
        TranscriptionEngine(transcription=False, vac=False, smart_turn=True)
    TranscriptionEngine.reset()
