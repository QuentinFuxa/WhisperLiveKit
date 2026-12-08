"""Contract tests for the MLX Sortformer diarization backend.

The backend's mlx-audio dependency is imported inside the model loader, so
these tests run hermetically: the mlx_audio modules are faked at the import
boundary and the streaming contract is exercised against a scripted model.
"""
import asyncio
import sys
import threading
from argparse import Namespace
from dataclasses import asdict
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from whisperlivekit.timed_objects import Silence

FRAMES_PER_CHUNK = 10


class FakeStreamingModel:
    """Scripted stand-in for the mlx-audio streaming Sortformer.

    Every chunk yields ``FRAMES_PER_CHUNK`` frames. The active speaker of a
    frame is encoded in the audio: sample value ``0.1 * k`` means speaker k.
    """

    def __init__(self, num_speakers=4):
        self.config = SimpleNamespace(modules_config=SimpleNamespace(num_speakers=num_speakers))
        self.num_speakers = num_speakers
        self.received_chunks = []
        self.threads = set()

    def init_streaming_state(self):
        self.threads.add(threading.current_thread().name)
        return {"chunks": 0}

    def feed(self, chunk, state, sample_rate=16000):
        self.threads.add(threading.current_thread().name)
        self.received_chunks.append(np.array(chunk))
        frame = len(chunk) / FRAMES_PER_CHUNK
        probs = np.full((FRAMES_PER_CHUNK, self.num_speakers), 0.05, dtype=np.float32)
        for index in range(FRAMES_PER_CHUNK):
            probs[index, int(round(chunk[int(index * frame)] * 10))] = 0.9
        return SimpleNamespace(speaker_probs=probs), {"chunks": state["chunks"] + 1}


@pytest.fixture
def fake_mlx_audio(monkeypatch):
    """Install a fake mlx_audio package whose load() returns a scripted model."""

    def install(model):
        vad = ModuleType("mlx_audio.vad")

        def load(repo):
            model.loaded_repo = repo
            return model

        vad.load = load
        mlx_audio = ModuleType("mlx_audio")
        mlx_audio.vad = vad
        monkeypatch.setitem(sys.modules, "mlx_audio", mlx_audio)
        monkeypatch.setitem(sys.modules, "mlx_audio.vad", vad)

    return install


def _shared(fake_mlx_audio, model, repo="test/repo"):
    from whisperlivekit.diarization.sortformer_mlx_backend import SortformerMLXDiarization

    fake_mlx_audio(model)
    return SortformerMLXDiarization(model_path=repo)


def _make_backend(fake_mlx_audio, model, **online_kwargs):
    from whisperlivekit.diarization.sortformer_mlx_backend import SortformerMLXDiarizationOnline

    return SortformerMLXDiarizationOnline(shared_model=_shared(fake_mlx_audio, model), **online_kwargs)


def _speech(seconds, speaker, sr=16000):
    return np.full(int(seconds * sr), 0.1 * speaker, dtype=np.float32)


def _tuples(segments):
    return [(s.speaker, s.start, s.end) for s in segments]


def test_module_import_is_lazy():
    """The module must import without mlx_audio in sys.modules (lazy loader)."""
    import whisperlivekit.diarization.sortformer_mlx_backend as backend

    assert hasattr(backend, "SortformerMLXDiarization")
    assert hasattr(backend, "SortformerMLXDiarizationOnline")


def test_loader_uses_default_repo_and_model_path_override(fake_mlx_audio):
    from whisperlivekit.diarization.sortformer_mlx_backend import DEFAULT_MODEL, SortformerMLXDiarization

    model = FakeStreamingModel()
    fake_mlx_audio(model)
    SortformerMLXDiarization()
    assert model.loaded_repo == DEFAULT_MODEL
    SortformerMLXDiarization(model_path="/models/sortformer-mlx")
    assert model.loaded_repo == "/models/sortformer-mlx"


def test_partial_chunk_is_held_until_full(fake_mlx_audio):
    model = FakeStreamingModel()
    online = _make_backend(fake_mlx_audio, model)

    online.insert_audio_chunk(_speech(0.6, 0))
    assert asyncio.run(online.diarize()) == []
    assert model.received_chunks == []

    online.insert_audio_chunk(_speech(0.6, 0))
    assert _tuples(asyncio.run(online.diarize())) == [(0, 0.0, 1.0)]
    assert len(model.received_chunks[0]) == 16000
    assert len(online.buffer_audio) == 3200


def test_max_speakers_keeps_first_arrival_ordered_channels(fake_mlx_audio):
    model = FakeStreamingModel()
    online = _make_backend(fake_mlx_audio, model, max_speakers=2)

    # Channel 3 is the strongest in the second half, but only channels 0-1 are
    # retained: the frames go to the best retained channel, never to label 3.
    online.insert_audio_chunk(np.concatenate([_speech(0.5, 1), _speech(0.5, 3)]))
    assert _tuples(asyncio.run(online.diarize())) == [(1, 0.0, 0.5), (0, 0.5, 1.0)]


def test_max_speakers_is_validated_against_the_checkpoint(fake_mlx_audio):
    with pytest.raises(ValueError, match="between 1 and 2"):
        _make_backend(fake_mlx_audio, FakeStreamingModel(num_speakers=2), max_speakers=3)


def test_sessions_sharing_a_model_keep_separate_streaming_state(fake_mlx_audio):
    from whisperlivekit.diarization.sortformer_mlx_backend import SortformerMLXDiarizationOnline

    model = FakeStreamingModel()
    shared = _shared(fake_mlx_audio, model)
    first = SortformerMLXDiarizationOnline(shared_model=shared)
    second = SortformerMLXDiarizationOnline(shared_model=shared)

    async def run():
        for _ in range(3):
            first.insert_audio_chunk(_speech(1.0, 0))
            await first.diarize()
        second.insert_audio_chunk(_speech(1.0, 1))
        return await second.diarize()

    assert _tuples(asyncio.run(run())) == [(1, 0.0, 1.0)]
    assert first._state == {"chunks": 3}
    assert second._state == {"chunks": 1}


def test_model_runs_on_one_dedicated_thread_off_the_event_loop(fake_mlx_audio):
    model = FakeStreamingModel()
    online = _make_backend(fake_mlx_audio, model)

    async def run():
        for _ in range(3):
            online.insert_audio_chunk(_speech(1.0, 0))
            await asyncio.to_thread(lambda: None)  # a default-pool thread exists too
            await online.diarize()

    asyncio.run(run())
    assert len(model.threads) == 1
    assert next(iter(model.threads)).startswith("wlk-sortformer-mlx")


def test_close_clears_session_state(fake_mlx_audio):
    online = _make_backend(fake_mlx_audio, FakeStreamingModel())

    online.insert_audio_chunk(_speech(1.5, 1))
    asyncio.run(online.diarize())
    assert online.get_segments()

    online.close()
    assert online.get_segments() == []
    assert len(online.buffer_audio) == 0


async def _run_diarization_processor(fake_mlx_audio, items):
    """Feed ``items`` through the real AudioProcessor.diarization_processor."""
    from whisperlivekit.audio_processor import AudioProcessor
    from whisperlivekit.config import WhisperLiveKitConfig
    from whisperlivekit.core import TranscriptionEngine
    from whisperlivekit.diarization.sortformer_mlx_backend import SortformerMLXDiarizationOnline
    from whisperlivekit.processing_queue import SENTINEL

    model = FakeStreamingModel()
    engine = object.__new__(TranscriptionEngine)
    engine.args = Namespace(**asdict(WhisperLiveKitConfig(
        transcription=False, diarization=True, diarization_backend="mlx-sortformer",
        vac=False, pcm_input=True,
    )))
    engine.asr = None
    engine.translation_model = None
    engine.diarization_model = _shared(fake_mlx_audio, model)
    processor = AudioProcessor(transcription_engine=engine)
    assert isinstance(processor.diarization, SortformerMLXDiarizationOnline)
    try:
        for item in items:
            await processor.diarization_queue.put(item)
        await processor.diarization_queue.put(SENTINEL)
        await asyncio.wait_for(processor.diarization_processor(), 5)
        return processor.state, model
    finally:
        await processor.cleanup()


def _ended_silence(start, end):
    silence = Silence(start=start, end=end, is_starting=False, has_ended=True)
    silence.compute_duration()
    return silence


@pytest.mark.asyncio
async def test_processor_extends_segments_shifts_after_silence_and_drains_eof(fake_mlx_audio):
    # Stream: speaker 0 for 1 s, speaker 1 for 1.5 s, a 3 s pause removed by
    # the VAD, then speaker 0 for 1.2 s. The tail (0.7 s) is a partial chunk.
    state, model = await _run_diarization_processor(fake_mlx_audio, [
        _speech(1.0, 0),
        _speech(1.5, 1),
        Silence(start=2.5, is_starting=True),
        _ended_silence(2.5, 5.5),
        _speech(1.2, 0),
    ])

    assert _tuples(state.new_diarization) == [
        (0, 0.0, 1.0),
        (1, 1.0, 2.0),
        # One model chunk spans the pause: its first half keeps the old clock.
        (1, 2.0, 2.5),
        (0, 5.5, 6.0),
        # End-of-stream partial chunk.
        (0, 6.0, 6.7),
    ]
    assert state.end_attributed_speaker == pytest.approx(6.7)
    assert [len(chunk) for chunk in model.received_chunks] == [16000, 16000, 16000, 11200]


@pytest.mark.asyncio
async def test_processor_keeps_segments_when_a_call_returns_nothing(fake_mlx_audio):
    state, _ = await _run_diarization_processor(fake_mlx_audio, [
        _speech(1.0, 1),
        Silence(start=1.0, is_starting=True),  # splits the queue: next diarize() returns []
        _speech(0.04, 1),
    ])

    # The 0.04 s tail is shorter than one model frame and is dropped at EOF.
    assert _tuples(state.new_diarization) == [(1, 0.0, 1.0)]


def test_config_accepts_mlx_sortformer_with_max_speakers():
    from whisperlivekit.config import WhisperLiveKitConfig

    config = WhisperLiveKitConfig(diarization_backend="mlx-sortformer", sortformer_max_speakers=2)
    assert config.diarization_backend == "mlx-sortformer"


def test_config_still_rejects_max_speakers_for_other_backends():
    from whisperlivekit.config import WhisperLiveKitConfig

    with pytest.raises(ValueError, match="sortformer_max_speakers requires"):
        WhisperLiveKitConfig(diarization_backend="diart", sortformer_max_speakers=2)


def test_online_diarization_factory_wires_mlx_backend(fake_mlx_audio):
    from whisperlivekit.core import online_diarization_factory
    from whisperlivekit.diarization import sortformer_mlx_backend as backend

    shared = _shared(fake_mlx_audio, FakeStreamingModel())
    args = SimpleNamespace(diarization_backend="mlx-sortformer", sortformer_max_speakers=3)

    online = online_diarization_factory(args, shared)

    assert isinstance(online, backend.SortformerMLXDiarizationOnline)
    assert online.max_speakers == 3
