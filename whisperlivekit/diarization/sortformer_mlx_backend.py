"""Streaming Sortformer diarization on Apple Silicon through mlx-audio (no NeMo).

Uses the mlx-community conversion of nvidia/diar_streaming_sortformer_4spk-v2.1.
The session contract mirrors the NeMo backend in ``sortformer_backend.py``:
``buffer_audio`` selects the buffered path in ``AudioProcessor``, each
``diarize()`` call consumes at most one chunk, ``insert_silence()`` shifts later
timestamps by the pause the VAD removed, and speakers are the argmax over the
first ``max_speakers`` arrival-ordered channels.
"""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import numpy as np

from whisperlivekit.timed_objects import SpeakerSegment

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "mlx-community/diar_streaming_sortformer_4spk-v2.1-fp16"

# MLX graphs retain stream IDs owned by the thread that created them. Keep model
# loading, streaming state creation and every forward pass on one thread.
_MLX_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wlk-sortformer-mlx")

# Same chunk length as the NeMo backend.
CHUNK_SECONDS = 1.0
# One diarization frame (hop 160 x subsampling 8 at 16 kHz). A shorter end-of-stream
# remainder produces no frame and is dropped.
MIN_TAIL_SAMPLES = 1280
# get_segments() is not read by the pipeline; keep a bounded history for callers.
MAX_KEPT_SEGMENTS = 1024


def _load_model(repo: str):
    from mlx_audio.vad import load

    return load(repo)


class SortformerMLXDiarization:
    """Loads the MLX Sortformer once; sessions share it read-only."""

    def __init__(self, model_name: str = DEFAULT_MODEL, model_path: Optional[str] = None):
        repo = model_path or model_name
        logger.info("Loading MLX Sortformer diarization model %s", repo)
        self.model = _MLX_EXECUTOR.submit(_load_model, repo).result()
        self.model_name = repo
        self.num_speakers = int(self.model.config.modules_config.num_speakers)


class SortformerMLXDiarizationOnline:
    """Per-session streaming state on top of a shared MLX Sortformer."""

    def __init__(
        self,
        shared_model: SortformerMLXDiarization,
        sample_rate: int = 16000,
        max_speakers: Optional[int] = None,
    ):
        n_spk = shared_model.num_speakers
        if max_speakers is not None and not 1 <= max_speakers <= n_spk:
            raise ValueError(f"max_speakers must be between 1 and {n_spk} for the loaded Sortformer checkpoint.")
        self.sample_rate = sample_rate
        self.max_speakers = max_speakers or n_spk
        self.chunk_samples = int(CHUNK_SECONDS * sample_rate)
        self._model = shared_model.model
        self._state = None  # created on the MLX thread at the first chunk
        self.buffer_audio = np.array([], dtype=np.float32)
        self._consumed_samples = 0
        # (voiced sample position, seconds of removed silence before it)
        self._offsets = [(0, 0.0)]
        self._segments: deque[SpeakerSegment] = deque(maxlen=MAX_KEPT_SEGMENTS)

    @property
    def global_time_offset(self) -> float:
        return self._offsets[-1][1]

    def insert_audio_chunk(self, pcm_array: np.ndarray):
        self.buffer_audio = np.concatenate([self.buffer_audio, np.asarray(pcm_array, dtype=np.float32)])

    def insert_silence(self, silence_duration: Optional[float]):
        """Shift every sample received after this point by the removed pause.

        Audio buffered before the pause keeps the previous offset, even when it
        is diarized in the same chunk as audio received after it.
        """
        if not silence_duration:
            return
        position = self._consumed_samples + len(self.buffer_audio)
        offset = self.global_time_offset + silence_duration
        if self._offsets[-1][0] == position:
            self._offsets[-1] = (position, offset)
        else:
            self._offsets.append((position, offset))

    async def diarize(self) -> List[SpeakerSegment]:
        """Diarize one full chunk if one is buffered; return ``[]`` otherwise."""
        if len(self.buffer_audio) < self.chunk_samples:
            return []
        chunk = self.buffer_audio[:self.chunk_samples]
        self.buffer_audio = self.buffer_audio[self.chunk_samples:]
        return await self._diarize_chunk(chunk)

    async def flush(self) -> List[SpeakerSegment]:
        """Diarize the partial chunk left at the end of the stream."""
        chunk, self.buffer_audio = self.buffer_audio, np.array([], dtype=np.float32)
        if len(chunk) < MIN_TAIL_SAMPLES:
            return []
        return await self._diarize_chunk(chunk)

    async def _diarize_chunk(self, chunk: np.ndarray) -> List[SpeakerSegment]:
        start = self._consumed_samples
        self._consumed_samples += len(chunk)
        loop = asyncio.get_running_loop()
        probs = await loop.run_in_executor(_MLX_EXECUTOR, self._feed, chunk)
        segments = self._to_segments(probs, start, len(chunk))
        self._segments.extend(segments)
        return segments

    def _feed(self, chunk: np.ndarray) -> np.ndarray:
        """Run one streaming step on the MLX thread; return (frames, speakers) probabilities."""
        if self._state is None:
            self._state = self._model.init_streaming_state()
        result, self._state = self._model.feed(chunk, self._state, sample_rate=self.sample_rate)
        return np.array(result.speaker_probs, dtype=np.float32)

    def _stream_time(self, sample: float) -> float:
        offset = 0.0
        for position, value in self._offsets:
            if position > sample:
                break
            offset = value
        return sample / self.sample_rate + offset

    def _to_segments(self, probs: np.ndarray, start_sample: int, n_samples: int) -> List[SpeakerSegment]:
        if not len(probs):
            return []
        if probs.shape[1] < self.max_speakers:
            raise RuntimeError("Sortformer returned fewer speaker channels than configured.")
        # Channels are ordered by speaker arrival, so keeping the first N keeps
        # stable identities across chunks (same rule as the NeMo backend).
        speakers = np.argmax(probs[:, :self.max_speakers], axis=1)
        # Spread the frames over the real chunk length: the model's frame clock
        # (80 ms) does not divide every chunk exactly and would drift.
        frame_samples = n_samples / len(speakers)
        frame_seconds = frame_samples / self.sample_rate

        segments: List[SpeakerSegment] = []
        current = None  # [speaker, start, end]
        for index, speaker in enumerate(speakers):
            begin = self._stream_time(start_sample + index * frame_samples)
            if current and current[0] == speaker and abs(begin - current[2]) < 1e-6:
                current[2] = begin + frame_seconds
                continue
            if current:
                segments.append(SpeakerSegment(speaker=current[0], start=round(current[1], 2), end=round(current[2], 2)))
            current = [int(speaker), begin, begin + frame_seconds]
        segments.append(SpeakerSegment(speaker=current[0], start=round(current[1], 2), end=round(current[2], 2)))

        # Breakpoints before the consumed audio are no longer needed.
        while len(self._offsets) > 1 and self._offsets[1][0] <= self._consumed_samples:
            self._offsets.pop(0)
        return segments

    def get_segments(self) -> List[SpeakerSegment]:
        """Most recent segments of this session (bounded)."""
        return list(self._segments)

    def close(self):
        self._segments.clear()
        self.buffer_audio = np.array([], dtype=np.float32)
        self._state = None
