"""In-process testing harness for the full WhisperLiveKit pipeline.

Wraps AudioProcessor to provide a controllable, observable interface
for testing transcription, diarization, silence detection, and timing
without needing a running server or WebSocket connection.

Usage::

    import asyncio
    from whisperlivekit.test_harness import TestHarness

    async def main():
        async with TestHarness(model_size="base", lan="en") as h:
            # Load audio with timeline control
            player = h.load_audio("interview.wav")

            # Play first 5 seconds at real-time speed
            await player.play(5.0, speed=1.0)
            print(h.state.text)  # Check what's transcribed so far

            # Pause for 7 seconds (triggers silence detection)
            await h.pause(7.0, speed=1.0)
            assert h.state.has_silence

            # Resume playback
            await player.play(5.0, speed=1.0)

            # Finish and evaluate
            result = await h.finish()
            print(f"WER: {result.wer('expected transcription'):.2%}")
            print(f"Speakers: {result.speakers}")
            print(f"Silence segments: {len(result.silence_segments)}")

            # Inspect historical state at specific audio position
            snap = h.snapshot_at(3.0)
            print(f"At 3s: '{snap.text}'")

    asyncio.run(main())
"""

import asyncio
import logging
import math
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from whisperlivekit.timed_objects import ASRToken, FrontData, join_texts

logger = logging.getLogger(__name__)

# Engine cache: avoids reloading models when switching backends in tests.
# Key is a frozen config tuple, value is the TranscriptionEngine instance.
_engine_cache: Dict[str, "Any"] = {}

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2  # s16le


def _parse_time(time_str: str) -> float:
    """Parse 'H:MM:SS.cc' timestamp string to seconds."""
    parts = time_str.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def _load_audio_pcm_soundfile(audio_path: str, sample_rate: int) -> Optional[bytes]:
    """Decode via soundfile when the file already matches the target format.

    Returns None when the file cannot be decoded or needs resampling or
    downmixing; those stay ffmpeg's job.
    """
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return None
    try:
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    except Exception:
        return None
    if sr != sample_rate or data.shape[1] != 1:
        return None
    # libsndfile does not scale floating-point WAV data when reading int16;
    # normalized recordings would otherwise become almost entirely silence.
    return np.clip(np.rint(data[:, 0] * 32768), -32768, 32767).astype("<i2").tobytes()


def load_audio_pcm(audio_path: str, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Load any audio file and convert to PCM s16le mono.

    Files soundfile can decode at the target rate and channel count need no
    external executable, which keeps the standard test samples usable on
    runners without ffmpeg; everything else is converted via ffmpeg.
    """
    pcm = _load_audio_pcm_soundfile(audio_path, sample_rate)
    if pcm is not None:
        return pcm
    cmd = [
        "ffmpeg", "-i", str(audio_path),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-ar", str(sample_rate), "-ac", "1",
        "-loglevel", "error",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {proc.stderr.decode().strip()}")
    if not proc.stdout:
        raise RuntimeError(f"ffmpeg produced no output for {audio_path}")
    return proc.stdout


# ---------------------------------------------------------------------------
# TestState — observable transcription state
# ---------------------------------------------------------------------------

@dataclass
class TestState:
    """Observable transcription state at a point in time.

    Provides accessors for inspecting lines, buffers, speakers, timestamps,
    silence segments, and computing evaluation metrics like WER.

    All time-based queries accept seconds as floats.
    """

    lines: List[Dict[str, Any]] = field(default_factory=list)
    # The timed tokens of each entry of ``lines``, for output that needs word times.
    line_tokens: List[Optional[List[ASRToken]]] = field(default_factory=list)
    buffer_transcription: str = ""
    buffer_diarization: str = ""
    buffer_translation: str = ""
    remaining_time_transcription: float = 0.0
    remaining_time_transcription_processing: float = 0.0
    remaining_time_transcription_policy: float = 0.0
    remaining_time_diarization: float = 0.0
    audio_position: float = 0.0
    status: str = ""
    error: str = ""
    translation_error: str = ""
    # Display state derived from the caption event stream by the CaptionDisplay
    # the harness was given (``TestHarness(caption_display=...)``). None when no
    # display consumer asked for the stream — the FrontData-derived fields above
    # remain the web snapshot path.
    display: Optional[Any] = None

    @classmethod
    def from_front_data(cls, front_data: FrontData, audio_position: float = 0.0) -> "TestState":
        d = front_data.to_dict()
        return cls(
            lines=d.get("lines", []),
            line_tokens=[line.tokens for line in front_data.lines if line.text or line.speaker == -2],
            buffer_transcription=d.get("buffer_transcription", ""),
            buffer_diarization=d.get("buffer_diarization", ""),
            buffer_translation=d.get("buffer_translation", ""),
            remaining_time_transcription=d.get("remaining_time_transcription", 0),
            remaining_time_transcription_processing=d.get("remaining_time_transcription_processing", 0),
            remaining_time_transcription_policy=d.get("remaining_time_transcription_policy", 0),
            remaining_time_diarization=d.get("remaining_time_diarization", 0),
            audio_position=audio_position,
            status=d.get("status", ""),
            error=d.get("error", ""),
            translation_error=d.get("translation_error", ""),
        )

    # ── Text accessors ──

    @property
    def text(self) -> str:
        """Full transcription: committed lines + buffer."""
        return join_texts([l.get("text") for l in self.lines] + [self.buffer_transcription])

    @property
    def committed_text(self) -> str:
        """Only committed (finalized) lines, no buffer."""
        return join_texts(l.get("text") for l in self.lines)

    @property
    def committed_word_count(self) -> int:
        """Number of words in committed lines."""
        t = self.committed_text
        return len(t.split()) if t.strip() else 0

    @property
    def buffer_word_count(self) -> int:
        """Number of words in the unconfirmed buffer."""
        return len(self.buffer_transcription.split()) if self.buffer_transcription.strip() else 0

    # ── Speaker accessors ──

    @property
    def speakers(self) -> Set[int]:
        """Set of speaker IDs (excluding silence marker -2)."""
        return {l["speaker"] for l in self.lines if l.get("speaker", 0) > 0}

    @property
    def n_speakers(self) -> int:
        return len(self.speakers)

    def speaker_at(self, time_s: float) -> Optional[int]:
        """Speaker ID at the given timestamp, or None if no segment covers it."""
        line = self.line_at(time_s)
        return line["speaker"] if line else None

    def speakers_in(self, start_s: float, end_s: float) -> Set[int]:
        """All speaker IDs active in the time range (excluding silence -2)."""
        return {
            l.get("speaker")
            for l in self.lines_between(start_s, end_s)
            if l.get("speaker", 0) > 0
        }

    @property
    def speaker_timeline(self) -> List[Dict[str, Any]]:
        """Timeline: [{"start": float, "end": float, "speaker": int}] for all lines."""
        return [
            {
                "start": _parse_time(l.get("start", "0:00:00")),
                "end": _parse_time(l.get("end", "0:00:00")),
                "speaker": l.get("speaker", -1),
            }
            for l in self.lines
        ]

    @property
    def n_speaker_changes(self) -> int:
        """Number of speaker transitions (excluding silence segments)."""
        speech = [s for s in self.speaker_timeline if s["speaker"] != -2]
        return sum(
            1 for i in range(1, len(speech))
            if speech[i]["speaker"] != speech[i - 1]["speaker"]
        )

    # ── Silence accessors ──

    @property
    def has_silence(self) -> bool:
        """Whether any silence segment (speaker=-2) exists."""
        return any(l.get("speaker") == -2 for l in self.lines)

    @property
    def silence_segments(self) -> List[Dict[str, Any]]:
        """All silence segments (raw line dicts)."""
        return [l for l in self.lines if l.get("speaker") == -2]

    def silence_at(self, time_s: float) -> bool:
        """True if time_s falls within a silence segment."""
        line = self.line_at(time_s)
        return line is not None and line.get("speaker") == -2

    # ── Line / segment accessors ──

    @property
    def speech_lines(self) -> List[Dict[str, Any]]:
        """Lines excluding silence segments."""
        return [l for l in self.lines if l.get("speaker", 0) != -2 and l.get("text")]

    def line_at(self, time_s: float) -> Optional[Dict[str, Any]]:
        """Find the line covering the given timestamp (seconds)."""
        for line in self.lines:
            start = _parse_time(line.get("start", "0:00:00"))
            end = _parse_time(line.get("end", "0:00:00"))
            if start <= time_s <= end:
                return line
        return None

    def text_at(self, time_s: float) -> Optional[str]:
        """Text of the segment covering the given timestamp."""
        line = self.line_at(time_s)
        return line["text"] if line else None

    def lines_between(self, start_s: float, end_s: float) -> List[Dict[str, Any]]:
        """All lines overlapping the time range [start_s, end_s]."""
        result = []
        for line in self.lines:
            ls = _parse_time(line.get("start", "0:00:00"))
            le = _parse_time(line.get("end", "0:00:00"))
            if le >= start_s and ls <= end_s:
                result.append(line)
        return result

    def text_between(self, start_s: float, end_s: float) -> str:
        """Concatenated text of all lines overlapping the time range."""
        return " ".join(
            l["text"] for l in self.lines_between(start_s, end_s)
            if l.get("text")
        )

    # ── Evaluation ──

    def wer(self, reference: str) -> float:
        """Word Error Rate of committed text against reference.

        Returns:
            WER as a float (0.0 = perfect, 1.0 = 100% error rate).
        """
        from whisperlivekit.metrics import compute_wer
        result = compute_wer(reference, self.committed_text)
        return result["wer"]

    def wer_detailed(self, reference: str) -> Dict:
        """Full WER breakdown: substitutions, insertions, deletions, etc."""
        from whisperlivekit.metrics import compute_wer
        return compute_wer(reference, self.committed_text)

    # ── Timing validation ──

    @property
    def timestamps(self) -> List[Dict[str, Any]]:
        """All line timestamps as [{"start": float, "end": float, "speaker": int, "text": str}]."""
        result = []
        for line in self.lines:
            result.append({
                "start": _parse_time(line.get("start", "0:00:00")),
                "end": _parse_time(line.get("end", "0:00:00")),
                "speaker": line.get("speaker", -1),
                "text": line.get("text", ""),
            })
        return result

    @property
    def timing_valid(self) -> bool:
        """All timestamps have start <= end and no negative values."""
        for ts in self.timestamps:
            if ts["start"] < 0 or ts["end"] < 0:
                return False
            if ts["end"] < ts["start"]:
                return False
        return True

    @property
    def timing_monotonic(self) -> bool:
        """Line start times are non-decreasing."""
        stamps = self.timestamps
        for i in range(1, len(stamps)):
            if stamps[i]["start"] < stamps[i - 1]["start"]:
                return False
        return True

    def timing_errors(self) -> List[str]:
        """Human-readable list of timing issues found."""
        errors = []
        stamps = self.timestamps
        for i, ts in enumerate(stamps):
            if ts["start"] < 0:
                errors.append(f"Line {i}: negative start {ts['start']:.2f}s")
            if ts["end"] < 0:
                errors.append(f"Line {i}: negative end {ts['end']:.2f}s")
            if ts["end"] < ts["start"]:
                errors.append(
                    f"Line {i}: end ({ts['end']:.2f}s) < start ({ts['start']:.2f}s)"
                )
        for i in range(1, len(stamps)):
            if stamps[i]["start"] < stamps[i - 1]["start"]:
                errors.append(
                    f"Line {i}: start ({stamps[i]['start']:.2f}s) < previous start "
                    f"({stamps[i-1]['start']:.2f}s) — non-monotonic"
                )
        return errors


# ---------------------------------------------------------------------------
# AudioPlayer — timeline control for a loaded audio file
# ---------------------------------------------------------------------------

class AudioPlayer:
    """Controls playback of a loaded audio file through the pipeline.

    Tracks position in the audio, enabling play/pause/resume patterns::

        player = h.load_audio("speech.wav")
        await player.play(3.0)           # Play first 3 seconds
        await h.pause(7.0)               # 7s silence (triggers detection)
        await player.play(5.0)           # Play next 5 seconds
        await player.play()              # Play all remaining audio

    Args:
        harness: The TestHarness instance.
        pcm_data: Raw PCM s16le 16kHz mono bytes.
        sample_rate: Audio sample rate (default 16000).
    """

    def __init__(self, harness: "TestHarness", pcm_data: bytes, sample_rate: int = SAMPLE_RATE):
        self._harness = harness
        self._pcm = pcm_data
        self._sr = sample_rate
        self._bps = sample_rate * BYTES_PER_SAMPLE  # bytes per second
        self._pos = 0  # current position in bytes

    @property
    def position(self) -> float:
        """Current playback position in seconds."""
        return self._pos / self._bps

    @property
    def duration(self) -> float:
        """Total audio duration in seconds."""
        return len(self._pcm) / self._bps

    @property
    def remaining(self) -> float:
        """Remaining audio in seconds."""
        return max(0.0, (len(self._pcm) - self._pos) / self._bps)

    @property
    def done(self) -> bool:
        """True if all audio has been played."""
        return self._pos >= len(self._pcm)

    async def play(
        self,
        duration_s: Optional[float] = None,
        speed: float = 1.0,
        chunk_duration: float = 0.5,
    ) -> None:
        """Play audio from the current position.

        Args:
            duration_s: Seconds of audio to play. None = all remaining.
            speed: 1.0 = real-time, 0 = instant, >1 = faster.
            chunk_duration: Size of each chunk fed to the pipeline (seconds).
        """
        if duration_s is None:
            end_pos = len(self._pcm)
        else:
            end_pos = min(self._pos + int(duration_s * self._bps), len(self._pcm))

        # Align to sample boundary
        end_pos = (end_pos // BYTES_PER_SAMPLE) * BYTES_PER_SAMPLE

        if end_pos <= self._pos:
            return

        segment = self._pcm[self._pos:end_pos]
        self._pos = end_pos
        await self._harness.feed_pcm(segment, speed=speed, chunk_duration=chunk_duration)

    async def play_until(
        self,
        time_s: float,
        speed: float = 1.0,
        chunk_duration: float = 0.5,
    ) -> None:
        """Play until reaching time_s in the audio timeline."""
        target = min(int(time_s * self._bps), len(self._pcm))
        target = (target // BYTES_PER_SAMPLE) * BYTES_PER_SAMPLE

        if target <= self._pos:
            return

        segment = self._pcm[self._pos:target]
        self._pos = target
        await self._harness.feed_pcm(segment, speed=speed, chunk_duration=chunk_duration)

    def seek(self, time_s: float) -> None:
        """Move the playback cursor without feeding audio."""
        pos = int(time_s * self._bps)
        pos = (pos // BYTES_PER_SAMPLE) * BYTES_PER_SAMPLE
        self._pos = max(0, min(pos, len(self._pcm)))

    def reset(self) -> None:
        """Reset to the beginning of the audio."""
        self._pos = 0


# ---------------------------------------------------------------------------
# TestHarness — pipeline controller
# ---------------------------------------------------------------------------

class TestHarness:
    """In-process testing harness for the full WhisperLiveKit pipeline.

    Use as an async context manager. Provides methods to feed audio,
    pause/resume, inspect state, and evaluate results.

    Methods:
        load_audio(path)    → AudioPlayer with play/seek controls
        feed(path, speed)   → feed entire audio file (simple mode)
        pause(duration)     → inject silence (triggers detection if > 5s)
        drain(seconds)      → let pipeline catch up
        finalize()          → commit the pending hypothesis, keep the session open
        finish()            → flush and return final state
        cut()               → abrupt stop, return partial state
        wait_for(pred)      → wait for condition on state

    State inspection:
        .state              → current TestState
        .history            → all historical states
        .snapshot_at(t)     → state at audio position t
        .metrics            → SessionMetrics (latency, RTF, etc.)

    Args:
        stream_events: collect the sample-clock stream events; required by
            finalize().
        caption_display: optional ``CaptionDisplay`` to feed the caption event
            stream to; its ``state()`` is attached to every ``TestState`` as
            ``.display``. None allocates no display state.
        All other keyword arguments are passed to TranscriptionEngine.
        Common: model_size, lan, backend, diarization, vac.
    """

    def __init__(
        self,
        *,
        stream_events: bool = False,
        caption_display: Optional[Any] = None,
        **kwargs: Any,
    ):
        kwargs.setdefault("pcm_input", True)
        self._engine_kwargs = kwargs
        self._stream_event_queue: Optional[asyncio.Queue] = (
            asyncio.Queue() if stream_events else None
        )
        # The display model to feed the caption event stream to, so tests can
        # read ``state.display``. Supplied by the caller (the model owns the
        # hold clock and policy); None keeps the processor allocation-free.
        self._caption_display = caption_display
        self._flush_ref = 0
        self._engine = None
        self._processor = None
        self._results_gen = None
        self._collect_task = None
        self._state = TestState()
        self._audio_position = 0.0
        self._history: List[TestState] = []
        self._on_update: Optional[Callable[[TestState], None]] = None

    async def __aenter__(self) -> "TestHarness":
        from whisperlivekit.audio_processor import AudioProcessor
        from whisperlivekit.core import TranscriptionEngine

        # Cache engines by config to avoid reloading models when switching
        # backends between tests. The singleton is reset only when the
        # requested config doesn't match any cached engine.
        # A list option (an attention context) is not hashable.
        cache_key = repr(sorted(self._engine_kwargs.items()))

        if cache_key not in _engine_cache:
            TranscriptionEngine.reset()
            _engine_cache[cache_key] = TranscriptionEngine(**self._engine_kwargs)

        engine = _engine_cache[cache_key]
        self._engine = engine

        processor_kwargs = {"transcription_engine": engine}
        if self._stream_event_queue is not None:
            processor_kwargs["stream_event_queue"] = self._stream_event_queue
        if self._caption_display is not None:
            processor_kwargs["caption_display"] = self._caption_display
        self._processor = AudioProcessor(**processor_kwargs)
        try:
            self._results_gen = await self._processor.create_tasks()
        except BaseException:
            await self._processor.cleanup()
            raise
        self._collect_task = asyncio.create_task(self._collect_results())
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._processor:
            await self._processor.cleanup()
        if self._collect_task:
            if not self._collect_task.done():
                self._collect_task.cancel()
            await asyncio.gather(self._collect_task, return_exceptions=True)

    async def _collect_results(self) -> None:
        """Background task: consume results from the pipeline."""
        async for front_data in self._results_gen:
            if front_data.status == "error":
                raise RuntimeError(front_data.error or "Transcription pipeline failed")
            self._state = TestState.from_front_data(front_data, self._audio_position)
            # attach the display state (a snapshot copy) so a display consumer
            # can read the caption stream's rendering state
            if self._caption_display is not None:
                self._state.display = self._caption_display.state()
            self._history.append(self._state)
            if self._on_update:
                self._on_update(self._state)

    # ── Properties ──

    @property
    def engine(self):
        """The shared TranscriptionEngine, for driving another session on it."""
        return self._engine

    @property
    def state(self) -> TestState:
        """Current transcription state (updated live as results arrive)."""
        return self._state

    @property
    def history(self) -> List[TestState]:
        """All states received so far, in order."""
        return self._history

    @property
    def audio_position(self) -> float:
        """How many seconds of audio have been fed so far."""
        return self._audio_position

    @property
    def metrics(self):
        """Pipeline's SessionMetrics (latency, RTF, token counts, etc.)."""
        if self._processor:
            return self._processor.metrics
        return None

    def on_update(self, callback: Callable[[TestState], None]) -> None:
        """Register a callback invoked on each new state update."""
        self._on_update = callback

    # ── Audio loading and feeding ──

    def load_audio(self, source) -> AudioPlayer:
        """Load audio and return a player with timeline control.

        Args:
            source: Path to audio file (str), or a TestSample with .path attribute.

        Returns:
            AudioPlayer with play/play_until/seek/reset methods.
        """
        path = source.path if hasattr(source, "path") else str(source)
        pcm = load_audio_pcm(path)
        return AudioPlayer(self, pcm)

    async def feed(
        self,
        audio_path: str,
        speed: float = 1.0,
        chunk_duration: float = 0.5,
    ) -> None:
        """Feed an entire audio file to the pipeline (simple mode).

        For timeline control (play/pause/resume), use load_audio() instead.

        Args:
            audio_path: Path to any audio file ffmpeg can decode.
            speed: Playback speed (1.0 = real-time, 0 = instant).
            chunk_duration: Size of each PCM chunk in seconds.
        """
        pcm = load_audio_pcm(audio_path)
        await self.feed_pcm(pcm, speed=speed, chunk_duration=chunk_duration)

    async def feed_pcm(
        self,
        pcm_data: bytes,
        speed: float = 1.0,
        chunk_duration: float = 0.5,
    ) -> None:
        """Feed raw PCM s16le 16kHz mono bytes to the pipeline.

        Args:
            pcm_data: Raw PCM bytes.
            speed: Playback speed multiplier.
            chunk_duration: Duration of each chunk sent (seconds).
        """
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("Feed speed must be finite and non-negative")
        if not math.isfinite(chunk_duration) or chunk_duration * SAMPLE_RATE < 1:
            raise ValueError("Chunk duration must be finite and at least one audio sample")
        chunk_bytes = int(chunk_duration * SAMPLE_RATE) * BYTES_PER_SAMPLE
        loop = asyncio.get_running_loop()
        started = loop.time()
        offset = 0
        while offset < len(pcm_data):
            end = min(offset + chunk_bytes, len(pcm_data))
            if speed > 0:
                # A captured packet is available only after its final sample.
                # Absolute deadlines avoid accumulating write/scheduler delays,
                # and leave no artificial drain interval after the last packet.
                due = started + end / (SAMPLE_RATE * BYTES_PER_SAMPLE) / speed
                delay = due - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)
            await self._processor.process_audio(pcm_data[offset:end])
            chunk_seconds = (end - offset) / (SAMPLE_RATE * BYTES_PER_SAMPLE)
            self._audio_position += chunk_seconds
            offset = end

    # ── Pause / silence ──

    async def pause(self, duration_s: float, speed: float = 1.0) -> None:
        """Inject silence to simulate a pause in speech.

        Pauses > 5s trigger silence segment detection (MIN_DURATION_REAL_SILENCE).
        Pauses < 5s are treated as brief gaps and produce no silence segment
        (provided speech resumes afterward).

        Args:
            duration_s: Duration of silence in seconds.
            speed: Playback speed (1.0 = real-time, 0 = instant).
        """
        silent_pcm = bytes(int(duration_s * SAMPLE_RATE * BYTES_PER_SAMPLE))
        await self.feed_pcm(silent_pcm, speed=speed)

    async def silence(self, duration_s: float, speed: float = 1.0) -> None:
        """Alias for pause(). Inject silence for the given duration."""
        await self.pause(duration_s, speed=speed)

    # ── Waiting ──

    async def wait_for(
        self,
        predicate: Callable[[TestState], bool],
        timeout: float = 30.0,
        poll_interval: float = 0.1,
    ) -> TestState:
        """Wait until predicate(state) returns True.

        Raises:
            TimeoutError: If the condition is not met within timeout.
        """
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            if predicate(self._state):
                return self._state
            await asyncio.sleep(poll_interval)
        raise TimeoutError(
            f"Condition not met within {timeout}s. "
            f"Current state: {len(self._state.lines)} lines, "
            f"buffer='{self._state.buffer_transcription[:50]}', "
            f"audio_pos={self._audio_position:.1f}s"
        )

    async def wait_for_text(self, timeout: float = 30.0) -> TestState:
        """Wait until any transcription text appears."""
        return await self.wait_for(lambda s: s.text.strip(), timeout=timeout)

    async def wait_for_lines(self, n: int = 1, timeout: float = 30.0) -> TestState:
        """Wait until at least n committed speech lines exist."""
        return await self.wait_for(lambda s: len(s.speech_lines) >= n, timeout=timeout)

    async def wait_for_silence(self, timeout: float = 30.0) -> TestState:
        """Wait until a silence segment is detected."""
        return await self.wait_for(lambda s: s.has_silence, timeout=timeout)

    async def wait_for_speakers(self, n: int = 2, timeout: float = 30.0) -> TestState:
        """Wait until at least n distinct speakers are detected."""
        return await self.wait_for(lambda s: s.n_speakers >= n, timeout=timeout)

    async def drain(self, seconds: float = 2.0) -> None:
        """Let the pipeline process without feeding audio.

        Useful after feeding audio to allow the ASR backend to catch up.
        """
        await asyncio.sleep(seconds)

    async def finalize(self, timeout: float = 30.0) -> TestState:
        """Commit the pending hypothesis and keep the session open.

        Returns:
            TestState from the snapshot that holds the flushed words.

        Raises:
            RuntimeError: the harness was built without stream_events=True,
                or the session can no longer be flushed.
            TimeoutError: the flush has not completed within the budget.
        """
        if self._stream_event_queue is None:
            raise RuntimeError("finalize() needs TestHarness(stream_events=True).")
        self._flush_ref += 1
        async with asyncio.timeout(timeout):
            if not await self._processor.request_flush(ref=self._flush_ref):
                raise RuntimeError("The session cannot be flushed.")
            while True:
                event = await self._stream_event_queue.get()
                if event.kind == "flush_complete" and event.ref == self._flush_ref:
                    break
        return self._state

    # ── Finishing ──

    async def finish(self, timeout: float = 30.0) -> TestState:
        """Signal end of audio and wait for pipeline to flush all results.

        Returns:
            Final TestState with all committed lines and empty buffer.

        Raises:
            TimeoutError: the pipeline has not finished within the budget.
            RuntimeError: the pipeline reported an error.
        """
        async with asyncio.timeout(timeout):
            await self._processor.process_audio(b"")
            if self._collect_task:
                await self._collect_task
        if self._state.translation_error:
            raise RuntimeError(self._state.translation_error)
        return self._state

    async def cut(self, timeout: float = 5.0) -> TestState:
        """Abrupt audio stop — signal EOF and return current state quickly.

        Simulates user closing the connection mid-speech. Sends EOF but
        uses a short timeout, so partial results are returned even if
        the pipeline hasn't fully flushed.

        Returns:
            TestState with whatever has been processed so far.
        """
        await self._processor.process_audio(b"")
        if self._collect_task:
            try:
                await asyncio.wait_for(self._collect_task, timeout=timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
        return self._state

    # ── History inspection ──

    def snapshot_at(self, audio_time: float) -> Optional[TestState]:
        """Find the historical state closest to when audio_time was reached.

        Args:
            audio_time: Audio position in seconds.

        Returns:
            The TestState captured at that point, or None if no history.
        """
        if not self._history:
            return None
        best = None
        best_diff = float("inf")
        for s in self._history:
            diff = abs(s.audio_position - audio_time)
            if diff < best_diff:
                best_diff = diff
                best = s
        return best

    # ── Debug ──

    def print_state(self) -> None:
        """Print current state to stdout for debugging."""
        s = self._state
        print(f"--- Audio: {self._audio_position:.1f}s | Status: {s.status} ---")
        for line in s.lines:
            speaker = line.get("speaker", "?")
            text = line.get("text", "")
            start = line.get("start", "")
            end = line.get("end", "")
            tag = "SILENCE" if speaker == -2 else f"Speaker {speaker}"
            print(f"  [{start} -> {end}] {tag}: {text}")
        if s.buffer_transcription:
            print(f"  [buffer] {s.buffer_transcription}")
        if s.buffer_diarization:
            print(f"  [diar buffer] {s.buffer_diarization}")
        print(f"  Speakers: {s.speakers or 'none'} | Silence: {s.has_silence}")
        print()
