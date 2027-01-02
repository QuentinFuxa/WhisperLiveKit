"""End-of-turn detection: has the speaker finished, or are they pausing mid-sentence?

Silence alone cannot tell. `Smart Turn <https://huggingface.co/pipecat-ai/smart-turn-v3>`_
is an 8 MB classifier that listens to the intonation of the last eight seconds. It runs on
CPU, once per pause.
"""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 8 * SAMPLE_RATE
# The model is trained on clips that end with about this much silence.
PAUSE_SAMPLES = SAMPLE_RATE // 5
LEAD_IN_SAMPLES = SAMPLE_RATE // 5
# On real phone requests, 0.5 ends more turns too early than a plain 500 ms silence does
# in French. With this threshold, a pause of about one second is enough for the others.
THRESHOLD = 0.95

# Not asyncio's default threads: under load, transcription keeps those busy, and the
# session would wait for one before it reads more audio.
_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="smart-turn")

MODEL_REPO = "pipecat-ai/smart-turn-v3"
MODEL_FILE = "smart-turn-v3.2-cpu.onnx"


class SmartTurnModel:
    """The classifier, stateless and shared by every session."""

    def __init__(self) -> None:
        import onnxruntime
        from huggingface_hub import hf_hub_download

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            hf_hub_download(MODEL_REPO, MODEL_FILE),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.probability(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def probability(self, audio: np.ndarray) -> float:
        """Probability that 16 kHz mono ``audio`` ends a turn."""
        from whisperlivekit.whisper.audio import log_mel_spectrogram

        audio = audio[-WINDOW_SAMPLES:].astype(np.float32)
        audio = np.pad(audio, (WINDOW_SAMPLES - len(audio), 0))
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        features = log_mel_spectrogram(audio).numpy()[None]
        return float(self.session.run(None, {self.input_name: features})[0].reshape(-1)[0])

    def is_complete(self, audio: np.ndarray) -> bool:
        return self.probability(audio) > THRESHOLD


class TurnDetector:
    """One session's audio of the current turn, on the session's sample clock.

    A turn starts at the first speech after a finished turn, and can hold several pauses.
    """

    def __init__(self, model: SmartTurnModel, max_pause_seconds: float) -> None:
        self.model = model
        self.max_pause_samples = int(max_pause_seconds * SAMPLE_RATE)
        self._audio = np.zeros(0, dtype=np.float32)
        self._end = 0
        self._turn_start: Optional[int] = None
        self._pause_start: Optional[int] = None
        self._judged = False
        self._complete = False

    def append(self, pcm: np.ndarray) -> None:
        self._end += len(pcm)
        # Room for a pause that started at the beginning of a long chunk.
        keep = WINDOW_SAMPLES + LEAD_IN_SAMPLES + PAUSE_SAMPLES + len(pcm)
        self._audio = np.concatenate([self._audio, pcm])[-keep:]

    def speech_started(self, sample: int) -> None:
        paused = sample - self._pause_start if self._pause_start is not None else 0
        if self._turn_start is None or self._complete or paused >= self.max_pause_samples:
            self._turn_start = max(0, sample - LEAD_IN_SAMPLES)
        self._pause_start = None

    def speech_stopped(self, sample: int) -> None:
        self._pause_start = sample
        self._judged = self._complete = False

    async def turn_completed(self, until: int) -> bool:
        """Judge the open pause once, when ``until`` is far enough into it."""
        if self._turn_start is None or self._pause_start is None or self._judged:
            return False
        end = self._pause_start + PAUSE_SAMPLES
        if until < end:
            return False
        self._judged = True
        offset = self._end - len(self._audio)
        audio = self._audio[max(0, self._turn_start - offset):end - offset]
        try:
            self._complete = await asyncio.get_running_loop().run_in_executor(
                _EXECUTOR, self.model.is_complete, audio
            )
        except Exception:
            # The pause then ends the turn by its length.
            logger.exception("End-of-turn detection failed")
        return self._complete
