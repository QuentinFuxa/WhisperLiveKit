"""Audio files, telephony and 24 kHz PCM input -> 16 kHz PCM for the streaming pipeline."""

import subprocess
from typing import Optional

import numpy as np


def _mulaw_table() -> np.ndarray:
    # G.711 mu-law expansion: bytes are stored inverted; sign, 3-bit exponent, 4-bit mantissa.
    codes = ~np.arange(256, dtype=np.int32) & 0xFF
    exponent = (codes >> 4) & 0x07
    mantissa = codes & 0x0F
    magnitude = (((mantissa << 3) + 0x84) << exponent) - 0x84
    return np.where(codes & 0x80, -magnitude, magnitude).astype(np.int32)


def _alaw_table() -> np.ndarray:
    # G.711 A-law expansion: even bits are inverted (XOR 0x55); a set sign bit is positive.
    codes = np.arange(256, dtype=np.int32) ^ 0x55
    segment = (codes >> 4) & 0x07
    mantissa = codes & 0x0F
    magnitude = np.where(
        segment == 0,
        (mantissa << 4) + 8,
        ((mantissa << 4) + 0x108) << np.maximum(segment - 1, 0),
    )
    return np.where(codes & 0x80, magnitude, -magnitude).astype(np.int32)


_G711_TABLES = {"mulaw": _mulaw_table(), "alaw": _alaw_table()}


class G711Upsampler:
    """Decodes 8 kHz G.711 frames to 16 kHz s16le PCM, one session at a time.

    Each input sample becomes two output samples: the midpoint from the previous
    sample, then the sample itself. The previous sample carries across frames, so
    splitting a stream into frames doesn't change the output.
    """

    def __init__(self, encoding: str) -> None:
        self._table = _G711_TABLES[encoding]
        self._previous = 0

    def convert(self, data: bytes) -> bytes:
        samples = self._table[np.frombuffer(data, dtype=np.uint8)]
        if samples.size == 0:
            return b""
        before = np.concatenate(([self._previous], samples[:-1]))
        out = np.empty(samples.size * 2, dtype=np.int32)
        out[0::2] = (before + samples) // 2
        out[1::2] = samples
        self._previous = int(samples[-1])
        return out.astype("<i2").tobytes()


def _resampling_filter(up: int, down: int, taps_per_phase: int) -> np.ndarray:
    """Kaiser-windowed sinc low-pass at the upsampled rate, split into phases.

    The cutoff sits just below the output Nyquist frequency so that content
    above it is attenuated before decimation instead of aliasing back.
    """
    length = up * taps_per_phase
    cutoff = 0.5 / max(up, down) * 0.9375  # 7.5 kHz for 24 kHz -> 16 kHz
    n = np.arange(length) - (length - 1) / 2
    taps = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(length, 8.0)
    taps *= up / taps.sum()
    # phases[p][k] weights input x[i - k] for an output at upsampled position i * up + p;
    # reversed so a window ordered oldest -> newest can be dotted directly.
    return taps.reshape(taps_per_phase, up).T[:, ::-1].copy()


class Pcm24kTo16kResampler:
    """Streams 24 kHz s16le PCM to 16 kHz s16le PCM with a polyphase FIR filter.

    The filter history, the output phase and any odd trailing byte carry across
    calls, so splitting a stream into chunks doesn't change the output.
    """

    _UP = 2
    _DOWN = 3
    _PHASES = _resampling_filter(_UP, _DOWN, taps_per_phase=120)

    def __init__(self) -> None:
        taps = self._PHASES.shape[1]
        self._history = np.zeros(taps - 1)
        self._received = 0
        self._emitted = 0
        self._odd_byte = b""

    def convert(self, data: bytes) -> bytes:
        data = self._odd_byte + data
        usable = len(data) - len(data) % 2
        self._odd_byte = data[usable:]
        samples = np.frombuffer(data[:usable], dtype="<i2").astype(np.float64)
        if samples.size == 0:
            return b""
        buffer = np.concatenate((self._history, samples))
        first_index = self._received - self._history.size
        self._received += samples.size
        # Output n reads input index (3n) // 2 at phase (3n) % 2; keep the outputs
        # whose newest input sample has arrived.
        end = (self._UP * self._received + self._UP) // self._DOWN
        outputs = np.arange(self._emitted, end)
        self._emitted = end
        self._history = buffer[buffer.size - self._history.size:]
        if outputs.size == 0:
            return b""
        positions = outputs * self._DOWN
        newest = positions // self._UP - first_index
        phases = positions % self._UP
        taps = self._PHASES.shape[1]
        windows = np.lib.stride_tricks.sliding_window_view(buffer, taps)[newest - (taps - 1)]
        values = np.einsum("ij,ij->i", windows, self._PHASES[phases])
        return np.clip(np.rint(values), -32768, 32767).astype("<i2").tobytes()


def _load_audio_pcm_soundfile(audio_path: str, sample_rate: int) -> Optional[bytes]:
    """Decode via soundfile when the file already matches the target format.

    Returns None when the file cannot be decoded or needs resampling or
    downmixing; those stay ffmpeg's job.
    """
    try:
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


def load_audio_pcm(audio_path: str, sample_rate: int = 16_000) -> bytes:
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
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {proc.stderr.decode().strip()}")
    if not proc.stdout:
        raise RuntimeError(f"ffmpeg produced no output for {audio_path}")
    return proc.stdout
