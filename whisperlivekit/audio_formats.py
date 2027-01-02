"""Telephony and PCM input at other rates -> 16 kHz PCM for the streaming pipeline."""

from functools import lru_cache
from math import gcd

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


@lru_cache(maxsize=None)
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


class PcmTo16kResampler:
    """Streams s16le PCM at ``rate`` to 16 kHz s16le PCM with a polyphase FIR filter.

    The filter history, the output phase and any odd trailing byte carry across
    calls, so splitting a stream into chunks doesn't change the output.
    """

    def __init__(self, rate: int) -> None:
        divisor = gcd(rate, 16000)
        self._up = 16000 // divisor
        self._down = rate // divisor
        # At least 5 ms of input per output sample.
        self._phases = _resampling_filter(self._up, self._down, taps_per_phase=max(120, rate // 200))
        taps = self._phases.shape[1]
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
        # Output n reads input index (down * n) // up at phase (down * n) % up; keep the outputs
        # whose newest input sample has arrived.
        end = (self._up * self._received + self._down - 1) // self._down
        outputs = np.arange(self._emitted, end)
        self._emitted = end
        self._history = buffer[buffer.size - self._history.size:]
        if outputs.size == 0:
            return b""
        positions = outputs * self._down
        newest = positions // self._up - first_index
        phases = positions % self._up
        taps = self._phases.shape[1]
        windows = np.lib.stride_tricks.sliding_window_view(buffer, taps)[newest - (taps - 1)]
        values = np.einsum("ij,ij->i", windows, self._phases[phases])
        return np.clip(np.rint(values), -32768, 32767).astype("<i2").tobytes()
