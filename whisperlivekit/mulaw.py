"""G.711 mu-law telephony audio -> 16 kHz PCM for the streaming pipeline."""

import numpy as np


def _decode_table() -> np.ndarray:
    # G.711 mu-law expansion: bytes are stored inverted; sign, 3-bit exponent, 4-bit mantissa.
    codes = ~np.arange(256, dtype=np.int32) & 0xFF
    exponent = (codes >> 4) & 0x07
    mantissa = codes & 0x0F
    magnitude = (((mantissa << 3) + 0x84) << exponent) - 0x84
    return np.where(codes & 0x80, -magnitude, magnitude).astype(np.int32)


_MULAW_TO_LINEAR = _decode_table()


class MulawUpsampler:
    """Decodes 8 kHz mu-law frames to 16 kHz s16le PCM, one session at a time.

    Each input sample becomes two output samples: the midpoint from the previous
    sample, then the sample itself. The previous sample carries across frames, so
    splitting a stream into frames doesn't change the output.
    """

    def __init__(self) -> None:
        self._previous = 0

    def convert(self, data: bytes) -> bytes:
        samples = _MULAW_TO_LINEAR[np.frombuffer(data, dtype=np.uint8)]
        if samples.size == 0:
            return b""
        before = np.concatenate(([self._previous], samples[:-1]))
        out = np.empty(samples.size * 2, dtype=np.int32)
        out[0::2] = (before + samples) // 2
        out[1::2] = samples
        self._previous = int(samples[-1])
        return out.astype("<i2").tobytes()
