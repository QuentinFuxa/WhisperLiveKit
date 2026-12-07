"""G.711 mu-law telephony audio -> 16 kHz PCM for the streaming pipeline."""

import numpy as np

from whisperlivekit.mulaw import MulawUpsampler


def _samples(pcm: bytes) -> list:
    return np.frombuffer(pcm, dtype="<i2").tolist()


def test_decodes_g711_reference_codes_and_doubles_the_rate():
    upsampler = MulawUpsampler()

    pcm = upsampler.convert(bytes([0xFF, 0x80, 0x00]))

    # G.711: 0xFF is silence, 0x80 the positive peak, 0x00 the negative peak.
    assert _samples(pcm)[1::2] == [0, 32124, -32124]
    assert len(pcm) == 3 * 2 * 2


def test_interpolates_between_samples_across_frame_boundaries():
    whole = MulawUpsampler().convert(bytes([0x80, 0x00, 0x80, 0x00]))
    split = MulawUpsampler()

    pieces = split.convert(bytes([0x80, 0x00])) + split.convert(bytes([0x80, 0x00]))

    assert pieces == whole
    assert _samples(whole)[:4] == [16062, 32124, 0, -32124]
