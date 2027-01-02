"""Telephony and 24 kHz PCM input conversion to the pipeline's 16 kHz PCM."""

import numpy as np
import pytest

from whisperlivekit.audio_formats import G711Upsampler, PcmTo16kResampler


def _samples(pcm: bytes) -> list:
    return np.frombuffer(pcm, dtype="<i2").tolist()


def _alaw_reference(code: int) -> int:
    """ITU-T G.711 A-law expansion, written out per segment."""
    code ^= 0x55
    mantissa = code & 0x0F
    segment = (code >> 4) & 0x07
    if segment == 0:
        magnitude = (mantissa << 4) + 8
    else:
        magnitude = ((mantissa << 4) + 0x108) << (segment - 1)
    return magnitude if code & 0x80 else -magnitude


def test_decodes_g711_reference_codes_and_doubles_the_rate():
    upsampler = G711Upsampler("mulaw")

    pcm = upsampler.convert(bytes([0xFF, 0x80, 0x00]))

    # G.711: 0xFF is silence, 0x80 the positive peak, 0x00 the negative peak.
    assert _samples(pcm)[1::2] == [0, 32124, -32124]
    assert len(pcm) == 3 * 2 * 2


def test_alaw_table_matches_the_g711_expansion_for_every_code():
    pcm = G711Upsampler("alaw").convert(bytes(range(256)))

    assert _samples(pcm)[1::2] == [_alaw_reference(code) for code in range(256)]
    # Known anchors: 0xD5 and 0x55 are the smallest levels, 0xAA and 0x2A the peaks.
    decoded = dict(zip(range(256), _samples(pcm)[1::2]))
    assert (decoded[0xD5], decoded[0x55], decoded[0xAA], decoded[0x2A]) == (8, -8, 32256, -32256)


@pytest.mark.parametrize("encoding", ["mulaw", "alaw"])
def test_interpolates_between_samples_across_frame_boundaries(encoding):
    frames = bytes([0x80, 0x00, 0xAA, 0x2A, 0x13])
    whole = G711Upsampler(encoding).convert(frames)
    split = G711Upsampler(encoding)

    pieces = split.convert(frames[:2]) + split.convert(frames[2:3]) + split.convert(frames[3:])

    assert pieces == whole


def test_mulaw_interpolation_values():
    assert _samples(G711Upsampler("mulaw").convert(bytes([0x80, 0x00, 0x80, 0x00])))[:4] == [
        16062,
        32124,
        0,
        -32124,
    ]


def _tone(frequency: float, seconds: float = 1.0, amplitude: float = 10000.0, rate: int = 24000) -> bytes:
    t = np.arange(int(rate * seconds)) / rate
    return (amplitude * np.sin(2 * np.pi * frequency * t)).astype("<i2").tobytes()


def _resample(pcm: bytes, rate: int = 24000) -> np.ndarray:
    return np.frombuffer(PcmTo16kResampler(rate).convert(pcm), dtype="<i2").astype(np.float64)


@pytest.mark.parametrize("rate", [8000, 24000, 44100, 48000])
def test_resampler_output_does_not_depend_on_chunk_boundaries(rate):
    rng = np.random.default_rng(0)
    pcm = _tone(440, 0.5) + rng.integers(-20000, 20000, 7001, dtype=np.int16).tobytes()
    whole = PcmTo16kResampler(rate).convert(pcm)

    resampler = PcmTo16kResampler(rate)
    pieces, offset = [], 0
    while offset < len(pcm):
        # Odd sizes split samples across appends.
        size = int(rng.integers(1, 900))
        pieces.append(resampler.convert(pcm[offset:offset + size]))
        offset += size

    assert b"".join(pieces) == whole
    # The output lasts as long as the input, starting with its first sample.
    assert len(whole) // 2 == -(-(len(pcm) // 2) * 16000 // rate)


@pytest.mark.parametrize(("frequency", "rate"), [
    (200.0, 24000), (1000.0, 24000), (3400.0, 24000), (6500.0, 24000),
    (3400.0, 8000), (3400.0, 44100), (6500.0, 48000),
])
def test_resampled_tone_keeps_its_frequency_and_level(frequency, rate):
    out = _resample(_tone(frequency, rate=rate), rate)[400:]  # skip the filter's onset

    spectrum = np.abs(np.fft.rfft(out * np.hanning(out.size)))
    peak_hz = np.argmax(spectrum) * 16000 / out.size
    level_db = 20 * np.log10(np.sqrt(np.mean(out**2)) / (10000 / np.sqrt(2)))

    assert peak_hz == pytest.approx(frequency, abs=2.0)
    assert abs(level_db) < 0.05


@pytest.mark.parametrize(("frequency", "rate"), [
    (8500.0, 24000), (10000.0, 24000), (11500.0, 24000), (10000.0, 44100), (15000.0, 48000),
])
def test_content_above_the_output_nyquist_does_not_alias(frequency, rate):
    out = _resample(_tone(frequency, rate=rate), rate)[400:]

    level_db = 20 * np.log10((np.sqrt(np.mean(out**2)) + 1e-9) / (10000 / np.sqrt(2)))

    # Without filtering these tones fold back to 7.5, 6 and 4.5 kHz at full level.
    assert level_db < -70
