"""Coalescing must not drop audio at a boundary.

These cases exercise LocalAgreement. Its finish() runs no inference, and
HypothesisBuffer commits a token only after two agreeing passes, so deferred
audio reaching a boundary without a prior pass is lost silently. Speaker changes
also reset the hypothesis buffer, so their second pass must be returned first.

Audio must be fed at speed=1.0: at speed=0 the whole file arrives as a single
chunk, nothing is ever deferred, and these tests would pass vacuously. The cut
point matters too; it has to leave a sub-threshold remainder outstanding.
"""

import logging
from difflib import SequenceMatcher
from statistics import median

import pytest

from whisperlivekit.timed_objects import ASRToken, ChangeSpeaker
from whisperlivekit.tokens_alignment import TokensAlignment

logger = logging.getLogger(__name__)

COALESCE_S = 0.75
# Chosen so the feed stops mid-speech leaving ~0.2s deferred; see module docstring.
CUT_S = 9.7

BASE = {"model_size": "tiny", "lan": "en", "backend_policy": "localagreement"}

# Where each word of the clip starts, in seconds, from the forced alignments
# published for LibriSpeech (https://zenodo.org/records/2619474, CC BY 4.0).
WORD_STARTS = """
the 0.20 english 0.38 forwarded 0.84 to 1.36 the 1.55 french 1.67 baskets 2.08
of 2.64 flowers 2.71 of 3.24 which 3.46 they 3.72 had 3.90 made 4.09 a 4.31
plentiful 4.38 provision 4.88 to 5.47 greet 5.62 the 5.94 arrival 6.09 of 6.63
the 6.84 young 6.98 princess 7.31 the 8.35 french 8.52 in 9.04 return 9.22
invited 9.73 the 10.26 english 10.43 to 10.74 a 10.97 supper 11.03 which 11.60
was 12.13 to 12.28 be 12.38 given 12.52 the 13.15 next 13.26 day 13.64
""".split()


@pytest.fixture(scope="session")
def sample():
    from whisperlivekit.test_data import get_samples
    return {s.name: s for s in get_samples()}["librispeech_1"]


def test_sample_decodes_without_ffmpeg(sample, monkeypatch):
    """CI runners have no ffmpeg; the standard samples must not require it."""
    from whisperlivekit import audio_formats

    def no_ffmpeg(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "ffmpeg")

    monkeypatch.setattr(audio_formats.subprocess, "run", no_ffmpeg)
    pcm = audio_formats.load_audio_pcm(sample.path)
    assert len(pcm) > 16000 * 2, "expected more than one second of s16le audio"


async def _transcribe(sample, coalesce_s, silence_s=None):
    from whisperlivekit.test_harness import TestHarness

    async with TestHarness(**BASE, asr_coalesce_min_s=coalesce_s) as h:
        player = h.load_audio(sample)
        await player.play_until(CUT_S, speed=1.0, chunk_duration=0.5)
        if silence_s:
            await h.pause(silence_s, speed=0)
            await h.drain(3.0)
        result = await h.finish(timeout=90)
        return (
            result.text.split(),
            h.metrics.n_transcription_calls,
            len(h.metrics.transcription_durations),
        )


async def _transcribe_across_speaker_boundary(sample, coalesce_s):
    from whisperlivekit.test_harness import TestHarness

    async with TestHarness(**BASE, asr_coalesce_min_s=coalesce_s) as h:
        player = h.load_audio(sample)
        await player.play_until(CUT_S, speed=1.0, chunk_duration=0.5)
        await h._processor.transcription_queue.put(
            ChangeSpeaker(speaker=2, start=CUT_S)
        )
        await h.drain(3.0)
        result = await h.finish(timeout=90)
        return (
            result.text.split(),
            h.metrics.n_transcription_calls,
            len(h.metrics.transcription_durations),
        )


@pytest.mark.asyncio
async def test_end_of_stream_transcribes_deferred_audio(sample):
    """Audio still deferred when the stream ends must be inferred by finish()."""
    baseline, baseline_calls, baseline_durations = await _transcribe(
        sample,
        coalesce_s=0.0,
    )
    coalesced, coalesced_calls, coalesced_durations = await _transcribe(
        sample,
        coalesce_s=COALESCE_S,
    )

    assert baseline, "baseline produced no text"
    logger.info("baseline=%s", " ".join(baseline[-6:]))
    logger.info("coalesced=%s", " ".join(coalesced[-6:]))
    logger.info(
        "EOF ASR calls: baseline=%d coalesced=%d",
        baseline_calls,
        coalesced_calls,
    )

    assert coalesced[-3:] == baseline[-3:], (
        f"tail diverged: baseline ended {baseline[-3:]}, coalesced ended {coalesced[-3:]}"
    )
    assert baseline_durations == baseline_calls
    assert coalesced_durations == coalesced_calls
    assert coalesced_calls < baseline_calls, "test did not exercise coalescing"


@pytest.mark.asyncio
async def test_deferred_audio_survives_a_long_silence(sample):
    """A >5s silence calls init(), discarding anything not yet committed."""
    baseline, baseline_calls, baseline_durations = await _transcribe(
        sample,
        coalesce_s=0.0,
        silence_s=7.0,
    )
    coalesced, coalesced_calls, coalesced_durations = await _transcribe(
        sample,
        coalesce_s=COALESCE_S,
        silence_s=7.0,
    )

    assert baseline, "baseline produced no text"
    logger.info("baseline=%s", " ".join(baseline[-6:]))
    logger.info("coalesced=%s", " ".join(coalesced[-6:]))
    logger.info(
        "silence ASR calls: baseline=%d coalesced=%d",
        baseline_calls,
        coalesced_calls,
    )

    assert coalesced[-3:] == baseline[-3:], (
        f"tail diverged: baseline ended {baseline[-3:]}, coalesced ended {coalesced[-3:]}"
    )
    assert baseline_durations == baseline_calls
    assert coalesced_durations == coalesced_calls
    assert coalesced_calls < baseline_calls, "test did not exercise coalescing"


@pytest.mark.asyncio
async def test_flush_request_commits_the_tail_and_the_clip_continues(sample):
    """A flush commits what stopping at the same point would, deferred audio
    included, and the rest of the clip is transcribed in the same session."""
    from whisperlivekit.test_harness import TestHarness

    stopped, _, _ = await _transcribe(sample, coalesce_s=COALESCE_S)

    async with TestHarness(
        **BASE,
        asr_coalesce_min_s=COALESCE_S,
        stream_events=True,
    ) as h:
        player = h.load_audio(sample)
        await player.play_until(CUT_S, speed=1.0, chunk_duration=0.5)
        flushed_state = await h.finalize(timeout=90)
        flushed = flushed_state.committed_text.split()
        pending = flushed_state.buffer_transcription
        await player.play(speed=1.0, chunk_duration=0.5)
        result = await h.finish(timeout=90)
        final = result.text.split()

    assert stopped, "baseline produced no text"
    logger.info("stopped=%s", " ".join(stopped[-6:]))
    logger.info("flushed=%s", " ".join(flushed[-6:]))
    logger.info("final=%s", " ".join(final[-6:]))

    assert not pending.strip(), f"flush left a pending buffer: '{pending}'"
    assert flushed[-3:] == stopped[-3:], (
        f"tail diverged: stop ended {stopped[-3:]}, flush ended {flushed[-3:]}"
    )
    assert final[:len(flushed)] == flushed, "flushed words were revised later"
    assert len(final) > len(flushed), "audio after the flush was not transcribed"


@pytest.mark.asyncio
async def test_deferred_audio_survives_a_speaker_change(sample):
    """The second boundary pass must be emitted before new_speaker() resets."""
    baseline, baseline_calls, baseline_durations = (
        await _transcribe_across_speaker_boundary(
            sample,
            coalesce_s=0.0,
        )
    )
    coalesced, coalesced_calls, coalesced_durations = (
        await _transcribe_across_speaker_boundary(
            sample,
            coalesce_s=COALESCE_S,
        )
    )

    logger.info(
        "speaker ASR calls: baseline=%d coalesced=%d",
        baseline_calls,
        coalesced_calls,
    )

    assert baseline, "baseline produced no text"
    assert coalesced[-3:] == baseline[-3:], (
        f"tail diverged: baseline ended {baseline[-3:]}, coalesced ended {coalesced[-3:]}"
    )
    assert baseline_durations == baseline_calls
    assert coalesced_durations == coalesced_calls
    # Both totals include the speaker-boundary pass and terminal finish pass.
    # The strict difference therefore still measures arrival-pass coalescing.
    assert coalesced_calls < baseline_calls, "test did not exercise coalescing"


@pytest.mark.asyncio
async def test_simulstreaming_keeps_all_words_of_a_file(sample):
    """A file is decoded in few calls that each write many tokens."""
    from whisperlivekit.test_harness import TestHarness

    async with TestHarness(**{**BASE, "backend_policy": "simulstreaming"}) as h:
        await h.load_audio(sample).play(speed=0)
        result = await h.finish(timeout=90)

    assert "in return invited the english to a supper" in result.text.lower()


@pytest.mark.asyncio
async def test_silence_without_the_vac_adds_no_words(sample):
    """With --no-vac, silence reaches the model, which can answer with words
    nobody said. Speech after the silence must still be transcribed."""
    pytest.importorskip("faster_whisper")
    from whisperlivekit.test_harness import TestHarness

    options = {**BASE, "backend": "faster-whisper", "vac": False}

    async with TestHarness(**options) as h:
        await h.silence(8.0)
        silence_only = await h.finish(timeout=90)

    async with TestHarness(**options) as h:
        await h.silence(6.0)
        await h.load_audio(sample).play_until(CUT_S, speed=1.0, chunk_duration=0.5)
        speech = await h.finish(timeout=90)

    assert not silence_only.text.strip(), f"silence became '{silence_only.text}'"
    assert speech.text.lower().split()[:3] == ["the", "english", "forwarded"]


@pytest.mark.asyncio
async def test_simulstreaming_words_start_where_they_are_spoken(sample):
    """Word times must be those of the audio, not of the decoder's attention,
    which peaks later and can go back."""
    from whisperlivekit.test_harness import TestHarness

    async with TestHarness(**{**BASE, "backend_policy": "simulstreaming"}) as h:
        await h.load_audio(sample).play(speed=1.0, chunk_duration=0.5)
        await h.finish(timeout=90)
        tokens = [t for t in h._processor.state.tokens if isinstance(t, ASRToken)]

    words = TokensAlignment.words(tokens, "")
    spoken = [word.text.lower().strip(".,") for word in words]
    matches = SequenceMatcher(None, spoken, WORD_STARTS[::2], autojunk=False).get_matching_blocks()
    late = [
        words[match.a + i].start - float(WORD_STARTS[2 * (match.b + i) + 1])
        for match in matches
        for i in range(match.size)
    ]
    logger.info("start errors=%s", " ".join(f"{error:+.2f}" for error in late))

    assert len(late) > 30, f"too few words recognised: {spoken}"
    assert median(abs(error) for error in late) < 0.2
    assert all(a.end <= b.start for a, b in zip(words, words[1:]))
