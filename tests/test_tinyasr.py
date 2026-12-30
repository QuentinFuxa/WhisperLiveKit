"""TinyASR adapter, against a stand-in for the native library."""

import json

import numpy as np
import pytest

from whisperlivekit.asr_tinyasr import TINYASR_PACKS, TinyASR, TinyASROnlineProcessor


class _Library:
    """Commits one word per second of audio received."""

    def __init__(self):
        self.received, self.sent, self.freed = 0, 0, 0

    def tinyasr_session_push(self, session, pcm, samples):
        self.received += samples
        words = []
        while (self.sent + 1) * 16000 <= self.received:
            words.append({"text": f"w{self.sent}", "start": self.sent + .2, "end": self.sent + .8})
            self.sent += 1
        return json.dumps([{"type": "commit", "words": words},
                           {"type": "partial", "open": [{"text": "op", "start": self.sent, "end": self.sent}],
                            "tail": [{"text": "en", "start": self.sent, "end": self.sent, "join": True}]}]).encode()

    def tinyasr_session_finish(self, session):
        return b'[{"type":"commit","words":[{"text":"end.","start":0.0,"end":0.1}]}]'

    def tinyasr_session_free(self, session):
        self.freed += 1


@pytest.fixture
def processor():
    asr = TinyASR.__new__(TinyASR)
    asr.lib, asr.original_language = _Library(), "en"
    asr.models_for = lambda language: 1
    asr.new_session = lambda language: 1
    return TinyASROnlineProcessor(asr)


def _speech(seconds):
    return np.zeros(int(seconds * 16000), dtype=np.float32)


def test_a_pause_keeps_the_session_and_the_stream_clock(processor):
    processor.insert_audio_chunk(_speech(2), 12.0)
    tokens, _ = processor.process_iter()
    assert [(t.text, t.start) for t in tokens] == [(" w0", pytest.approx(10.2)), (" w1", pytest.approx(11.2))]
    assert processor.get_buffer().text == " open"

    # Only 2 s of a 20 s pause reach the model; words after it stay on the stream clock.
    processor.start_silence()
    processor.end_silence(20.0, 12.0)
    processor.insert_audio_chunk(_speech(1), 33.0)
    tokens, _ = processor.process_iter()
    assert processor.asr.lib.received == 5 * 16000
    assert tokens[-1].start == pytest.approx(32.2)
    assert processor.asr.lib.freed == 0


def test_finish_commits_the_open_words_and_frees_the_session(processor):
    processor.insert_audio_chunk(_speech(.5), .5)
    tokens, end = processor.finish()
    assert [t.text for t in tokens] == [" end."]
    assert end == .5
    assert processor.get_buffer().text == ""
    assert processor.asr.lib.freed == 1
    assert processor.finish() == ([], .5)


def test_automatic_language_is_refused_with_the_supported_codes():
    asr = TinyASR.__new__(TinyASR)
    with pytest.raises(ValueError, match="explicit language, not 'auto'"):
        TinyASR.models_for(asr, "auto")
    assert TINYASR_PACKS["en"] == "en-ru-uk"
    assert TINYASR_PACKS["fr"] == "fr-de"
