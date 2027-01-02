"""TinyASR adapter, against a stand-in for the native library."""

import json

import numpy as np
import pytest

from whisperlivekit.asr_tinyasr import (
    TINYASR_PACKS,
    TinyASR,
    TinyASRAutoProcessor,
    TinyASROnlineProcessor,
    tinyasr_session,
)
from whisperlivekit.session_asr_proxy import SessionASRProxy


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
    asr.lib, asr.original_language, asr.commit_margin = _Library(), "en", 1.5
    asr.models_for = lambda language: 1
    asr.new_session = lambda language: 1
    return TinyASROnlineProcessor(asr, "en")


def _speech(seconds):
    return np.zeros(int(seconds * 16000), dtype=np.float32)


def test_a_pause_keeps_the_session_and_the_stream_clock(processor):
    processor.insert_audio_chunk(_speech(2), 12.0)
    tokens, _ = processor.process_iter()
    assert [(t.text, t.start) for t in tokens] == [(" w0", pytest.approx(10.2)), (" w1", pytest.approx(11.2))]
    assert processor.get_buffer().text == " open"

    # Only 3.2 s of a 20 s pause reach the model; words after it stay on the stream clock.
    processor.start_silence()
    processor.end_silence(20.0, 12.0)
    processor.insert_audio_chunk(_speech(1.8), 33.8)
    tokens, _ = processor.process_iter()
    assert processor.asr.lib.received == 7 * 16000
    assert tokens[-1].start == pytest.approx(33.0)
    assert processor.asr.lib.freed == 0


def test_finish_commits_the_open_words_and_frees_the_session(processor):
    processor.insert_audio_chunk(_speech(.5), .5)
    tokens, end = processor.finish()
    assert [t.text for t in tokens] == [" end."]
    assert end == .5
    assert processor.get_buffer().text == ""
    assert processor.asr.lib.freed == 1
    assert processor.finish() == ([], .5)


def test_a_session_needs_one_language_that_a_pack_has():
    asr = TinyASR.__new__(TinyASR)
    with pytest.raises(ValueError, match="explicit language, not 'xx'"):
        TinyASR.models_for(asr, "xx")
    assert TINYASR_PACKS["en"] == "en-ru-uk"
    assert TINYASR_PACKS["fr"] == "fr-de"


class _Script:
    """Answers each push with the next scripted events."""

    def __init__(self, *batches):
        self.batches = list(batches)

    def tinyasr_session_push(self, session, pcm, samples):
        return json.dumps(self.batches.pop(0)).encode()

    tinyasr_session_finish = lambda self, session: b"[]"  # noqa: E731

    def tinyasr_session_free(self, session):
        pass


def _words(text, start=0.0):
    return [{"text": word, "start": start + i * .5, "end": start + i * .5 + .4} for i, word in enumerate(text.split())]


def _open(text):
    return {"type": "partial", "open": _words(text), "tail": []}


def _commit(text):
    return {"type": "commit", "words": _words(text)}


def _committed(processor, script, step=1.0):
    processor.asr.lib = script
    batches = []
    for i in range(len(script.batches)):
        processor.insert_audio_chunk(_speech(step), (i + 1) * step)
        batches.append("".join(token.text for token in processor.process_iter()[0]))
    return batches


def test_words_are_committed_once_the_audio_extends_past_them(processor):
    script = _Script([_open("ask not")], [_open("ask not what your")], [_open("ask not what your country can")])
    # After 2 s only "ask" (ends at 0.4 s) has 1.5 s of audio behind it, after 3 s the first three words.
    assert _committed(processor, script) == ["", " ask", " not what"]
    assert processor.get_buffer().text == " your country can"


def test_a_finished_sentence_adds_only_what_was_not_committed(processor):
    # The last decode splits a committed word in two and ends the sentence.
    script = _Script([_open("we cannot go")], [], [_open("we cannot go there now")],
                     [_commit("we can not go there now.")])
    assert "".join(_committed(processor, script)) == " we cannot go there now."


def test_the_end_mark_follows_a_sentence_committed_early(processor):
    # The mark on the last word is a guess until the sentence is over.
    script = _Script([_open("so my friends!")], [], [], [_commit("so my friends.")])
    assert _committed(processor, script) == ["", " so", " my friends", "."]


def test_early_words_of_the_next_sentence_survive_the_end_of_the_previous_one(processor):
    script = _Script([_open("one two. three four")], [], [], [_commit("one two."),
                     {"type": "partial", "open": _words("three four", 1.0) + _words("five", 4.0), "tail": []}])
    assert "".join(_committed(processor, script)) == " one two. three four"
    assert processor.get_buffer().text == " five"


def test_a_late_end_mark_is_not_put_after_words_of_the_next_sentence(processor):
    script = _Script([_open("one two three four")], [], [], [_commit("one two."),
                     {"type": "partial", "open": _words("three four", 1.0), "tail": []}])
    assert "".join(_committed(processor, script)) == " one two three four"


def test_an_end_mark_held_back_comes_before_the_next_sentence(processor):
    script = _Script([_open("one two.")], [], [], [_open("one two. three four")], [_commit("one two.")])
    assert _committed(processor, script) == ["", " one", " two", ". three four", ""]


def test_a_large_margin_waits_for_the_end_of_the_sentence(processor):
    processor.asr.commit_margin = 1000
    script = _Script([_open("ask not what")], [], [], [_commit("ask not what.")])
    assert _committed(processor, script) == ["", "", "", " ask not what."]


def test_a_new_vocabulary_reaches_the_open_session_and_the_next_ones(processor):
    contexts = []
    processor.asr.lib.tinyasr_session_set_context = lambda session, likely, others, *rest: contexts.append(
        (likely, others))
    processor.insert_audio_chunk(_speech(1), 1.0)
    processor.process_iter()
    assert contexts == []
    processor.set_vocabulary(["Tsunakawa Bank", "Export"])
    assert contexts == []  # The library is only called from the decoding thread.
    for end in (2.0, 3.0):
        processor.insert_audio_chunk(_speech(1), end)
        processor.process_iter()
    assert contexts == [(None, b"Tsunakawa Bank\nExport")]
    processor.finish()
    processor.insert_audio_chunk(_speech(1), 4.0)
    processor.process_iter()
    assert contexts == [(None, b"Tsunakawa Bank\nExport")] * 2


def test_the_open_sentence_chooses_the_phrases_that_go_first(processor):
    contexts = []
    script = _Script([_open("ask tunakawa bank")], [_open("ask Tsunakawa Bank")], [_open("ask Tsunakawa Bank to")],
                     [_commit("ask Tsunakawa Bank to.")], [])
    script.tinyasr_session_set_context = lambda session, likely, *rest: contexts.append(likely)
    processor.set_vocabulary(["Tsunakawa Bank", "Export"])
    _committed(processor, script)
    # Kept while it is written right, or the next decode would lose it again.
    assert contexts == [None, b"Tsunakawa Bank", None]


class _Tongues:
    """Writes the language of the session, one word per second of audio received."""

    def tinyasr_session_push(self, session, pcm, samples):
        before = session[1]
        session[1] += samples
        words = [{"text": session[0], "start": float(second), "end": second + .8}
                 for second in range(before // 16000, (before + samples) // 16000)]
        return json.dumps([{"type": "commit", "words": words}]).encode()

    tinyasr_session_finish = lambda self, session: b"[]"  # noqa: E731

    def tinyasr_session_free(self, session):
        pass

    def tinyasr_session_set_context(self, session, *context):
        pass


@pytest.fixture
def listener():
    """An engine without a language, and what its detector answers for a length of speech."""
    asr = TinyASR.__new__(TinyASR)
    asr.lib, asr.original_language, asr.commit_margin = _Tongues(), "auto", 1.5
    asr.models_for = lambda language: 1
    asr.new_session = lambda language: [language, 0]
    asr.answers = lambda seconds: (None, 0.0)
    asr.language_of = lambda audio: asr.answers(len(audio) / 16000)
    return asr


def _listen(processor, seconds, start=0.0):
    tokens = []
    for i in range(int(seconds * 2)):
        processor.insert_audio_chunk(_speech(.5), start + (i + 1) * .5)
        tokens += processor.process_iter()[0]
    return tokens


def test_the_first_utterance_waits_for_its_language_and_loses_nothing(listener):
    listener.answers = lambda seconds: ("en", .4) if seconds < 2 else ("fr", .9)
    processor = tinyasr_session(listener)
    assert isinstance(processor, TinyASRAutoProcessor)
    assert _listen(processor, 1.5) == []
    assert processor.get_buffer().text == ""
    tokens = _listen(processor, .5, 1.5)
    assert [(t.text, t.start, t.detected_language) for t in tokens] == [(" fr", 0.0, "fr"), (" fr", 1.0, "fr")]


def test_a_likely_language_is_shown_and_another_one_can_still_win(listener):
    listener.answers = lambda seconds: ("en", .6) if seconds < 3 else ("nl", .9)
    processor = TinyASRAutoProcessor(listener)
    assert _listen(processor, 2.0) == []
    assert processor.get_buffer().text == " en en"
    assert {t.text for t in _listen(processor, 1.0, 2.0)} == {" nl"}


def test_a_long_doubt_ends_with_the_best_guess(listener):
    # It counts from the first speech heard, not from the first sound.
    listener.answers = lambda seconds: (None, 0.0) if seconds < 3 else ("de", .3)
    processor = TinyASRAutoProcessor(listener)
    assert _listen(processor, 6.5) == []
    assert [t.text for t in _listen(processor, .5, 6.5)] == [" de"] * 7


def test_a_pause_commits_a_likely_language_and_shows_an_unlikely_one(listener):
    listener.answers = lambda seconds: ("it", .5)
    processor = TinyASRAutoProcessor(listener)
    assert _listen(processor, 1.0) == []
    assert processor.start_silence()[0][0].text == " it"

    listener.answers = lambda seconds: ("da", .3)
    processor = TinyASRAutoProcessor(listener)
    _listen(processor, 1.0)
    assert processor.start_silence()[0] == []
    assert processor.get_buffer().text == " da"
    assert processor.flush_utterance()[0][0].text == " da"  # The client wants it now.


def test_the_language_can_change_after_a_long_pause_only(listener):
    listener.answers = lambda seconds: ("fr", .9)
    processor = TinyASRAutoProcessor(listener)
    assert len(_listen(processor, 2.0)) == 2
    listener.answers = lambda seconds: ("en", .9 if seconds >= 1.5 else .3)
    processor.start_silence()
    assert processor.end_silence(.3, 2.0) == []
    assert {t.text for t in _listen(processor, 2.0, 2.3)} == {" fr"}  # Same utterance: no question asked.
    processor.start_silence()
    processor.end_silence(1.2, 4.3)
    assert _listen(processor, 1.0, 5.5) == []
    assert processor.get_buffer().text == " fr"  # Shown while in doubt.
    tokens = _listen(processor, .5, 6.5)
    assert [(t.text, t.start) for t in tokens] == [(" en", pytest.approx(5.5))]
    # An unsure answer keeps the language of the conversation.
    listener.answers = lambda seconds: ("sv", .6)
    processor.start_silence()
    processor.end_silence(2.0, 7.0)
    _listen(processor, 1.0, 9.0)
    assert {t.text for t in processor.finish()[0]} == {" en"}


def test_silence_alone_settles_nothing(listener):
    processor = TinyASRAutoProcessor(listener)
    assert processor.start_silence()[0] == []
    assert processor.end_silence(2.0, 0.0) == []
    assert processor.finish()[0] == []
    listener.answers = lambda seconds: ("fr", .9)
    assert [t.start for t in _listen(processor, 1.0, 2.0)] == [2.0]


def test_a_best_guess_is_corrected_from_its_last_word_on(listener):
    listener.answers = lambda seconds: ("tk", .6) if seconds < 4 else ("it", .9)
    processor = TinyASRAutoProcessor(listener)
    _listen(processor, 2.0)
    assert [t.text for t in processor.start_silence()[0]] == [" tk"] * 2
    processor.end_silence(.3, 2.0)
    tokens = _listen(processor, 4.0, 2.3)
    assert [t.text for t in tokens] == [" tk", " tk", " it", " it"]
    assert all(later.start >= word.end for word, later in zip(tokens, tokens[1:]))
    assert processor._heard == []  # Sure: no more questions.


def test_an_early_guess_gives_way_to_one_on_more_speech(listener):
    def weak(seconds):
        return ("uz" if seconds < 2 else "de", .2)

    listener.answers = weak
    processor = TinyASRAutoProcessor(listener)
    _listen(processor, 1.0)
    processor.start_silence()
    assert processor.get_buffer().text == " uz"
    processor.end_silence(.3, 1.0)
    assert {t.text for t in _listen(processor, 5.0, 1.3)} == {" de"}
    # A short utterance says too little to replace it.
    processor = TinyASRAutoProcessor(listener)
    _listen(processor, 1.0)
    processor.start_silence()
    processor.end_silence(.3, 1.0)
    _listen(processor, 1.0, 1.3)
    assert {t.text for t in processor.finish()[0]} == {" uz"}


def test_a_pause_without_words_does_not_settle_a_likely_language(listener):
    listener.answers = lambda seconds: ("tk", .7) if seconds < 2 else ("it", .9)
    processor = TinyASRAutoProcessor(listener)
    processor.insert_audio_chunk(_speech(.4), .5)
    assert processor.start_silence()[0] == []
    processor.end_silence(.3, .5)
    assert {t.text for t in _listen(processor, 2.5, .8)} == {" it"}


def test_a_long_silence_is_not_kept(listener):
    listener.answers, asked = lambda seconds: (None, 0.0), []
    processor = TinyASRAutoProcessor(listener)
    _listen(processor, 60.0)
    listener.answers = lambda seconds: asked.append(seconds) or ("fr", .9)
    assert {t.text for t in _listen(processor, 1.0, 60.0)} == {" fr"}
    assert asked == [5.5]


def test_a_client_can_name_its_language(listener):
    processor = tinyasr_session(SessionASRProxy(listener, "fr"))
    assert (type(processor), processor.language) == (TinyASROnlineProcessor, "fr")
