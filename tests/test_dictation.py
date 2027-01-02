"""Dictated names come out as the list writes them, and nothing else changes."""
from types import SimpleNamespace

import pytest

from whisperlivekit.dictation import DictatedNames, DictationProcessor
from whisperlivekit.timed_objects import ASRToken, Transcript

PAGE = ["/home/user/test.vsix", "/home/user", "1.png", "pic2.png", "pic6.png", "Bubble_Sort_tutorial.docx",
        "workspace2.code-workspace", "quentin@example.com", "aws_bill", "Real-time", "CI/CD", "funbrain.com", "Save",
        "README.md", "this.state", "file.name", "1.pdf", "1.2k", "Version 2.3", "No.1", "about.me", "look.me", "दिन.pdf"]


class _Backend:
    """Commits what it is told to, one token per word."""

    def __init__(self, sep=""):
        self.asr, self.phrases, self.time, self.next = SimpleNamespace(sep=sep), None, 0, ""

    def set_vocabulary(self, phrases):
        self.phrases = phrases

    def process_iter(self):
        words, self.next = self.next.split(), ""
        tokens = [ASRToken(self.time + i, self.time + i + 1, word if self.asr.sep else f" {word}")
                  for i, word in enumerate(words)]
        self.time += len(words)
        return tokens, self.time

    start_silence = finish = process_iter

    def end_silence(self, duration, offset):
        return None

    def new_speaker(self, change):
        return self.process_iter()

    def get_buffer(self):
        return Transcript(start=self.time, end=self.time, text="")


def _write(text, sep="", step=1, page=PAGE):
    processor = DictationProcessor(_Backend(sep))
    processor.set_vocabulary(page)
    words, out = text.split(), []
    for i in range(0, len(words), step):
        processor._inner.next = " ".join(words[i:i + step])
        out += processor.process_iter()[0]
    return sep.join(token.text for token in out + processor.finish()[0]).strip()


@pytest.mark.parametrize("sep", ["", " "])
@pytest.mark.parametrize("step", [1, 4])
@pytest.mark.parametrize("said, written", [
    ("open slash home slash user slash test dot vsix please", "open /home/user/test.vsix please"),
    ("open forward slash home slash user, then stop", "open /home/user, then stop"),
    ("the screenshot, 1, png, from there", "the screenshot, 1.png, from there"),
    ("pick two dotpng is not pic six dot png.", "pic2.png is not pic6.png."),
    ("the bubble underscore sort underscore tutorial dot dox file", "the Bubble_Sort_tutorial.docx file"),
    ("workspace two dot code dash workspace", "workspace2.code-workspace"),
    ("write to quentin at example dot com", "write to quentin@example.com"),
    ("le fichier barre oblique home barre oblique user", "le fichier /home/user"),
    ('he said ("read me dot md") twice', 'he said ("README.md") twice'),
    ("in the bubble sort tutorial docx file", "in the Bubble_Sort_tutorial.docx file"),
    ("slash home. slash user.", "/home/user."),
    ("दिन dot pdf", "दिन.pdf"),
])
def test_a_dictated_name_is_written_as_listed(said, written, sep, step):
    assert _write(said, sep, step) == written


@pytest.mark.parametrize("word", ["data", "दिन", "डेटा", "กิน", "หมู่"])
@pytest.mark.parametrize("name, said", [
    ("{}.pdf", "{} dot pdf."), ("{}.pdf", "{} pdf."), ("/home/{}", "slash home slash {}."),
])
def test_a_vowel_sign_is_part_of_its_word(word, name, said):
    name = name.format(word)
    assert _write(said.format(word), page=[name]) == name + "."


@pytest.mark.parametrize("text", [
    "in real time, and save the C I C D", "send my aws bill to the user at home", "open funbrain.com",
    "the dot is a point at the end", "pic seven dot png", "a test of the workspace", "home", "",
    # A page can have these names without anybody dictating them.
    "in this state the app", "I read the file. Name it", "envoie-moi un pdf par mail", "I have one png file",
    "there are 12 k users", "version 23 is out", "no one knows", "tell me about me", "look at me", "I need one.",
    "look forward to it", "the read me. MD is a title",
])
def test_what_is_not_dictated_stays_as_it_is(text):
    assert _write(text) == text


def test_the_start_of_a_name_waits_and_is_shown():
    backend = _Backend()
    processor = DictationProcessor(backend)
    processor.set_vocabulary(PAGE)
    backend.next = "open slash home"
    assert [t.text for t in processor.process_iter()[0]] == [" open"]
    assert processor.get_buffer().text == " slash home"
    backend.next = "slash user slash test dot"
    assert processor.start_silence()[0] == []  # People stop to think in the middle of a path.
    assert processor.end_silence(0.5, 8) == []
    backend.next = "vsix"
    (name,), _ = processor.finish()
    assert (name.text, name.start, name.end) == (" /home/user/test.vsix", 1, 9)
    assert processor.get_buffer().text == ""
    assert backend.phrases == PAGE


def test_a_name_left_unfinished_comes_out():
    def paused(*words):
        backend = _Backend()
        processor = DictationProcessor(backend)
        processor.set_vocabulary(PAGE)
        backend.next = " ".join(words)
        assert processor.start_silence()[0] == [] and processor.waiting
        return processor

    for leave in (lambda p: p.release()[0], lambda p: p.flush_utterance()[0], lambda p: p.end_silence(2.0, 0)):
        processor = paused("slash", "home", "slash")
        assert "".join(t.text for t in leave(processor)) == " slash home slash"
        assert not processor.waiting and processor.get_buffer().text == ""


def test_held_words_come_out_without_any_pause_event():
    backend = _Backend()
    processor = DictationProcessor(backend)
    processor.set_vocabulary(PAGE)
    backend.insert_audio_chunk = lambda audio, end: None
    processor.insert_audio_chunk(None, 1.0)
    backend.next = "slash home"
    assert processor.process_iter()[0] == []
    for end in (2.0, 3.0):  # A backend can take a while to write the next word.
        processor.insert_audio_chunk(None, end)
        assert processor.process_iter()[0] == []
    processor.insert_audio_chunk(None, 4.0)
    assert [t.text for t in processor.process_iter()[0]] == [" slash", " home"]


def test_a_sentence_does_not_wait_at_a_pause():
    backend = _Backend()
    processor = DictationProcessor(backend)
    processor.set_vocabulary(PAGE)
    backend.next = "we went home"  # Could be the start of a path, but no punctuation was said.
    assert len(processor.start_silence()[0]) == 3


def test_a_list_without_names_holds_nothing():
    names = DictatedNames(["Save", "Real-time", "New York", "1", "e.g", "Version 2.3"])
    assert names.names == {} and not names.may_go_on(["slash"])
