"""Which listed phrases were said: from the client's list to the lines it receives."""
import json
import time
from types import SimpleNamespace

import pytest

from whisperlivekit import basic_server
from whisperlivekit.audio_processor import AudioProcessor
from whisperlivekit.diff_protocol import DiffTracker
from whisperlivekit.mentions import MentionFinder
from whisperlivekit.timed_objects import ASRToken, FrontData, Segment
from whisperlivekit.vocabulary import normalize_vocabulary


def _tokens(text, start=0.0):
    """A token per piece between two bars, half a second each."""
    return [ASRToken(start + i / 2, start + i / 2 + 0.5, piece) for i, piece in enumerate(text.split("|"))]


def _finder(*entries):
    finder = MentionFinder()
    _list(finder, *entries)
    return finder


def _list(finder, *entries):
    phrases, ids, _ = normalize_vocabulary([
        entry if isinstance(entry, (str, dict)) else {"text": entry[0], "id": entry[1]} for entry in entries])
    finder.set_phrases(phrases, ids)


def _named(tokens):
    return [(mention.phrase, *mention.ids) for token in tokens for mention in token.mentions]


def _said(text, *entries):
    tokens = _tokens(text)
    _finder(*entries).read(tokens, "")
    return _named(tokens)


def test_a_list_gives_identifiers_to_some_of_its_phrases():
    reply = [{"text": "Reply", "id": i} for i in range(3)]
    assert normalize_vocabulary(["Inbox", *reply, {"text": " Export  as CSV", "id": "e1"}, {"text": "Inbox"}]) == (
        ("Inbox", "Reply", "Export as CSV"), {"Reply": (0, 1, 2), "Export as CSV": ("e1",)}, 0)
    # Every line that says it would carry them all.
    phrases, ids, ignored = normalize_vocabulary([{"text": "Reply", "id": i} for i in range(55)])
    assert (phrases, len(ids["Reply"]), ignored) == (("Reply",), 50, 5)
    assert normalize_vocabulary(["Export \ud83d", {"text": "\ud83d", "id": 1}]) == (("Export",), {}, 1)
    for wrong in ([{"id": "a"}], [{"text": "a", "id": True}], [{"text": "a", "id": 1.5}],
                  [{"text": "a", "id": ["b"]}], [{"text": "a", "id": "x" * 101}], [{"text": "a", "id": 2**53}], [{"text": "a", "id": "cut \ud83d"}], [["a", "b"]]):
        with pytest.raises(ValueError):
            normalize_vocabulary(wrong)


@pytest.mark.parametrize("text, named", [
    (" Click| on| export| as| C|SV|.", [("Export as CSV", "csv")]),  # Not "Export".
    (" Export| it| to| git|hub", [("Export", "export"), ("GitHub", "gh")]),
    (" open| whisper| live| kit", [("WhisperLiveKit", "wlk")]),
    (" Exports| are| ex|porting", []),
    (" Click| save|.| As| for| the| rest", []),  # Not "Save as".
    (" Save| as", [("Save as", "save-as")]),
    (" call| Dr.| Jones", [("Dr. Jones", "jones")]),
    (" ouvre| l'|accueil| et| l’export", [("Accueil", "home"), ("Export", "export")]),
    (" open| Ada's| page| it's", [("Ada", "ada")]),
    (" a| file| in| column| A", [("A", "col-a")]),
    (" open settings now", [("Settings", "set")]),  # A whole hypothesis in one token.
    ("请|打开|设置|。", [("设置", "zh")]),
])
def test_what_is_written_names_a_phrase(text, named):
    assert _said(text, ("Export", "export"), ("Export as CSV", "csv"), ("GitHub", "gh"), ("WhisperLiveKit", "wlk"),
                 ("Save as", "save-as"), ("Dr. Jones", "jones"), ("Accueil", "home"), ("Ada", "ada"), ("S", "size-s"),
                 ("A", "col-a"), ("L", "size-l"), ("Settings", "set"), ("设置", "zh")) == named


@pytest.mark.parametrize("text, entries, named", [
    (" C#", ("C++", "C#", "C"), ["C#"]),
    (" C|++| or| C", ("C++", "C#", "C"), ["C++", "C"]),
    (" vitamin| C", ("C#",), []),
    (" version| 15", ("Version 1.5",), []),
    (" version| 1|.|5", ("Version 1.5", "Version 15"), ["Version 1.5"]),
    (" general| and| 42", ("#general", "#42"), ["#general", "#42"]),
    (" ano", ("año", "ano"), ["ano"]),
    (" Jose|'s| résumé", ("José", "Resume", "Résumé"), ["José", "Résumé"]),  # An accent left out.
    ("バス", ("パス",), []),
    (" कल", ("काल",), []),
    ("ม้า", ("มา", "ม"), []),
    ("ม|้|า", ("มา", "ม"), []),
    ("ไม|้| |พ|ี|่", ("ไม", "ไม้", "พี", "พี่"), ["ไม้", "พี่"]),
    (" page| 1|,| 2| and| 3", ("Page 1", "Page 12"), ["Page 1"]),
    (" press| F|1| 2| times", ("F1", "F12"), ["F1"]),
    (" ask| Ada|,| Martin| is| away", ("Ada Martin", "Ada"), ["Ada"]),
    (" ask| Ada|,|Martin", ("Ada Martin", "Ada"), ["Ada"]),
    (" Call| of| Duty|:| Warzone| by| Atlas|,| Inc|.", ("Call of Duty", "Call of Duty Warzone", "Atlas Inc"),
     ["Call of Duty Warzone", "Atlas Inc"]),
    (" No|.| Reply| to| Chanel| No|.| 5", ("No Reply", "Reply", "Chanel No 5"), ["Reply", "Chanel No 5"]),
    (" Kramer| vs.| Kramer", ("Kramer vs Kramer",), ["Kramer vs Kramer"]),
    (" أطلس|؟| برو", ("أطلس برو", "أطلس"), ["أطلس"]),
    (" J.| K.| Rowling| and| Dr.| Jones", ("J.K. Rowling", "Dr Jones"), ["J.K. Rowling", "Dr Jones"]),
    (" Atlas|\u2014|the| one|...|and| Nova", ("Atlas", "One", "Nova"), ["Atlas", "One", "Nova"]),
])
def test_names_that_differ_by_a_sign_are_not_the_same(text, entries, named):
    assert [phrase for phrase, _ in _said(text, *((entry, entry) for entry in entries))] == named


def test_two_things_with_one_name_are_both_given():
    assert _said(" Press| delete", ("Delete", 1), ("DELETE", 2)) == [("Delete", 1, 2)]
    # A phrase without an identifier is still what was said.
    assert _said(" Export| as| CSV", ("Export", "e"), "Export as CSV") == []


def test_a_phrase_committed_in_several_times_is_one_mention():
    finder, line = _finder(("Export", "e"), ("Export as CSV", "csv")), []
    for text, named in ((" Export", "e"), (" as", "e"), (" C", "e"), ("SV", "csv"), (" now", "csv"),
                        (" Export", "csv e"), ("s", "csv")):
        line += _tokens(text, len(line) / 2)
        finder.read(line[-1:], "")
        assert " ".join(ids for _, ids in _named(line)) == named
    mention = Segment.from_tokens(line).to_dict()["mentions"]
    assert mention == [{"phrase": "Export as CSV", "ids": ["csv"], "start": 0.0, "end": 2.0}]
    # What was said before a pause, or before a client asked for the text, is settled.
    for later, end in ((0.0, finder.end), (2.0, lambda: None)):
        finder.read(before := _tokens(" export", 10.0), "")
        end()
        finder.read(after := _tokens(" as| CSV", 10.6 + later), "")
        assert (_named(before), _named(after)) == ([("Export", "e")], [])
    # A name split between two speakers belongs to neither.
    finder.read(line := _tokens(" export| as| CSV", 20.0), "")
    assert "mentions" not in Segment.from_tokens(line[1:]).to_dict()


def test_the_first_list_comes_in_the_middle_of_a_word():
    finder = _finder()
    finder.read(_tokens(" data"), "")
    _list(finder, ("Base", "b"))
    finder.read(line := _tokens("base| base", 0.5), "")
    assert [token.mentions != () for token in line] == [False, True]


def test_a_new_list_does_not_change_what_was_already_said():
    finder = _finder(("Export as CSV", "old"), ("Settings", "old-settings"))
    finder.read(first := _tokens(" settings| export"), "")
    _list(finder, ("Export as CSV", "new"), ("Settings", "new-settings"))
    # The list changed in the middle of a phrase.
    finder.read(second := _tokens(" as| CSV| settings"), "")
    assert _named(first + second) == [("Settings", "old-settings"), ("Export as CSV", "old"), ("Settings", "new-settings")]
    _list(finder)
    finder.read(third := _tokens(" settings"), "")
    assert _named(first + second)[-1] == ("Settings", "new-settings") and not _named(third)


def test_only_the_last_words_are_read_again():
    # 2000 labels and an hour of speech, committed a word at a time.
    finder = _finder(*((f"Open the file number {i}", i) for i in range(2000)))
    started = time.perf_counter()
    for _ in range(2000):
        for token in _tokens(" open| the| file| again| please"):
            finder.read([token], "")
        assert len(finder._open) <= 5
    finder.read(_tokens(" open| the"), "")
    for _ in range(2000):  # Nothing here ends a word or the start of a phrase.
        finder.read(_tokens(" ♪"), "")
        finder.read(_tokens("♪ha"), "")
    finder.read(_tokens(" น"), "")
    for _ in range(4000):
        finder.read(_tokens("้"), "")
    assert len(finder._open) <= 250
    assert time.perf_counter() - started < 5
    # The same words in a single call, as at the end of a file.
    finder.read(tokens := _tokens("|".join([" open| the| file| number| 7"] * 2000)), "")
    assert len(_named(tokens)) == 2000


def test_a_client_gets_its_identifiers_back_with_the_line():
    processor = object.__new__(AudioProcessor)
    processor.args = SimpleNamespace(backend="nemotron-onnx")
    received = []
    processor.transcription = SimpleNamespace(set_vocabulary=received.append)
    processor._server_vocabulary, processor._mentions = ("WhisperLiveKit",), MentionFinder()
    message = {"type": "vocabulary", "phrases": ["Inbox", {"text": "Export as CSV", "id": "b17"}]}
    assert basic_server._apply_control(processor, json.dumps(message)) == {
        "type": "vocabulary", "phrases": 2, "ignored": 0}
    assert received == [("WhisperLiveKit", "Inbox", "Export as CSV")]
    wrong = {"type": "vocabulary", "phrases": [{"text": "a", "id": {}}]}
    assert "must be a string" in basic_server._apply_control(processor, json.dumps(wrong))["error"]

    tracker, line = DiffTracker(), _tokens(" Inbox|,| export| as")
    processor._mentions.read(line, "")
    first = tracker.to_message(FrontData(lines=[Segment.from_tokens(line)]))
    assert "mentions" not in first["lines"][0]
    line += _tokens(" csv", 2.0)
    processor._mentions.read(line[-1:], "")
    diff = tracker.to_message(FrontData(lines=[Segment.from_tokens(line)]))
    assert diff["new_lines"][0]["mentions"] == [
        {"phrase": "Export as CSV", "ids": ["b17"], "start": 1.0, "end": 2.5}]
