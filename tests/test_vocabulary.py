"""The phrases of a session: the lists themselves, and how a client sends them."""
import json
from types import SimpleNamespace

import pytest

from whisperlivekit import basic_server
from whisperlivekit.audio_processor import AudioProcessor
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.vocabulary import (
    PhraseIndex,
    PhraseTrie,
    keeps_its_spelling,
    normalize_phrases,
    piece_trie,
    read_vocabulary,
)


def test_a_page_with_a_paragraph_keeps_its_other_phrases():
    kept, ignored = normalize_phrases(["  Export  as CSV ", "x" * 101, "…", "Export as CSV"])
    assert kept == ("Export as CSV",)
    assert ignored == 2
    for wrong in ("Export", None, ["Export", 3]):
        with pytest.raises(ValueError, match="list of strings"):
            normalize_phrases(wrong)
    with pytest.raises(ValueError, match="at most 2000"):
        normalize_phrases([f"phrase {i}" for i in range(2001)])


def test_a_vocabulary_file_is_read_whole_or_refused(tmp_path):
    path = tmp_path / "names.txt"
    path.write_text("Élodie Durand\n\nREADME.md\n", encoding="utf-8")
    assert read_vocabulary(path) == ("Élodie Durand", "README.md")
    path.write_text("x" * 101, encoding="utf-8")
    with pytest.raises(ValueError, match="too long"):
        read_vocabulary(path)


def test_the_trie_follows_a_phrase_through_any_spelling_of_the_model():
    pieces = piece_trie(dict(enumerate([" Qu", " qu", "ent", "in", " F", "ux", "a", " Quent", "ux a"])))
    trie = PhraseTrie(["Quentin Fuxa"], pieces)
    started = trie.bonuses(())
    assert set(started) == {0, 1, 7}
    assert started[0] > started[1] > 0  # The written case is preferred.
    for spelling in ([0, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], [7, 3, 4, 5, 6]):
        active = ()
        for token in spelling:
            assert token in trie.bonuses(active)
            active = trie.advance(active, token)
        assert active == ()  # The phrase is over: only a new one can start.
    assert set(trie.bonuses(trie.advance((), 0))) == {0, 1, 7, 2}


def test_the_index_finds_what_a_name_was_heard_as():
    index = PhraseIndex(["Tsunakawa", "Hyoung-il Ha", "OK", "Export as CSV"])
    assert index.similar(["Tunakawa"]) == ["Tsunakawa"]
    assert index.similar(["Hyo", "Yil", "Ha"]) == ["Hyoung-il Ha"]
    assert index.similar(["tsunakawa"]) == []  # Already right.
    assert index.similar(["okay"]) == [] and index.similar(["tomorrow"]) == []
    # The words around a name stay out of it.
    assert index.similar(["Mr", "Tunakawa"]) == index.similar(["Tunakawa", "is"]) == []
    assert index.may_continue("Exports", 1) and index.may_continue("export as", 2)
    assert not index.may_continue("report", 1) and not index.may_continue("export as csv", 3)


def test_only_unusual_spellings_are_imposed():
    assert all(map(keeps_its_spelling, ("WhisperLiveKit", "README.md", "GIMP", "Q3 2026")))
    assert not any(map(keeps_its_spelling, ("Settings", "New York", "save", "Élodie")))


def test_a_backend_without_vocabulary_refuses_the_file_at_startup():
    with pytest.raises(ValueError, match="takes no vocabulary"):
        WhisperLiveKitConfig(backend="faster-whisper", vocabulary="names.txt")
    WhisperLiveKitConfig(backend="nemotron-mlx-asr", vocabulary="names.txt")


def _session(transcription, server=()):
    processor = object.__new__(AudioProcessor)
    processor.transcription, processor._server_vocabulary = transcription, server
    return processor


def test_a_client_replaces_its_list_and_keeps_the_server_s():
    received = []
    session = _session(SimpleNamespace(set_vocabulary=received.append), ("WhisperLiveKit",))
    send = lambda message: basic_server._apply_control(session, json.dumps(message))  # noqa: E731
    assert send({"type": "vocabulary", "phrases": ["Export", "x" * 101]}) == {
        "type": "vocabulary", "phrases": 1, "ignored": 1}
    assert send({"type": "vocabulary", "phrases": []})["phrases"] == 0
    assert received == [("WhisperLiveKit", "Export"), ("WhisperLiveKit",)]


@pytest.mark.parametrize("text", ["not json", "[]", '{"type": "other"}', '{"type": "vocabulary"}'])
def test_a_wrong_message_is_answered_without_ending_the_session(text):
    session = _session(SimpleNamespace(set_vocabulary=lambda phrases: None))
    assert basic_server._apply_control(session, text)["type"] == "error"
    unsupported = _session(SimpleNamespace())
    answer = basic_server._apply_control(unsupported, '{"type": "vocabulary", "phrases": ["a"]}')
    assert "takes no vocabulary" in answer["error"]
