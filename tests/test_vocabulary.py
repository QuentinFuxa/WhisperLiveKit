"""The phrases of a session: the lists themselves, and how a client sends them."""
import json
from types import SimpleNamespace

import numpy as np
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
    kept, ignored = normalize_phrases([f"phrase {i}" for i in range(2003)])
    assert (len(kept), kept[-1], ignored) == (2000, "phrase 1999", 3)


def test_a_vocabulary_file_is_read_whole_or_refused(tmp_path):
    path = tmp_path / "names.txt"
    path.write_text("Élodie Durand\n\nREADME.md\n", encoding="utf-8")
    assert read_vocabulary(path) == ("Élodie Durand", "README.md")
    path.write_text("x" * 101, encoding="utf-8")
    with pytest.raises(ValueError, match="1 phrases too many"):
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


def test_a_page_costs_no_more_than_a_short_list():
    # Comparing a phrase with the audio is slow: only the closest ones are, in order.
    index = PhraseIndex([f"Tsunakawa {letter}" for letter in "abcdefgh"] + ["Tsunakawa", "Tsuna", "Export"])
    assert index.similar(["Tunakawa"])[0] == "Tsunakawa"
    assert len(index.similar(["Tunakawa"])) == PhraseIndex.CLOSEST


def test_what_was_just_heard_tells_which_phrases_matter():
    index = PhraseIndex(["Tsunakawa Bank", "README.md", "Export as CSV", "Settings", "Open"])
    heard = ["open", "the", "read", "me", "md", "of", "tunakawa", "bank"]
    assert index.likely(heard) == ("Open", "README.md", "Tsunakawa Bank")
    assert index.likely([]) == ()


def test_vowel_signs_tell_words_apart_and_accents_do_not():
    # Hindi "game" and "open", Thai "house" and "bloom": only their marks differ.
    index = PhraseIndex(["खेल", "खोल", "บ้าน", "บาน", "côté", "اُردُو"])
    for word in ("खेल", "खोल", "บ้าน", "บาน"):
        assert index.likely([word]) == (word,)
    assert index.likely(["दिन"]) == ()
    assert index.likely(["cote"]) == index.likely(["co\u0302te\u0301"]) == ("côté",)
    assert index.likely(["اردو"]) == ("اُردُو",)


def test_only_unusual_spellings_are_imposed():
    assert all(map(keeps_its_spelling, ("WhisperLiveKit", "README.md", "GIMP", "Q3 2026")))
    assert not any(map(keeps_its_spelling, ("Settings", "New York", "save", "Élodie", "खेल", "บ้าน")))


def test_a_backend_without_vocabulary_refuses_the_file_at_startup():
    with pytest.raises(ValueError, match="takes no vocabulary"):
        WhisperLiveKitConfig(backend="funasr", vocabulary="names.txt")
    for backend in ("auto", "faster-whisper", "nemotron-mlx-asr"):
        WhisperLiveKitConfig(backend=backend, vocabulary="names.txt")


def _session(transcription, server=(), backend="nemotron-onnx"):
    processor = object.__new__(AudioProcessor)
    processor.args = SimpleNamespace(backend=backend)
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
    # LocalAgreement could be given phrases, but this model reads no prompt.
    unsupported = _session(SimpleNamespace(set_vocabulary=None), backend="funasr")
    answer = basic_server._apply_control(unsupported, '{"type": "vocabulary", "phrases": ["a"]}')
    assert "takes no vocabulary" in answer["error"]


def test_simulstreaming_favors_what_starts_and_continues_a_phrase():
    torch = pytest.importorskip("torch")
    from whisperlivekit.simul_whisper.align_att_base import AlignAttBase
    from whisperlivekit.whisper.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(True, language="en", task="transcribe")
    decoder = SimpleNamespace(_favored=None, tokenizer=tokenizer)
    decoder.set_vocabulary = lambda phrases: AlignAttBase.set_vocabulary(decoder, phrases)

    def favored(written, token):
        tokens = torch.tensor([tokenizer.encode(written)])
        return float(AlignAttBase._favor_phrases(decoder, torch.zeros(1, 51865), tokens)[0, tokenizer.encode(token)[0]])

    assert favored(" the G", "IMP") == 0
    decoder.set_vocabulary(["GIMP"])
    assert favored(" the", " G") > 0 == favored(" the", "IMP")
    assert favored(" the G", "IMP") > favored(" the", " G")
    # Each beam has its own text.
    beams = torch.tensor([tokenizer.encode(" the G"), tokenizer.encode(" a cat")])
    bonuses = AlignAttBase._favor_phrases(decoder, torch.zeros(2, 51865), beams)[:, tokenizer.encode("IMP")[0]]
    assert bonuses[0] > 0 == bonuses[1]
    decoder.set_vocabulary(["Thunderbird"])
    assert favored(" the G", "IMP") == 0


def test_localagreement_reminds_whisper_of_what_it_may_have_misheard():
    from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor
    from whisperlivekit.timed_objects import ASRToken

    prompts, heard, corrected = [], [" open", " tunakawa", " bank"], [" open", " Tsunakawa", " Bank"]
    asr = SimpleNamespace(
        sep="", tokenizer=None, confidence_validation=False, buffer_trimming="segment", buffer_trimming_sec=15,
        transcribe=lambda audio, init_prompt: prompts.append(init_prompt) or (corrected if init_prompt else heard),
        ts_words=lambda words: [ASRToken(i, i + 1, word) for i, word in enumerate(words)],
        segments_end_ts=lambda result: [])
    session = OnlineASRProcessor(asr)
    session.set_vocabulary(["Tsunakawa Bank", "Settings", "Export as CSV"])
    session.insert_audio_chunk(np.zeros(16000, dtype=np.float32), 1.0)
    assert session.process_iter()[0] == []
    # The pass of a pause confirms the last words. This one corrects them, which takes one more.
    words, _ = session.start_silence()
    assert "".join(word.text for word in words) == " open Tsunakawa Bank"
    assert prompts == ["", "Tsunakawa Bank. ", "Tsunakawa Bank. "]
    session.set_vocabulary([])
    session.insert_audio_chunk(np.zeros(16000, dtype=np.float32), 2.0)
    session.process_iter()
    assert prompts[-1] == ""
