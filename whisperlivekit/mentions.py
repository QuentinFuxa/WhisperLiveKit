"""Which phrases of a session's vocabulary were said, with the identifiers a client gave them.

A client knows what its phrases stand for: a contact, a product, a file, a button. It can
give each one an identifier of its own, and the transcript then says which one was named,
instead of leaving the client to search its list for a text.

This only reads committed words, so it is the same for every backend. It compares letters
and digits, and nothing looks "close enough": correcting what was misheard is the work of
the vocabulary, before. A phrase reported here was written in the transcript.
"""
import re
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass
from itertools import islice
from typing import Any, Dict, NamedTuple, Optional, Tuple, Union

from whisperlivekit.timed_objects import _SPACELESS_CHAR_RE, PUNCTUATION_MARKS
from whisperlivekit.tokens_alignment import TokensAlignment
from whisperlivekit.vocabulary import MAX_PHRASE_CHARS, bare

# "l'accueil", "dell'archivio": the name starts after the apostrophe.
_ELISION = re.compile(
    r"\W*(?:[cdjlmnst]|qu|jusqu|lorsqu|puisqu|un|all|dall|dell|nell|sull|quell)['’](?=\w)", re.IGNORECASE)
_POSSESSIVE = re.compile(r"(?<=\w)['’]s\W*$", re.IGNORECASE)
# A name may end before a dash that has no space around it, and in Thai or Chinese anywhere.
_PARTS = re.compile(f"((?<!\\d),|,(?!\\d)|[\u2014\u2013…]+|\\.{{2,}}|{_SPACELESS_CHAR_RE.pattern})")
# The point of "J. K. Rowling" and "Dr. Jones" ends no sentence.
_ABBREVIATION = re.compile(r"\W*(?:(?:[^\W\d_]\.)+|(?:dr|mrs?|ms|prof|st|jr|sr|mme|mlle|vs)\.)", re.IGNORECASE)
# What separates two names: "ask Ada, Martin is away" is not "Ada Martin".
_SEPARATORS = f"[{''.join(map(re.escape, sorted(PUNCTUATION_MARKS)))}؟।۔,;،、，；]"
_SEPARATED = re.compile(_SEPARATORS + r"[\"'’”»)\]」』）】]*$")
# What a comma or a point does not separate from the word before: "Atlas, Inc.", "No. 5".
_TITLE = re.compile(r"jr|sr|inc|ltd|llc")
_MARK_INSIDE = re.compile(_SEPARATORS + ".")
_SYMBOLS = re.compile(r"[\W_]")
# More than any phrase has: symbols without a letter must not keep the words open forever.
_MOST_PIECES = _MOST_CHARS = 2 * MAX_PHRASE_CHARS


def _is_mark(char):
    """Whether this is an accent, a vowel or a tone that belongs to the letter before."""
    return bool(char) and unicodedata.category(char)[0] == "M"


def _identity(text, accents=True):
    """What makes two names the same one: more than the letters and digits of ``bare``.

    ``C``, ``C++`` and ``C#`` are not, nor ``1.5``, ``1 5`` and ``15``, nor two words of a script
    whose marks are letters. Only Latin accents may be left out, as people do.
    """
    kept, gap, latin = [], "", False
    for char in unicodedata.normalize("NFD", text.lower()):
        if _is_mark(char):
            if accents or not latin:
                kept.append(char)
        elif char.isalnum() or char in "+#" and not gap and kept and (kept[-1].isalpha() or kept[-1] == "+"):
            if gap and char.isdigit() and kept and kept[-1].isdigit():
                kept.append(" " if " " in gap else ".")  # "1, 2" is not 12.
            kept.append(char)
            gap, latin = "", "LATIN" in unicodedata.name(char, "")
        else:
            gap += char
    return "".join(kept)


@dataclass(frozen=True)
class Mention:
    """A listed phrase in the transcript. Several things may have the same name."""

    phrase: str
    ids: Tuple[Union[str, int], ...]
    start: float
    end: float
    tokens: int = 1  # How many it takes. They may be split between two speakers.

    def to_dict(self) -> Dict[str, Any]:
        return {"phrase": self.phrase, "ids": list(self.ids),
                "start": round(self.start, 2), "end": round(self.end, 2)}


def mentions_of(tokens):
    """The mentions that are whole in the tokens of a line."""
    return [mention.to_dict() for count, token in enumerate(tokens, 1)
            for mention in token.mentions if mention.tokens <= count]


class _Piece(NamedTuple):
    """A word, or the part of one where a name may start or end."""

    text: str
    key: str
    starts: bool = True
    ends: bool = True


def _pieces(text):
    pieces = []
    for word in text.split():
        elision = _ELISION.match(word)
        if elision:
            pieces.append(_Piece(elision[0], bare(elision[0]), ends=False))
            word = word[elision.end():]
        possessive = _POSSESSIVE.search(word)
        if possessive:
            word = word[:possessive.start()]
        parts = []
        for part in filter(None, _PARTS.split(word)):
            if parts and _is_mark(part[0]):
                parts[-1] += part  # A vowel or a tone of the letter before.
            else:
                parts.append(part)
        pieces.extend(_Piece(part, bare(part)) for part in parts)
        if possessive:
            pieces.append(_Piece(possessive[0], "s", starts=False))
    return pieces


def _breaks(pieces):
    """Where a sentence or a part of it ends inside of a text, in letters and digits from its start."""
    ends, length, closed, last = set(), 0, "", ""
    for piece in pieces:
        if piece.key and closed:
            goes_on = _TITLE.fullmatch(piece.key) if closed == "," else last == "no" and piece.key[0].isdigit()
            if not goes_on:
                ends.add(length)
            closed = ""
        length += len(piece.key)
        last = piece.key or last
        mark = _SEPARATED.search(piece.text)
        if mark and not closed and not _ABBREVIATION.fullmatch(piece.text):
            closed = mark[0][0]
    return ends


class _Names:
    """The phrases of one list, by their letters and digits."""

    def __init__(self, phrases, ids):
        # Phrases without an identifier count too: "Export as CSV" does not name "Export".
        self._found = {}
        for phrase in phrases:
            self._found.setdefault(bare(phrase), []).append((phrase, ids.get(phrase, ())))
        self._keys = sorted(self._found)

    def _start(self, key):
        at = bisect_left(self._keys, key)
        return at < len(self._keys) and self._keys[at].startswith(key)

    def _same(self, key, said):
        """``(phrase, ids)`` of what these pieces name, if they name something."""
        text, ends = " ".join(piece.text for piece in said), _breaks(said)
        for accents in (True, False):
            identity = _identity(text, accents)
            same = [
                (phrase, ids) for phrase, ids in self._found[key]
                if _identity(phrase, accents) == identity
                # The article "a" is not the column "A".
                and (len(identity) > 1 or _SYMBOLS.sub("", text) == _SYMBOLS.sub("", phrase))
                # "Click save. As for the rest" is not "Save as".
                and (not ends or _MARK_INSIDE.search(phrase) and ends <= _breaks(_pieces(phrase)))]
            if same:
                phrase = next((phrase for phrase, ids in same if ids), same[0][0])
                return phrase, tuple(dict.fromkeys(identifier for _, ids in same for identifier in ids))
        return None

    def match(self, pieces, at):
        """``(pieces read, phrase, ids, whether the next words may change that)``."""
        key, best = "", (1, None, ())
        for count, piece in enumerate(islice(pieces, at, at + _MOST_PIECES), 1):
            key += piece.key
            if not self._start(key):
                return *best, False
            if piece.key and piece.ends and key in self._found:
                same = self._same(key, pieces[at:at + count])
                if same:
                    best = count, *same
        return *best, len(pieces) - at < _MOST_PIECES


class _Word:
    """A committed word, and the list that was in effect when it started."""

    def __init__(self, token, names):
        self.tokens, self.names = [token], names

    @property
    def text(self):
        return "".join(token.text or "" for token in self.tokens)


class MentionFinder:
    """Marks the committed tokens where a listed phrase ends.

    A phrase can be committed in several times, so the last words stay open: "Export"
    becomes "Export as CSV" when the rest arrives. A word is compared with the list that
    was in effect when it was committed, and so is the rest of the phrase it starts.
    """

    # Nobody stops for that long inside of a name: what was said before is settled.
    PAUSE_SECONDS = 2.0

    def __init__(self):
        self._names: Optional[_Names] = None
        self._open = []
        self._last = None  # The last token read without a list: a word may go on after it.

    def set_phrases(self, phrases, ids):
        """Replace the list. ``ids``: the identifiers of each phrase that has some."""
        self._names = _Names(phrases, ids) if ids else None
        if ids and not self._open and self._last:
            self._open = [_Word(self._last, None)]

    def read(self, tokens, sep):
        """Mark these tokens, the next ones of the transcript. ``sep``: see ``asr.sep``."""
        if not self._names and not self._open:
            self._last = tokens[-1] if tokens else self._last
            return
        for token in tokens:
            text = token.text or ""
            if self._open and token.start - self._open[-1].tokens[-1].end > self.PAUSE_SECONDS:
                self._mark(sep)
                self.end()
            last = self._open[-1].text if self._open else ""
            if len(last) >= _MOST_CHARS:
                self._mark(sep)
                self.end()
                last = ""
            if (last.strip() and not sep
                    # Whisper writes the vowels and tones of Thai as tokens of their own.
                    and (_is_mark(text[:1]) or not TokensAlignment._opens_word(text, last[-1], True))):
                self._open[-1].tokens.append(token)
            else:
                self._open.append(_Word(token, self._names))
        self._mark(sep)

    def end(self):
        """The next words do not go on with a phrase of the previous ones."""
        self._open.clear()
        self._last = None

    def _mark(self, sep):
        pieces, owners = [], []
        for position, word in enumerate(self._open):
            for token in word.tokens:
                token.mentions = ()
            found = _pieces(word.text)
            pieces += found
            owners += [position] * len(found)
        at, settled, keep = 0, True, max(0, len(self._open) - 1)
        while at < len(pieces):
            names, count, ids, changes = self._open[owners[at]].names, 1, (), False
            if names and pieces[at].key and pieces[at].starts:
                count, phrase, ids, changes = names.match(pieces, at)
            if settled and (at == 0 or owners[at] != owners[at - 1]):
                keep = owners[at]
            settled = settled and not changes
            if ids:
                said = [token for word in self._open[owners[at]:owners[at + count - 1] + 1] for token in word.tokens]
                words = TokensAlignment.words(said, sep)
                said[-1].mentions += (Mention(
                    phrase, ids, words[0].start, max(word.end for word in words), len(said)),)
            at += count
        del self._open[:keep]
        if len(self._open) == 1 and not self._open[0].names and not self._names:
            self._last = self._open.pop().tokens[-1]
