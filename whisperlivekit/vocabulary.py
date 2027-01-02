"""The phrases a session expects: names, product words, the labels of a page.

A list can change at every page a user opens, so nothing here depends on the audio
or on a model's prompt. Replacing 200 phrases rebuilds two small indexes, in about
a millisecond, and no audio is encoded again.

``PhraseTrie`` tells a decoder which of its pieces continue a phrase.
``PhraseIndex`` finds the phrases a few written words look like.
"""
import re
import unicodedata
from collections import Counter, defaultdict
from functools import cached_property
from os.path import commonprefix

MAX_PHRASES = 2000
MAX_PHRASE_CHARS = 100
MAX_ID_CHARS = 100
# They all come back each time the phrase is said.
MAX_IDS_PER_PHRASE = 50
# Longer phrases still guide the decoder; they are only not looked up by likeness.
MAX_WORDS = 5


def _valid(text):
    """Without the half characters that JavaScript leaves when it cuts an emoji: they can
    neither be given to a model nor sent back."""
    return text.encode("utf-8", "ignore").decode("utf-8")


def _entry(entry):
    """``(text, identifier or None)`` of an entry of a client's list."""
    if isinstance(entry, str):
        return _valid(entry), None
    if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
        raise ValueError('vocabulary must be a list of strings, or of {"text": ..., "id": ...} objects.')
    identifier = entry.get("id")
    if not (identifier is None or isinstance(identifier, str) and len(identifier) <= MAX_ID_CHARS
            # Beyond that, JavaScript clients would get another number back.
            or type(identifier) is int and abs(identifier) < 2**53):
        raise ValueError(
            f"The id of a phrase must be a string of at most {MAX_ID_CHARS} characters, or an integer below 2^53.")
    if isinstance(identifier, str) and _valid(identifier) != identifier:
        raise ValueError("The id of a phrase has half of a character, such as an emoji cut in two.")
    return _valid(entry["text"]), identifier


def normalize_vocabulary(entries):
    """A client's list, cleaned: ``(phrases kept, {phrase: identifiers}, number ignored)``.

    A page has labels that are whole paragraphs, and some pages never end. What does
    not fit is ignored, and counted, so that it does not cost the user the rest. Two
    contacts called Ada Martin are one phrase with two identifiers.
    """
    if not isinstance(entries, (list, tuple)):
        raise ValueError("vocabulary must be a list of strings.")
    kept, ignored = {}, 0
    for text, identifier in map(_entry, entries):
        phrase = " ".join(text.split())
        if len(phrase) <= MAX_PHRASE_CHARS and any(char.isalnum() for char in phrase):
            identifiers = kept.setdefault(phrase, {})
            if identifier is not None:
                identifiers[identifier] = None
        else:
            ignored += 1
    phrases = tuple(kept)[:MAX_PHRASES]
    ignored += len(kept) - len(phrases)
    ids = {phrase: tuple(kept[phrase])[:MAX_IDS_PER_PHRASE] for phrase in phrases if kept[phrase]}
    ignored += sum(len(kept[phrase]) - len(found) for phrase, found in ids.items())
    return phrases, ids, ignored


def normalize_phrases(phrases):
    """The same for a list without identifiers: ``(phrases kept, number ignored)``."""
    kept, _, ignored = normalize_vocabulary(phrases)
    return kept, ignored


def read_vocabulary(path):
    """The phrases of a UTF-8 file, one per line."""
    with open(path, encoding="utf-8") as file:
        phrases, ignored = normalize_phrases([line for line in file if line.strip()])
    if ignored:
        raise ValueError(
            f"{path} has {ignored} phrases too many: more than {MAX_PHRASES} in all, longer than "
            f"{MAX_PHRASE_CHARS} characters, or without a letter or digit.")
    return phrases


def _fold(text):
    return text.lower().replace("’", "'")


# Marks that are often left out, by the start of their Unicode names: accents, and the vowel
# points of Arabic and Hebrew. The vowel signs and tones of Hindi or Thai spell the word.
_OPTIONAL_MARKS = ("COMBINING", "ARABIC", "HEBREW", "SYRIAC", "VARIATION SELECTOR")


def _spells(char):
    return char.isalnum() or unicodedata.category(char)[0] == "M" and not (
        unicodedata.name(char, "").startswith(_OPTIONAL_MARKS))


def bare(text):
    """Letters, their vowel signs and digits only: ``WhisperLiveKit`` and ``whisper live kit`` are equal."""
    return "".join(filter(_spells, unicodedata.normalize("NFD", text.lower())))


def signs_as_letters(text):
    """The text with a letter in place of each vowel sign, which ``\\w`` does not match."""
    return "".join("a" if _spells(char) and not char.isalnum() else char for char in text)


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def piece_trie(pieces):
    """A model's pieces, as a character trie: ``{char: node, None: [(id, text)]}``.

    ``pieces`` maps a token id to its text, with the space it carries. One per model.
    """
    root = {}
    for token, text in pieces.items():
        node = root
        for char in _fold(text):
            node = node.setdefault(char, {})
        node.setdefault(None, []).append((token, text))
    return root


class _Node:
    __slots__ = ("next", "written", "moves")

    def __init__(self):
        self.next = {}
        self.written = set()  # The character as the phrases write it, case included.
        self.moves = None


class PhraseTrie:
    """Which pieces start or continue a phrase, however the model spells it."""

    # In logits. Four times as much recognizes a few more names from a short list, but
    # with 200 ordinary labels on top it bends common words: "on my" became "or mis".
    START, CONTINUE, SAME_CASE = 1.0, 3.0, 0.5

    def __init__(self, phrases, pieces):
        self._pieces = pieces
        self.root = _Node()
        for phrase in phrases:
            node = self.root
            for char in " " + phrase:
                node = node.next.setdefault(_fold(char), _Node())
                node.written.add(char)

    def _moves(self, node):
        """``{token: (node reached, bonus)}``, computed the first time it is needed."""
        if node.moves is None:
            node.moves = {}
            bonus = self.START if node is self.root else self.CONTINUE
            stack = [(node, self._pieces, ())]
            while stack:
                here, piece, path = stack.pop()
                for token, text in piece.get(None, ()) if path else ():
                    same_case = all(char in step.written for char, step in zip(text, path))
                    node.moves[token] = here, bonus + self.SAME_CASE * same_case
                for char, reached in here.next.items():
                    if char in piece:
                        stack.append((reached, piece[char], path + (reached,)))
        return node.moves

    def bonuses(self, active):
        """``{token: bonus}`` for the next symbol. ``active``: phrases under way."""
        merged = {}
        for node in (self.root, *active):
            for token, (_, bonus) in self._moves(node).items():
                merged[token] = max(bonus, merged.get(token, 0.0))
        return merged

    def advance(self, active, token):
        """The phrases under way once a symbol is emitted."""
        reached = (self._moves(node).get(token) for node in (self.root, *active))
        return tuple(move[0] for move in reached if move and move[0].next)


# ---------------------------------------------------------------------------
# Likeness
# ---------------------------------------------------------------------------

def edits(first, second):
    """The number of characters to add, remove or change to turn one text into the other."""
    # The names of a page often share their start, such as the files of a folder.
    start = len(commonprefix((first, second)))
    first, second = first[start:], second[start:]
    end = len(commonprefix((first[::-1], second[::-1])))
    first, second = first[:len(first) - end], second[:len(second) - end]
    row = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        previous, row = row, [i]
        for j, b in enumerate(second, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (a != b)))
    return row[-1]


def _bigrams(text):
    padded = f"^{text}$"
    return {padded[i:i + 2] for i in range(len(padded) - 1)}


class PhraseIndex:
    """Phrases that a few written words look like."""

    LIKENESS = 0.5
    # Waiting for the next words delays the text, so it takes a closer start.
    START_LIKENESS = 0.75
    # Two or three letters look like too many words.
    MIN_CHARS = 4
    # Comparing a phrase with the audio is what costs: a whole page must not cost more
    # than a short list.
    CLOSEST = 4

    def __init__(self, phrases):
        self.exact = {}
        self._found = {}  # The same words come back at every step.
        self._entries, self._postings = [], defaultdict(list)
        self._starts = set()
        for phrase in phrases:
            words = phrase.split()
            text = bare(phrase)
            self.exact.setdefault(text, phrase)
            if len(text) < self.MIN_CHARS or len(words) > MAX_WORDS:
                continue
            self._add(text, len(words), phrase)
            for count in range(1, len(words)):
                start = bare("".join(words[:count]))
                if len(start) >= self.MIN_CHARS and (start, count) not in self._starts:
                    self._starts.add((start, count))
                    self._add(start, count, None)

    def _add(self, text, words, phrase):
        for bigram in _bigrams(text):
            self._postings[bigram].append(len(self._entries))
        self._entries.append((text, words, phrase))

    def _like(self, text, words, spread, wanted, likeness):
        shared = Counter()
        for bigram in _bigrams(text):
            shared.update(self._postings.get(bigram, ()))
        for entry, count in shared.items():
            other, size, phrase = self._entries[entry]
            longest = max(len(text), len(other))
            if (wanted(phrase) and abs(words - size) <= spread and 4 * count >= longest + 1
                    and abs(len(text) - len(other)) <= (1 - likeness) * longest
                    and edits(text, other) <= (1 - likeness) * longest):
                yield phrase

    def similar(self, words):
        """The phrases a list of written words is closest to, itself excluded.

        "open the whisper lifekit" is close to WhisperLiveKit too, but its first
        words are not part of the name: without them it is closer.
        """
        key = tuple(words)
        if key not in self._found:
            if len(self._found) > 5000:
                self._found.clear()
            self._found[key] = self._similar(words)
        return self._found[key]

    def _similar(self, words):
        text = bare("".join(words))
        if text in self.exact:
            return []
        shorter = [bare("".join(part)) for part in (words[1:], words[:-1])] if len(words) > 1 else []
        found = []
        # A name is often heard as one word more or fewer than it is written.
        for phrase in self._like(text, len(words), 2, lambda phrase: phrase is not None, self.LIKENESS):
            target = bare(phrase)
            distance = edits(text, target)
            if all(distance < edits(part, target) for part in shorter):
                found.append((distance / max(len(text), len(target)), phrase))
        return [phrase for _, phrase in sorted(found)[:self.CLOSEST]]

    def likely(self, words):
        """The phrases that any of these words may stand for, already right or not.

        For a model that decodes the same audio again: it can only be reminded of a few
        phrases at a time, and what it just wrote tells which ones of a page matter.
        """
        found = {}
        for first in range(len(words)):
            for last in range(first + 1, min(first + MAX_WORDS, len(words)) + 1):
                exact = self.exact.get(bare("".join(words[first:last])))
                found.update(dict.fromkeys([exact] if exact else self.similar(words[first:last])))
        return tuple(found)

    def may_continue(self, text, words):
        """Whether a text looks like the first words of a longer phrase."""
        return any(True for _ in self._like(
            bare(text), words, 0, lambda phrase: phrase is None, self.START_LIKENESS))


class Vocabulary:
    """The phrases of a session, and their index once a decode needs it.

    A client replaces the list while a decode runs on another thread. What is computed
    from a list stays with it, so a decode works on one list from start to end.
    """

    def __init__(self, phrases=()):
        self.phrases = tuple(phrases)

    def __bool__(self):
        return bool(self.phrases)

    @cached_property
    def index(self):
        return PhraseIndex(self.phrases)


def keeps_its_spelling(phrase):
    """Whether a phrase is written in a way speech does not tell: ``WhisperLiveKit``,
    ``README.md``, ``GIMP``. ``Settings`` or ``New York`` are not."""
    return not re.fullmatch(r"[^\W\d_]?[^\W\d_A-Z]*(?: [^\W\d_]?[^\W\d_A-Z]*)*", signs_as_letters(phrase))
