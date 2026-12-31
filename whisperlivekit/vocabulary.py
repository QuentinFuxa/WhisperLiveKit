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

MAX_PHRASES = 2000
MAX_PHRASE_CHARS = 100
# Longer phrases still guide the decoder; they are only not looked up by likeness.
MAX_WORDS = 5


def normalize_phrases(phrases):
    """A client's list, cleaned: ``(phrases kept, number ignored)``.

    A page has labels that are whole paragraphs. They are ignored, and counted, so
    that one of them does not cost the user the rest of the page.
    """
    if not isinstance(phrases, (list, tuple)) or not all(isinstance(p, str) for p in phrases):
        raise ValueError("vocabulary must be a list of strings.")
    kept, ignored = {}, 0
    for phrase in phrases:
        phrase = " ".join(phrase.split())
        if len(phrase) <= MAX_PHRASE_CHARS and any(char.isalnum() for char in phrase):
            kept[phrase] = None
        else:
            ignored += 1
    if len(kept) > MAX_PHRASES:
        raise ValueError(f"vocabulary holds at most {MAX_PHRASES} phrases, got {len(kept)}.")
    return tuple(kept), ignored


def read_vocabulary(path):
    """The phrases of a UTF-8 file, one per line."""
    with open(path, encoding="utf-8") as file:
        phrases, ignored = normalize_phrases([line for line in file if line.strip()])
    if ignored:
        raise ValueError(
            f"{path} has {ignored} phrases that are too long (at most "
            f"{MAX_PHRASE_CHARS} characters) or have no letter or digit.")
    return phrases


def _fold(text):
    return text.lower().replace("’", "'")


def bare(text):
    """Letters and digits only: ``WhisperLiveKit`` and ``whisper live kit`` are equal."""
    return "".join(char for char in unicodedata.normalize("NFD", text.lower()) if char.isalnum())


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

def _edits(first, second):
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

    def __init__(self, phrases):
        self.exact = {}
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
                    and _edits(text, other) <= (1 - likeness) * longest):
                yield phrase

    def similar(self, words):
        """Phrases that a list of written words is close to, itself excluded.

        "open the whisper lifekit" is close to WhisperLiveKit too, but its first
        words are not part of the name: without them it is closer.
        """
        text = bare("".join(words))
        if text in self.exact:
            return []
        shorter = [bare("".join(part)) for part in (words[1:], words[:-1])] if len(words) > 1 else []
        found = []
        # A name is often heard as one word more or fewer than it is written.
        for phrase in self._like(text, len(words), 2, lambda phrase: phrase is not None, self.LIKENESS):
            target = bare(phrase)
            if all(_edits(text, target) < _edits(part, target) for part in shorter):
                found.append(phrase)
        return found

    def may_continue(self, text, words):
        """Whether a text looks like the first words of a longer phrase."""
        return any(True for _ in self._like(
            bare(text), words, 0, lambda phrase: phrase is None, self.START_LIKENESS))


def keeps_its_spelling(phrase):
    """Whether a phrase is written in a way speech does not tell: ``WhisperLiveKit``,
    ``README.md``, ``GIMP``. ``Settings`` or ``New York`` are not."""
    return not re.fullmatch(r"[^\W\d_]?[^\W\d_A-Z]*(?: [^\W\d_]?[^\W\d_A-Z]*)*", phrase)
