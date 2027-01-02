"""File names, paths and addresses, written as the page writes them.

People say "slash home slash user slash test dot vsix", and that is what a speech model
writes, or "1, png" for ``1.png``. No acoustic evidence helps: the words were heard right.
The list of phrases a session expects has the spelling, so what was said is compared with
how each name of the list would be said.

This only reads the committed words, so it is the same for every backend. Words that may
be the start of a name wait for the next ones, and are shown meanwhile.

"I read the file. Name it" is not ``file.name``: what makes a name is that its punctuation
was said, or its file extension.
"""
import re
from dataclasses import replace

from whisperlivekit.timed_objects import Transcript
from whisperlivekit.vocabulary import bare, edits

# How punctuation is said, and what it may stand for: people mix up the two slashes.
_MARKS = {bare(word): written for written, words in {
    ".": "dot point punkt punto ponto",
    "/\\": "slash backslash schrägstrich barra",
    "_": "underscore unterstrich",
    "-": "dash hyphen minus tiret bindestrich guion trattino hífen",
    "@": "at arobase klammeraffe arroba chiocciola",
}.items() for word in words.split()}
_BEFORE_A_MARK = ("forward", "barre")  # "forward slash", "barre oblique"
_MARKS["oblique"] = "/\\"
_NUMBERS = {bare(word): str(number) for words in (
    "zero one two three four five six seven eight nine ten",
    "zéro un deux trois quatre cinq six sept huit neuf dix",
    "null eins zwei drei vier fünf sechs sieben acht neun zehn",
    "cero uno dos tres cuatro cinco seis siete ocho nueve diez",
    "zero uno due tre quattro cinque sei sette otto nove dieci",
) for number, word in enumerate(words.split())}
# People also say "the secret docx". Those that are words, such as ``app``, are left out.
_EXTENSIONS = frozenset(
    "avi cpp css csv db doc docx epub exe gif gz html ipynb jpeg jpg js json jsx log md mov mp3 mp4 odp ods "
    "odt pdf php png ppt pptx ps1 py rtf sh sql srt svg tar toml ts tsx txt vsix wav webm webp xls xlsx xml "
    "yaml yml zip".split())

_NAME = re.compile(r"[^\W_][.@_\\][^\W_]|^[/~.][^\W_]|[^\W\d_]\d|\d[^\W\d_]|[^\W_]/[^\W_]+/")
_PARTS = re.compile(r"[^\W\d_]+|\d+")
_ENDS_A_SENTENCE = re.compile(r"[.!?…][\"'”’»)\]]*$")
_OPENING, _CLOSING = re.compile(r"\s*[\"'“‘«(\[]*"), re.compile(r"[^\w]*$")


def _extension(name):
    end = name.rpartition(".")[2].lower()
    return end if end in _EXTENSIONS else None


def _digits(text):
    return "".join(char for char in text if char.isdigit())


class _Said:
    """What a few words say: letters and digits on one side, punctuation on the other."""

    def __init__(self, words):
        self.key, self.marks, self.opening = "", [], None
        self.one_name = True  # Or the end of a sentence and the start of the next one.
        plain = [bare(word) for word in words]
        for position, word in enumerate(plain):
            following = plain[position + 1] if position + 1 < len(plain) else None
            if word in _BEFORE_A_MARK and _MARKS.get(following) == "/\\":
                continue
            if word in _MARKS:
                self.marks.append(_MARKS[word])
                if not self.key:
                    self.opening = _MARKS[word]
                continue
            if position and word.startswith("dot") and word[3:] in _EXTENSIONS:
                self.marks.append(".")  # "dotpng"
                word = word[3:]
            self.key += _NUMBERS.get(word, word)
            if following is not None and following not in _MARKS and _ENDS_A_SENTENCE.search(words[position]):
                self.one_name = False
        # "1, png": nobody writes that comma.
        self.comma = len(words) == 2 and plain[0].isdigit() and words[0].rstrip()[-1:] == ","

    def may_be(self, name, last):
        """Whether the punctuation that was said is that of the name."""
        if not self.one_name or any(not set(mark) & set(name) for mark in self.marks):
            return False
        if self.opening and name[0] not in self.opening:
            return False
        if self.marks:
            return True
        extension = _extension(name)
        return extension is not None and extension == bare(last) and (
            self.comma or any(len(part) >= 3 for part in re.findall(r"[^\W\d_]+", name[:-len(extension)])))


class DictatedNames:
    """The names of a list, and the words that dictate them."""

    # How close a name must be when its words were not all heard right. Its digits must be.
    LIKENESS = 0.85
    MIN_CHARS = 6

    def __init__(self, phrases):
        self.names, self._starts, self._longest = {}, set(), 0
        for phrase in phrases:
            key = bare(phrase)
            if len(key) < 3 or not _NAME.search(phrase) or " " in phrase and not _extension(phrase):
                continue
            self.names.setdefault(key, phrase)
            start, parts = "", _PARTS.findall(phrase)
            for part in parts:
                start += bare(part)
                self._starts.add(start)
            marks = sum(not char.isalnum() for char in phrase)
            self._longest = max(self._longest, len(parts) + 2 * marks)

    def _near(self, key):
        """The name closest to what was said, if it is close enough."""
        best, found, digits = self.LIKENESS, None, _digits(key)
        for other, name in self.names.items():
            longest = max(len(key), len(other))
            if (other[0] == key[0] and abs(len(key) - len(other)) <= (1 - best) * longest
                    and _digits(other) == digits):
                likeness = 1 - edits(key, other) / longest
                if likeness >= best:
                    best, found = likeness, name
        return found

    def _starts_like(self, key):
        """Whether a longer name starts about like this."""
        wrong, digits = max(1, int((1 - self.LIKENESS) * len(key))), _digits(key)
        return any(
            other[0] == key[0] and len(other) > len(key) and (other.startswith(key) or any(
                _digits(other[:end]) == digits and edits(key, other[:end]) <= wrong
                for end in range(len(key) - 1, len(key) + 2)))
            for other in self.names)

    def match(self, words):
        """``(number of words, name)`` of the name these words start with, or ``None``."""
        nearly = None
        for count in range(min(len(words), self._longest), 1, -1):
            last = words[count - 1]
            if bare(last) in _MARKS:
                continue
            said = _Said(words[:count])
            name = self.names.get(said.key)
            if name and said.may_be(name, last):
                return count, name
            if not nearly and len(said.key) >= self.MIN_CHARS and (said.marks or bare(last) in _EXTENSIONS):
                name = self._near(said.key)
                if name and said.may_be(name, last):
                    nearly = count, name
        return nearly

    def may_go_on(self, words):
        """Whether these words may be the start of a name, or of a longer one."""
        if len(words) >= self._longest:
            return False
        if bare(words[-1]) in _BEFORE_A_MARK:
            return self.may_go_on(words[:-1]) if words[1:] else any(name[0] in "/\\" for name in self.names.values())
        said = _Said(words)
        if not said.one_name:
            return False
        if said.marks:
            return self._starts_like(said.key) if said.key else any(
                name[0] in said.opening for name in self.names.values())
        if _ENDS_A_SENTENCE.search(words[-1]):
            return False
        # Or inside of a word: "read me dot md".
        if (said.key in self._starts or len(said.key) >= 4) and any(
                len(name) > len(said.key) and name.startswith(said.key) for name in self.names):
            return True
        # "pick two dot png" for pic2.png: one more word tells.
        return len(said.key) >= 4 and (len(words) == 1 or len(words) == 2 and said.key[-1].isdigit()) and any(
            start[0] == said.key[0] and abs(len(start) - len(said.key)) <= 1 and edits(start, said.key) <= 1
            for start in self._starts if len(start) >= 3)

    def dictating(self, words):
        """Whether the speaker is in the middle of a name, punctuation said and all."""
        return bool(_Said(words).marks) and self.may_go_on(words)


class DictationProcessor:
    """An ``OnlineProcessor`` whose committed words go through ``DictatedNames``.

    People stop to think in the middle of a path. A name that has started waits for the
    end of a short pause, and for ``release`` when nothing more is said.
    """

    _SHORT_PAUSE_SECONDS = 0.8
    # Without voice detection, no pause is announced: audio without a new word.
    _LONGEST_WAIT_SECONDS = 2.5

    def __init__(self, inner):
        self._inner = inner
        self._names = DictatedNames(())
        self._held = []  # Words, each a list of tokens.
        self._paused, self._end = False, 0.0
        self._heard = self._last_word = 0.0  # Stream times.

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def set_vocabulary(self, phrases):
        self._inner.set_vocabulary(phrases)
        self._names = DictatedNames(phrases)

    def _write(self, tokens, *, final=False, pause=False):
        names, sep, done = self._names, self._inner.asr.sep, []
        if tokens:
            self._last_word = self._heard
        go_on = names.dictating if pause else names.may_go_on
        for token in tokens or []:
            if sep or token.text[:1].isspace():
                self._held.append([token])
            elif self._held:
                self._held[-1].append(token)
            else:
                done.append(token)  # The rest of a word that is out already.
        while self._held:
            words = ["".join(token.text for token in word) for word in self._held]
            if not final and names.names and go_on(words):
                break
            count, name = names.names and names.match(words) or (1, None)
            tokens = [token for word in self._held[:count] for token in word]
            del self._held[:count]
            if name:
                opening = _OPENING.match(words[0])[0]
                text = opening + name + _CLOSING.search(words[count - 1].rstrip())[0]
                tokens = [replace(tokens[0], end=tokens[-1].end, text=text, spoken=None)]
            done.extend(tokens)
        return done

    @property
    def waiting(self):
        """Whether the speaker paused in the middle of what may be a name."""
        return self._paused and bool(self._held)

    def release(self):
        """Commit the words that wait, as the pause lasts."""
        return self._write([], final=True), self._end

    def insert_audio_chunk(self, audio, audio_stream_end_time):
        self._paused, self._heard = False, audio_stream_end_time
        self._inner.insert_audio_chunk(audio, audio_stream_end_time)

    def process_iter(self, is_last=False):
        tokens, end = self._inner.process_iter(is_last) if is_last else self._inner.process_iter()
        too_long = not tokens and self._heard - self._last_word > self._LONGEST_WAIT_SECONDS
        return self._write(tokens, final=is_last or too_long), end

    def start_silence(self):
        tokens, self._end = self._inner.start_silence()
        self._paused = True
        return self._write(tokens, pause=True), self._end

    def end_silence(self, silence_duration, offset):
        tokens = self._inner.end_silence(silence_duration, offset)
        return self._write(tokens, final=silence_duration > self._SHORT_PAUSE_SECONDS, pause=True)

    def new_speaker(self, change_speaker):
        tokens, end = self._inner.new_speaker(change_speaker)
        return self._write(tokens, final=True), end

    def flush_utterance(self):
        if self._paused and not self._inner.get_buffer().text.strip():
            return self.release()  # The pause already flushed the backend.
        flush = getattr(self._inner, "flush_utterance", None) or self._inner.start_silence
        tokens, end = flush()
        return self._write(tokens, final=True), end

    def flush_turn(self):
        flush = getattr(self._inner, "flush_turn", None)
        if flush is None or self._paused:
            return self.flush_utterance()
        tokens, end = flush()
        return self._write(tokens, final=True), end

    def finish(self):
        tokens, end = self._inner.finish()
        return self._write(tokens, final=True), end

    def get_buffer(self):
        buffer = self._inner.get_buffer()
        held = [token for word in self._held for token in word]
        if not held:
            return buffer
        sep = self._inner.asr.sep
        text = sep.join(token.text for token in held) + (sep + buffer.text if buffer.text else "")
        return Transcript(start=held[0].start, end=buffer.end or held[-1].end, text=text)
