"""Experimental adapter for TinyASR, Telegram's int4 streaming models.

TinyASR is a Rust library with a C API and no Python package, so it is loaded
with ctypes. Build it from https://github.com/dkaraush/tinyasr::

    cargo rustc --release --features c-api --crate-type cdylib

and point ``WLK_TINYASR_LIB`` at the resulting shared library. Model packs of 30
to 40 MB come from the Hugging Face repository on first use, one per language
group; ``WLK_TINYASR_MODELS`` names a directory of packs to use instead.

A TinyASR session decodes the open sentence again every 0.32 s and freezes it only
when it ends, often ten seconds after its first words. The adapter commits earlier,
with the rule AlignAtt applies to cross-attention: a transducer has none, but it
gives the frame that emitted each word, and a word is committed once the audio
extends far enough past that frame. TinyASR takes exactly one language and never
guesses it. With ``auto``, TinyLID, a 4 MB model of the same library, listens to the
start of each utterance and picks it.
"""
from __future__ import annotations

import ctypes
import gzip
import json
import os
import shutil
import threading
from pathlib import Path

import numpy as np

from whisperlivekit.metrics import normalize_text
from whisperlivekit.timed_objects import ASRToken, Transcript
from whisperlivekit.vocabulary import Vocabulary

TINYASR_REPO = "TelegramMessenger/TinyASR"
TINYASR_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"

# The C API this adapter was written against (tinyasr_version()).
_API_VERSION = 10

_PACKS = (
    "en-ru-uk", "am", "ar", "be", "bg-sr-hr-bs-sl-mk", "bn", "el", "en-es-it-pt", "fa", "fr-de",
    "gu-bn-pa-si-or-as", "he", "hi-mr-ur", "hu-fi-et", "id-ms", "ja", "ka-hy", "kk-ky", "ko", "ku",
    "lt-lv", "mn", "my", "nl-sv-no-da-is-af", "pl-cs-sk", "ro-sq", "ta-te-kn-ml", "tg", "th-lo",
    "tk", "tr-az", "tt-ba", "uz", "vi", "yue", "zh", "en-km",
)

_END_MARKS = ".!?…。！？।؟"

# The first pack that names a language serves it.
TINYASR_PACKS = {}
for _pack in _PACKS:
    for _language in _pack.split("-"):
        TINYASR_PACKS.setdefault(_language, _pack)


def _load_library(path):
    lib = ctypes.CDLL(path)
    pointer, text, size, uint = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32
    for name, result, arguments in (
        ("tinyasr_version", uint, []),
        ("tinyasr_load_file", pointer, [text, text, text, size]),
        ("tinyasr_session_new", pointer, [pointer, text, pointer, uint, ctypes.c_int, text, size]),
        ("tinyasr_session_push", text, [pointer, pointer, size]),
        ("tinyasr_session_finish", text, [pointer]),
        ("tinyasr_session_free", None, [pointer]),
        ("tinyasr_session_set_context", None, [pointer, text, text, text, ctypes.c_float]),
        ("tinylid_load", pointer, [text, size]),
        ("tinylid_set_vad", ctypes.c_int32, [pointer, text, size]),
        ("tinylid_detect", ctypes.c_int32, [pointer, pointer, size, text, text, size, pointer]),
    ):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    if lib.tinyasr_version() != _API_VERSION:
        raise RuntimeError(f"TinyASR API version {lib.tinyasr_version()} is not supported, expected {_API_VERSION}.")
    return lib


def _unpacked(name):
    """Path of an uncompressed model file, downloading and unpacking it once."""
    local = os.environ.get("WLK_TINYASR_MODELS")
    if local:
        path = Path(local).expanduser() / name
        if not path.is_file():
            raise FileNotFoundError(f"TinyASR model file not found: {path}")
        return path
    path = Path.home() / ".cache/whisperlivekit/tinyasr" / TINYASR_REVISION[:12] / name
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        archive = hf_hub_download(TINYASR_REPO, f"models/{name}.gz", revision=TINYASR_REVISION)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
        with gzip.open(archive, "rb") as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        partial.replace(path)
    return path


class TinyASR:
    """The shared library and the language packs loaded so far."""

    sep = ""
    # Bonus per symbol of a listed word, from the development split of Contextual Earnings-22.
    vocabulary_score = 2.5

    def __init__(self, lan="en", commit_margin=1.5):
        library = os.environ.get("WLK_TINYASR_LIB")
        if not library:
            raise RuntimeError(
                "The tinyasr backend needs the TinyASR shared library. Build it with "
                "`cargo rustc --release --features c-api --crate-type cdylib` and set WLK_TINYASR_LIB to its path."
            )
        self.lib = _load_library(library)
        self.original_language = lan
        self.commit_margin = commit_margin
        self.backend_choice = "tinyasr"
        self.tokenizer = None
        self._models = {}
        self._languages = None
        self._lock = threading.Lock()
        if lan == "auto":
            self.language_of(np.zeros(16_000, dtype=np.float32))
        else:
            self.models_for(lan)

    def models_for(self, language):
        """Loaded models for a language. They stay loaded: sessions share them."""
        pack = TINYASR_PACKS.get(language)
        if pack is None:
            raise ValueError(
                f"TinyASR needs one explicit language, not {language!r}. "
                f"Use one of: {', '.join(sorted(TINYASR_PACKS))}."
            )
        with self._lock:
            if pack not in self._models:
                error = ctypes.create_string_buffer(512)
                models = self.lib.tinyasr_load_file(
                    os.fsencode(_unpacked(f"{pack}.tzf")), os.fsencode(_unpacked("silero_vad.onnx")),
                    error, len(error),
                )
                if not models:
                    raise RuntimeError(f"TinyASR could not load {pack}: {error.value.decode()}")
                self._models[pack] = models
            return self._models[pack]

    def language_of(self, audio):
        """``(language, probability)`` of the speech in it; ``(None, 0.0)`` without speech."""
        with self._lock:
            if self._languages is None:
                model, voice = (_unpacked(name).read_bytes() for name in ("tinylid.bin", "silero_vad.onnx"))
                self._languages = self.lib.tinylid_load(model, len(model))
                if not self._languages or self.lib.tinylid_set_vad(self._languages, voice, len(voice)):
                    raise RuntimeError("TinyASR could not load its language detector.")
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        language, probability = ctypes.create_string_buffer(32), ctypes.c_float()
        found = self.lib.tinylid_detect(
            self._languages, audio.ctypes.data, len(audio), ",".join(TINYASR_PACKS).encode(),
            language, len(language), ctypes.byref(probability))
        return (language.value.decode(), probability.value) if found == 1 else (None, 0.0)

    def new_session(self, language):
        error = ctypes.create_string_buffer(512)
        session = self.lib.tinyasr_session_new(
            self.models_for(language), language.encode(), None, 0, 0, error, len(error))
        if not session:
            raise RuntimeError(f"TinyASR could not start a session: {error.value.decode()}")
        return session


def _covered(committed, words):
    """Number of leading ``words`` that the committed ones stand for.

    A new decode can reword, split or merge what was committed: align on the edit
    distance, and settle ties with the last committed word, then with its time.
    """
    if not committed:
        return 0
    texts = [normalize_text(word["text"]) for word in words]
    row = list(range(len(texts) + 1))
    for i, done in enumerate(committed, 1):
        done_text, previous, row = normalize_text(done["text"]), row, [i]
        for j, text in enumerate(texts, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (done_text != text)))
    ends = [0.0] + [word["end"] for word in words]
    return min(range(len(row)), key=lambda j: (
        row[j], j == 0 or texts[j - 1] != done_text, abs(ends[j] - committed[-1]["end"])))


class TinyASROnlineProcessor:
    """One client stream, fed to a single TinyASR session.

    WLK's voice activity controller cuts the audio at every 100 ms pause. TinyASR
    decides by itself whether a pause ends the sentence, and loses the context of
    the sentence if its session ends there, so pauses reach it as silence.
    """

    SAMPLING_RATE = 16_000
    exact_buffer = True
    # Silence sent as soon as a pause starts, enough for the end-of-turn decision.
    _PAUSE_START_SECONDS = 0.5
    # An open sentence always ends after 3 s of silence; more would add nothing.
    _PAUSE_MAX_SECONDS = 3.2

    def __init__(self, asr, language):
        self.asr = asr
        self.language = language
        asr.models_for(self.language)
        self.sep = ""
        self.end = 0.0
        self._last_end = 0.0
        self._pending = []
        self._session = None
        self._vocabulary, self._applied = Vocabulary(), None
        self._start(0.0)

    def set_vocabulary(self, phrases):
        """Replace the phrases to expect, from the next decode of the open sentence on."""
        self._vocabulary = Vocabulary(phrases)

    def _apply_vocabulary(self):
        """TinyASR takes free text, and keeps the 32 rarest words and pairs of words.

        That is few for a page. But the open sentence is decoded again and again, so the
        phrases that look like its words go first, in the field that weighs the most.
        """
        vocabulary = self._vocabulary
        words = [word["text"] for word in self._words + self._tail]
        likely = "\n".join(vocabulary.index.likely(words)) if vocabulary else ""
        if self._applied != (vocabulary.phrases, likely):
            self._applied = vocabulary.phrases, likely
            self.asr.lib.tinyasr_session_set_context(
                self._session, likely.encode() or None, "\n".join(vocabulary.phrases).encode() or None, None,
                self.asr.vocabulary_score)

    def _start(self, offset):
        # (session time, seconds to add from there on) after each pause.
        self._offsets = [(0.0, offset)]
        self._sent = 0.0
        # The open sentence as decoded last, the stream's guess after it, and the
        # words of that sentence already committed. All in session time.
        self._words, self._tail, self._early = [], [], []

    def insert_audio_chunk(self, audio, audio_stream_end_time):
        audio = np.asarray(audio, dtype=np.float32)
        if not len(audio):
            return
        if self._session is None and not self._pending:
            self._start(max(0.0, audio_stream_end_time - len(audio) / self.SAMPLING_RATE))
        self._pending.append(audio)
        self.end = audio_stream_end_time

    def _tokens(self, words):
        tokens = []
        for word in words:
            # A new decode moves words by a few frames: keep the stream in order.
            start = max(self._stream_time(word["start"]), self._last_end)
            tokens.append(ASRToken(
                start=start, end=max(start, self._stream_time(word["end"])),
                text=word["text"] if word.get("join") else f" {word['text']}",
                detected_language=self.language,
            ))
        return tokens

    def _apply(self, events):
        words = []
        for event in json.loads(events or b"[]"):
            if event["type"] == "commit" and event["words"]:
                words += self._rest_of(event["words"])
                self._words, self._tail = [], []
            elif event["type"] == "partial":
                self._words, self._tail = event["open"], event["tail"]
        words += self._settled()
        tokens = self._tokens(words)
        if tokens:
            self._last_end = tokens[-1].end
        return tokens

    def _settled(self):
        """Words of the open sentence that the audio now extends far enough past."""
        ready = 0
        while ready < len(self._words) and self._sent - self._words[ready]["end"] >= self.asr.commit_margin:
            ready += 1
        covered = _covered(self._early, self._words)
        words = self._words[covered:ready]
        if not words:
            return []
        if ready == len(self._words):
            # Whether the sentence stops here is not decided yet.
            words = words[:-1] + [{**words[-1], "text": words[-1]["text"].rstrip(_END_MARKS)}]
        # It is once other words follow.
        mark = self._missing_mark(self._early[-1], self._words[covered - 1]) if covered else []
        if mark:
            self._early[-1] = {**self._early[-1], "text": self._early[-1]["text"] + mark[0]["text"]}
        self._early = self._early + words
        return mark + words

    @staticmethod
    def _missing_mark(committed, word):
        """The end mark of a word that was committed without it, as a word to join to it."""
        mark = word["text"][len(word["text"].rstrip(_END_MARKS)):]
        if not mark or committed["text"][-1] in _END_MARKS:
            return []
        return [{**word, "start": word["end"], "text": mark, "join": True}]

    def _rest_of(self, sentence):
        """What a finished sentence adds to its words committed early."""
        end = sentence[-1]["end"] + 0.1
        done = [word for word in self._early if (word["start"] + word["end"]) / 2 <= end]
        self._early = self._early[len(done):]
        covered = _covered(done, sentence)
        rest = sentence[covered:]
        # Words of the next sentence can be out already: the mark would follow them.
        if covered and not self._early:
            rest = self._missing_mark(done[-1], sentence[covered - 1]) + rest
        return rest

    def process_iter(self, is_last=False):
        committed = []
        if self._pending:
            if self._session is None:
                self._session = self.asr.new_session(self.language)
                self._applied = (), ""
            self._apply_vocabulary()
            audio = np.ascontiguousarray(np.concatenate(self._pending))
            self._pending = []
            self._sent += len(audio) / self.SAMPLING_RATE
            committed = self._apply(self.asr.lib.tinyasr_session_push(
                self._session, audio.ctypes.data, len(audio)))
        if is_last and self._session is not None:
            committed += self._apply(self.asr.lib.tinyasr_session_finish(self._session))
            self._free()
            self._start(0.0)
        return committed, self.end

    def finish(self):
        return self.process_iter(is_last=True)

    def start_silence(self):
        if self._session is None and not self._pending:
            return [], self.end
        self._pending.append(self._silence(self._PAUSE_START_SECONDS))
        return self.process_iter()

    def new_speaker(self, change_speaker):
        return self.finish()

    def end_silence(self, silence_duration, offset):
        self.end += silence_duration
        if self._session is None:
            return []
        sent = max(self._PAUSE_START_SECONDS, min(silence_duration, self._PAUSE_MAX_SECONDS))
        self._pending.append(self._silence(sent - self._PAUSE_START_SECONDS))
        self._offsets.append((self._sent + sum(map(len, self._pending)) / self.SAMPLING_RATE,
                              self._offsets[-1][1] + silence_duration - sent))
        # Returned here, the words that the pause settled are placed before it.
        return self.process_iter()[0]

    def _silence(self, seconds):
        return np.zeros(int(seconds * self.SAMPLING_RATE), dtype=np.float32)

    def _stream_time(self, session_time):
        """Session times skip the part of long pauses that was not sent."""
        offset = next(offset for start, offset in reversed(self._offsets) if session_time >= start)
        return min(session_time + offset, self.end)

    def get_buffer(self):
        open_words = self._words[_covered(self._early, self._words):]
        return Transcript.from_tokens(self._tokens(open_words + self._tail), sep="")

    def _free(self):
        if self._session is not None:
            self.asr.lib.tinyasr_session_free(self._session)
            self._session = None

    def __del__(self):
        if getattr(self, "_session", None) is not None:
            self._free()


class TinyASRAutoProcessor:
    """One client stream whose language is not known, and can change after a pause.

    An utterance opens with a doubt. TinyLID is right 97 to 100 times in 100 when it says
    it is sure, which takes 1 to 5 s of speech, and 85 times when it finds a language
    likely. So a likely language is decoded and shown, and its words are committed once it
    is sure. If another one wins, its session hears the utterance again from the start.

    At a pause, or after a few seconds, the best guess has to do. Its words are committed,
    and a language that turns out to be sure takes over after the last of them.
    """

    SAMPLING_RATE = TinyASROnlineProcessor.SAMPLING_RATE
    exact_buffer = True
    _SURE, _LIKELY = 0.8, 0.5
    # How often to ask, how long after a first answer to take the best guess, and how
    # much speech to ask about.
    _STEP_SECONDS, _LONGEST_DOUBT_SECONDS, _LONGEST_SPEECH_SECONDS = 0.5, 4.0, 15.0
    _NEW_UTTERANCE_SECONDS = 0.8
    _SILENCE_KEPT_SECONDS = 5.0

    def __init__(self, asr):
        self.asr = asr
        self.sep = ""
        self.end = 0.0
        self._session = None  # The ``TinyASROnlineProcessor`` of the current language.
        self._to_change = self._LIKELY  # How probable another language must be.
        self._phrases = ()
        self._doubt()

    def _doubt(self):
        self._asking = self._withholding = True
        self._heard, self._withheld = [], []  # The utterance so far: calls to play again, and words.
        self._asked, self._answered, self._committed_end = 0.0, None, 0.0

    @property
    def language(self):
        return self._session and self._session.language

    def set_vocabulary(self, phrases):
        self._phrases = phrases
        if self._session:
            self._session.set_vocabulary(phrases)

    def _hear_again(self, language):
        """Decode what is not committed yet in another language, and return its words."""
        self._session, words = TinyASROnlineProcessor(self.asr, language), []
        self._session.set_vocabulary(self._phrases)
        for call, arguments in self._heard:
            if call == "insert_audio_chunk":
                audio, end = arguments
                new = round((end - self._committed_end) * self.SAMPLING_RATE)
                arguments = audio[max(0, len(audio) - max(0, new)):], end
            result = getattr(self._session, call)(*arguments)
            if call == "start_silence":
                words += result[0]
            elif call == "end_silence":
                words += result
        return words + self._session.process_iter()[0]

    def _ask(self, every_step):
        """``(language, probability)`` of the utterance so far, or ``None`` if it is too soon."""
        audio = [arguments[0] for call, arguments in self._heard if call == "insert_audio_chunk"]
        seconds = sum(map(len, audio)) / self.SAMPLING_RATE
        if not audio or every_step and seconds < self._asked + self._STEP_SECONDS:
            return None
        self._asked = seconds
        return self.asr.language_of(np.concatenate(audio))

    def _settle(self, enough):
        """The withheld words, if the language is ``enough`` probable to commit them."""
        answer = self._ask(every_step=enough == self._SURE)
        if not answer:
            return []
        language, probability = answer
        if not language and not self._withheld:
            self._forget_silence()
        if language and self._answered is None:
            self._answered = self._asked
        to_change = self._to_change
        if self._answered is not None and self._asked >= self._answered + self._LONGEST_DOUBT_SECONDS:
            enough = 0.0
            if to_change < self._SURE:
                to_change = 0.0  # A guess on this much speech is better than the first one.
        settled = probability >= enough
        if self._session:
            another = settled and probability >= to_change
        else:
            another = probability >= self._LIKELY or enough < self._SURE
        if another and language and language != self.language:
            self._withheld = self._hear_again(language)
        if not settled or not self._session or enough and not self._withheld and probability < self._SURE:
            return []
        words, self._withheld, self._withholding = self._withheld, [], False
        self._decide(probability)
        return self._went_out(words)

    def _decide(self, probability):
        """A sure language ends the questions. People rarely change it."""
        if probability >= self._SURE or self._asked >= self._LONGEST_SPEECH_SECONDS:
            self._asking, self._heard = False, []
        if probability >= self._SURE:
            self._to_change = self._SURE

    def _correct(self, words):
        """Words in a language that was only the best guess: another one can take over."""
        self._went_out(words)
        answer = self._ask(every_step=True)
        if answer:
            language, probability = answer
            if probability >= self._SURE and language != self.language:
                words = words + self._hear_again(language)
            self._decide(probability)
        return words

    def _went_out(self, words):
        if words:
            self._committed_end = words[-1].end
        return words

    def _forget_silence(self):
        """Without voice detection, silence lasts: keep the end, where a word may be starting."""
        while self._heard:
            call, arguments = self._heard[0]
            seconds = len(arguments[0]) / self.SAMPLING_RATE if call == "insert_audio_chunk" else 0.0
            if self._asked - seconds < self._SILENCE_KEPT_SECONDS:
                break
            self._heard.pop(0)
            self._asked -= seconds

    def _call(self, call, *arguments):
        """Pass a call on, and keep it while the language is in question."""
        if self._asking:
            self._heard.append((call, arguments))
        return getattr(self._session, call)(*arguments) if self._session else None

    def _commit(self, words, enough=_SURE):
        if self._withholding:
            self._withheld += words
            return self._settle(enough)
        return self._correct(words) if self._asking else words

    def insert_audio_chunk(self, audio, audio_stream_end_time):
        self._call("insert_audio_chunk", np.array(audio, dtype=np.float32), audio_stream_end_time)
        self.end = audio_stream_end_time

    def process_iter(self, is_last=False):
        words = self._session.process_iter()[0] if self._session else []
        words = self._commit(words, 0.0 if is_last else self._SURE)
        if is_last and self._session:
            words += self._session.finish()[0]
        return words, self.end

    def finish(self):
        words = self.process_iter(is_last=True)
        self._doubt()
        return words

    def start_silence(self, enough=_LIKELY):
        """A pause can be the end: a likely language is enough. Words in an unlikely one
        stay provisional until the speaker goes on, or for good after a longer pause."""
        started = self._call("start_silence")
        return self._commit(started[0] if started else [], enough), self.end

    def flush_utterance(self):
        return self.start_silence(enough=0.0)

    def new_speaker(self, change_speaker):
        return self.finish()

    def end_silence(self, silence_duration, offset):
        over = silence_duration > self._NEW_UTTERANCE_SECONDS
        words = self._commit(self._call("end_silence", silence_duration, offset) or [],
                             0.0 if over else self._SURE)
        self.end += silence_duration
        if over and self._session:
            words += self._session.finish()[0]
            self._doubt()
        return words

    def get_buffer(self):
        if not self._session:
            return Transcript(start=self.end, end=self.end, text="")
        buffer = self._session.get_buffer()
        if self._withheld:
            buffer.text = "".join(token.text for token in self._withheld) + buffer.text
            buffer.start = self._withheld[0].start
        return buffer


def tinyasr_session(asr):
    """The session processor for the language that a client, or else the server, asks for."""
    language = (asr._session_language if getattr(asr, "_override_language", False)
                else asr.original_language)
    if language in (None, "auto"):
        return TinyASRAutoProcessor(asr)
    return TinyASROnlineProcessor(asr, language)
