"""Experimental adapter for TinyASR, Telegram's int4 streaming models.

TinyASR is a Rust library with a C API and no Python package, so it is loaded
with ctypes. Build it from https://github.com/dkaraush/tinyasr::

    cargo rustc --release --features c-api --crate-type cdylib

and point ``WLK_TINYASR_LIB`` at the resulting shared library. Model packs of 30
to 40 MB come from the Hugging Face repository on first use, one per language
group; ``WLK_TINYASR_MODELS`` names a directory of packs to use instead.

A TinyASR session publishes revisable words, then commits them at the pauses and
sentence ends it detects. It takes exactly one language and never guesses it.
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

from whisperlivekit.timed_objects import ASRToken, Transcript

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

    def __init__(self, lan="en"):
        library = os.environ.get("WLK_TINYASR_LIB")
        if not library:
            raise RuntimeError(
                "The tinyasr backend needs the TinyASR shared library. Build it with "
                "`cargo rustc --release --features c-api --crate-type cdylib` and set WLK_TINYASR_LIB to its path."
            )
        self.lib = _load_library(library)
        self.original_language = lan
        self.backend_choice = "tinyasr"
        self.tokenizer = None
        self._models = {}
        self._lock = threading.Lock()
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

    def new_session(self, language):
        error = ctypes.create_string_buffer(512)
        session = self.lib.tinyasr_session_new(
            self.models_for(language), language.encode(), None, 0, 0, error, len(error))
        if not session:
            raise RuntimeError(f"TinyASR could not start a session: {error.value.decode()}")
        return session


class TinyASROnlineProcessor:
    """One client stream, fed to a single TinyASR session.

    WLK's voice activity controller cuts the audio at every 100 ms pause. TinyASR
    decides by itself whether a pause ends the sentence, and loses the context of
    the sentence if its session ends there, so pauses reach it as silence.
    """

    SAMPLING_RATE = 16_000
    # Silence sent as soon as a pause starts, enough for the end-of-turn decision.
    _PAUSE_START_SECONDS = 0.5
    # An open sentence always ends after 1.6 s of silence; more would add nothing.
    _PAUSE_MAX_SECONDS = 2.0

    def __init__(self, asr):
        self.asr = asr
        self.language = (asr._session_language if getattr(asr, "_override_language", False)
                         else asr.original_language)
        asr.models_for(self.language)
        self.sep = ""
        self.end = 0.0
        self._pending = []
        self._session = None
        # (session time, seconds to add from there on) after each pause.
        self._offsets = [(0.0, 0.0)]
        self._sent = 0.0
        self._open = []

    def insert_audio_chunk(self, audio, audio_stream_end_time):
        audio = np.asarray(audio, dtype=np.float32)
        if not len(audio):
            return
        if self._session is None and not self._pending:
            self._offsets = [(0.0, max(0.0, audio_stream_end_time - len(audio) / self.SAMPLING_RATE))]
            self._sent = 0.0
        self._pending.append(audio)
        self.end = audio_stream_end_time

    def _tokens(self, words):
        tokens = []
        for word in words:
            start = self._stream_time(word["start"])
            tokens.append(ASRToken(
                start=start, end=max(start, self._stream_time(word["end"])),
                text=word["text"] if word.get("join") else f" {word['text']}",
                detected_language=self.language,
            ))
        return tokens

    def _apply(self, events):
        committed = []
        for event in json.loads(events or b"[]"):
            if event["type"] == "commit":
                committed += self._tokens(event["words"])
            elif event["type"] == "partial":
                self._open = self._tokens(event["open"] + event["tail"])
        return committed

    def process_iter(self, is_last=False):
        committed = []
        if self._pending:
            if self._session is None:
                self._session = self.asr.new_session(self.language)
            audio = np.ascontiguousarray(np.concatenate(self._pending))
            self._pending = []
            self._sent += len(audio) / self.SAMPLING_RATE
            committed = self._apply(self.asr.lib.tinyasr_session_push(
                self._session, audio.ctypes.data, len(audio)))
        if is_last and self._session is not None:
            committed += self._apply(self.asr.lib.tinyasr_session_finish(self._session))
            self._free()
            self._open = []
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
            return
        sent = max(self._PAUSE_START_SECONDS, min(silence_duration, self._PAUSE_MAX_SECONDS))
        self._pending.append(self._silence(sent - self._PAUSE_START_SECONDS))
        self._offsets.append((self._sent + sum(map(len, self._pending)) / self.SAMPLING_RATE,
                              self._offsets[-1][1] + silence_duration - sent))

    def _silence(self, seconds):
        return np.zeros(int(seconds * self.SAMPLING_RATE), dtype=np.float32)

    def _stream_time(self, session_time):
        """Session times skip the part of long pauses that was not sent."""
        offset = next(offset for start, offset in reversed(self._offsets) if session_time >= start)
        return min(session_time + offset, self.end)

    def get_buffer(self):
        return Transcript.from_tokens(self._open, sep="")

    def _free(self):
        if self._session is not None:
            self.asr.lib.tinyasr_session_free(self._session)
            self._session = None

    def __del__(self):
        if getattr(self, "_session", None) is not None:
            self._free()
