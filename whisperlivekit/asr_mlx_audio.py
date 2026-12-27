"""Every mlx-audio speech model behind one backend, described by a profile table.

``mlx_audio.stt.load`` returns a different family per repository: an RNNT
transducer whose encoder caches WLK drives symbol by symbol (nemotron), an
encoder-decoder re-decoded window by window under LocalAgreement (cohere), and
whatever else mlx-audio ships. What the pipeline needs to know about a family is
the same four things every time, so they are a table rather than a backend:

  ``streaming_shape``  ``rnnt`` (mid-stream symbols, WLK owns endpointing) or
                       ``windowed`` (the whole buffer re-decoded per call, and
                       LocalAgreement commits the agreed prefix)
  ``language_prompt``  how a WLK language becomes this model's prompt
  ``word_separator``   the separator a word carries, because the policy joins
                       tokens with ``sep=""`` and CJK must join with nothing
  ``timestamp_source`` where a token's time comes from, which fixes its
                       resolution: the encoder frame that emitted it, a
                       word-boundary head, or the segment

Plus what the family emits (``emits_provisionals``) and the extra keyword
arguments its ``generate()`` wants (``generate_kwargs``). No MLX import happens
at module load: the model is loaded on one thread (see ``_MLX_EXECUTOR``) and
every decode runs there too, because MLX graphs retain the stream IDs of the
thread that built them.

The two backends this one replaces are kept as names (``asr_capabilities``
holds that table): ``nemotron-mlx-asr`` and ``cohere-mlx`` select the same
backend and the same model through ``asr_model``.
"""
from __future__ import annotations

import logging
import sys
import unicodedata
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

from whisperlivekit.asr_capabilities import (
    COMMIT_TOKEN,
    COMMIT_WINDOW,
    MLX_AUDIO_BACKEND,
    TIMESTAMP_ENCODER_FRAME,
    TIMESTAMP_SEGMENT,
    TIMESTAMP_WORD_ALIGNMENT,
    AsrCapabilities,
)
from whisperlivekit.timed_objects import ASRToken, Transcript

logger = logging.getLogger(__name__)

# The default model: the transducer, which needs no LocalAgreement to commit and
# is the one mlx-audio model this project has measured. A run that names no model
# gets it (``WhisperLiveKitConfig.asr_model``).
DEFAULT_MLX_AUDIO_MODEL = "mlx-community/nemotron-3.5-asr-streaming-0.6b"

# The two streaming shapes.
RNNT = "rnnt"
WINDOWED = "windowed"

_SAMPLING_RATE = 16_000

# LocalAgreement re-transcribes the buffer from the VAD boundary, and a pause can
# leave a fragment behind. Below this the buffer cannot hold words to align, so
# there is nothing to decode.
_MIN_DECODE_SAMPLES = 400

# MLX graphs retain stream IDs owned by the thread that created them. Keep model
# loading and every decode on that same thread across sessions.
_MLX_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wlk-mlx-audio")

# ---------------------------------------------------------------------------
# Language prompts
# ---------------------------------------------------------------------------

_DEFAULT_LANGUAGE_TAGS = {
    "de": "de-DE", "en": "en-US", "es": "es-ES", "fr": "fr-FR",
    "it": "it-IT", "ja": "ja-JP", "ko": "ko-KR", "pt": "pt-PT", "zh": "zh-CN",
}

# The languages the Cohere decoder prompt has tokens for. There is one ``zh`` and
# no ``zh-Hant``/``zh-TW``: Mandarin comes back in Simplified characters, so the
# OpenCC step stays the thing that makes the display Traditional.
COHERE_LANGUAGES = (
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
)


def _nemotron_prompt(language, model):
    """The transducer's prompt key for a WLK language; ``None`` for auto.

    The prompt dictionary is keyed by region-tagged codes (``en-US``), so this is
    the profile that resolves a region-tagged request itself instead of letting a
    protocol adapter strip it.
    """
    if not language or str(language).casefold() == "auto":
        return None
    keys = {key.casefold(): key for key in model.prompt_dictionary}
    normalized = str(language).replace('_', '-').casefold()
    if normalized in keys:
        return keys[normalized]
    primary = normalized.split('-')[0]
    default = _DEFAULT_LANGUAGE_TAGS.get(primary, '').casefold()
    if default in keys:
        return keys[default]
    matches = [value for key, value in keys.items() if key.split('-')[0] == primary]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"ASR language {language!r} is not supported; available: "
        f"{', '.join(keys.values())}"
    )


def _resolve_language(language):
    """The Cohere prompt code for a WLK language; ``None`` for auto.

    ``zh-TW``/``zh-Hant`` normalize to ``zh`` — the prompt has one Mandarin token,
    and Traditional characters are the display step's job, not the model's.
    """
    if not language or str(language).strip().casefold() == "auto":
        return None
    primary = str(language).strip().replace("_", "-").casefold().split("-")[0]
    if primary in COHERE_LANGUAGES:
        return primary
    raise ValueError(
        f"Cohere Transcribe 2 does not support language {language!r}; available: "
        f"{', '.join(COHERE_LANGUAGES)} or auto"
    )


def _cohere_prompt(language, model):
    """Cohere's prompt language: a two-letter code, or ``None`` for auto."""
    return _resolve_language(language)


def _passthrough_prompt(language, model):
    """An undescribed family: hand the code over and let the model reject it."""
    if not language or str(language).strip().casefold() == "auto":
        return None
    return str(language).strip()


# ---------------------------------------------------------------------------
# Word separators
# ---------------------------------------------------------------------------

# The prompt's own no-space languages: a word separator would space every
# character of the transcript.
_NO_SPACE_LANGUAGES = ("ja", "zh")


def _decoder_carried(language, text):
    """The transducer's own ``▁`` symbol carries the separator, so add nothing.

    What that costs is the space-run collapsing in ``MlxAudioRnnOnlineProcessor``:
    the decoder emits a standalone space token and then a space-prefixed word, and
    joined verbatim that reads ``the.  We``.
    """
    return ""


def _is_cjk_majority(text):
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    cjk = sum(
        unicodedata.name(char, "").startswith(("CJK", "HIRAGANA", "KATAKANA"))
        for char in letters
    )
    return 2 * cjk > len(letters)


def _word_separator(language, text):
    """The separator each word carries, so ``sep=""`` does not glue words.

    LocalAgreement joins tokens with ``asr.sep``, which has to be ``""``: a
    Chinese or Japanese transcript must join with nothing. mlx-audio strips the
    space from the words it returns, so every other script's word has to carry
    its own — including the first word of a window, because a window that starts
    mid-utterance (after buffer trimming) would otherwise glue onto the text
    already committed.
    """
    if language in _NO_SPACE_LANGUAGES:
        return ""
    if language is None and _is_cjk_majority(text):
        return ""
    return " "


# ---------------------------------------------------------------------------
# generate() keyword arguments
# ---------------------------------------------------------------------------

def _nemotron_generate_kwargs(language):
    return {"language": language}


def _cohere_generate_kwargs(language):
    # The reference frontend's "clean" mode: no filler words or disfluencies.
    # "verbatim" keeps them, which is a transcript, not a caption.
    return {
        "language": language or "auto",
        "transcript_mode": "clean",
        "sample_rate": _SAMPLING_RATE,
        "word_timestamps": True,
    }


def _plain_generate_kwargs(language):
    return {}


# ---------------------------------------------------------------------------
# The profile table
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MlxAudioProfile:
    """One mlx-audio model family, as the pipeline needs to see it."""

    name: str
    streaming_shape: str
    language_prompt: Callable[[str | None, object], str | None]
    word_separator: Callable[[str | None, str], str]
    timestamp_source: str
    emits_provisionals: bool
    generate_kwargs: Callable[[str | None], dict]
    # The ``language_prompt`` builder resolves a region-tagged code (``en-GB``)
    # itself, so a protocol adapter must not strip the region first.
    resolves_language_region: bool = False
    # Imported before the weights load, when the family ships as a module of its
    # own that an older mlx-audio does not have.
    required_module: str = ""

    def capabilities(self) -> AsrCapabilities:
        """What this family declares to the config, the display and the stats."""
        return AsrCapabilities(
            emits_provisionals=self.emits_provisionals,
            has_word_timestamps=self.timestamp_source == TIMESTAMP_WORD_ALIGNMENT,
            commit_shape=(COMMIT_TOKEN if self.streaming_shape == RNNT
                          else COMMIT_WINDOW),
            resolves_language_region=self.resolves_language_region,
        )


NEMOTRON_PROFILE = MlxAudioProfile(
    name="nemotron",
    streaming_shape=RNNT,
    language_prompt=_nemotron_prompt,
    word_separator=_decoder_carried,
    # Token times are encoder emission times, not forced word alignments. They
    # exist while the utterance is open, which is what the RNNT loop reports.
    timestamp_source=TIMESTAMP_ENCODER_FRAME,
    # RNNT symbols are committed as they are emitted; there is no mutable tail,
    # so ``get_buffer()`` is always empty and no provisional ever arrives.
    emits_provisionals=False,
    generate_kwargs=_nemotron_generate_kwargs,
    resolves_language_region=True,
)

COHERE_PROFILE = MlxAudioProfile(
    name="cohere",
    streaming_shape=WINDOWED,
    language_prompt=_cohere_prompt,
    word_separator=_word_separator,
    # mlx-audio aligns a CTC head on encoder layer 8 and a word-boundary head
    # (Viterbi, ``alignment.py``) and returns one entry per word, so ``ts_words``
    # hands the policy words with real start and end times.
    timestamp_source=TIMESTAMP_WORD_ALIGNMENT,
    # The policy's own hypothesis buffer is the rolling tail: words decoded but
    # not yet agreed on are published as a provisional.
    emits_provisionals=True,
    generate_kwargs=_cohere_generate_kwargs,
    required_module="mlx_audio.stt.models.cohere_asr_v2",
)

GENERIC_PROFILE = MlxAudioProfile(
    name="generic",
    streaming_shape=WINDOWED,
    language_prompt=_passthrough_prompt,
    word_separator=_word_separator,
    # Whatever the family's segments say. No word-level claim is made, so the
    # declaration does not offer a word-accurate frontier.
    timestamp_source=TIMESTAMP_SEGMENT,
    emits_provisionals=True,
    generate_kwargs=_plain_generate_kwargs,
)

PROFILES: Mapping[str, MlxAudioProfile] = {
    profile.name: profile
    for profile in (NEMOTRON_PROFILE, COHERE_PROFILE, GENERIC_PROFILE)
}

# The repository-leaf marker that selects a family. The quant suffix varies per
# repository (``...-0.6b``, ``...-0.6b-8bit``) and a local path's last component
# is the same name, so the leaf is matched, not the whole id.
_FAMILY_MARKERS = (("nemotron", NEMOTRON_PROFILE), ("cohere", COHERE_PROFILE))


def profile_for(model_id) -> MlxAudioProfile:
    """The profile for a model id or local path; GENERIC_PROFILE if unknown.

    mlx-audio serves more families than this table describes. An unknown model
    gets the windowed shape, which is the only thing a ``generate()``-only model
    is guaranteed to support.
    """
    leaf = str(model_id or "").rstrip("/").split("/")[-1].replace("_", "-").casefold()
    for marker, profile in _FAMILY_MARKERS:
        if marker in leaf:
            return profile
    return GENERIC_PROFILE


# ---------------------------------------------------------------------------
# The shared model
# ---------------------------------------------------------------------------

class _Window:
    """One decode's segments and the language they were decoded in.

    The language rides the result because ``SessionASRProxy`` restores the shared
    ``original_language`` as soon as ``transcribe`` returns, so ``ts_words`` —
    which the LocalAgreement policy calls next — cannot read it back off the
    adapter without seeing another session's language.
    """

    __slots__ = ("segments", "language")

    def __init__(self, segments, language):
        self.segments = segments
        self.language = language


class MlxAudioASR:
    """One mlx-audio model, loaded once, decoded by its profile's shape.

    The RNNT shape is driven by ``MlxAudioRnnOnlineProcessor``. The windowed
    shape is the LocalAgreement contract — ``transcribe`` -> ``ts_words`` ->
    ``ASRToken``, plus ``segments_end_ts`` for sentence trimming — so the policy
    that commits for a windowed family is the generic one.
    """

    sep = ""
    backend_choice = MLX_AUDIO_BACKEND

    def __init__(self, lan="auto", model_id=DEFAULT_MLX_AUDIO_MODEL,
                 att_context=None, logfile=sys.stderr):
        self.logfile = logfile
        self.model_id = model_id
        self.profile = profile_for(model_id)
        self.capabilities = self.profile.capabilities()
        # The transducer's attention context, in 80 ms encoder frames. None takes the
        # model's own; the loaded model decides what it means (``_rnnt_context``).
        self.att_context = att_context
        _MLX_EXECUTOR.submit(self._load_model, lan).result()

    # ---- loading ----
    def _load_model(self, language):
        import mlx.core as mx
        from mlx_audio.stt import load

        profile = self.profile
        if profile.required_module:
            try:
                __import__(profile.required_module)
            except ImportError as exc:
                raise RuntimeError(
                    f"The {profile.name} profile needs mlx-audio >= 0.6.10, which "
                    f"ships {profile.required_module}; the installed mlx-audio does "
                    "not have it. Install the shared MLX dependencies with "
                    f"pip install 'whisperlivekit[nemotron-mlx-asr]'. Cause: {exc}"
                ) from exc
        self.model = load(self.model_id, strict=True)
        self.original_language = profile.language_prompt(language, self.model)
        if profile.streaming_shape == RNNT:
            self.att_context = _rnnt_context(self.model, self.att_context)
            # Compile the encoder before the first session needs it.
            self.model.generate(
                mx.zeros((8000,), dtype=mx.float32),
                att_context_size=self.att_context,
                **profile.generate_kwargs(self.original_language),
            )

    # ---- the windowed shape (LocalAgreement's contract) ----
    def transcribe(self, audio, init_prompt=""):
        """Transcribe the whole buffer; returns the window the policy projects.

        ``init_prompt`` has no counterpart in either windowed family's decoder
        prompt. It is also redundant here — the buffer is re-decoded in full on
        every call, so rolling words add nothing.
        """
        audio = np.asarray(audio, dtype=np.float32)
        # Normalized at decode time, not just at construction: a session's
        # language override arrives raw ('zh-tw'), and the prompt has one token
        # per language.
        language = self.profile.language_prompt(self.original_language, self.model)
        if len(audio) < _MIN_DECODE_SAMPLES:
            return _Window([], language)
        return _MLX_EXECUTOR.submit(
            self._transcribe_on_model_thread, audio, language
        ).result()

    def _transcribe_on_model_thread(self, audio, language):
        try:
            out = self.model.generate(
                audio, **self.profile.generate_kwargs(language)
            )
        except ValueError as exc:
            # The Viterbi word alignment has no feasible path for some windows —
            # a silence-only buffer does it every time. Such a window holds no
            # words to commit; it is not a session failure.
            logger.warning("%s: no word alignment for this window: %s",
                           self.profile.name, exc)
            return _Window([], language)
        return _Window(list(out.segments or []), language)

    def ts_words(self, window):
        """One token per word — the timestamp heads' own granularity."""
        tokens = []
        for segment in window.segments:
            text = (segment.get("text") or "").strip()
            separator = self.profile.word_separator(window.language, text)
            words = segment.get("words") or []
            if not words:
                # The aligner returned no words for a window that still decoded
                # text. Commit the segment once over its own span rather than
                # dropping what was said; there are no word times to report.
                if text:
                    tokens.append(ASRToken(segment["start"], segment["end"],
                                           separator + text,
                                           detected_language=window.language))
                continue
            for word in words:
                tokens.append(ASRToken(word["start"], word["end"],
                                       separator + word["word"],
                                       detected_language=window.language))
        return tokens

    def segments_end_ts(self, window):
        return [segment["end"] for segment in window.segments]


# ---------------------------------------------------------------------------
# The RNNT shape
# ---------------------------------------------------------------------------

def _rnnt_context(model, context):
    """The attention context to stream with, checked against what the model takes.

    Nemotron 3.5 caches its left context: ``[left, right]``. Unified re-encodes it
    at every step and names its chunk: ``[left, chunk, right]``.
    """
    names = ("left", "chunk", "right") if model.buffered else ("left", "right")
    context = list(context or ((70, 7, 7) if model.buffered else (56, 6)))
    if (len(context) != len(names) or any(value < 0 for value in context)
            or model.buffered and context[1] < 1):
        raise ValueError(
            f"This model needs an attention context of {len(names)} encoder frame "
            f"counts ({', '.join(names)}), got {context}"
        )
    return context


class _CachedEncoder:
    """The cache-aware encoder, with the interface of mlx-audio's buffered one."""

    def __init__(self, model, context, language):
        from mlx_audio.stt.models.nemotron_asr.audio import StreamingLogMelSpectrogram
        from mlx_audio.stt.models.nemotron_asr.streaming import ConformerStreamingState

        self._model = model
        self._language = language
        self._mel = StreamingLogMelSpectrogram(model.preprocessor_config)
        self._state = ConformerStreamingState(model.encoder, att_context_size=context)

    def push(self, audio, *, final=False):
        mel = self._mel.push(audio, final=final)
        chunks = [self._model.apply_prompt(encoded, self._language)
                  for encoded in self._state.push(mel, final=final)]
        self._state.materialize(*chunks)
        return chunks


def _open_encoder(model, context, language):
    if not model.buffered:
        return _CachedEncoder(model, context, language)
    from mlx_audio.stt.models.nemotron_asr.buffered import (
        BufferedContext,
        BufferedEncoderState,
    )
    return BufferedEncoderState(model, BufferedContext(*context), language)


class MlxAudioRnnOnlineProcessor:
    """Mid-stream RNNT commits: the encoder and decoder states survive between pushes.

    WLK's voice activity controller cuts the audio at every 100 ms pause. Starting
    the model over there costs it the context of the sentence, and with it the
    language: French resumes in English. So a pause reaches the model as silence,
    just enough for the words before it to come out. After a longer pause the model
    does start over: with the language detected automatically, it would miss the
    first sentence of a speaker who answers in another one.

    An utterance opens with the same silence. The controller cuts right at the first
    word, which the models otherwise miss or take for English.

    Token times are encoder emission times, not forced word alignments.
    """

    SAMPLING_RATE = _SAMPLING_RATE
    _NEW_UTTERANCE_SECONDS = 0.8

    def __init__(self, asr, logfile=None):
        self.asr = asr
        self.model = asr.model
        self.profile = asr.profile
        self.sep = ""
        language = (asr._session_language if getattr(asr, '_override_language', False)
                    else asr.original_language)
        self.language = self.profile.language_prompt(language, self.model)
        frame_samples = (self.model.encoder_config.subsampling_factor
                         * self.model.preprocessor_config.hop_length)
        self._frame_sec = frame_samples / self.SAMPLING_RATE
        # A chunk is encoded once its right context is there. The two extra frames
        # cover the cached encoder's chunk (right + 1) and the last mel window.
        pause_samples = (sum(asr.att_context[1:]) + 2) * frame_samples
        self._pause = np.zeros(pause_samples, dtype=np.float32)
        self._pending = []
        self._audio_end = 0.0
        self._last_text_ends_with_space = False
        self._reset()

    def _reset(self):
        self._encoder = None
        self._last_token = self.model.blank_id
        self._decoder_hidden = None
        self._detected_language = self.language
        self._frame_offset = 0
        self._sent_samples = 0
        # (stream time, session time) where the two part: the model hears a pause as
        # a fixed length of silence, whatever its duration in the session.
        self._anchors = deque()

    def insert_audio_chunk(self, audio, audio_stream_end_time):
        audio = np.asarray(audio, dtype=np.float32)
        if not len(audio):
            return
        start = max(0.0, audio_stream_end_time - len(audio) / self.SAMPLING_RATE)
        if not self._anchors:
            self._append(self._pause)
            self._anchors.append((0.0, start))
        sent = self._sent_samples / self.SAMPLING_RATE
        heard, heard_start = self._anchors[-1]
        if abs(heard_start + sent - heard - start) > 1e-3:
            self._anchors.append((sent, start))
        self._append(audio.copy())
        self._audio_end = audio_stream_end_time

    def _append(self, audio):
        self._pending.append(audio)
        self._sent_samples += len(audio)

    def _process(self, **boundary):
        return _MLX_EXECUTOR.submit(self._process_on_model_thread, **boundary).result()

    def _process_on_model_thread(self, *, pause=False, final=False):
        import mlx.core as mx

        if not self._pending and self._encoder is None:
            return [], self._audio_end
        if self._encoder is None:
            self._encoder = _open_encoder(self.model, self.asr.att_context, self.language)
        audio = np.concatenate(self._pending) if self._pending else np.empty(0, dtype=np.float32)
        self._pending.clear()
        tokens = []
        for encoded in self._encoder.push(mx.array(audio), final=final):
            tokens.extend(self._decode_chunk(encoded))
        mx.eval(*(self._decoder_hidden or ()))
        # The flag describes the last text handed to the caller, so a call that
        # returns nothing keeps the value the previous call left.
        carried_ends_with_space = self._last_text_ends_with_space
        tokens = self._collapse_space_runs(tokens)
        if pause or final:
            # The model closes an utterance with a standalone '▁' token and opens the
            # next one with a space-prefixed first word. Both encode the same
            # separator, so joining the committed pieces reads 'test.  We'. Keep the
            # next utterance's space and drop this trailing one.
            while tokens and not tokens[-1].text.strip():
                tokens.pop()
            if tokens:
                tokens[-1].text = tokens[-1].text.rstrip()
                # The returned line no longer ends in a space; the next utterance's
                # leading space supplies the separator.
                self._last_text_ends_with_space = False
            else:
                # Trailing silence, or only the closing space token that was just
                # popped: nothing is returned, so the caller's last line is unchanged.
                self._last_text_ends_with_space = carried_ends_with_space
        if final:
            self._reset()
        return tokens, self._audio_end

    def _session_span(self, frame):
        """When a frame was heard. Frames come in order, so passed anchors go."""
        stream_time = frame * self._frame_sec
        while len(self._anchors) > 1 and self._anchors[1][0] <= stream_time:
            self._anchors.popleft()
        heard, start = self._anchors[0]
        # A frame of the silence sent for a pause belongs before the next speech.
        limit = self._anchors[1][1] if len(self._anchors) > 1 else self._audio_end
        start = min(start + stream_time - heard, limit)
        return start, min(start + self._frame_sec, limit)

    def _collapse_space_runs(self, tokens):
        # The decoder emits a standalone space token and then a space-prefixed word
        # whenever a word starts after a token boundary -- at an utterance start, but
        # also mid-utterance and across decode batches. Joined verbatim that reads
        # 'the.  We'. Collapse each run to exactly one space: the space separates the
        # two words, so dropping all of it would glue them into 'the.We'.
        kept = []
        for token in tokens:
            text = token.text
            if self._last_text_ends_with_space and text.startswith(' '):
                text = text.lstrip(' ')
                token.text = text
            if not text:
                continue
            self._last_text_ends_with_space = text.endswith(' ')
            kept.append(token)
        return kept

    def _decode_chunk(self, prompted):
        # The greedy recurrence follows mlx-audio's Model._decode_prompted_chunks;
        # only its state lifetime and WLK token conversion differ.
        import mlx.core as mx
        from mlx_audio.stt.models.nemotron_asr import tokenizer

        model = self.model
        frame, symbols = 0, 0
        tokens = []
        while frame < prompted.shape[1]:
            feature = prompted[:, frame:frame+1]
            current = (mx.array([[self._last_token]], dtype=mx.int32)
                       if self._last_token != model.blank_id else None)
            decoded, (h, c) = model.decoder(current, self._decoder_hidden)
            predicted = int(mx.argmax(model.joint(feature, decoded.astype(feature.dtype))))
            if predicted != model.blank_id:
                self._last_token = predicted
                self._decoder_hidden = (h.astype(feature.dtype), c.astype(feature.dtype))
                detected = tokenizer.detected_language([predicted], model.vocabulary)
                if detected:
                    self._detected_language = detected
                if not tokenizer.is_special_token(predicted, model.vocabulary):
                    text = tokenizer.decode([predicted], model.vocabulary)
                    if text:
                        start, end = self._session_span(self._frame_offset + frame)
                        # What the profile's separator rule adds to the symbol;
                        # the transducer carries its own space, so this is "".
                        text = self.profile.word_separator(self._detected_language, text) + text
                        tokens.append(ASRToken(start=start, end=end,
                                               text=text,
                                               detected_language=self._detected_language))
                symbols += 1
                if model.max_symbols is not None and symbols >= model.max_symbols:
                    frame += 1
                    symbols = 0
            else:
                frame += 1
                symbols = 0
        self._frame_offset += prompted.shape[1]
        return tokens

    def process_iter(self, is_last=False):
        return self._process(final=is_last)

    def finish(self):
        return self._process(final=True)

    def start_silence(self):
        if self._encoder is None and not self._pending:
            return [], self._audio_end
        self._append(self._pause)
        return self._process(pause=True)

    def new_speaker(self, *args, **kwargs):
        return self.finish()

    def end_silence(self, silence_duration, offset):
        late = self.finish()[0] if silence_duration > self._NEW_UTTERANCE_SECONDS else []
        self._audio_end += silence_duration
        return late  # Symbols that came out in the silence belong before the pause.

    def get_buffer(self):
        # RNNT symbols are committed as they are emitted; there is no mutable tail.
        return Transcript(start=self._audio_end, end=self._audio_end, text='')
