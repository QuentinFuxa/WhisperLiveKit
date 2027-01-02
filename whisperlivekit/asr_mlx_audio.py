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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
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
from whisperlivekit.timed_objects import ASRToken
from whisperlivekit.transducer import (
    BufferedEncoder,
    Transducer,
    checked_context,
    phrase_pieces,
    prompt_key,
)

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
    return prompt_key(language, model.prompt_dictionary)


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

    What that costs is the space-run collapsing in ``RnntOnlineProcessor``:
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
    # ``generate`` refuses a NumPy array.
    takes_mlx_audio: bool = False

    def capabilities(self) -> AsrCapabilities:
        """What this family declares to the config, the display and the stats."""
        return AsrCapabilities(
            emits_provisionals=self.emits_provisionals,
            has_word_timestamps=self.timestamp_source == TIMESTAMP_WORD_ALIGNMENT,
            commit_shape=(COMMIT_TOKEN if self.streaming_shape == RNNT
                          else COMMIT_WINDOW),
            resolves_language_region=self.resolves_language_region,
            takes_vocabulary=self.streaming_shape == RNNT,
        )


NEMOTRON_PROFILE = MlxAudioProfile(
    name="nemotron",
    streaming_shape=RNNT,
    language_prompt=_nemotron_prompt,
    word_separator=_decoder_carried,
    # Token times are encoder emission times, not forced word alignments. They
    # exist while the utterance is open, which is what the RNNT loop reports.
    timestamp_source=TIMESTAMP_ENCODER_FRAME,
    # RNNT symbols are committed as they are emitted: no provisional ever arrives.
    emits_provisionals=False,
    generate_kwargs=_nemotron_generate_kwargs,
    resolves_language_region=True,
)

# Its encoder hears past each chunk, and those words are shown before they are final.
UNIFIED_PROFILE = replace(NEMOTRON_PROFILE, name="nemotron-unified", emits_provisionals=True)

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

# NVIDIA's offline transducer, 25 European languages. It finds the language by itself and
# cannot be told. Its symbols come with the encoder frame that wrote them.
PARAKEET_PROFILE = MlxAudioProfile(
    name="parakeet",
    streaming_shape=WINDOWED,
    language_prompt=_passthrough_prompt,
    word_separator=_word_separator,
    timestamp_source=TIMESTAMP_ENCODER_FRAME,
    emits_provisionals=True,
    generate_kwargs=_plain_generate_kwargs,
    takes_mlx_audio=True,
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
    for profile in (NEMOTRON_PROFILE, UNIFIED_PROFILE, COHERE_PROFILE, PARAKEET_PROFILE, GENERIC_PROFILE)
}

# The repository-leaf marker that selects a family. The quant suffix varies per
# repository (``...-0.6b``, ``...-0.6b-8bit``) and a local path's last component
# is the same name, so the leaf is matched, not the whole id.
_FAMILY_MARKERS = (("unified-asr", UNIFIED_PROFILE), ("nemotron", NEMOTRON_PROFILE),
                   ("cohere", COHERE_PROFILE), ("parakeet", PARAKEET_PROFILE))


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

def _segments(result):
    """The segments of a result, each with its words when the family times them."""
    if getattr(result, "segments", None):
        return list(result.segments)
    segments = []
    for sentence in getattr(result, "sentences", None) or []:
        words = []
        for token in sentence.tokens:
            if token.text[:1].isspace() or not words:
                words.append({"word": token.text.strip(), "start": token.start, "end": token.end})
            else:
                words[-1].update(word=words[-1]["word"] + token.text.rstrip(), end=token.end)
        words = [word for word in words if word["word"]]
        if words:
            segments.append({"text": sentence.text, "start": words[0]["start"], "end": words[-1]["end"],
                             "words": words})
    return segments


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

    The RNNT shape is driven by ``transducer.RnntOnlineProcessor``. The windowed
    shape is the LocalAgreement contract — ``transcribe`` -> ``ts_words`` ->
    ``ASRToken``, plus ``segments_end_ts`` for sentence trimming — so the policy
    that commits for a windowed family is the generic one.
    """

    sep = ""
    backend_choice = MLX_AUDIO_BACKEND
    executor = _MLX_EXECUTOR

    def __init__(self, lan="auto", model_id=DEFAULT_MLX_AUDIO_MODEL,
                 att_context=None, logfile=sys.stderr):
        self.logfile = logfile
        self.model_id = model_id
        self.profile = profile_for(model_id)
        self.capabilities = self.profile.capabilities()
        # The transducer's attention context, in 80 ms encoder frames. None takes the
        # model's own; the loaded model decides what it means (``_rnnt_context``).
        self.att_context = att_context
        self._pieces = self._sentencepiece = None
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
            self.frame_samples = _frame_samples(self.model)
            self.transducer = _transducer(self.model)
            # Compile the encoder before the first session needs it.
            self.model.generate(
                mx.zeros((8000,), dtype=mx.float32),
                att_context_size=self.att_context,
                **profile.generate_kwargs(self.original_language),
            )

    # ---- what a transducer session needs ----
    def language_prompt(self, language):
        return self.profile.language_prompt(language, self.model)

    def open_encoder(self, language):
        return _open_encoder(self.model, self.att_context, language)

    def pieces(self):
        if self._pieces is None:
            self._pieces = phrase_pieces(self.transducer)
        return self._pieces

    def encode_text(self, text):
        """The pieces the model was trained to write a text with."""
        if self._sentencepiece is None:
            import sentencepiece

            self._sentencepiece = sentencepiece.SentencePieceProcessor(
                model_file=str(self._tokenizer_path()))
        return self._sentencepiece.encode(text)

    def _tokenizer_path(self):
        from huggingface_hub import hf_hub_download

        local = Path(self.model_id) / "tokenizer.model"
        return local if local.exists() else hf_hub_download(self.model_id, "tokenizer.model")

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
        if self.profile.takes_mlx_audio:
            import mlx.core as mx

            audio = mx.array(audio)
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
        return _Window(_segments(out), language)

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
    return checked_context(
        context or ((70, 7, 7) if model.buffered else (56, 6)),
        ("left", "chunk", "right") if model.buffered else ("left", "right"))


class _CachedEncoder:
    """The cache-aware encoder. It encodes nothing past its chunks."""

    ahead = ()

    def __init__(self, model, context, language):
        from mlx_audio.stt.models.nemotron_asr.audio import StreamingLogMelSpectrogram
        from mlx_audio.stt.models.nemotron_asr.streaming import ConformerStreamingState

        self._model = model
        self._language = language
        self._mel = StreamingLogMelSpectrogram(model.preprocessor_config)
        self._state = ConformerStreamingState(model.encoder, att_context_size=context)

    def push(self, audio, *, final=False):
        import mlx.core as mx

        mel = self._mel.push(mx.array(audio), final=final)
        chunks = [self._model.apply_prompt(encoded, self._language)
                  for encoded in self._state.push(mel, final=final)]
        self._state.materialize(*chunks)
        return [_numpy(chunk[0]) for chunk in chunks]


def _open_encoder(model, context, language):
    if not model.buffered:
        return _CachedEncoder(model, context, language)
    return BufferedEncoder(lambda windows: _encode_windows(model, context, language, windows),
                           context, _frame_samples(model))


# A file arrives all at once: its windows are encoded this many at a time.
_WINDOW_BATCH = 16


def _encode_windows(model, context, language, windows):
    """The frames of each window. All are padded to one size, so that MLX compiles and
    caches buffers for that size only; the model masks the padding."""
    import mlx.core as mx
    from mlx_audio.stt.models.nemotron_asr.audio import log_mel_spectrogram

    hop, encoded = model.preprocessor_config.hop_length, []
    size = sum(context) * _frame_samples(model) // hop + 1
    for first in range(0, len(windows), _WINDOW_BATCH):
        batch = windows[first:first + _WINDOW_BATCH]
        mels = [log_mel_spectrogram(mx.array(window), model.preprocessor_config) for window in batch]
        mels = [mx.pad(mel, ((0, 0), (0, size - mel.shape[1]), (0, 0))) for mel in mels]
        frames, lengths = model.encoder(
            mx.concatenate(mels).astype(model.compute_dtype),
            lengths=mx.array([len(window) // hop for window in batch], dtype=mx.int32),
            att_context_size=list(context))
        frames, lengths = _numpy(model.apply_prompt(frames, language)), lengths.tolist()
        encoded.extend(window[:length] for window, length in zip(frames, lengths))
    return encoded


def _frame_samples(model):
    return model.encoder_config.subsampling_factor * model.preprocessor_config.hop_length


def _numpy(array):
    import mlx.core as mx

    return np.array(array.astype(mx.float32))


def _transducer(model):
    """The model's prediction and joint networks, for the CPU."""
    import mlx.core as mx

    def weight(module):
        if "scales" not in module:
            return _numpy(module.weight)
        return _numpy(mx.dequantize(module.weight, module.scales, module.get("biases"),
                                    group_size=module.group_size, bits=module.bits))

    network, joint = model.decoder.prediction, model.joint
    return Transducer(
        model.vocabulary,
        embedding=weight(network["embed"]),
        layers=[(np.concatenate([_numpy(layer.Wx), _numpy(layer.Wh)], axis=1), _numpy(layer.bias))
                for layer in network["dec_rnn"].lstm],
        encoder=(weight(joint.enc), _numpy(joint.enc.bias)),
        prediction=(weight(joint.pred), _numpy(joint.pred.bias)),
        output=(weight(joint.joint_net[2]), _numpy(joint.joint_net[2].bias)),
        blank_id=model.blank_id, max_symbols=model.max_symbols)
