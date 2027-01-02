"""What an ASR backend can emit, declared once and read instead of inferred.

Four questions decide how the pipeline treats a backend: does it ever publish a
rolling tail (a provisional), are its token times word-accurate, is a commit one
symbol or one whole window, and does it resolve a region-tagged language itself.
Each used to be answered by matching the backend's name at the call site — the config forcing LocalAgreement, the terminal
deciding where a source row comes from, the Deepgram adapter deciding whether a
region-tagged language survives. A fourth backend spelled the same fact again,
and the copies went stale: a chunk-committing backend printed no source row
because the row was keyed off a provisional that never arrives.

So the backend publishes a declaration, and the call sites ask it. The name of a
backend is still how the engine picks a module; it is not how anything decides
behaviour.
"""
from dataclasses import dataclass, replace

# One backend serves every mlx-audio speech model; the model id selects the
# family (see ``asr_mlx_audio``).
MLX_AUDIO_BACKEND = "mlx-audio-asr"

# The two backends ``mlx-audio-asr`` replaces, and the ``WhisperLiveKitConfig``
# field each one's model id came from. The names survive so an existing command
# line keeps working: they select the same backend and the same model, through
# ``asr_model``.
MLX_AUDIO_BACKEND_ALIASES = {
    "nemotron-mlx-asr": "nemotron_mlx_asr_model",
    "cohere-mlx": "cohere_mlx_model",
}


def canonical_backend(backend):
    """The backend name an alias selects: ``mlx-audio-asr``."""
    return MLX_AUDIO_BACKEND if backend in MLX_AUDIO_BACKEND_ALIASES else backend


# How the commit arrives.
COMMIT_TOKEN = "token"    # mid-stream, symbol by symbol (an RNNT, a token stream)
COMMIT_WINDOW = "window"  # whole-window re-decodes, committed by LocalAgreement
COMMIT_POLICY = "policy"  # not declared: the run's backend policy decides

# Where a token's time comes from, which is what fixes its resolution.
TIMESTAMP_ENCODER_FRAME = "encoder-frame"   # the encoder frame that emitted it
TIMESTAMP_WORD_ALIGNMENT = "word-alignment"  # a CTC/word-boundary head aligned it
TIMESTAMP_SEGMENT = "segment"               # segment start/end only


@dataclass(frozen=True)
class AsrCapabilities:
    """One backend's declaration. Frozen: it is a fact about the model, not state."""

    # A rolling hypothesis the display can show dimmed before the commit.
    emits_provisionals: bool
    # Token times name words, not encoder steps: the accurate frontier for
    # simultaneous MT. False does not mean "no times" — see ``commit_shape``.
    has_word_timestamps: bool
    # One of COMMIT_TOKEN / COMMIT_WINDOW / COMMIT_POLICY.
    commit_shape: str
    # The language prompt takes a region-tagged code (``en-GB``) and resolves it
    # itself, so a protocol adapter must not strip the region first.
    resolves_language_region: bool = False
    # The session can be given phrases to expect, and new ones while it runs.
    takes_vocabulary: bool = False

    @property
    def requires_local_agreement(self) -> bool:
        """A window commit has one policy: the prefix two decodes agree on."""
        return self.commit_shape == COMMIT_WINDOW

    @property
    def commit_name(self) -> str:
        """The commit shape as a banner spells it."""
        return {
            COMMIT_TOKEN: "token commits",
            COMMIT_WINDOW: "window commits",
            COMMIT_POLICY: "policy commits",
        }[self.commit_shape]

    def describe(self) -> str:
        """One line naming what the pipeline will get from this backend."""
        parts = [self.commit_name]
        if self.emits_provisionals:
            parts.append("provisional tail")
        if self.has_word_timestamps:
            parts.append("word timestamps")
        if self.resolves_language_region:
            parts.append("region-aware language")
        if self.takes_vocabulary:
            parts.append("live vocabulary")
        return " · ".join(parts)


# A backend that declares nothing: whatever the run's policy asks for, and a tail
# if its policy has one. Not a guess about the backend — the absence of a fact.
UNDECLARED_CAPABILITIES = AsrCapabilities(
    emits_provisionals=True,
    has_word_timestamps=False,
    commit_shape=COMMIT_POLICY,
)

# Whisper follows the run's policy, and takes phrases under both: in the prompt of the
# next pass with LocalAgreement, while it decodes with SimulStreaming.
_WHISPER = replace(UNDECLARED_CAPABILITIES, takes_vocabulary=True)
WHISPER_BACKENDS = frozenset({"auto", "whisper", "faster-whisper", "mlx-whisper", "openai-api"})

# What is known before a model loads. Everything else is driven by the policy the run
# asks for, so it needs no entry.
_DECLARED_BY_BACKEND = {
    **dict.fromkeys(WHISPER_BACKENDS, _WHISPER),
    # SenseVoiceSmall through LocalAgreement: whole-window re-decodes commit the
    # agreed prefix, and its tokens carry their own times.
    "funasr": AsrCapabilities(
        emits_provisionals=True,
        has_word_timestamps=True,
        commit_shape=COMMIT_WINDOW,
    ),
    # Nemotron Unified: symbols are final, and the audio ahead of them is provisional.
    "nemotron-onnx": AsrCapabilities(
        emits_provisionals=True,
        has_word_timestamps=False,
        commit_shape=COMMIT_TOKEN,
        resolves_language_region=True,
        takes_vocabulary=True,
    ),
    "tinyasr": AsrCapabilities(
        emits_provisionals=True,
        has_word_timestamps=False,
        commit_shape=COMMIT_TOKEN,
        takes_vocabulary=True,
    ),
}


def declared_capabilities(backend, model_id="") -> AsrCapabilities:
    """The declaration for ``backend``, or UNDECLARED_CAPABILITIES.

    ``backend`` may be a legacy alias: the mlx-audio profiles are resolved
    through the same table the config uses, so a name and its alias declare the
    same thing. ``model_id`` is what selects the family for ``mlx-audio-asr`` —
    one backend serves several — and an absent id means the backend's default
    model, which is the model a config with no ``asr_model`` gets.
    """
    declared = _DECLARED_BY_BACKEND.get(backend)
    if declared is not None:
        return declared
    if canonical_backend(backend) != MLX_AUDIO_BACKEND:
        return UNDECLARED_CAPABILITIES
    from whisperlivekit.asr_mlx_audio import DEFAULT_MLX_AUDIO_MODEL, profile_for

    return profile_for(model_id or DEFAULT_MLX_AUDIO_MODEL).capabilities()
