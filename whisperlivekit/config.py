"""Typed configuration for the WhisperLiveKit pipeline."""
import logging
import math
import warnings
from dataclasses import dataclass, field, fields
from typing import Optional

from whisperlivekit.asr_capabilities import (
    MLX_AUDIO_BACKEND,
    MLX_AUDIO_BACKEND_ALIASES,
    declared_capabilities,
)

logger = logging.getLogger(__name__)

FUNASR_LANGUAGES = frozenset({"auto", "zh", "yue", "en", "ja", "ko"})
COHERE_LANGUAGES = frozenset({"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"})
COHERE_MODELS = {
    "base": "CohereLabs/cohere-transcribe-2.0",
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
}
COHERE_FILES = ["*.json", "*.jinja", "model*.safetensors", "alignment_tokenizer/*"]


def _resolve_mlx_audio_selection(backend, asr_model, legacy_models):
    """Map a legacy mlx-audio backend name (and its model flag) onto the one backend.

    ``backend`` becomes ``mlx-audio-asr`` and ``asr_model`` names the model, so
    everything downstream reads one backend name and one model field.
    ``legacy_models`` maps each alias's own config field to its value; an explicit
    ``asr_model`` wins, and a disagreement is reported rather than silently
    dropping one of them.
    """
    from whisperlivekit.asr_mlx_audio import DEFAULT_MLX_AUDIO_MODEL

    if backend == MLX_AUDIO_BACKEND:
        return backend, asr_model or DEFAULT_MLX_AUDIO_MODEL
    if backend not in MLX_AUDIO_BACKEND_ALIASES:
        return backend, asr_model
    model_field = MLX_AUDIO_BACKEND_ALIASES[backend]
    legacy_model = legacy_models.get(model_field)
    if asr_model and legacy_model and asr_model != legacy_model:
        raise ValueError(
            f"asr_model {asr_model!r} and {model_field} {legacy_model!r} name "
            f"different models; {backend} takes one."
        )
    resolved = asr_model or legacy_model
    if not resolved:
        raise ValueError(f"{backend} is an alias for {MLX_AUDIO_BACKEND}; pass asr_model.")
    logger.debug("%s is an alias for %s, model %s", backend, MLX_AUDIO_BACKEND, resolved)
    return MLX_AUDIO_BACKEND, resolved


# The ASR backends ``TranscriptionEngine`` can select. SimulStreaming loads Whisper
# for a name it does not know, so every CLI takes its choices from here and
# ``WhisperLiveKitConfig`` rejects any other name.
ASR_BACKENDS = (
    "auto",
    "mlx-whisper",
    "faster-whisper",
    "whisper",
    "openai-api",
    "funasr",
    "cohere",
    "voxtral",
    "voxtral-mlx",
    MLX_AUDIO_BACKEND,
    *MLX_AUDIO_BACKEND_ALIASES,
    "qwen3-vllm",
    "qwen3-vllm-metal",
    "qwen3-streaming",
    "mlx-qwen3-asr",
    "canary",
    "nemotron-onnx",
    "tinyasr",
)

# The MT backends ``TranscriptionEngine`` routes to a path of their own: alignatt
# over its sidecar, mlx-llm-mt and its hunyuan-mlx alias in process, nllb in
# process through nllw. Any other name falls through to the nllb branch, so it is
# not a second spelling for it: neither CLI accepts one, and
# ``WhisperLiveKitConfig`` rejects one on every path that reaches it.
TRANSLATION_BACKENDS = ("nllb", "alignatt", "mlx-llm-mt", "hunyuan-mlx")


def validate_cohere_language(language: str) -> None:
    """Validate a server or session language for Cohere Transcribe 2."""
    if language != "auto" and language not in COHERE_LANGUAGES:
        raise ValueError(f"Cohere Transcribe 2 supports only: auto, {', '.join(sorted(COHERE_LANGUAGES))}.")


def validate_pause_segmentation_seconds(value: float) -> float:
    """Return a normalized pause threshold or raise for invalid input."""
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "pause_segmentation_seconds must be finite and non-negative."
        ) from exc
    if not math.isfinite(normalized) or normalized < 0:
        raise ValueError(
            "pause_segmentation_seconds must be finite and non-negative."
        )
    return normalized


def parse_cors_origins(origins: Optional[str]) -> list[str]:
    """Parse comma-separated CORS origins for FastAPI."""
    if origins is None:
        return []
    if isinstance(origins, (list, tuple)):
        return [str(origin).strip() for origin in origins if str(origin).strip()]
    return [origin.strip() for origin in str(origins).split(",") if origin.strip()]


@dataclass
class WhisperLiveKitConfig:
    """Single source of truth for all WhisperLiveKit configuration.

    Replaces the previous dict-based parameter system in TranscriptionEngine.
    All fields have defaults matching the prior behaviour.
    """

    # Server / global
    host: str = "localhost"
    port: int = 8000
    # None = no auth; WLK_API_TOKEN env var applies when unset.
    api_token: Optional[str] = None
    # Optional JSONL path: records the caption event stream, one line per
    # event, tagged with the writing session's id (see docs/configuration.md).
    event_log: Optional[str] = None
    translate_on_complete: bool = False
    diarization: bool = False
    punctuation_split: bool = False
    target_language: str = ""
    # "nllb" (in-process, CPU-friendly) or "alignatt" (Alignatt4LLM sidecar
    # over WebSocket, streaming LLM translation with attention-gated commits)
    # or "mlx-llm-mt" (in-process MLX translation via mlx-lm).
    translation_backend: str = "nllb"
    alignatt_url: str = "ws://localhost:8765"
    mlx_llm_mt_model: str = "hy-mt2-1.8b-8bit"
    # Simultaneous-MT variant of mlx-llm-mt: drafts over the unstable ASR tail
    # with the AlignAtt commit policy and a compatible MLX calibration.
    mlx_llm_mt_simultaneous: bool = False
    mlx_llm_mt_calibration: Optional[str] = None
    mlx_llm_mt_simul_commit: str = "paper"  # paper | mass | argmax
    mlx_llm_mt_simul_mass_threshold: float = 0.5
    mlx_llm_mt_simul_soft_max_s: float = 4.0
    mlx_llm_mt_simul_hard_max_s: float = 20.0

    # Audio a word needs after it before the tinyasr backend commits it (seconds).
    tinyasr_commit_margin: float = 1.5

    # mlx-qwen3-asr backend (pure-MLX qwen3-asr; coexists with mlx-lm on transformers 5.x)
    mlx_qwen3_asr_model: str = "Qwen/Qwen3-ASR-0.6B"
    mlx_qwen3_asr_context: str = ""  # hotword bias (space-separated terms)
    mlx_qwen3_asr_chunk_sec: float = 2.0
    mlx_qwen3_asr_max_context_sec: float = 30.0
    mlx_qwen3_asr_finalization_mode: str = "accuracy"
    alignatt_preset: Optional[str] = None
    # quality | balanced | low; see docs/translation-alignatt.md
    alignatt_latency: str = "balanced"
    alignatt_context: str = ""
    vac: bool = True
    vac_chunk_size: float = 0.04
    log_level: str = "DEBUG"
    ssl_certfile: Optional[str] = None
    ssl_keyfile: Optional[str] = None
    forwarded_allow_ips: Optional[str] = None
    cors_origins: str = ""
    transcription: bool = True
    vad: bool = True
    pcm_input: bool = False
    disable_punctuation_split: bool = False
    diarization_backend: str = "sortformer"
    sortformer_model_path: Optional[str] = None
    backend_policy: str = "simulstreaming"
    backend: str = "auto"

    # Transcription common
    warmup_file: Optional[str] = None
    min_chunk_size: float = 0.1
    # Defer ASR until this much new audio has accrued; non-finite or <= 0 disables.
    asr_coalesce_min_s: float = 0.0
    # None = auto: unlimited history in mode=full, 300 s in diff mode.
    retention_seconds: Optional[float] = None
    # REST /v1/audio/transcriptions budget; 0 = auto (max(120, 2.5x audio)).
    rest_timeout: float = 0.0
    max_buffered_audio: float = 30.0
    backpressure_timeout: float = 30.0
    model_size: str = "base"
    model_cache_dir: Optional[str] = None
    model_dir: Optional[str] = None
    model_path: Optional[str] = None
    encoder_model_path: Optional[str] = None
    decoder_model_path: Optional[str] = None
    lora_path: Optional[str] = None
    lan: str = "auto"
    direct_english_translation: bool = False

    # LocalAgreement-specific
    buffer_trimming: str = "segment"
    confidence_validation: bool = False
    buffer_trimming_sec: float = 15.0

    # SimulStreaming-specific
    disable_fast_encoder: bool = False
    custom_alignment_heads: Optional[str] = None
    frame_threshold: int = 25
    beams: int = 1
    decoder_type: Optional[str] = None
    audio_max_len: float = 30.0
    audio_min_len: float = 0.0
    cif_ckpt_path: Optional[str] = None
    never_fire: bool = False
    init_prompt: Optional[str] = None
    static_init_prompt: Optional[str] = None
    max_context_tokens: Optional[int] = None

    # Diarization (diart)
    segmentation_model: str = "pyannote/segmentation-3.0"
    embedding_model: str = "pyannote/embedding"

    # Translation
    nllb_backend: str = "transformers"
    nllb_size: str = "600M"

    # vLLM Qwen3 backends
    vllm_model: str = ""
    vllm_aligner_model: str = "Qwen/Qwen3-ForcedAligner-0.6B"
    vllm_tensor_parallel_size: int = 1
    vllm_gpu_memory_utilization: float = 0.45
    vllm_dtype: str = "auto"
    vllm_max_model_len: int = 0
    qwen3_vllm_audio_backend: str = "standard"
    qwen3_vllm_causal_decoder_backend: str = "vllm-text"
    qwen3_vllm_causal_attn_implementation: str = "auto"
    qwen3_vllm_text_decoder_model: str = ""
    qwen3_vllm_live_idle_timeout_ms: float = 50.0
    qwen3_vllm_tower_checkpoint: str = ""
    qwen3_vllm_left_context_sec: float = 15.0
    qwen3_vllm_block_frames: int = 192
    qwen3_vllm_cache_block_size: int = 0
    qwen3_vllm_segment_max_steps: int = 150
    qwen3_vllm_segment_min_sec: float = 0.0
    qwen3_vllm_prompt_context_words: int = 0
    # None keeps the deprecated WLK_QWEN3_VLLM_*_MULTIPROCESSING env fallback.
    qwen3_vllm_live_multiprocessing: Optional[bool] = None
    qwen3_vllm_aligner_multiprocessing: Optional[bool] = None
    holdback_words: Optional[int] = None
    trim_sentence_buffer: bool = True
    qwen3_vllm_metal_audio_backend: str = "standard"
    qwen3_vllm_metal_tower_checkpoint: str = ""
    qwen3_vllm_metal_left_context_sec: float = 15.0
    qwen3_vllm_metal_block_frames: int = 192

    # Qwen3 streaming backend (HF Transformers, bounded-recompute cache)
    qwen3_streaming_chunk_sec: float = 2.0
    qwen3_streaming_left_context_sec: float = 12.0
    qwen3_streaming_right_context_ms: int = 640
    qwen3_streaming_segment_max_steps: int = 200
    qwen3_streaming_segment_keep_tail_steps: int = 0
    qwen3_streaming_hold_back_words: int = 6
    # None = auto (2 windowed, 1 causal; see qwen3_asr_causal asr.py).
    qwen3_streaming_stable_iterations: Optional[int] = None
    qwen3_streaming_max_new_tokens: int = 256
    qwen3_streaming_device: str = "auto"
    qwen3_streaming_dtype: str = "auto"
    qwen3_streaming_attn_implementation: str = "auto"
    qwen3_streaming_context: str = ""
    qwen3_streaming_prompt_context_words: int = 0
    qwen3_streaming_audio_backend: str = "windowed"
    qwen3_streaming_tower_checkpoint: str = ""
    qwen3_streaming_block_frames: int = 192

    # Canary backend (NeMo EncDecMultiTaskModel on LocalAgreement)
    canary_model: str = "nvidia/canary-1b-v2"
    canary_default_lang: str = "en"
    canary_lid_model: str = "langid_ambernet"
    canary_lid_min_sec: float = 2.0
    canary_lid_min_conf: float = 0.5

    # Keep new fields at the end to preserve positional dataclass construction.
    # Pauses longer than this become stable transcript boundaries; 0 disables.
    pause_segmentation_seconds: float = 5.0
    # None exposes every speaker channel provided by the Sortformer checkpoint.
    sortformer_max_speakers: Optional[int] = None
    # Shared by the streaming WebSocket routes within one application/worker.
    max_concurrent_sessions: int = 64
    # Native /asr and Wyoming receive timeout in seconds; 0 disables. Deepgram keeps its
    # protocol-specific 30-second timeout and KeepAlive messages.
    session_idle_timeout: float = 60.0
    # Nemotron MLX ASR backend (FastConformer-RNNT transducer via mlx-audio)
    nemotron_mlx_asr_model: str = "mlx-community/nemotron-3.5-asr-streaming-0.6b"
    # In 80 ms frames; None takes the default of the loaded model.
    nemotron_mlx_asr_att_context: Optional[list] = None
    # Cohere Transcribe 2 backend (encoder-decoder via mlx-audio; word timestamps)
    cohere_mlx_model: str = "mlx-community/cohere-transcribe-2.0-nano-8bit"
    # tcp://HOST:PORT for the Wyoming speech-to-text listener; None disables it.
    wyoming_uri: Optional[str] = None
    # Share of max_concurrent_sessions one peer address may hold; 0 disables.
    max_sessions_per_client: int = 0
    # The mlx-audio speech model id (HuggingFace repo or local path). One
    # backend, ``mlx-audio-asr``, serves every family mlx-audio loads; the
    # model's profile says how it streams (see ``asr_mlx_audio``).
    asr_model: str = ""
    # File of phrases every session expects, one per line.
    vocabulary: Optional[str] = None
    # Model that answers /v1/realtime conversations; None disables them.
    llm_model: Optional[str] = None
    # Base URL of its OpenAI-compatible API. The default is Ollama's.
    llm_url: str = "http://localhost:11434/v1"
    # None = the WLK_LLM_API_KEY env var. No flag: other users can read a command line.
    llm_api_key: Optional[str] = field(default=None, repr=False)
    # System prompt of sessions that send none.
    llm_instructions: Optional[str] = None
    # Extra fields of each chat completion request.
    llm_options: Optional[dict] = None

    def __post_init__(self):
        self.backend = self.backend or "auto"
        if self.backend not in ASR_BACKENDS:
            raise ValueError(
                f"backend {self.backend!r} is not one of: {', '.join(ASR_BACKENDS)}."
            )
        self.backend, self.asr_model = _resolve_mlx_audio_selection(
            self.backend, self.asr_model,
            {
                field_name: getattr(self, field_name)
                for field_name in MLX_AUDIO_BACKEND_ALIASES.values()
            },
        )
        if self.translation_backend not in TRANSLATION_BACKENDS:
            accepted = ", ".join(TRANSLATION_BACKENDS)
            raise ValueError(
                f"translation_backend {self.translation_backend!r} is not one of: "
                f"{accepted}. The engine routes only those names and sends every "
                "other one down the nllb branch."
            )
        if (
            isinstance(self.max_concurrent_sessions, bool)
            or not isinstance(self.max_concurrent_sessions, int)
            or self.max_concurrent_sessions < 1
        ):
            raise ValueError("max_concurrent_sessions must be a positive integer.")
        if (
            isinstance(self.max_sessions_per_client, bool)
            or not isinstance(self.max_sessions_per_client, int)
            or self.max_sessions_per_client < 0
        ):
            raise ValueError("max_sessions_per_client must be a non-negative integer.")
        if not str(self.llm_url).startswith(("http://", "https://")):
            raise ValueError("llm_url must start with http:// or https://.")
        if self.llm_options is not None and not isinstance(self.llm_options, dict):
            raise ValueError("llm_options must be a JSON object.")
        self.session_idle_timeout = float(self.session_idle_timeout)
        if not math.isfinite(self.session_idle_timeout) or self.session_idle_timeout < 0:
            raise ValueError("session_idle_timeout must be finite and non-negative.")
        for name in ("max_buffered_audio", "backpressure_timeout"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
            setattr(self, name, value)
        if self.punctuation_split or self.disable_punctuation_split:
            logger.warning(
                "--punctuation-split and --disable-punctuation-split are deprecated "
                "and have no effect. Speaker turns and --pause-segmentation-seconds "
                "control transcript boundaries."
            )
        self.pause_segmentation_seconds = validate_pause_segmentation_seconds(
            self.pause_segmentation_seconds
        )
        if self.sortformer_max_speakers is not None:
            if (
                isinstance(self.sortformer_max_speakers, bool)
                or not isinstance(self.sortformer_max_speakers, int)
                or not 1 <= self.sortformer_max_speakers <= 4
            ):
                raise ValueError(
                    "sortformer_max_speakers must be an integer between 1 and 4."
                )
            if self.diarization_backend not in ("sortformer", "mlx-sortformer"):
                raise ValueError(
                    "sortformer_max_speakers requires diarization_backend=sortformer "
                    "or mlx-sortformer."
                )
        if self.diarization and self.diarization_backend == "diart":
            warnings.warn(
                "The diart diarization backend is deprecated and may be removed in a "
                "future release: Diart 0.9.2 requires NumPy below 2 and Python 3.12 "
                "or older. Use diarization_backend=sortformer.",
                FutureWarning,
                stacklevel=2,
            )

        # .en model suffix forces English for Whisper-family backends.
        if (
            self.backend not in ("funasr", "cohere")
            and self.model_size
            and self.model_size.endswith(".en")
        ):
            self.lan = "en"

        if self.backend_policy == "1":
            self.backend_policy = "simulstreaming"
        elif self.backend_policy == "2":
            self.backend_policy = "localagreement"

        if self.backend == "canary":
            if not math.isfinite(self.canary_lid_min_sec) or self.canary_lid_min_sec < 0:
                raise ValueError(
                    "canary_lid_min_sec must be finite and non-negative."
                )
            if (
                not math.isfinite(self.canary_lid_min_conf)
                or not 0.0 <= self.canary_lid_min_conf <= 1.0
            ):
                raise ValueError(
                    "canary_lid_min_conf must be between 0 and 1."
                )

        if self.vocabulary and not declared_capabilities(self.backend, self.asr_model).takes_vocabulary:
            raise ValueError(
                f"backend {self.backend!r} takes no vocabulary; use a Whisper backend, "
                "nemotron-onnx, tinyasr, or mlx-audio-asr with a Nemotron model."
            )
        if declared_capabilities(self.backend, self.asr_model).requires_local_agreement:
            # The declaration settles the policy, so this is not a correction the
            # operator needs warning about: a window commit is committed by
            # LocalAgreement and by nothing else.
            self.backend_policy = "localagreement"

        if self.backend == "cohere":
            label = "Cohere Transcribe 2"
            validate_cohere_language(self.lan)
            self.model_size = self.model_path or self.model_dir or COHERE_MODELS.get(self.model_size, self.model_size)
        elif self.backend == "funasr":
            label = "FunASR"
            if self.lan not in FUNASR_LANGUAGES:
                supported = ", ".join(sorted(FUNASR_LANGUAGES))
                raise ValueError(f"FunASR SenseVoiceSmall supports only: {supported}.")
        else:
            return

        if self.backend_policy == "simulstreaming":
            logger.warning(
                "%s requires LocalAgreement; using backend_policy=localagreement.", label
            )
            self.backend_policy = "localagreement"
        elif self.backend_policy != "localagreement":
            raise ValueError(f"{label} requires the LocalAgreement backend policy.")
        if self.direct_english_translation:
            raise ValueError(f"{label} does not support direct English translation.")
        if self.buffer_trimming == "sentence" and self.lan == "auto":
            raise ValueError(f"{label} sentence trimming requires an explicit language.")

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_namespace(cls, ns) -> "WhisperLiveKitConfig":
        """Create config from an argparse Namespace, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in vars(ns).items() if k in known})

    @classmethod
    def from_kwargs(cls, **kwargs) -> "WhisperLiveKitConfig":
        """Create config from keyword arguments; warns on unknown keys."""
        known = {f.name for f in fields(cls)}
        unknown = set(kwargs.keys()) - known
        if unknown:
            logger.warning("Unknown config keys ignored: %s", unknown)
        return cls(**{k: v for k, v in kwargs.items() if k in known})
