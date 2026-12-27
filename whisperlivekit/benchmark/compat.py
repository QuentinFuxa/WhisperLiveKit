"""Backend detection and language compatibility matrix."""

import logging
from typing import Dict, List, Optional, Set

from whisperlivekit.asr_capabilities import MLX_AUDIO_BACKEND, canonical_backend
from whisperlivekit.asr_onnx import PROMPTS as NEMOTRON_UNIFIED_PROMPTS
from whisperlivekit.asr_tinyasr import TINYASR_PACKS
from whisperlivekit.backend_support import QWEN_LANGUAGES
from whisperlivekit.config import COHERE_LANGUAGES, WhisperLiveKitConfig

logger = logging.getLogger(__name__)


# Language support per backend.
# None means all Whisper-supported languages.
# A set means only those languages are supported.
BACKEND_LANGUAGES: Dict[str, Optional[Set[str]]] = {
    "mlx-qwen3-asr": QWEN_LANGUAGES,
    "nemotron-mlx-asr": {"en", "fr", "zh", "de", "es", "it", "ja", "ko", "pt"},
    "whisper": None,
    "faster-whisper": None,
    "mlx-whisper": None,
    "openai-api": None,
    # https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602
    "voxtral-mlx": {"en", "es", "fr", "pt", "hi", "de", "nl", "it", "ru", "ar", "ko", "ja", "zh"},
    "voxtral": {"en", "es", "fr", "pt", "hi", "de", "nl", "it", "ru", "ar", "ko", "ja", "zh"},
    # The qwen3 combos declare their own language restriction (the causal
    # tower is English-only, the windowed tower is multilingual).
    "funasr": {"zh", "yue", "en", "ja", "ko"},
    "cohere": set(COHERE_LANGUAGES),
    "nemotron-onnx": {code.split("-")[0] for code in NEMOTRON_UNIFIED_PROMPTS},
    "tinyasr": set(TINYASR_PACKS),
}


def backend_supports_language(backend: str, language: str, engine_kwargs: Optional[dict] = None) -> bool:
    """Check if a backend supports a given language code."""
    if canonical_backend(backend) == MLX_AUDIO_BACKEND:
        from whisperlivekit.asr_mlx_audio import (
            COHERE_PROFILE,
            NEMOTRON_PROFILE,
            UNIFIED_PROFILE,
            profile_for,
        )

        config = WhisperLiveKitConfig(backend=backend, **(engine_kwargs or {}))
        profile = profile_for(config.asr_model)
        if profile is COHERE_PROFILE:
            return language in COHERE_LANGUAGES
        if profile is UNIFIED_PROFILE:
            return language in BACKEND_LANGUAGES["nemotron-onnx"]
        if profile is not NEMOTRON_PROFILE:
            # Generic mlx-audio models handle the language prompt themselves.
            return True
        backend = "nemotron-mlx-asr"
    if backend == "canary":
        from whisperlivekit.canary_backend import CANARY_LANGS
        return language in CANARY_LANGS
    if backend in ("qwen3-streaming", "qwen3-vllm", "qwen3-vllm-metal"):
        # This CLI uses the default windowed/standard tower, not the
        # English-only experimental causal tower. Use its published inventory.
        return language in QWEN_LANGUAGES
    if backend not in BACKEND_LANGUAGES:
        raise ValueError(f"Unknown benchmark backend: {backend}")
    langs = BACKEND_LANGUAGES[backend]
    if langs is None:
        from whisperlivekit.whisper.tokenizer import LANGUAGES
        return language in LANGUAGES
    return language in langs


def detect_available_backends() -> List[str]:
    """Probe which ASR backends are importable."""
    backends = []

    try:
        import whisper  # noqa: F401
        backends.append("whisper")
    except ImportError:
        pass

    try:
        import faster_whisper  # noqa: F401
        backends.append("faster-whisper")
    except ImportError:
        pass

    try:
        import mlx_whisper  # noqa: F401
        backends.append("mlx-whisper")
    except ImportError:
        pass

    try:
        import mlx.core  # noqa: F401

        from whisperlivekit.voxtral_mlx.loader import load_voxtral_model  # noqa: F401
        backends.append("voxtral-mlx")
    except ImportError:
        pass

    try:
        from transformers import VoxtralRealtimeForConditionalGeneration  # noqa: F401
        backends.append("voxtral")
    except ImportError:
        pass

    return backends


def resolve_backend(backend: str) -> str:
    """Resolve 'auto' to the best available backend."""
    if backend != "auto":
        return backend

    available = detect_available_backends()
    if not available:
        raise RuntimeError(
            "No ASR backend available. Install at least one: "
            "pip install openai-whisper, faster-whisper, or mlx-whisper"
        )

    # Priority order
    priority = [
        "faster-whisper", "mlx-whisper", "voxtral-mlx", "voxtral",
        "whisper",
    ]
    for p in priority:
        if p in available:
            return p
    return available[0]
