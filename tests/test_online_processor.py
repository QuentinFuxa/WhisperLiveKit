"""Every backend that ``online_factory`` can return follows the written contract."""
import importlib
import inspect

import pytest

from whisperlivekit.online_processor import OnlineProcessor

PROCESSORS = [
    ("whisperlivekit.simul_whisper.backend", "SimulStreamingOnlineProcessor"),
    ("whisperlivekit.local_agreement.online_asr", "OnlineASRProcessor"),
    ("whisperlivekit.transducer", "RnntOnlineProcessor"),
    ("whisperlivekit.asr_mlx_qwen3", "MlxQwen3AsrOnlineProcessor"),
    ("whisperlivekit.voxtral_mlx_asr", "VoxtralMLXOnlineProcessor"),
    ("whisperlivekit.voxtral_hf_streaming", "VoxtralHFStreamingOnlineProcessor"),
    ("qwen3_asr_causal.online", "Qwen3StreamingOnlineProcessor"),
    ("qwen3_asr_causal.vllm", "Qwen3VLLMOnlineProcessor"),
    ("qwen3_asr_causal.metal", "Qwen3VLLMMetalOnlineProcessor"),
]
CONTRACT = {name: method for name, method in vars(OnlineProcessor).items()
            if inspect.isfunction(method) and not name.startswith("_")}


def test_the_contract_lists_what_the_pipeline_calls():
    import re
    from pathlib import Path

    import whisperlivekit.audio_processor as pipeline

    called = set(re.findall(r"self\.transcription\.(\w+)", Path(pipeline.__file__).read_text()))
    optional = {"set_vocabulary", "release"}
    assert called - {"asr", "SAMPLING_RATE"} - optional == set(CONTRACT)


@pytest.mark.parametrize("module, name", PROCESSORS, ids=[name for _, name in PROCESSORS])
def test_a_backend_accepts_the_calls_of_the_pipeline(module, name):
    try:
        processor = getattr(importlib.import_module(module), name)
    except ImportError as exc:
        pytest.skip(f"backend not installed: {exc}")
    assert processor.SAMPLING_RATE == 16_000
    for method, expected in CONTRACT.items():
        arguments = [None] * len(inspect.signature(expected).parameters)
        if method == "process_iter":
            arguments = arguments[:1]
        inspect.signature(getattr(processor, method)).bind(*arguments)
