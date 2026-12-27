"""A server that runs one engine does not load the libraries of the others."""
import subprocess
import sys

import numpy as np
import pytest

HEAVY = ("torch", "transformers", "mlx_whisper", "faster_whisper", "ctranslate2")


def test_importing_the_server_loads_no_model_library():
    code = f"import sys, whisperlivekit.basic_server; print([m for m in {HEAVY!r} if m in sys.modules])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_the_mlx_transducer_needs_none_of_them():
    pytest.importorskip("mlx_audio")
    code = f"""
import sys, types
import whisperlivekit.asr_mlx_audio as backend
backend.MlxAudioASR = lambda **kwargs: types.SimpleNamespace(
    capabilities=backend.NEMOTRON_PROFILE.capabilities(), profile=backend.NEMOTRON_PROFILE)
from whisperlivekit.core import TranscriptionEngine
engine = TranscriptionEngine(backend="nemotron-mlx-asr", lan="en")
assert engine.vac_session is not None
print([m for m in {HEAVY!r} if m in sys.modules])"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_both_voice_activity_models_hear_the_same_speech():
    from whisperlivekit.silero_vad_iterator import FixedVADIterator, OnnxWrapper, load_jit_vad, load_onnx_session

    pytest.importorskip("onnxruntime")
    pytest.importorskip("torch")
    # A voiced sound: a 120 Hz pulse train through two resonances, between silences.
    rate, rng = 16_000, np.random.default_rng(0)
    pulses = np.zeros(rate)
    pulses[::rate // 120] = 1.0
    time = np.arange(400) / rate
    voice = sum(np.convolve(pulses, np.exp(-90 * time) * np.sin(2 * np.pi * f * time))[:rate] for f in (700, 1200))
    audio = np.concatenate([np.zeros(rate), 0.3 * voice / np.abs(voice).max(), np.zeros(rate)])
    audio = (audio + 1e-4 * rng.standard_normal(len(audio))).astype(np.float32)
    probabilities = []
    for model in (OnnxWrapper(load_onnx_session()), load_jit_vad()):
        model.reset_states()
        frames = audio[:len(audio) // 512 * 512].reshape(-1, 512)
        probabilities.append([model(frame, rate).item() for frame in frames])
        events = FixedVADIterator(model)(audio)
        assert all(set(event) <= {"start", "end"} for event in events)
    np.testing.assert_allclose(*probabilities, atol=1e-3)
