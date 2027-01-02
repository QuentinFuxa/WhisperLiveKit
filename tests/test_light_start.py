"""A server that runs one engine neither loads nor needs the libraries of the others."""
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


def test_whisper_runs_without_pytorch():
    # None in sys.modules is what Python sees for a package that is not installed.
    code = """
import sys
sys.modules["torch"] = None
import whisperlivekit.local_agreement.whisper_online as whisper_online
whisper_online.FasterWhisperASR = lambda **kwargs: type("Model", (), {"transcribe": lambda self, audio: None})()
from whisperlivekit.core import TranscriptionEngine
engine = TranscriptionEngine(backend="faster-whisper", lan="en", warmup_file="")
assert engine.args.backend_policy == "localagreement"
TranscriptionEngine.reset()
for needs_torch in ({"backend": "whisper"}, {"lora_path": "adapter"}):
    try:
        TranscriptionEngine(lan="en", **needs_torch)
    except ImportError as error:
        print(error)"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.count("PyTorch is not installed") == 2


def test_word_times_follow_the_cheapest_path():
    pytest.importorskip("torch")
    from whisperlivekit.whisper.timing import dtw_cpu

    def a_cell_at_a_time(costs):
        """OpenAI's version, ties included."""
        total = np.full((costs.shape[0] + 1, costs.shape[1] + 1), np.inf)
        total[0, 0] = 0
        came_from = {}
        for i, j in np.ndindex(costs.shape):
            both, row, column = total[i, j], total[i, j + 1], total[i + 1, j]
            if both < row and both < column:
                best, came_from[i, j] = both, (i - 1, j - 1)
            elif row < both and row < column:
                best, came_from[i, j] = row, (i - 1, j)
            else:
                best, came_from[i, j] = column, (i, j - 1)
            total[i + 1, j + 1] = costs[i, j] + best
        path = [(costs.shape[0] - 1, costs.shape[1] - 1)]
        while path[-1] != (0, 0):
            i, j = path[-1]
            path.append((i, j - 1) if i == 0 else (i - 1, j) if j == 0 else came_from[i, j])
        return np.array(path[::-1]).T

    rng = np.random.default_rng(0)
    for shape in ((1, 1), (1, 9), (9, 1), (7, 7), (12, 90), (40, 15)):
        for costs in (-rng.random(shape), rng.integers(0, 3, shape).astype(float)):
            np.testing.assert_array_equal(dtw_cpu(costs), a_cell_at_a_time(costs))


def test_the_voice_detector_hears_where_speech_starts():
    from whisperlivekit.silero_vad_iterator import FixedVADIterator, OnnxWrapper, load_onnx_session

    # A voiced sound: a 120 Hz pulse train through two resonances, between silences.
    rate, rng = 16_000, np.random.default_rng(0)
    pulses = np.zeros(rate)
    pulses[::rate // 120] = 1.0
    time = np.arange(400) / rate
    voice = sum(np.convolve(pulses, np.exp(-90 * time) * np.sin(2 * np.pi * f * time))[:rate] for f in (700, 1200))
    audio = np.concatenate([np.zeros(rate), 0.3 * voice / np.abs(voice).max(), np.zeros(rate)])
    audio = (audio + 1e-4 * rng.standard_normal(len(audio))).astype(np.float32)
    start, end = FixedVADIterator(OnnxWrapper(load_onnx_session()))(audio)
    assert start["start"] == pytest.approx(rate, abs=0.15 * rate)
    assert start["start"] < end["end"] <= len(audio)
