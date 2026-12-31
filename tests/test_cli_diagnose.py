import wave
from functools import partial

from whisperlivekit import cli, test_harness


def test_diagnose_short_clip_passes_realtime_check(tmp_path, monkeypatch, capsys):
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(bytes(32000))

    # Exercise PCM ingestion and EOF without downloading a model or timing inference.
    harness = partial(test_harness.TestHarness, transcription=False, vac=False)
    monkeypatch.setattr(test_harness, "TestHarness", harness)
    cli.cmd_diagnose([str(path), "--speed", "0"])

    check = next(line for line in capsys.readouterr().err.splitlines() if "RTF <" in line)
    assert "PASS" in check
