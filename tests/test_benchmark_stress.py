"""Scenario scoring, automatic language and report comparison in `wlk bench`."""

import io
import json
import wave

import pytest

from whisperlivekit.benchmark.compare import compare_scores, print_comparison
from whisperlivekit.benchmark.datasets import BenchmarkSample
from whisperlivekit.benchmark.runner import BenchmarkRunner


def _sample(tmp_path, name, category, reference, language="en"):
    path = tmp_path / f"{name}.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * 1600)
    return BenchmarkSample(name=name, path=str(path), reference=reference, duration=.1,
                           language=language, category=category)


@pytest.fixture
def harness(monkeypatch):
    """Replace the pipeline: every session answers with the next text."""
    from types import SimpleNamespace

    from whisperlivekit import test_harness

    texts, languages = [], []

    class Harness:
        def __init__(self, **kwargs):
            languages.append(kwargs["lan"])
            self._processor = SimpleNamespace(args=SimpleNamespace(lan=kwargs["lan"]))
            self.state = SimpleNamespace(
                text=texts[len(languages) - 1], committed_text=texts[len(languages) - 1], lines=[],
                speech_lines=[], buffer_translation="", translation_error="",
                timing_valid=True, timing_monotonic=True)
            self.metrics = SimpleNamespace(total_processing_time_s=.01, avg_latency_ms=1, p95_latency_ms=1,
                                           n_transcription_calls=1, n_tokens_produced=1)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        def on_update(self, callback):
            pass

        def load_audio(self, path):
            async def play(speed):
                pass
            return SimpleNamespace(play=play)

        async def finish(self, timeout):
            return self.state

    monkeypatch.setattr(test_harness, "TestHarness", Harness)
    return SimpleNamespace(texts=texts, languages=languages)


@pytest.mark.asyncio
async def test_words_on_audio_without_speech_are_reported_apart_from_wer(tmp_path, harness):
    harness.texts += ["hello there", "Thank you.", "谢谢 观看"]
    samples = [_sample(tmp_path, "speech", "pause", "hello there you"),
               _sample(tmp_path, "silence", "nonspeech", ""),
               _sample(tmp_path, "silence_zh", "nonspeech", "", language="zh")]
    report = await BenchmarkRunner(backend="whisper", samples=samples).run()
    summary = report.to_dict()["summary"]

    assert [r.invented_words for r in report.results] == [None, 2, 4]
    assert summary["invented_words"] == 6
    assert summary["weighted_wer"] == pytest.approx(1 / 3)
    assert summary["by_category"]["en/pause"]["deletions"] == 1
    assert summary["by_category"]["en/nonspeech"]["error_rate"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("auto, expected", [(False, ["en", "fr"]), (True, ["auto", "auto"])])
async def test_auto_language_withholds_the_sample_language(tmp_path, harness, auto, expected):
    harness.texts += ["a", "b"]
    samples = [_sample(tmp_path, "a", "clean", "a"), _sample(tmp_path, "b", "clean", "b", language="fr")]
    await BenchmarkRunner(backend="whisper", samples=samples, auto_language=auto).run()
    assert harness.languages == expected


def _report(errors, corpus="same", speed=0):
    return {"corpus_sha256": corpus, "config": {"feed_speed": speed}, "summary": {"overall_rtf": .1},
            "results": [{"sample": f"s{i}", "status": "ok", "wer": count / 10, "cer": None, "wer_details": {
                "substitutions": count, "insertions": 0, "deletions": 0, "ref_words": 10}}
                for i, count in enumerate(errors)]}


def test_comparison_separates_a_consistent_gain_from_noise():
    baseline = _report([4, 5, 4, 5, 4, 5, 4, 5])
    better = compare_scores(baseline, _report([1, 2, 1, 2, 1, 2, 1, 2]), "wer")
    assert better["difference"] == pytest.approx(-.3)
    assert better["high"] < 0

    noise = compare_scores(baseline, _report([0, 9, 4, 5, 8, 1, 4, 4]), "wer")
    assert noise["low"] < 0 < noise["high"]
    assert compare_scores(baseline, _report([]), "wer") is None


def test_comparison_uses_only_samples_scored_in_both_reports():
    candidate = _report([4, 0])
    candidate["results"][1]["status"] = "error"
    assert compare_scores(_report([4, 9]), candidate, "wer")["samples"] == 1


def test_comparison_refuses_reports_of_different_runs(tmp_path):
    paths = []
    for name, report in (("a", _report([1])), ("b", _report([1], corpus="other"))):
        paths.append(str(tmp_path / f"{name}.json"))
        (tmp_path / f"{name}.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="same corpus"):
        print_comparison(paths, io.StringIO())
