"""Run diagnostic benchmarks through the same audio pipeline as clients."""

import hashlib
import logging
import math
import time
from dataclasses import fields, replace
from typing import Callable, List, Optional

from whisperlivekit.benchmark.compat import backend_supports_language, resolve_backend
from whisperlivekit.benchmark.datasets import BenchmarkSample, get_benchmark_samples
from whisperlivekit.benchmark.metrics import (
    BenchmarkReport,
    SampleResult,
    count_phrases,
    describe_translation_config,
    drafts_provisional_text,
    get_system_info,
    same_language,
)
from whisperlivekit.benchmark.resources import ResourceMonitor
from whisperlivekit.benchmark.word_delay import word_delays

logger = logging.getLogger(__name__)


def _line_translation(line) -> str:
    """Translation text carried by one front-end line, or "" when it has none."""
    translation = line.get("translation")
    if not translation:
        return ""
    text = translation if isinstance(translation, str) else getattr(translation, "text", "")
    return (text or "").strip()


def _committed_translation(lines) -> str:
    """Join the translations attached to the committed lines."""
    return " ".join(text for text in (_line_translation(line) for line in lines) if text)


def _is_source_echo(text: str, source_text: str) -> bool:
    """Whether text offered as a translation is the source sentence itself.

    A segment backend leaves the sentence it is about to translate in
    ``buffer_translation`` while it waits for the boundary that completes the
    segment, so that buffer speaks the source language. Timing or scoring it
    reports English source as a Chinese translation and credits a lead the
    reader never had. The backend's name cannot decide this on its own, because
    a drafting backend's buffer can hold source text too. Normalized characters
    are what separates the two: text the source contains, or that contains the
    whole source, is the same sentence, so it is not target text. A translation
    that equals its source word for word (a short sentence of shared loanwords)
    is read the same way: the row reports no translation rather than its source.
    """
    from whisperlivekit.metrics import normalize_text

    spoken = "".join(normalize_text(source_text).split())
    written = "".join(normalize_text(text).split())
    if not spoken or not written:
        return False
    return written in spoken or spoken in written


def _published_draft(state) -> str:
    """The target-language draft the buffer holds, or "" when it holds source text."""
    buffer = state.buffer_translation or ""
    return "" if _is_source_echo(buffer, state.text) else buffer


def _reported_translation(state, *, drafting_backend: bool) -> str:
    """The translation a row reports: its committed line text, else the buffer.

    The buffer is the fallback for a drafting backend whose last snapshot
    carries provisional target text only. Untranslated source text there is not
    a translation, so such a row reports none.
    """
    return _committed_translation(state.lines) or (_published_draft(state) if drafting_backend else "")


class BenchmarkRunner:
    def __init__(
        self, backend: str = "auto", model_size: str = "base",
        languages: Optional[List[str]] = None, categories: Optional[List[str]] = None,
        quick: bool = False, speed: float = 0, on_progress: Optional[Callable] = None,
        samples=None, repeats=1, warmup=False, engine_kwargs=None, auto_language=False, context=False,
    ):
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("Benchmark speed must be finite and non-negative")
        if not isinstance(repeats, int) or repeats < 1:
            raise ValueError("Benchmark repeats must be a positive integer")
        self.backend = resolve_backend(backend)
        self.model_size, self.languages, self.categories = model_size, languages, categories
        self.quick, self.speed, self.on_progress = quick, speed, on_progress
        self.samples, self.repeats, self.warmup = samples, repeats, warmup
        self.engine_kwargs = engine_kwargs or {}
        self.auto_language = auto_language
        self.context = context
        from whisperlivekit.config import WhisperLiveKitConfig
        unknown = self.engine_kwargs.keys() - {field.name for field in fields(WhisperLiveKitConfig)}
        if unknown:
            raise ValueError(f"Unknown benchmark engine options: {sorted(unknown)}")
        if {"backend", "model_size", "lan"} & self.engine_kwargs.keys():
            raise ValueError("Set backend, model_size and language using the benchmark options")
        if "translation_backend" in self.engine_kwargs:
            # Judge the requested name before any sample runs, through the one
            # bound `WhisperLiveKitConfig` applies rather than a second copy of
            # the set. Left to the engine, an unlisted name reaches the nllb
            # branch and every row is scored under a translator nobody asked for.
            WhisperLiveKitConfig.from_kwargs(
                translation_backend=self.engine_kwargs["translation_backend"])

    async def run(self) -> BenchmarkReport:
        from whisperlivekit.metrics import compute_wer

        samples = self.samples if self.samples is not None else get_benchmark_samples(
            languages=self.languages, categories=self.categories, quick=self.quick,
        )
        samples = [sample for sample in samples
                   if (not self.languages or sample.language in self.languages)
                   and (not self.categories or sample.category in self.categories)]
        if not samples:
            raise RuntimeError("No benchmark samples available for the selected languages/categories")
        kwargs = {"model_size": self.model_size, "pcm_input": True, "backend": self.backend,
                  **self.engine_kwargs}
        report = BenchmarkReport(backend=self.backend, model_size=self.model_size,
                                 system_info=get_system_info(), feed_speed=self.speed, context=self.context)
        if self.warmup:
            for language in dict.fromkeys(sample.language for sample in samples):
                sample = next(sample for sample in samples if sample.language == language)
                result = await self._run_sample(sample, kwargs, compute_wer)
                report.warmup_results.append(replace(result, repeat=0))
        for repeat in range(1, self.repeats + 1):
            for i, sample in enumerate(samples):
                if self.on_progress:
                    self.on_progress(sample.name, (repeat-1)*len(samples)+i, self.repeats*len(samples))
                result = await self._run_sample(sample, kwargs, compute_wer)
                report.results.append(replace(result, repeat=repeat))
        if self.on_progress:
            self.on_progress("done", self.repeats*len(samples), self.repeats*len(samples))
        # Hash after timing: reading weights beforehand would warm the OS cache.
        from whisperlivekit.benchmark.metrics import describe_model_artifacts
        report.model_artifacts = describe_model_artifacts(kwargs)
        # Record what the engine ran with, not only what was asked for: the
        # configuration fills in defaults engine_kwargs never mentions, such as
        # the alignatt endpoint or the MT model id. When every row was skipped or
        # failed before the harness, there is no effective_config and this falls
        # back to the request, which carries no translation_backend unless the
        # caller named one: such a record names no backend. Pre-existing; no lead
        # is affected, since a skipped row has none.
        effective = next((r.effective_config for r in report.results if r.effective_config), None)
        report.translation = describe_translation_config(
            effective or self.engine_kwargs, (sample.language for sample in samples))
        return report

    async def _run_sample(self, sample: BenchmarkSample, harness_kwargs: dict, compute_wer) -> SampleResult:
        from whisperlivekit.metrics import compute_chrf, normalize_text
        from whisperlivekit.test_harness import TestHarness

        target_language = harness_kwargs.get("target_language", "")
        result = SampleResult(sample_name=sample.name, language=sample.language, category=sample.category,
                              duration_s=sample.duration, reference=sample.reference,
                              source=sample.source, tags=sorted(sample.tags),
                              target_language=target_language)
        if not backend_supports_language(self.backend, sample.language, self.engine_kwargs):
            result.status = "skipped"
            result.error = f"Language {sample.language} unsupported by benchmark backend {self.backend}"
            return result
        kwargs = {**harness_kwargs, "lan": "auto" if self.auto_language else sample.language}
        feed_started = None
        # The text each line currently shows, and the moment it took that text:
        # a line whose translation is revised later has to time the text the row
        # reports, not the first translation that line ever showed.
        line_translation_times = {}
        # First provisional translation the backend published. A drafting
        # backend can finish a short sample without publishing one, and then the
        # lead it would license does not exist.
        first_provisional_time_s = None

        # What the reader saw, each time it changed.
        snapshots = []

        def observe(state):
            nonlocal first_provisional_time_s, line_translation_times
            if state.translation_error and state.translation_error not in result.translation_errors:
                result.translation_errors.append(state.translation_error)
            if self.speed != 1:
                return
            elapsed = time.perf_counter() - feed_started
            if not snapshots or snapshots[-1][1:] != (state.committed_text, state.text):
                snapshots.append((elapsed, state.committed_text, state.text))
            # Untranslated source in the buffer is not a draft: nothing was
            # translated at this moment, so it starts no translation clock.
            draft = _published_draft(state) if drafting_backend else ""
            if first_provisional_time_s is None and draft:
                first_provisional_time_s = elapsed
            if state.committed_text and result.first_text_time_s is None:
                result.first_text_time_s = elapsed
            if state.text and result.first_visible_time_s is None:
                result.first_visible_time_s = elapsed
            if result.first_translation_time_s is None and (
                draft or any(line.get("translation") for line in state.lines)
            ):
                result.first_translation_time_s = elapsed
            # Each update is a full snapshot. Carry a timestamp forward only
            # while that line still displays the same translation.
            current_times = {}
            for line in state.lines:
                text = _line_translation(line)
                if text:
                    key = (str(line.get("start")), text)
                    current_times[key] = line_translation_times.get(key, elapsed)
            line_translation_times = current_times

        monitor = ResourceMonitor()
        try:
            with open(sample.path, "rb") as audio:
                result.audio_sha256 = hashlib.file_digest(audio, "sha256").hexdigest()
            if sample.expected_sha256 and result.audio_sha256 != sample.expected_sha256:
                raise ValueError("Audio SHA-256 differs from the corpus manifest")
            with monitor:
                startup = time.perf_counter()
                async with TestHarness(**kwargs) as harness:
                    if self.context and sample.page:
                        harness._processor.set_vocabulary(sample.page)
                    harness.on_update(observe)
                    result.startup_time_s = time.perf_counter() - startup
                    result.effective_config = {
                        key: value for key, value in vars(harness._processor.args).items()
                        if key != "api_token"
                    }
                    # Drafting is a property of the MT backend the engine
                    # resolved, not of the flags the caller passed: the bench
                    # CLI leaves --translation-backend unset by default and the
                    # configuration fills in nllb, which drafts. It is not a
                    # property of the buffer either: a segment backend can hold
                    # untranslated source text there, and a lead computed from
                    # that would invent a provisional translation.
                    drafting_backend = drafts_provisional_text(result.effective_config)
                    feed_started = time.perf_counter()
                    try:
                        # Decode before starting the audio clock; conversion is not streaming latency.
                        player = harness.load_audio(sample.path)
                        feed_started = time.perf_counter()
                        await player.play(speed=self.speed)
                        feed_finished = time.perf_counter()
                        result.feed_time_s = feed_finished - feed_started
                        state = await harness.finish(timeout=max(120, sample.duration * 2.5))
                        finished = time.perf_counter()
                        result.finalization_time_s = finished - feed_finished
                        if self.speed:
                            result.source_end_lag_s = finished - feed_started - sample.duration/self.speed
                    finally:
                        result.wall_time_s = time.perf_counter() - feed_started
                        result.hypothesis = harness.state.committed_text or harness.state.text
                        result.translation = _reported_translation(harness.state, drafting_backend=drafting_backend)
                        if line_translation_times:
                            result.final_translation_time_s = max(line_translation_times.values())
                        if drafting_backend and first_provisional_time_s is not None \
                                and result.final_translation_time_s is not None:
                            # A draft that arrived after the final text gave the
                            # reader nothing, so the lead is zero, never negative.
                            result.provisional_lead_s = max(
                                result.final_translation_time_s - first_provisional_time_s, 0.0)
                    metrics = harness.metrics
                    result.processing_time_s = metrics.total_processing_time_s
                    result.rtf = result.processing_time_s / sample.duration if sample.duration > 0 else None
                    result.avg_latency_ms, result.p95_latency_ms = metrics.avg_latency_ms, metrics.p95_latency_ms
                    result.n_transcription_calls, result.n_tokens = metrics.n_transcription_calls, metrics.n_tokens_produced
                    result.n_lines = len(state.speech_lines)
                    result.timing_valid, result.timing_monotonic = state.timing_valid, state.timing_monotonic
            if result.translation_errors:
                raise RuntimeError("Translation failed: " + "; ".join(result.translation_errors))
            if result.target_language and not same_language(sample.language, result.target_language):
                result.translation_reference = sample.translation_references.get(result.target_language, "")
                if result.translation_reference.strip():
                    # A reference with an empty final output is a 0% measurement,
                    # not a missing one: a dropped translation has to show up in
                    # the pair's corpus score. A row with no reference for the
                    # target language is not scored at all.
                    result.chrf = compute_chrf(result.translation_reference, result.translation)
            by_character = sample.language in {"zh", "cmn", "ja", "yue"}
            if self.speed == 1 and sample.word_ends:
                result.word_shown_delays_s, result.word_commit_delays_s, result.rewritten_words = word_delays(
                    sample.reference, sample.word_ends, snapshots, by_character=by_character)
            if sample.phrases:
                result.phrases_found, result.phrases_said = count_phrases(
                    sample.phrases, sample.reference, result.hypothesis)
            if sample.category == "nonspeech":
                invented = normalize_text(result.hypothesis).split()
                result.invented_words = len("".join(invented)) if by_character else len(invented)
            if sample.reference.strip():
                if by_character:
                    ref = " ".join("".join(normalize_text(sample.reference).split()))
                    hyp = " ".join("".join(normalize_text(result.hypothesis).split()))
                    scores = compute_wer(ref, hyp)
                    result.cer = scores["wer"]
                    result.cer_details = {key: scores[key] for key in ("substitutions", "insertions", "deletions")}
                    result.cer_details.update(ref_chars=scores["ref_words"], hyp_chars=scores["hyp_words"])
                else:
                    scores = compute_wer(sample.reference, result.hypothesis)
                    result.wer = scores["wer"]
                    result.wer_details = {key: scores[key] for key in (
                        "substitutions", "insertions", "deletions", "ref_words", "hyp_words")}
        except Exception as exc:
            result.status = "timeout" if isinstance(exc, TimeoutError) else "error"
            result.error = f"{type(exc).__name__}: {exc}"
            result.wer = result.cer = result.rtf = result.processing_time_s = None
            logger.warning("Benchmark %s failed: %s", sample.name, result.error)
        finally:
            result.rss_peak_bytes, result.rss_samples = monitor.rss_peak_bytes, monitor.rss_samples
            result.mlx_peak_bytes, result.mlx_active_bytes = monitor.mlx_peak_bytes, monitor.mlx_active_bytes
        return result
