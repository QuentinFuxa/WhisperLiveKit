"""Terminal summaries and versioned JSON export of diagnostic benchmarks."""

import json
import sys
from pathlib import Path
from typing import TextIO

from whisperlivekit.benchmark.metrics import BenchmarkReport


def _number(value, decimals=2):
    return f"{value:.{decimals}f}" if value is not None else "n/a"


def print_report(report: BenchmarkReport, out: TextIO = sys.stderr) -> None:
    out.write(f"\nWhisperLiveKit benchmark: {report.backend} / {report.model_size}\n")
    out.write(f"Feed speed: {report.feed_speed} (0 = immediate, 1 = real time)\n")
    out.write(f"{'Sample':<26} {'State':<8} {'WER/CER%':>8} {'ASR RTF':>8} {'Wall s':>8} {'First s':>8} {'EOF s':>8}\n")
    for result in report.results:
        out.write(
            f"{result.sample_name:<26} {result.status:<8} "
            f"{_number((result.cer if result.cer is not None else result.wer) * 100 if result.cer is not None or result.wer is not None else None):>8} "
            f"{_number(result.rtf, 3):>8} {_number(result.wall_time_s):>8} "
            f"{_number(result.first_visible_time_s):>8} {_number(result.finalization_time_s):>8}\n"
        )
        if result.error:
            out.write(f"  {result.error}\n")
        if result.chrf is not None or result.target_language:
            out.write(
                f"  translation -> {result.target_language or 'none'}: "
                f"chrF {_number(result.chrf)}; first {_number(result.first_translation_time_s)}s; "
                f"final {_number(result.final_translation_time_s)}s; "
                f"provisional lead {_number(result.provisional_lead_s)}s\n"
            )
        if result.status == "ok" and not (result.timing_valid and result.timing_monotonic):
            out.write("  Timestamp ordering/bounds require inspection.\n")
    out.write(f"\n{len(report.successful_results)}/{report.n_samples} completed; {report.n_failed} failed.\n")
    out.write(f"Successful samples: weighted WER {_number(report.weighted_wer * 100 if report.weighted_wer is not None else None)}%; ASR RTF {_number(report.overall_rtf, 3)}\n")
    if report.weighted_cer is not None:
        out.write(f"Chinese/Japanese character error rate: {report.weighted_cer * 100:.2f}%\n")
    groups = report.by_category
    if len({key.split("/")[1] for key in groups}) > 1:
        out.write(f"\n{'Language/category':<22} {'Rows':>5} {'WER/CER%':>9} {'Subst.':>7} {'Added':>6} {'Lost':>6}\n")
        for key, group in groups.items():
            rate = group["error_rate"]
            out.write(f"{key:<22} {group['n_rows']:>5} {_number(rate * 100 if rate is not None else None):>9} "
                      f"{group['substitutions']:>7} {group['insertions']:>6} {group['deletions']:>6}\n")
    if report.invented_words is not None:
        out.write(f"Words invented on audio without speech: {report.invented_words}\n")
    if report.phrases_said:
        out.write(f"Names on screen: {report.phrases_found}/{report.phrases_said} recognized "
                  f"({report.phrases_found / report.phrases_said:.0%}), "
                  f"{'with' if report.context else 'without'} the page as context\n")
    if report.rewritten_words is not None:
        def delay(field):
            return " / ".join(f"{_number(report.word_delay(field, quantile))} s" for quantile in (.5, .95))
        out.write(f"After a word is said (median / p95): shown for good {delay('word_shown_delays_s')}, "
                  f"committed {delay('word_commit_delays_s')}; "
                  f"{report.rewritten_words:.0%} of the words were rewritten on screen\n")
    translation = report.translation
    if translation.get("target_language"):
        producer = " ".join(part for part in (translation.get("backend"), translation.get("model")) if part)
        out.write(f"Translation into {translation['target_language']}"
                  f"{' via ' + producer if producer else ''}: corpus chrF per source->target pair\n")
        for pair, record in report.corpus_chrf_by_pair.items():
            unscored = f", {record['n_unscored']} unscored" if record["n_unscored"] else ""
            out.write(f"  {pair} {_number(record['corpus_chrf'])}% "
                      f"({record['n_rows']} scored rows{unscored})\n")
        out.write(
            f"Translation latency: per-row mean chrF {_number(report.avg_chrf)}%; "
            f"first translation p95 {_number(report.percentile('first_translation_time_s'))}s; "
            f"final translation p95 {_number(report.percentile('final_translation_time_s'))}s; "
            f"provisional lead p95 {_number(report.percentile('provisional_lead_s'))}s\n"
        )
    out.write("ASR RTF measures inference calls. Wall time includes audio pacing and EOF drain.\n")
    out.write("First visible text is measured only at speed=1; it is not per-word latency. EOF time starts after actual feeding ends.\n")
    out.write("Failed samples are excluded from scores; inspect their records before comparing runs.\n\n")


def print_transcriptions(report: BenchmarkReport, out: TextIO = sys.stderr) -> None:
    for result in report.results:
        out.write(f"\n{result.sample_name} ({result.language}, {result.status})\n")
        out.write(f"  ref: {result.reference}\n  hyp: {result.hypothesis}\n")


def write_json(report: BenchmarkReport, path: str) -> None:
    Path(path).write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
