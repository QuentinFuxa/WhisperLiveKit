"""Compare benchmark reports on the samples they share."""

import json
import sys
from pathlib import Path

import numpy as np

_EDITS = ("substitutions", "insertions", "deletions")


def _errors_by_sample(report, metric):
    """{sample: (errors, reference length)}, with repeats of a sample added up."""
    length = "ref_words" if metric == "wer" else "ref_chars"
    totals = {}
    for row in report["results"]:
        if row["status"] == "ok" and row[metric] is not None:
            details = row[f"{metric}_details"]
            errors, units = totals.get(row["sample"], (0, 0))
            totals[row["sample"]] = (errors + sum(details[key] for key in _EDITS), units + details[length])
    return totals


def compare_scores(baseline, candidate, metric, resamples=10_000):
    """Error rates on shared samples and a paired bootstrap interval of their difference.

    Samples are resampled, not words or repeats: errors within one recording are
    not independent. Returns None when the reports share no scored sample.
    """
    first, second = _errors_by_sample(baseline, metric), _errors_by_sample(candidate, metric)
    names = sorted(first.keys() & second.keys())
    if not names:
        return None
    a = np.array([first[name] for name in names], dtype=float)
    b = np.array([second[name] for name in names], dtype=float)
    draws = np.random.default_rng(0).integers(0, len(names), (resamples, len(names)))
    sums_a, sums_b = a[draws].sum(axis=1), b[draws].sum(axis=1)
    differences = sums_b[:, 0] / sums_b[:, 1] - sums_a[:, 0] / sums_a[:, 1]
    low, high = np.quantile(differences, (.025, .975))
    rate_a, rate_b = a[:, 0].sum() / a[:, 1].sum(), b[:, 0].sum() / b[:, 1].sum()
    return {"samples": len(names), "baseline": rate_a, "candidate": rate_b,
            "difference": rate_b - rate_a, "low": low, "high": high}


def print_comparison(paths, out=sys.stdout):
    """Compare every report with the first one."""
    reports = [json.loads(Path(path).read_text()) for path in paths]
    baseline = reports[0]
    if len({(r["corpus_sha256"], r["config"]["feed_speed"]) for r in reports}) > 1:
        raise ValueError("Reports must use the same corpus and feed speed")
    out.write(f"\nBaseline: {paths[0]}\n")
    for path, report in zip(paths[1:], reports[1:]):
        out.write(f"\n{path}\n")
        for metric in ("wer", "cer"):
            score = compare_scores(baseline, report, metric)
            if score is None:
                continue
            verdict = "no clear difference" if score["low"] <= 0 <= score["high"] else (
                "better" if score["high"] < 0 else "worse")
            out.write(f"  {metric.upper()} {score['baseline']:.1%} -> {score['candidate']:.1%}  "
                      f"({score['difference'] * 100:+.1f} points, 95% interval {score['low'] * 100:+.1f} to "
                      f"{score['high'] * 100:+.1f}, {score['samples']} samples): {verdict}\n")
        for key, label, unit in (("n_failed", "failed samples", ""), ("invented_words", "invented words", ""),
                                 ("overall_rtf", "ASR RTF", ""), ("first_visible_p95_s", "first text p95", " s"),
                                 ("finalization_p95_s", "finalization p95", " s"),
                                 ("rss_peak_bytes", "process RSS peak", " MB")):
            before, after = baseline["summary"].get(key), report["summary"].get(key)
            if before is None or after is None:
                continue
            if key == "rss_peak_bytes":
                before, after = before / 1e6, after / 1e6
            out.write(f"  {label} {before:.4g}{unit} -> {after:.4g}{unit}\n")
