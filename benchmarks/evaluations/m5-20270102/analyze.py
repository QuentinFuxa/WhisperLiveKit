"""Turn the reports of this series into ``summary.json``: one row per model, with intervals.

Every model hears the same clips. An interval comes from drawing the clips again 2000
times, the same draws for every model. In each language, each situation counts as much:
read aloud, in a debate and, in English, in a meeting.
"""
import gzip
import json
import random
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
DRAWS = 2000


def report(name):
    path = HERE / "reports" / f"{name}.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))["results"] if path.exists() else []


def quantile(values, share):
    values = sorted(values)
    return values[min(len(values) - 1, int(share * len(values)))]


def rate(counts):
    total = sum(count[1] for count in counts)
    return 100 * sum(count[0] for count in counts) / total


def estimate(groups, seed=7):
    """Mean of the rates of the groups of ``(errors, words)``, and its 95% interval."""
    draw = random.Random(seed)
    means = [mean(rate(draw.choices(group, k=len(group))) for group in groups) for _ in range(DRAWS)]
    return {"value": round(mean(map(rate, groups)), 2),
            "low": round(quantile(means, .025), 2), "high": round(quantile(means, .975), 2)}


def errors(row):
    details = row["wer_details"]
    return details["substitutions"] + details["insertions"] + details["deletions"], details["ref_words"]


def summarize(model):
    name = model["id"]
    row = {key: model[key] for key in ("id", "name", "family")}
    clips = [clip for part in ("read", "spontaneous") for clip in report(f"accuracy-{part}-{name}")]
    failed = [clip["sample"] for clip in clips if clip["status"] != "ok"]
    # "800" and "eight hundred" are the same words said.
    clips = [clip for clip in clips if clip["status"] == "ok" and not any(map(str.isdigit, clip["reference"]))]
    live = [clip for clip in report(f"live-{name}") if clip["status"] == "ok"]
    for language in ("en", "fr"):
        groups = {}
        for clip in clips:
            if clip["language"] == language:
                groups.setdefault(clip["category"], []).append(errors(clip))
        heard = [clip for clip in live if clip["language"] == language]
        shown = [delay for clip in heard for delay in clip["word_shown_delays_s"]]
        committed = [delay for clip in heard for delay in clip["word_commit_delays_s"]]
        if groups:
            row[language] = {"wer": estimate(list(groups.values())),
                             "wer_by_situation": {key: round(rate(group), 1) for key, group in groups.items()}}
        if shown:
            row[language].update(
                shown_s={"median": round(quantile(shown, .5), 2), "p95": round(quantile(shown, .95), 2)},
                committed_s={"median": round(quantile(committed, .5), 2), "p95": round(quantile(committed, .95), 2)},
                rewritten=round(mean(clip["rewritten_words"] for clip in heard), 3))
    if live:
        row["compute_per_second"] = round(sum(clip["processing_time_s"] for clip in live)
                                          / sum(clip["duration_s"] for clip in live), 3)
        row["memory_gb"] = round(max(clip["rss_peak_bytes"] for clip in live) / 1e9, 1)
    for key, kind in (("names", "screen"), ("names_with_page", "page")):
        found = [(clip["phrases_found"], clip["phrases_said"]) for clip in report(f"{kind}-{name}")
                 if clip["status"] == "ok" and clip["phrases_said"]]
        if found:
            row[key] = estimate([found])
    row["failed"] = failed
    return row


if __name__ == "__main__":
    models = json.loads((HERE / "models.json").read_text())
    summary = [summarize(model) for model in models]
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for row in summary:
        print(f"{row['name']:30}", *(f"{language} {row[language]['wer']['value']:5.1f} "
              f"[{row[language]['wer']['low']:.1f}, {row[language]['wer']['high']:.1f}] "
              f"{row[language].get('shown_s', {})}" for language in ("en", "fr") if language in row),
              "| names", row.get("names", {}).get("value"), "->", row.get("names_with_page", {}).get("value"),
              "| compute", row.get("compute_per_second"), "GB", row.get("memory_gb"), "failed", len(row["failed"]))
