#!/usr/bin/env python3
"""Pick the clips that are sent in real time, from the two corpora already prepared.

A real-time run takes as long as its audio, for one model at a time. This keeps as many
clips of each situation: read aloud, in a debate and, in English, in a meeting. Clips with
digits are left out: "800" and "eight hundred" are the same word said, not the same text.
"""
import json
import random
from pathlib import Path

CORPORA = Path(__file__).resolve().parent.parent / "benchmarks/corpora"
CLIPS = {("en", "fleurs"): 6, ("en", "parliament"): 6, ("en", "meeting-close"): 6,
         ("fr", "fleurs"): 9, ("fr", "parliament"): 9}


def main():
    pools, word_ends, aligners = {}, {}, set()
    for corpus in ("fleurs-90", "spontaneous-180"):
        manifest = json.loads((CORPORA / f"{corpus}.json").read_text())
        words = json.loads((CORPORA / f"{corpus}.words.json").read_text())
        word_ends |= words["word_ends"]
        aligners.add(words["aligner"])
        for row in manifest["samples"]:
            if row["name"] in word_ends and not any(char.isdigit() for char in row["reference"]):
                row = {**row, "file": f"{manifest['cache_subdir']}/{row['file']}"}
                pools.setdefault((row["language"], row["category"]), []).append(row)
    pick = random.Random(7).sample
    samples = [row for kind, count in CLIPS.items() for row in pick(pools[kind], count)]
    names = [row["name"] for row in samples]
    (CORPORA / "live-36.json").write_text(json.dumps({
        "manifest_version": 1, "dataset": "FLEURS, VoxPopuli and AMI", "split": "test", "seed": 7,
        "cache_subdir": ".", "samples": samples}, ensure_ascii=False, indent=2) + "\n")
    (aligner,) = aligners
    (CORPORA / "live-36.words.json").write_text(json.dumps(
        {"aligner": aligner, "word_ends": {name: word_ends[name] for name in names}}) + "\n")
    print(f"{len(samples)} clips, {sum(row['duration'] for row in samples) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
