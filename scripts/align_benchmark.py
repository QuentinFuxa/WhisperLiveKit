#!/usr/bin/env python3
"""Write the end time of every reference word of a benchmark manifest.

Real-time runs compare them with the moment each word was shown. They come from
one forced aligner, Qwen3-ForcedAligner, so that no benchmarked backend is judged
on its own timestamps. Needs Apple Silicon and the mlx-qwen3-asr extra.
"""
import argparse
import json
from pathlib import Path

import soundfile as sf

from whisperlivekit.benchmark.datasets import load_manifest
from whisperlivekit.benchmark.word_delay import units

ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
LANGUAGES = {"en": "English", "fr": "French", "zh": "Chinese"}


def _letters(text):
    return [char for char in text if char.isalnum()]


def word_ends(reference, aligned, by_character):
    """One time per unit, matched by letters: the aligner cuts some words differently."""
    ends = [word.end_time for word in aligned for _ in _letters(word.text)]
    result, position = [], 0
    for unit in units(reference, by_character):
        position += len(_letters(unit))
        result.append(round(float(ends[max(0, min(position, len(ends)) - 1)]), 2))
    if position != len(ends):
        raise ValueError(f"{position} letters in the reference, {len(ends)} aligned: {reference}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="+")
    paths = parser.parse_args().manifest
    from mlx_qwen3_asr.forced_aligner import ForcedAligner

    aligner = ForcedAligner(ALIGNER)
    for path in paths:
        ends = {}
        for sample in load_manifest(path):
            if not sample.reference.strip():
                continue
            audio, _ = sf.read(sample.path, dtype="float32")
            by_character = sample.language == "zh"
            text = " ".join(units(sample.reference, by_character))
            aligned = aligner.align(audio, text, LANGUAGES[sample.language])
            ends[sample.name] = word_ends(sample.reference, aligned, by_character)
        rows = ",\n".join(f"    {json.dumps(name)}: {json.dumps(times)}" for name, times in ends.items())
        path.with_suffix(".words.json").write_text(
            f'{{\n  "aligner": {json.dumps(ALIGNER)},\n  "word_ends": {{\n{rows}\n  }}\n}}\n')


if __name__ == "__main__":
    main()
