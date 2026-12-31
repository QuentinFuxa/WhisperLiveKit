#!/usr/bin/env python3
"""Compose the stress corpus from the FLEURS clips cached by prepare_fleurs_benchmark.py.

Clean clips hide what live audio does to a pipeline. Each sample here is a recipe
of clip spans, silence and noise, so it needs no download and has an exact
reference:

  opening    a phrase under 2 s, a 7 s pause, then a full sentence
  pause      two sentences around a 10 s pause
  noise      two sentences around 6 s of noise
  quiet      one sentence at -46 dBFS
  nonspeech  silence, noise or hum: every transcribed word is invented
"""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

RATE = 16000
CACHE = Path.home() / ".cache/whisperlivekit/benchmark_data"

# Sample spans cut at a word boundary. whisper-small transcribes each span, on its
# own, exactly as the start of the clip's FLEURS reference.
OPENINGS = {
    "en": [
        {"name": "fleurs_en_1700", "start": 13280, "end": 40960,
         "reference": "it is thinner under"},
        {"name": "fleurs_en_1735", "start": 0, "end": 23680,
         "reference": "researchers from"},
        {"name": "fleurs_en_1739", "start": 0, "end": 25920,
         "reference": "resting on the top"},
        {"name": "fleurs_en_1793", "start": 0, "end": 23680,
         "reference": "if you're not"},
    ],
    "fr": [
        {"name": "fleurs_fr_1682", "start": 21919, "end": 50560,
         "reference": "bien que personne ne sache vraiment qui"},
        {"name": "fleurs_fr_1735", "start": 19680, "end": 48960,
         "reference": "des chercheurs de l'université"},
        {"name": "fleurs_fr_1793", "start": 45920, "end": 71040,
         "reference": "si vous n'avez pas l'habitude de"},
        {"name": "fleurs_fr_1797", "start": 17760, "end": 45760,
         "reference": "tout le monde fait partie de la société"},
    ],
    "zh": [
        {"name": "fleurs_zh_1682", "start": 35040, "end": 59520,
         "reference": "虽然没有人能确定"},
        {"name": "fleurs_zh_1711", "start": 20640, "end": 45440,
         "reference": "这些理论研究为什么"},
        {"name": "fleurs_zh_1793", "start": 9120, "end": 27520,
         "reference": "如果你不习惯"},
    ],
}


def speech(sample, dbfs=-20):
    """A clip span at a fixed RMS level, as float samples."""
    with wave.open(str(CACHE / "fleurs_v1" / sample["file"])) as audio:
        pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    pcm = pcm[sample.get("start", 0):sample.get("end")].astype(np.float64)
    return pcm * (32768 * 10 ** (dbfs / 20) / np.sqrt(np.mean(pcm ** 2)))


def silence(seconds):
    return np.zeros(int(seconds * RATE))


def noise(seconds, seed, dbfs=-40):
    values = np.random.default_rng(seed).integers(-1000, 1001, int(seconds * RATE)).astype(np.float64)
    return values * (32768 * 10 ** (dbfs / 20) / np.sqrt(np.mean(values ** 2)))


def hum(seconds, dbfs=-30):
    t = np.arange(int(seconds * RATE)) / RATE
    values = np.sin(2 * np.pi * 150 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return values * (32768 * 10 ** (dbfs / 20) / np.sqrt(np.mean(values ** 2)))


def recipes(language, clips):
    """Yield (name, category, reference, parts) for one language."""
    joiner = "" if language == "zh" else " "
    openings = OPENINGS[language]
    others = [clip for clip in clips if clip["name"] not in {opening["name"] for opening in openings}]
    by_name = {clip["name"]: clip for clip in clips}
    for i, opening in enumerate(openings):
        span = {**by_name[opening["name"]], **opening}
        yield (f"opening_{i}", "opening", joiner.join((opening["reference"], others[i]["reference"])),
               [speech(span), silence(7), speech(others[i])])
    for i in range(3):
        first, second = others[4 + 2 * i], others[5 + 2 * i]
        reference = joiner.join((first["reference"], second["reference"]))
        yield f"pause_{i}", "pause", reference, [speech(first), silence(10), speech(second)]
        yield f"noise_{i}", "noise", reference, [speech(first), noise(6, i), speech(second)]
        yield f"quiet_{i}", "quiet", others[10 + i]["reference"], [speech(others[10 + i], dbfs=-46)]
    yield "nonspeech_silence", "nonspeech", "", [silence(10)]
    yield "nonspeech_noise", "nonspeech", "", [noise(10, 100)]
    yield "nonspeech_hum", "nonspeech", "", [hum(10)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path("benchmarks/corpora/fleurs-90.json"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/corpora/stress.json"))
    args = parser.parse_args()
    source = json.loads(args.source.read_text())
    rows = []
    for language in ("en", "fr", "zh"):
        clips = [sample for sample in source["samples"] if sample["language"] == language]
        for name, category, reference, parts in recipes(language, clips):
            pcm = np.clip(np.rint(np.concatenate(parts)), -32768, 32767).astype("<i2")
            path = CACHE / "stress_v1" / language / f"{name}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                audio.writeframes(pcm.tobytes())
            rows.append({"name": f"{language}_{name}", "file": f"{language}/{path.name}", "reference": reference,
                         "duration": len(pcm) / RATE, "language": language, "category": category,
                         "sample_rate": RATE, "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "source": f"composed from {source['dataset']}@{source['revision']}"})
    manifest = {"manifest_version": 1, "dataset": source["dataset"], "revision": source["revision"],
                "cache_subdir": "stress_v1", "samples": rows, "continuous": []}
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"{args.output}: {len(rows)} samples, {sum(row['duration'] for row in rows):.0f} s")


if __name__ == "__main__":
    main()
