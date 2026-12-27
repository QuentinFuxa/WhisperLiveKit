#!/usr/bin/env python3
"""Freeze 180 clips of spontaneous speech: debates (VoxPopuli) and meetings (AMI).

FLEURS is read aloud by one person near a microphone. Here speakers hesitate, have
accents, and the same 50 meeting utterances are heard by a close microphone and by one
on the table. Downloads 2.4 GB of Parquet files, once. Needs the ``test`` extra.
"""
import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

VOXPOPULI = "facebook/voxpopuli", "db0a600a0776f910769e9dc1fdd7f218e8f78a45"
AMI = "edinburghcstr/ami", "0c2aaba73353af9145afbdea75badca51196ef12"
CACHE = Path.home() / ".cache/whisperlivekit/benchmark_data/spontaneous_v1"


def shard(dataset, config):
    repository, revision = dataset
    return hf_hub_download(repository, f"{config}/test/0000.parquet", repo_type="dataset", revision=revision)


def rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(64, columns=columns):
        yield from batch.to_pylist()


def freeze(name, audio, reference, language, category, source):
    values, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    assert rate == 16000 and values.ndim == 1
    path = CACHE / f"{name}.wav"
    sf.write(path, values, rate, subtype="PCM_16")
    return {"name": name, "file": path.name, "reference": reference, "duration": len(values) / rate,
            "language": language, "category": category, "sample_rate": rate,
            "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "source": source}


def debates(language, pick):
    path = shard(VOXPOPULI, language)
    texts = [row["raw_text"] or "" for row in rows(path, ["raw_text"])]
    chosen = set(pick([i for i, text in enumerate(texts) if 8 <= len(text.split()) <= 60], 40))
    for i, row in enumerate(rows(path, ["audio"])):
        if i in chosen:
            yield freeze(f"vox_{language}_{i}", row["audio"], texts[i], language, "parliament",
                         f"{VOXPOPULI[0]}@{VOXPOPULI[1]}/{language}/test/0000.parquet#{i}")


def meetings(pick):
    """The same utterances from the close (ihm) and the table (sdm) microphones."""
    paths = {microphone: shard(AMI, microphone) for microphone in ("ihm", "sdm")}
    spoken = {}
    for microphone, path in paths.items():
        spoken[microphone] = [
            ((row["meeting_id"], round(row["begin_time"], 2), round(row["end_time"], 2)), row["text"].lower())
            for row in rows(path, ["meeting_id", "begin_time", "end_time", "text"])]
    both = set(dict(spoken["ihm"])) & set(dict(spoken["sdm"]))
    long = sorted(key for key, text in dict(spoken["ihm"]).items()
                  if key in both and 4 <= key[2] - key[1] <= 20 and len(text.split()) >= 8)
    number = {key: i for i, key in enumerate(sorted(pick(long, 50)))}
    for microphone, category in (("ihm", "meeting-close"), ("sdm", "meeting-table")):
        for i, row in enumerate(rows(paths[microphone], ["audio"])):
            key, text = spoken[microphone][i]
            if key in number:
                yield freeze(f"ami_{microphone}_{number[key]}", row["audio"], text, "en", category,
                             f"{AMI[0]}@{AMI[1]}/{microphone}/test/0000.parquet#{i}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/corpora/spontaneous-180.json"))
    output = parser.parse_args().output
    CACHE.mkdir(parents=True, exist_ok=True)
    pick = random.Random(7).sample
    samples = [*debates("fr", pick), *debates("en", pick), *meetings(pick)]
    manifest = {"manifest_version": 1, "dataset": "VoxPopuli and AMI", "split": "test", "seed": 7,
                "licenses": {VOXPOPULI[0]: "CC0-1.0", AMI[0]: "CC-BY-4.0"},
                "cache_subdir": CACHE.name, "samples": samples}
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(output, f"{len(samples)} clips, {sum(sample['duration'] for sample in samples) / 60:.0f} minutes")


if __name__ == "__main__":
    main()
