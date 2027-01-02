#!/usr/bin/env python3
"""Spoken desktop tasks that name something written on the screen, and the page around it.

People read aloud the tasks of OSWorld (Talk2AgentBench): "remove the dock in GIMP". Each
task comes with the names found on its screen. Kept here are the first recordings of the
tasks that say one of them, and 1000 labels of the interface of VS Code stand for the rest
of the page: a client sends everything it sees, not the three names that matter.

The recordings have no stated licence, so nothing of them is in this repository: the
manifest is written next to the audio, from pinned revisions.
"""
import hashlib
import json
import random
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import soundfile as sf

from whisperlivekit.benchmark.metrics import count_phrases

TASKS = ("https://huggingface.co/datasets/tterumiimurett1/Talk2AgentBench/resolve/"
         "a521bf8725f37cce415f3f20c790f471b4574fc4/osworld/")
VSCODE = "microsoft/vscode", "5333c1dd678257d8b3d71cbd683e0923ad2d3d0d"  # 1.151.1, MIT
CACHE = Path.home() / ".cache/whisperlivekit/benchmark_data/desktop_v1"
LABEL = re.compile(r"localize2?\((?:'[^']*'|\{[^}]*\}),\s*(?:\"([^\"]+)\"|'([^']+)')")


def fetch(url):
    with urlopen(url, timeout=60) as answer:
        return answer.read()


def labels(count):
    """Titles of commands, menus and views, as a user of VS Code sees them."""
    repository, commit = VSCODE
    tree = json.loads(fetch(f"https://api.github.com/repos/{repository}/git/trees/{commit}?recursive=1"))["tree"]
    sources = sorted(entry["path"] for entry in tree if "test" not in entry["path"] and re.search(
        r"^src/vs/workbench/.*(contribution|[aA]ctions|[cC]ommands)\.ts$", entry["path"]))
    with ThreadPoolExecutor(16) as pool:
        texts = pool.map(fetch, (f"https://raw.githubusercontent.com/{repository}/{commit}/{path}" for path in sources))
    found = {}
    for text in texts:
        for quoted in LABEL.findall(text.decode()):
            label = "".join(quoted).replace("&&", "").strip(" .…:")
            if 3 <= len(label) <= 40 and len(label.split()) <= 5 and re.fullmatch(r"[\w '&/().,-]+", label):
                found[label] = None
    return sorted(random.Random(7).sample(sorted(found), count))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    # Two characters, such as the name of "1.png" without its extension, say nothing.
    named = {task["task_id"]: [name for name in task["biasing_list"] if len(re.findall(r"\w", name)) >= 3]
             for task in json.loads(fetch(TASKS + "bias_lists/OSWorld_biasing_list.json"))["tasks"]}
    recordings = [json.loads(line) for line in fetch(TASKS + "human_recordings/manifest.jsonl").splitlines()]
    chosen = [take for take in recordings if take["take"] == 1 and take["source_task_id"] in named
              and count_phrases(named[take["source_task_id"]], take["instruction"], take["instruction"])[1]]

    def sample(take):
        path = CACHE / f"{take['recording_id']}.mp3"
        if not path.exists():
            audio = fetch(TASKS + "human_recordings/" + urllib.parse.quote(take["audio"]))
            assert hashlib.sha256(audio).hexdigest() == take["sha256"], path.name
            path.write_bytes(audio)
        about = sf.info(path)
        return {"name": take["recording_id"], "file": path.name, "reference": take["instruction"],
                "duration": about.duration, "language": "en", "category": "desktop",
                "sample_rate": about.samplerate, "audio_sha256": take["sha256"],
                "source": "Talk2AgentBench", "phrases": named[take["source_task_id"]]}

    with ThreadPoolExecutor(8) as pool:
        samples = list(pool.map(sample, chosen))
    manifest = CACHE / "manifest.json"
    manifest.write_text(json.dumps({
        "manifest_version": 1, "dataset": "Talk2AgentBench", "split": "osworld", "cache_subdir": CACHE.name,
        "page": labels(1000), "samples": samples}, ensure_ascii=False, indent=2) + "\n")
    print(manifest, f"{len(samples)} tasks, {sum(row['duration'] for row in samples) / 60:.0f} minutes, "
          f"SHA-256 {hashlib.sha256(manifest.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
