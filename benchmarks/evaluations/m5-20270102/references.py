"""Score the transcripts published with Talk2AgentBench on the recordings of this series.

They come from models that heard each whole recording, in the cloud for gpt-4o-transcribe.
Writes ``references.json``. Nothing of the dataset is kept: it states no licence.
"""
import json
from pathlib import Path
from urllib.request import urlopen

from analyze import estimate

from whisperlivekit.benchmark.metrics import count_phrases

HERE = Path(__file__).parent
DESKTOP = Path.home() / ".cache/whisperlivekit/benchmark_data/desktop_v1/manifest.json"
PUBLISHED = ("https://huggingface.co/datasets/tterumiimurett1/Talk2AgentBench/resolve/"
             "a521bf8725f37cce415f3f20c790f471b4574fc4/osworld/human_recordings/asr/")
SETS = ("gpt-4o-transcribe/raw_asr", "whisper_v3/raw_asr", "parakeet_tdt_0.6b_v2/raw_asr",
        "parakeet_tdt_0.6b_v2/raw_asr_bias", "qwen2.5_omni_7b/raw_asr", "qwen2.5_omni_7b/raw_asr_bias")

samples, scores = json.loads(DESKTOP.read_text())["samples"], {}
for name in SETS:
    with urlopen(f"{PUBLISHED}{name}.jsonl", timeout=60) as answer:
        texts = {row["task_id"]: row["transcript"] for row in map(json.loads, answer)}
    scores[name] = estimate([[count_phrases(sample["phrases"], sample["reference"], texts[sample["name"]] or "")
                              for sample in samples]])
    print(name, scores[name])
(HERE / "references.json").write_text(json.dumps(scores, indent=2) + "\n")
