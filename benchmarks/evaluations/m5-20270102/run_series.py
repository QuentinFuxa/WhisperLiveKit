"""Run what is missing of this series. It can be stopped and started again at any time.

    python run_series.py          # accuracy and context first, three at a time, then delays
    python run_series.py --list   # what is done and what is left

Delays are measured in real time, one model at a time: leave the machine alone for them,
plugged in. Count about two hours for the first part and an hour and a half for the second.
TinyASR needs WLK_TINYASR_LIB (docs/backends.md).
"""
import gzip
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPORA = HERE.parent.parent / "corpora"
DESKTOP = Path.home() / ".cache/whisperlivekit/benchmark_data/desktop_v1/manifest.json"
TAKES_CONTEXT = ("whisper", "nemotron-3.5", "unified", "tinyasr")
RUNS = {
    "accuracy-read": (CORPORA / "fleurs-90.json", "en,fr", ["--speed", "0"]),
    "accuracy-spontaneous": (CORPORA / "spontaneous-180.json", "en,fr",
                             ["--speed", "0", "--categories", "parliament,meeting-close"]),
    "screen": (DESKTOP, "en", ["--speed", "0"]),
    "page": (DESKTOP, "en", ["--speed", "0", "--context"]),
    "live": (CORPORA / "live-36.json", "en,fr", ["--speed", "1", "--warmup"]),
}


def run(job):
    kind, model = job
    manifest, languages, options = RUNS[kind]
    target = HERE / "reports" / f"{kind}-{model['id']}.json.gz"
    with tempfile.TemporaryDirectory() as folder:
        report, config, log = (Path(folder) / name for name in ("report.json", "config.json", "log"))
        config.write_text(json.dumps(model.get("config", {})))
        with log.open("w") as output:
            code = subprocess.run(
                [str(Path(sys.executable).parent / "wlk"), "bench", "--backend", model["backend"],
                 "--model", model.get("model", "base"), "--config", str(config), "--languages", languages,
                 "--manifest", str(manifest), "--json", str(report), *options],
                stdout=output, stderr=output, env={**os.environ, "PYTHONPATH": str(HERE.parents[2])}).returncode
        if report.exists():
            target.write_bytes(gzip.compress(report.read_bytes(), mtime=0))
        print(f"{target.name}: {'done' if code == 0 else 'FAILED ' + log.read_text()[-400:]}", flush=True)


def main():
    models = json.loads((HERE / "models.json").read_text())
    jobs = [(kind, model) for kind in RUNS for model in models
            if kind != "page" or model["id"].startswith(TAKES_CONTEXT)]
    left = [job for job in jobs if not (HERE / "reports" / f"{job[0]}-{job[1]['id']}.json.gz").exists()]
    print(f"{len(jobs) - len(left)} of {len(jobs)} runs done")
    if "--list" in sys.argv:
        print(*(f"{kind}-{model['id']}" for kind, model in left), sep="\n")
        return
    (HERE / "reports").mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(run, (job for job in left if job[0] != "live")))
    for job in left:
        if job[0] == "live":
            run(job)


if __name__ == "__main__":
    main()
