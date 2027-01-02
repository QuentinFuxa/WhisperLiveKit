"""Assemble the browser demo of ``demo/`` into a folder that any static host can serve.

    python scripts/build_demo.py
    python -m http.server --directory demo/dist 7860

The page runs this checkout's own Python code, so build it again after a change.
"""
import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from whisperlivekit.asr_tinyasr import TINYASR_PACKS, TINYASR_REPO, TINYASR_REVISION  # noqa: E402

# Everything the page downloads from elsewhere is pinned. The browser checks the hashes.
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/"
TINYASR = "https://cdn.jsdelivr.net/gh/dkaraush/tinyasr@39021c5372df3d311c9968583c60331e03ab097b/web/"
WASM = {  # In order of preference: the first one uses instructions that not every browser has.
    "tinyasr-relaxed.wasm": "sha256-AvW2jAaacVloF5kq39/rFlfpebOf25RjxI7L73rPHh0=",
    "tinyasr.wasm": "sha256-/q9nT4W2b/gCQzl/PBDxA9Xu+S/64ndJBgHqRa8usOc=",
}


def config():
    return {
        "pyodide": PYODIDE,
        "wasm": [{"url": TINYASR + name, "integrity": integrity} for name, integrity in WASM.items()],
        "models": f"https://huggingface.co/{TINYASR_REPO}/resolve/{TINYASR_REVISION}/models/",
        "packs": TINYASR_PACKS,
    }


def build(output):
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(ROOT / "demo", output, ignore=shutil.ignore_patterns("dist", "__pycache__"))
    for name in ("logo.svg", "logo-dark.svg"):
        shutil.copy2(ROOT / "docs/images" / name, output / name)
    shutil.copy2(ROOT / "whisperlivekit/web/pcm_worklet.js", output / "pcm_worklet.js")
    (output / "config.json").write_text(json.dumps(config(), indent=1), "utf-8")
    with zipfile.ZipFile(output / "whisperlivekit.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "whisperlivekit").rglob("*.py")):
            archive.write(path, path.relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "demo/dist")
    arguments = parser.parse_args()
    build(arguments.output)
    print(f"Built {arguments.output}")
