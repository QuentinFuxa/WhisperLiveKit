---
title: WhisperLiveKit
emoji: 🎙️
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Live transcription that knows your names
tags:
  - automatic-speech-recognition
  - streaming
  - contextual-biasing
  - webassembly
models:
  - TelegramMessenger/TinyASR
---

# WhisperLiveKit in a browser tab

The same voice goes through [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) twice, without and
with a list of names. The list can change while someone speaks.

There is no server. The page runs the Python code of the package in [Pyodide](https://pyodide.org), in two web
workers, with TinyASR's own WebAssembly build as the model. Any host of static files can serve it, for any
number of visitors, and the audio stays on the visitor's computer.

## Build and try it

```bash
python scripts/build_demo.py
python -m http.server --directory demo/dist 7860
```

Then open <http://localhost:7860>. Browsers give the microphone to `localhost` and to HTTPS pages only.

## Publish it

This folder is a [static Space](https://huggingface.co/docs/hub/spaces-sdks-static) for Hugging Face, which
every account can have for free. Its settings are at the top of this file.

```bash
hf auth login
hf repos create <account>/whisperlivekit --type space --sdk static
hf upload <account>/whisperlivekit demo/dist . --type space --delete "*"
```

The last command also updates it. Build the page again first: it holds a copy of the package.

## What it depends on

| What | From | Pinned by |
|---|---|---|
| Pyodide and NumPy, 8 MB | jsDelivr | version |
| TinyASR's WebAssembly build, 0.3 MB | jsDelivr, from its GitHub repository | commit and hash |
| One model per language group, 30 to 40 MB | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) | revision |

Browsers need WebAssembly SIMD. Those with relaxed SIMD decode about twice as fast.

## Files

| File | Role |
|---|---|
| `app.js` | The page: downloads, audio, and what is shown |
| `worker.js` | One stream: Python, the package and the model in a web worker |
| `engine.py` | What replaces the shared library and the threads that a browser does not have |
| `tinyasr.js` | The calls of `whisperlivekit/asr_tinyasr.py`, on the WebAssembly build |
| `examples.json` | The recordings and their lists |
| `samples/` | Two cuts of [LibriVox](https://librivox.org) recordings, in the public domain, and the result shown before the first start |
