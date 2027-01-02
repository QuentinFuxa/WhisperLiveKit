<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/QuentinFuxa/WhisperLiveKit/refs/heads/main/docs/images/logo-dark.svg" />
    <img width="330" alt="WLK" src="https://raw.githubusercontent.com/QuentinFuxa/WhisperLiveKit/refs/heads/main/docs/images/logo.svg" />
  </picture>
</p>
<p align="center"><b>The local speech engine for live apps and agents</b></p>
<p align="center">
Words appear while people are still talking, with who said them and a translation if you want one.<br>
Everything runs on your machine, behind the APIs your code already speaks.
</p>


<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/QuentinFuxa/WhisperLiveKit/refs/heads/main/docs/images/demo-dark.webp" />
    <img width="730" alt="Two people talk in English: each sentence appears as it is spoken, with its speaker and its French translation" src="https://raw.githubusercontent.com/QuentinFuxa/WhisperLiveKit/refs/heads/main/docs/images/demo.webp" />
  </picture>
</p>


<p align="center">
<a href="https://pypi.org/project/whisperlivekit/"><img alt="PyPI Version" src="https://img.shields.io/pypi/v/whisperlivekit?color=g"></a>
<a href="https://pepy.tech/project/whisperlivekit"><img alt="PyPI Downloads" src="https://static.pepy.tech/personalized-badge/whisperlivekit?period=total&units=international_system&left_color=grey&right_color=brightgreen&left_text=installations"></a>
<a href="https://pypi.org/project/whisperlivekit/"><img alt="Python Versions" src="https://img.shields.io/badge/python-3.11--3.13-dark_green"></a>
<a href="https://huggingface.co/qfuxa/qwen3-asr-0.6b-streaming">
  <img alt="Hugging Face models" src="https://img.shields.io/badge/🤗-Hugging%20Face%20Weights-yellow" />
</a>
<a href="https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache 2.0-dark_green"></a>
</p>


<p align="center">
<a href="https://trendshift.io/repositories/14685?utm_source=repository-badge&amp;utm_medium=badge&amp;utm_campaign=badge-repository-14685" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/repositories/14685" alt="QuentinFuxa%2FWhisperLiveKit | Trendshift" width="250" height="55"/></a>
</p>

## Quick start

```bash
pip install whisperlivekit
wlk --model base --language en
```

Open http://localhost:8000, click the red button and talk. The first start downloads the
model (about 300 MB). There is no API key, and the audio stays on your machine.

The page and most audio files need ffmpeg (`brew install ffmpeg` or `sudo apt install ffmpeg`).
For the microphone alone, `--pcm-input` does without it.

Then, depending on what you need:

| To | Run |
|---|---|
| Get [fewer errors](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/benchmarks/RESULTS.md) than Whisper base without a GPU (25 European languages, measured in English and French) | `wlk --backend nemotron-onnx --language en` ¹ |
| Use the GPU of a Mac | `pip install "whisperlivekit[mlx-whisper]"`<br>`wlk --model base --language en` picks it by itself |
| Translate as people speak | `pip install "whisperlivekit[translation]"`<br>`wlk --model base --language en --target-language fr` |
| Tell speakers apart | `pip install "whisperlivekit[diarization-sortformer]" "torch<2.16"` ² (Python 3.12 or 3.13)<br>`wlk --model base --language en --diarization` |
| Talk in the terminal, without a browser | `pip install "whisperlivekit[listen]"`<br>`wlk listen --model base --language en` |
| Transcribe a file, or write its subtitles | `wlk transcribe meeting.wav`<br>`wlk transcribe --format srt podcast.mp3 -o podcast.srt` |

¹ Nemotron Unified, TinyASR and the live vocabulary below are newer than the version on PyPI. Until
the next release, add them to the installation above with
`pip install --force-reinstall --no-deps "whisperlivekit @ git+https://github.com/QuentinFuxa/WhisperLiveKit"`.<br>
² NeMo, which runs this model, does not start with torch 2.16.

`wlk models` lists the models, and `wlk check` verifies the installation. If something does not
work, see the [troubleshooting guide](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/troubleshooting.md).

## Connect your app

Code written for a hosted speech API works by changing its address:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
with open("meeting.wav", "rb") as audio:
    print(client.audio.transcriptions.create(model="whisper-1", file=audio).text)
```

| You have | Point it to |
|---|---|
| An OpenAI client, for audio files | `http://localhost:8000/v1` |
| An [OpenAI Realtime client](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/integrations.md#openai-realtime-clients), for live transcription | `http://localhost:8000/v1` |
| A Deepgram client, or a voice agent built with [Pipecat](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/integrations.md#pipecat) | `ws://localhost:8000` |
| A voice agent built with [LiveKit Agents](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/integrations.md#livekit-agents) | `http://localhost:8000/v1/listen` |
| Claude Desktop, Claude Code, Cursor or another MCP client | [`wlk mcp`](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/integrations.md#mcp-server-for-llm-agents) |
| Home Assistant | [`wlk --wyoming-uri tcp://127.0.0.1:10300`](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/integrations.md#home-assistant-wyoming) |
| A browser tab to transcribe | The [Chrome extension](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/chrome-extension/README.md) |
| Your own client | `ws://localhost:8000/asr`, the [native WebSocket](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/API.md#websocket-streaming-api): WebM or another encoded format, or 16 kHz mono PCM with `--pcm-input` |

These are subsets of the OpenAI and Deepgram APIs: [docs/API.md](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/API.md) says what is
supported. There is also a native [macOS app](https://github.com/QuentinFuxa/WhisperLiveKit/tree/main/macos/WhisperLiveKitMac).

One server handles several people at once, each with their own settings, given in the address of
the native WebSocket:

| Parameter | Example | Effect |
|---|---|---|
| `language` | `?language=fr` | Language spoken in this session |
| `target_language` | `?target_language=de` | Language to translate to (the server must run with `--target-language`) |
| `context` | `?context=WhisperLiveKit%2C+Qwen3-ASR` | Names and terms that condition the decoder for the whole session (Whisper models) |
| `mode` | `?mode=diff` | Send only what changed instead of the full state (experimental) |
| `token` | `?token=...` | API token, when the server runs with `--api-token` (an `Authorization: Bearer` header works too) |

## Tell it what people may say

A speech model misspells the words that matter most: the names of people, products and files. Your
app often knows them. It can send them on the native WebSocket at any moment, and replace them as the
conversation moves on:

```json
{"type": "vocabulary", "phrases": ["Irina Axenova", "REDengine", "BraunAbility"]}
```

Three sentences from earnings calls, heard by Nemotron Unified without and with the names of the call:

| Without | With |
|---|---|
| ...the conference over to Irena Axanova | ...the conference over to **Irina Axenova** |
| ...a whole new version of the red engine | ...a whole new version of the **REDengine** |
| Brownability | **BraunAbility** |

It does not catch every name. On 772 clips of such calls, the share of names recognized goes from
47% to 72%. Send up to 2000 phrases, in any order: contacts, a product catalog, file names, the
labels of a page. A new list does not encode any audio again, so it can change at every screen.

A phrase can carry an identifier of yours, and the transcript then says which one was spoken. Your app
or your agent gets the contact or the product itself, without searching for it in the text:

```json
{"type": "vocabulary", "phrases": [{"text": "Irina Axenova", "id": "contact-42"}]}
```

```json
{"text": " I would now like to join the conference over to Irina Axenova, Investor Relations.",
 "mentions": [{"phrase": "Irina Axenova", "ids": ["contact-42"], "start": 9.2, "end": 10.16}]}
```

It works with Whisper, Nemotron and TinyASR.
[How it works, and all the measurements](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/API.md#live-vocabulary).

## Choose a model

| Model | Runs on | Languages | Live vocabulary | Start it with |
|---|---|---|---|---|
| Whisper (default) | CPU, NVIDIA, Apple Silicon | 99 | Yes | `--model small` |
| [Nemotron Unified](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/backends.md#nemotron-unified) | Any CPU, Apple Silicon | 25, European | Yes | `--backend nemotron-onnx` |
| [Parakeet TDT v3](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/backends.md#mlx-audio-through-mlx) | Apple Silicon | 25, European | No | `--backend mlx-audio-asr --asr-model mlx-community/parakeet-tdt-0.6b-v3` |
| [Qwen3-ASR](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/backends.md#qwen3-asr-streaming-hf-transformers) | NVIDIA, Apple Silicon, CPU | 30 | No | `--backend qwen3-streaming --language en` |
| [Voxtral Mini 4B](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/backends.md#voxtral-backend) | NVIDIA, Apple Silicon | 13 | No | `--backend voxtral` or `voxtral-mlx` |
| [Cohere Transcribe 2](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/backends.md#cohere-transcribe-2) | NVIDIA, Apple Silicon, CPU | 14 | No | `--backend cohere` |
| [Canary 1B v2](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/backends.md#canary-backend) | NVIDIA, CPU (slow) | 25, European | No | `--backend canary` |
| [SenseVoiceSmall](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/backends.md#funasr--sensevoicesmall) | NVIDIA, CPU | Chinese, Cantonese, English, Japanese, Korean | No | `--backend funasr` |
| [TinyASR](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/backends.md#tinyasr-experimental) (experimental) | CPU, 40 MB per language group | 73 | Yes | `--backend tinyasr` |

Every model except Whisper and `nemotron-onnx` needs an [optional dependency](#optional-dependencies) or a
build step, given on its page. [benchmarks/RESULTS.md](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/benchmarks/RESULTS.md) compares the errors and the
delays of Whisper, Nemotron, TinyASR, Qwen3-ASR and Voxtral on an Apple M5.

## How it works

Whisper was made for complete recordings. Run on each small piece of a live stream, it loses the
context, cuts words in half and rewrites what it just said. WLK adds what a live stream needs around
the model: it detects speech and pauses, decides when a word is certain enough to be shown for good,
and keeps one shared model for all the sessions.

<img alt="Architecture" src="https://raw.githubusercontent.com/QuentinFuxa/WhisperLiveKit/refs/heads/main/architecture.png" />

It builds on published research:

- **When to write a word:** [AlignAtt](https://arxiv.org/pdf/2305.11408) with [Simul-Whisper](https://arxiv.org/pdf/2406.10052) and [SimulStreaming](https://arxiv.org/abs/2506.17077), or [LocalAgreement](https://www.isca-archive.org/interspeech_2020/liu20s_interspeech.pdf) with [WhisperStreaming](https://github.com/ufal/whisper_streaming).
- **Who is speaking:** [Streaming Sortformer](https://arxiv.org/abs/2507.18446).
- **Translation while people speak:** [NLLW](https://github.com/QuentinFuxa/NoLanguageLeftWaiting), from and to 200 languages, based on [NLLB](https://arxiv.org/abs/2207.04672), and [AlignAtt4LLM](https://github.com/QuentinFuxa/Alignatt4LLM) ([IWSLT 2026](https://arxiv.org/abs/2606.03967)) for translation with an LLM.
- **Encoding each block of audio once:** [Qwen3-ASR-causal](https://github.com/QuentinFuxa/Qwen3-ASR-causal), our streaming encoder for Qwen3-ASR.

## Optional dependencies

| Feature | `uv sync` | `pip install -e` |
|-----------|-------------|-------------|
| **Apple Silicon MLX Whisper backend** | `uv sync --extra mlx-whisper` | `pip install -e ".[mlx-whisper]"` |
| **Cohere Transcribe 2 / Nano** | `uv sync --extra cohere` | `pip install -e ".[cohere]"` |
| **FunASR SenseVoiceSmall** | `uv sync --extra funasr` | `pip install -e ".[funasr]"` |
| **Voxtral (MLX backend, Apple Silicon)** | `uv sync --extra voxtral-mlx` | `pip install -e ".[voxtral-mlx]"` |
| **CPU PyTorch stack** | `uv sync --extra cpu` | `pip install -e ".[cpu]"` |
| **CUDA 12.9 PyTorch stack** | `uv sync --extra cu129` | `pip install -e ".[cu129]"` |
| **Translation** | `uv sync --extra translation` | `pip install -e ".[translation]"` |
| **Sentence tokenizer** | `uv sync --extra sentence_tokenizer` | `pip install -e ".[sentence_tokenizer]"` |
| **Voxtral (HF backend)** | `uv sync --extra voxtral-hf` | `pip install -e ".[voxtral-hf]"` |
| **Qwen3-ASR vLLM (CUDA)** | `uv sync --extra qwen3-vllm` | `pip install -e ".[qwen3-vllm]"` |
| **Qwen3-ASR streaming (HF, CUDA/MPS/CPU)** | `uv sync --extra qwen3-streaming` | `pip install -e ".[qwen3-streaming]"` |
| **Qwen3-ASR vLLM Metal (Apple Silicon)** | Install vllm-metal with its official installer, activate `~/.venv-vllm-metal`, then `uv pip install -e ".[qwen3-vllm-metal]"` | Install vllm-metal with its official installer, activate `~/.venv-vllm-metal`, then `pip install -e ".[qwen3-vllm-metal]"` |
| **Speaker diarization (Sortformer / NeMo 3.1, Python 3.12+)** | `uv sync --extra diarization-sortformer` | `pip install -e ".[diarization-sortformer]"` |
| **Speaker diarization (Sortformer / MLX, Apple Silicon, no NeMo)** | `uv sync --extra diarization-mlx-sortformer` | `pip install -e ".[diarization-mlx-sortformer]"` |
| *[Deprecated]* Speaker diarization with Diart (Python 3.11 or 3.12) | `uv sync --extra diarization-diart` | `pip install -e ".[diarization-diart]"` |
| **Canary-1b-v2 (NeMo 3.1, CUDA/CPU, Python 3.12+)** | `uv sync --extra canary` | `pip install -e ".[canary]"` |

The Diart backend is deprecated: it is limited to Python 3.11 and 3.12 because Diart 0.9.2 requires NumPy below 2, and selecting it emits a `FutureWarning`. Use Sortformer for diarization.

Supported GPU profiles:

```bash
# Profile A: Sortformer diarization
uv sync --extra cu129 --extra diarization-sortformer

# Profile B: Voxtral HF + translation
uv sync --extra cu129 --extra voxtral-hf --extra translation

# Profile C: Qwen3-ASR vLLM
uv sync --extra qwen3-vllm
```

`qwen3-vllm` uses vLLM's CUDA wheel stack and must be installed in a separate environment from `cu129`. Several heavy extras (`voxtral-hf`, `qwen3-vllm-metal`, and the vLLM stacks) intentionally conflict with one another and must be installed in separate environments; the authoritative list is `[tool.uv].conflicts` in `pyproject.toml`. The `canary` extra conflicts with `voxtral-hf` and `qwen3-vllm-metal`, but is compatible with `diarization-sortformer` (both pull `nemo-toolkit[asr]`).

See **Parameters & Configuration** below on how to use them.

<p align="center">
<img src="https://raw.githubusercontent.com/QuentinFuxa/WhisperLiveKit/refs/heads/main/benchmark_scatter_en_aware.png" alt="Speed vs Accuracy — English" width="700">
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/QuentinFuxa/WhisperLiveKit/refs/heads/main/benchmark_scatter_fr_aware.png" alt="Speed vs Accuracy — French" width="700">
</p>

Benchmarks use 6 minutes of public [LibriVox](https://librivox.org/) audiobook recordings per language (30s + 60s + 120s + 180s), with ground truth from [Project Gutenberg](https://www.gutenberg.org/). The figures above were measured on an NVIDIA H100 (CUDA); the qwen3 causal tower is English-only, so it only appears on the English chart. Fully reproducible with `python scripts/run_scatter_benchmark.py` (the script picks a matching combo set on Apple Silicon: mlx-whisper and voxtral-mlx instead of the CUDA-only backends). Raw results: [benchmarks/h100_scatter/](https://github.com/QuentinFuxa/WhisperLiveKit/tree/main/benchmarks/h100_scatter/).
We are actively looking for benchmark results on other hardware (different NVIDIA GPUs, Apple Silicon chips, cloud instances). If you run the benchmarks on your machine, please share your results via an issue or PR!


#### Use it to capture audio from web pages.

Go to `chrome-extension` for instructions.

<p align="center">
<img src="https://raw.githubusercontent.com/QuentinFuxa/WhisperLiveKit/refs/heads/main/chrome-extension/demo-extension.png" alt="WhisperLiveKit Demo" width="600">
</p>


## Use it from Python

The server is a small FastAPI application. To put the engine in yours, share one `TranscriptionEngine`
and create one `AudioProcessor` per connection:

```python
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from whisperlivekit import AudioProcessor, TranscriptionEngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = TranscriptionEngine(model_size="base", lan="en", pcm_input=True)
    yield


app = FastAPI(lifespan=lifespan)


async def send_results(websocket: WebSocket, results):
    async for result in results:
        await websocket.send_json(result.to_dict())
    await websocket.send_json({"type": "ready_to_stop"})


@app.websocket("/asr")
async def transcribe(websocket: WebSocket):
    await websocket.accept()
    await websocket.send_json({"type": "config", "useAudioWorklet": True})  # for the bundled page
    processor = AudioProcessor(transcription_engine=app.state.engine)
    sender = asyncio.create_task(send_results(websocket, await processor.create_tasks()))
    try:
        while True:  # 16 kHz mono PCM, 16 bits; an empty message ends the audio
            audio = await websocket.receive_bytes()
            await processor.process_audio(audio)
            if not audio:
                await sender
                break
    except WebSocketDisconnect:
        pass
    finally:
        sender.cancel()
        await processor.cleanup()
```

[basic_server.py](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/whisperlivekit/basic_server.py) is the complete version.

The web page is [live_transcription.html](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/whisperlivekit/web/live_transcription.html). To serve it
from your application, `from whisperlivekit import get_inline_ui_html` gives it as a single file.


## Parameters & Configuration


| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Whisper model size. List and recommendations [here](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/default_and_custom_models.md) | `base` |
| `--model-path` | Local .pt file/directory **or** Hugging Face repo ID containing the Whisper model. Overrides `--model`. Recommendations [here](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/default_and_custom_models.md) | `None` |
| `--language` | List [here](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/supported_languages.md). If you use `auto`, the model attempts to detect the language automatically, but it tends to bias towards English. | `auto` |
| `--target-language` | If sets, translates using [NLLW](https://github.com/QuentinFuxa/NoLanguageLeftWaiting). [200 languages available](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/supported_languages.md). If you want to translate to english, you can also use `--direct-english-translation`. The STT model will try to directly output the translation. | `None` |
| `--translation-backend` | `nllb` (in-process, CPU-friendly) or `alignatt`: streaming LLM translation through an [Alignatt4LLM](https://github.com/QuentinFuxa/Alignatt4LLM) sidecar, with attention-gated append-only commits. See [docs/translation-alignatt.md](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/translation-alignatt.md). | `nllb` |
| `--diarization` | Enable speaker identification | `False` |
| `--backend-policy` | Streaming strategy: `1`/`simulstreaming` uses AlignAtt SimulStreaming, `2`/`localagreement` uses the LocalAgreement policy | `simulstreaming` |
| `--backend` | ASR backend selector. `auto` picks MLX on macOS (if installed), otherwise Faster-Whisper, otherwise vanilla Whisper. Options: `mlx-whisper`, `faster-whisper`, `whisper`, `openai-api` (LocalAgreement only), `funasr` (SenseVoiceSmall, LocalAgreement only), `cohere` (Transcribe 2, LocalAgreement), `voxtral-mlx` (Apple Silicon), `voxtral` (HuggingFace), `qwen3-vllm`, `qwen3-vllm-metal` (Apple Silicon), `qwen3-streaming` (HuggingFace, CUDA/MPS/CPU), `canary` (NeMo, CUDA/CPU, LocalAgreement only), `nemotron-onnx` ([Nemotron Unified](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/backends.md#nemotron-unified) on any CPU, 25 European languages) | `auto` |
| `--pause-segmentation-seconds` | Create a stable transcript boundary when a VAD pause is longer than this many seconds. Use `0` to disable pause-based segmentation. | `5.0` |
| `--vocabulary` | File of phrases to expect, one per line. Clients can change theirs while they stream, and [give each phrase an identifier](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/API.md#phrase-identifiers) to be told when it is said. Whisper, Nemotron and TinyASR. See [Live Vocabulary](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/API.md#live-vocabulary). | `None` |
| `--asr-coalesce-min-s` | Defer an ASR call until this much new audio has accrued. Trades update cadence for fewer encoder passes; use `0` to disable. | `0` |
| `--no-vac` | Disable Voice Activity Controller. With LocalAgreement and `faster-whisper`, the VAD filter of `faster-whisper` then skips non-speech instead. NOT ADVISED | `False` |
| `--no-vad` | With `--no-vac`, also disable that VAD filter, so all audio reaches the model (LocalAgreement with `faster-whisper` only). No effect while the VAC is enabled. NOT ADVISED | `False` |
| `--warmup-file` | Audio file path for model warmup | `jfk.wav` |
| `--host` | Server host address | `localhost` |
| `--port` | Server port | `8000` |
| `--ssl-certfile` | Path to the SSL certificate file (for HTTPS support) | `None` |
| `--ssl-keyfile` | Path to the SSL private key file (for HTTPS support) | `None` |
| `--forwarded-allow-ips` | Ip or Ips allowed to reverse proxy the whisperlivekit-server. Supported types are  IP Addresses (e.g. 127.0.0.1), IP Networks (e.g. 10.100.0.0/16), or Literals (e.g. /path/to/socket.sock) | `None` |
| `--cors-origins` | Comma-separated list of allowed CORS origins. Empty disables CORS; use `*` to allow all origins. | empty |
| `--pcm-input` | raw PCM (s16le) data is expected as input and FFmpeg will be bypassed. Frontend will use AudioWorklet instead of MediaRecorder | `False` |
| `--lora-path` | Path or Hugging Face repo ID for LoRA adapter weights (e.g., `qfuxa/whisper-base-french-lora`). Only works with native Whisper backend (`--backend whisper`) | `None` |

| Translation options | Description | Default |
|-----------|-------------|---------|
| `--nllb-backend` | `transformers` or `ctranslate2` | `transformers` |
| `--nllb-size` | `600M` or `1.3B` | `600M` |

| Diarization options | Description | Default |
|-----------|-------------|---------|
| `--diarization-backend` |  `sortformer`, `mlx-sortformer` (Apple Silicon) or `diart` (deprecated) | `sortformer` |
| `--sortformer-model-path` | Path to a local Sortformer `.nemo` file, a directory containing exactly one `.nemo` file, or a NeMo/Hugging Face model ID. With `mlx-sortformer`: a local MLX model directory or Hugging Face repo. | `None` |
| `--sortformer-max-speakers` | Declare a known upper bound from 1 to 4 for a Sortformer session. The first N speaker channels are retained in arrival order. | all checkpoint channels (4 for the default model) |
| `--disable-punctuation-split` | [NOT FUNCTIONAL IN 0.2.15 / 0.2.16] Disable punctuation based splits. See #214 | `False` |
| `--segmentation-model` | Hugging Face model ID for Diart segmentation model. [Available models](https://github.com/juanmc2005/diart/tree/main?tab=readme-ov-file#pre-trained-models) | `pyannote/segmentation-3.0` |
| `--embedding-model` | Hugging Face model ID for Diart embedding model. [Available models](https://github.com/juanmc2005/diart/tree/main?tab=readme-ov-file#pre-trained-models) | `pyannote/embedding` |

`--sortformer-max-speakers` is an assertion about the audio, not speaker-count
estimation. Use it only when the session is known to contain at most N speakers.
If more speakers are present, later arrival-ordered channels are excluded and
those speakers can be attributed to a retained label. The default preserves the
full checkpoint output. Sortformer produces independent activity probabilities,
including overlapping activity, but WhisperLiveKit currently resolves each
diarization frame and ASR token to one speaker. This option does not add
simultaneous-speaker output.

The default checkpoint is `nvidia/diar_streaming_sortformer_4spk-v2` (CC-BY-4.0).
`--sortformer-model-path nvidia/diar_streaming_sortformer_4spk-v2.1` selects the
newer checkpoint, which loads with the same NeMo install but is distributed
under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
The two have not been compared on WhisperLiveKit's streaming configuration.

`--diarization-backend mlx-sortformer` runs the same streaming Sortformer
through [mlx-audio](https://github.com/Blaizzy/mlx-audio) on Apple Silicon,
without NeMo. Its default model,
[`mlx-community/diar_streaming_sortformer_4spk-v2.1-fp16`](https://huggingface.co/mlx-community/diar_streaming_sortformer_4spk-v2.1-fp16),
is a conversion of `nvidia/diar_streaming_sortformer_4spk-v2.1`. Its model card
declares no license of its own; the upstream v2.1 weights are distributed under
the NVIDIA Open Model License linked above. The extra uses the same mlx-audio
range as `nemotron-mlx-asr`, so both install together, and has the same
conflicts (`qwen3-streaming`, `qwen3-vllm` and `qwen3-vllm-metal`). It also
installs alongside `mlx-qwen3-asr` and the NeMo extras.
`--sortformer-max-speakers` applies the same arrival-order cap.

| Canary backend options (only used with `--backend canary`) | Description | Default |
|-----------|-------------|---------|
| `--canary-model` | HuggingFace/NGC model id or local `.nemo` path | `nvidia/canary-1b-v2` |
| `--canary-default-lang` | Fallback language used until auto-detection locks in. An explicit `--language` bypasses it. | `en` |
| `--canary-lid-model` | NeMo language-ID model used for `--language auto` | `langid_ambernet` |
| `--canary-lid-min-sec` | Non-negative minimum seconds of audio before attempting language detection | `2.0` |
| `--canary-lid-min-conf` | Confidence threshold in `[0, 1]` to lock in the detected language | `0.5` |

| SimulStreaming backend options | Description | Default |
|-----------|-------------|---------|
| `--disable-fast-encoder` | Disable Faster Whisper or MLX Whisper backends for the encoder (if installed). Inference can be slower but helpful when GPU memory is limited | `False` |
| `--custom-alignment-heads` | Use your own alignment heads, useful when `--model-dir` is used. Use `scripts/determine_alignment_heads.py` to extract them.
 | `None` |
| `--frame-threshold` | AlignAtt frame threshold (lower = faster, higher = more accurate) | `25` |
| `--beams` | Number of beams for beam search (1 = greedy decoding) | `1` |
| `--decoder` | Force decoder type (`beam` or `greedy`) | `auto` |
| `--audio-max-len` | Maximum audio buffer length (seconds) | `30.0` |
| `--audio-min-len` | Minimum audio length to process (seconds) | `0.0` |
| `--cif-ckpt-path` | Path to CIF model for word boundary detection | `None` |
| `--never-fire` | Never truncate incomplete words | `False` |
| `--init-prompt` | Initial prompt for the model | `None` |
| `--static-init-prompt` | Static prompt that doesn't scroll | `None` |
| `--max-context-tokens` | Maximum context tokens | Depends on model used, but usually 448. |



| WhisperStreaming backend options | Description | Default |
|-----------|-------------|---------|
| `--confidence-validation` | Use confidence scores for faster validation | `False` |
| `--buffer_trimming` | Buffer trimming strategy (`sentence` or `segment`) | `segment` |




> For diarization using Diart, you need to accept user conditions [here](https://huggingface.co/pyannote/segmentation) for the `pyannote/segmentation` model, [here](https://huggingface.co/pyannote/segmentation-3.0) for the `pyannote/segmentation-3.0` model and [here](https://huggingface.co/pyannote/embedding) for the `pyannote/embedding` model. **Then**, login to HuggingFace: `huggingface-cli login`

## Deployment

[docs/deployment.md](https://github.com/QuentinFuxa/WhisperLiveKit/blob/main/docs/deployment.md) covers HTTPS, reverse proxies, API tokens, session limits and
several workers. Each worker loads its own copy of the model, so start with one.

## 🐋 Docker

Deploy the application easily using Docker with GPU or CPU support.

### Prerequisites
- Docker installed on your system
- For GPU support: NVIDIA Docker runtime installed

### Quick Start

**With GPU acceleration (recommended):**
```bash
docker build -t wlk .
docker run --gpus all -p 8000:8000 --name wlk wlk
```

**CPU only:**
```bash
docker build -f Dockerfile.cpu -t wlk --build-arg EXTRAS="cpu" .
docker run -p 8000:8000 --name wlk wlk
```

### Advanced Usage

**Custom configuration:**
```bash
# Example with custom model and language
docker run --gpus all -p 8000:8000 --name wlk wlk --model large-v3 --language fr
```

**Compose (recommended for cache + token wiring):**
```bash
# GPU Sortformer profile
docker compose up --build wlk-gpu-sortformer

# GPU Voxtral profile
docker compose up --build wlk-gpu-voxtral

# CPU service
docker compose up --build wlk-cpu
```

### Memory Requirements
- **Large models**: Ensure your Docker runtime has sufficient memory allocated


#### Customization

- `--build-arg` Options:
  - `EXTRAS="cu129,diarization-sortformer"` - GPU Sortformer profile extras.
  - `EXTRAS="cu129,voxtral-hf,translation"` - GPU Voxtral profile extras.
  - `EXTRAS="cpu,diarization-diart,translation"` - CPU profile extras.
  - Hugging Face cache + token are configured in `compose.yml` using a named volume and `HF_TKN_FILE` (default: `./token`).

## Testing & Benchmarks

```bash
# Quick benchmark with the CLI
wlk bench
wlk bench --backend faster-whisper --model large-v3
wlk bench --languages all --json results.json

# Install test dependencies for full suite
pip install -e ".[test]"

# Run unit tests (no model download required)
pytest tests/ -v

# Speed vs Accuracy scatter plot (all backends, compute-aware + unaware)
python scripts/create_long_samples.py        # generate ~90s test samples (cached)
python scripts/run_scatter_benchmark.py      # English (both modes)
python scripts/run_scatter_benchmark.py --lang fr  # French
```

## Use Cases
Capture discussions in real-time for meeting transcription, help hearing-impaired users follow conversations through accessibility tools, transcribe podcasts or videos automatically for content creation, transcribe support calls with speaker identification for customer service...
