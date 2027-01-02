# Server configuration

`wlk serve --help` is the complete CLI reference. Python integrations use
[`WhisperLiveKitConfig`](../whisperlivekit/config.py); the examples below use the
same settings as the CLI.

## Common settings

| Option | Purpose | Default |
|---|---|---|
| `--backend` | ASR implementation; see [backends](backends.md) | `auto` |
| `--model` | Model size or name for the selected backend | `base` |
| `--language` | Source language; coverage depends on the backend | `auto` |
| `--backend-policy` | Whisper streaming policy: `simulstreaming` or `localagreement` | `simulstreaming` |
| `--target-language` | Enable translation to this language | disabled |
| `--translation-backend` | `nllb`, the [AlignAtt4LLM server](translation-alignatt.md), or [local MLX translation](translation-mlx.md) | `nllb` |
| `--diarization` | Attribute words to speakers | disabled |
| `--pause-segmentation-seconds` | Split after a VAD pause longer than this threshold; `0` disables it | `5.0` |
| `--asr-coalesce-min-s` | Accumulate new audio before inference; trades update cadence for fewer calls | `0` |
| `--max-buffered-audio` | Maximum queued audio, in seconds, per ASR/diarization stage | `30` |
| `--backpressure-timeout` | Maximum wait for room in a processing queue, in seconds | `30` |
| `--max-concurrent-sessions` | Maximum simultaneous WebSocket sessions per application/worker | `64` |
| `--max-sessions-per-client` | Maximum simultaneous WebSocket sessions from one client address per application/worker; `0` disables | `0` |
| `--session-idle-timeout` | Seconds waiting for the next native `/asr` audio frame; `0` disables | `60` |
| `--pcm-input` | Accept mono 16 kHz signed 16-bit little-endian PCM and bypass FFmpeg | disabled |
| `--event-log` | Append the [caption event stream](#caption-event-log) to a JSONL file (consumed by the [reference client](https://github.com/clkao/WhisperLiveKit/tree/spacedock-ensign/tui-model-view)) | disabled |
| `--api-token` | Require authentication; falls back to `WLK_API_TOKEN` | unset |
| `--cors-origins` | Comma-separated browser origins allowed to call the API | none |
| `--host` / `--port` | Listening address | `localhost` / `8000` |
| `--wyoming-uri` | Also serve [Wyoming speech-to-text](API.md#wyoming-speech-to-text) on `tcp://HOST:PORT`; no authentication | disabled |
| `--llm-model` | Answer what is said with this [language model](integrations.md#talk-with-a-language-model), in the web page and on `/v1/realtime` | disabled |
| `--llm-url` | Base URL of its OpenAI-compatible API; the `WLK_LLM_API_KEY` environment variable holds the key, if there is one | `http://localhost:11434/v1` (Ollama) |
| `--llm-instructions` | System prompt of the conversations whose client sends none | short spoken answers |
| `--llm-options` | JSON object added to each request, e.g. `'{"temperature": 0.3}'` | none |

Backend-specific model paths, language restrictions and optional dependencies
are described in [backends.md](backends.md) and
[default_and_custom_models.md](default_and_custom_models.md).

## Decoding and session context

SimulStreaming selects greedy decoding when `--beams 1`, and beam search with
more beams. `--decoder beam` or `--decoder greedy` overrides that choice;
`greedy` requires one beam. `--init-prompt`, `--static-init-prompt` and
`--max-context-tokens` configure Whisper context. Backend support differs.

The native WebSocket accepts per-session `language`, `target_language` and
`context` parameters. REST uses `language` and `prompt`. Unsupported context is
rejected before processing audio. See [API.md](API.md) for protocol details.

The old `--punctuation-split` and `--disable-punctuation-split` flags are retained
for compatibility but have no effect and emit a warning. Diarization speaker
turns and `--pause-segmentation-seconds` control the corresponding boundaries.

## Long sessions and file requests

`--max-concurrent-sessions` must be a positive integer. The native `/asr` and
Deepgram-compatible `/v1/listen` routes share this capacity. Excess connections
are rejected before the WebSocket upgrade (HTTP 503), without creating a
processor or FFmpeg decoder. A slot remains occupied until session cleanup
finishes. Each application/worker has its own capacity; REST requests are not
included. Lower the limit to match the memory and throughput of your backend.

`--max-sessions-per-client` bounds how many of those sessions one client address
may hold, so a single client cannot occupy the whole capacity and lock the
others out. The address is the peer address after Uvicorn has applied trusted
proxy headers: behind a reverse proxy, set `--forwarded-allow-ips`, otherwise
every client shares the proxy's address and the limit applies to all of them
together. Clients behind one NAT also share an address.

On `/asr`, `--session-idle-timeout` limits the wait for each next audio frame,
including the first one. It must be finite and non-negative; `0` disables it.
Expiry closes the socket with code 1001 and releases the session resources.
Audio frames containing silence still count as activity; WebSocket ping/pong
frames do not. This timer does not interrupt audio processing or final drainage.
Deepgram retains its separate 30-second timeout, refreshed by audio or
`KeepAlive` messages.

`--retention-seconds` sets transcript history retention. Without an override,
`mode=full` retains the entire transcript and `mode=diff` retains 300 seconds on
the server. Diff clients must maintain their own accumulated transcript. Zero
or a negative explicit value means unlimited retention. A finite retention in
full mode intentionally removes older lines from subsequent responses.

REST accepts up to 512 MB of encoded audio and up to 512 MB after PCM conversion.
MP4, M4A and MOV files that have their index at the end are copied to the system
temporary directory during the conversion.
Conversion has a 120-second timeout by default. The subsequent pipeline budget,
including feeding and final drainage, is `max(120 seconds, 2.5 × audio duration)`.
`--rest-timeout N` sets each phase's budget to N seconds. Timeout returns HTTP 408;
cancellation and errors close the processor's tasks and conversion process.

Pending audio is bounded independently in the ASR and diarization queues.
When a queue is full, audio ingestion waits for room instead of dropping
samples. Processing queues also hold at most 256 items, including silence and
speaker boundaries; the translation queue uses this item limit. A queue that
cannot accept work within `--backpressure-timeout` ends the session with an
explicit error (HTTP 503 for REST; an error message followed by close code 1011
for WebSocket). Increase the timeout for slow models or long inference calls.
Both settings must be finite and positive.

`SESSION_METRICS` logs include `peak_queued_audio_s` (the largest audio queue)
and `backpressure_wait_s` (cumulative producer wait across processing queues).
They exclude the batch currently being processed and are not word latency.

These bounds do not cap all process memory: model buffers, an incoming network
message, REST uploads, translation-backend history and full transcript history
have their own lifetimes. Measure the workload and limit concurrent sessions
at deployment. See [deployment.md](deployment.md).

## Caption event log

`--event-log PATH` appends the caption event stream to `PATH` as JSONL: one
JSON object per line, written and flushed as each event is emitted, so the file
grows during the session instead of only at exit. Every line carries exactly
five keys: `session` (an 8-character id of the session that wrote it), `t`
(seconds since that session's stream started), `audio_t` (audio position),
`type` (`transcription_provisional`, `transcription_final`,
`translation_provisional`, `translation_final`) and `text`. All four event
types carry the same keys; a type adds no field of its own.

The file is opened in append mode, so a restart adds to an existing log.
Concurrent sessions that share a `PATH` — separate connections to one server,
or separate processes — interleave their lines; each line is written whole, so
the file stays parseable, and the `session` id separates the rows. Filter on it
to read one session's stream.

A `PATH` that cannot be written (missing directory, no permission) stops the
server at startup with a `ValueError` naming the path; it is not discovered on
the first connection.

The format has one known consumer outside this repo: a caption display model
with a terminal view in the
[`spacedock-ensign/tui-model-view` branch](https://github.com/clkao/WhisperLiveKit/tree/spacedock-ensign/tui-model-view)
of the `clkao/WhisperLiveKit` fork. It reads these lines and renders them; it is
a reference client, not a dependency of this package.

Recording is off by default. With it off the pipeline holds no event sink: the
translation loop receives no tap, and nothing is written. If a write fails
mid-session, the log is disabled with one warning and transcription continues.

## Embedding the server

Importing the server does not parse your program's command-line arguments.
Construct an ASGI application explicitly:

```python
from whisperlivekit import WhisperLiveKitConfig
from whisperlivekit.basic_server import create_app

app = create_app(WhisperLiveKitConfig(
    backend="faster-whisper",
    model_size="small",
    lan="fr",
    pcm_input=True,
))
```

The model loads at application startup. The transcription engine is shared
within the process; use separate processes for different model configurations.
`whisperlivekit.basic_server:app` remains available with default settings.
