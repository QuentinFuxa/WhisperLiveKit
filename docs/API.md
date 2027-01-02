# WhisperLiveKit API Reference

This document describes all APIs: the WebSocket streaming API, the OpenAI-compatible REST API, and the CLI.

---

## REST API (OpenAI-compatible)

### POST /v1/audio/transcriptions

Compatibility-oriented subset of the OpenAI Audio Transcriptions API. Only the
parameters listed below are accepted, and some are currently ignored as noted.

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F response_format=json
```

**Parameters (multipart form):**

| Parameter                 | Type     | Default | Description |
|--------------------------|----------|---------|-------------|
| `file`                   | file     | required | Audio file (any format ffmpeg can decode) |
| `model`                  | string   | `""`     | Accepted but ignored (uses server's backend) |
| `language`               | string   | `null`   | ISO 639-1 language code or null for auto-detection |
| `prompt`                 | string   | `""`     | Per-request terminology or names used as decoder context (Whisper-family and SimulStreaming backends) |
| `response_format`        | string   | `"json"` | `json`, `verbose_json`, `diarized_json`, `text`, `srt`, `vtt` |
| `timestamp_granularities`| array    | `null`   | Accepted for compatibility |

A file from which ffmpeg can't decode any audio returns HTTP 400 with the reason.

**Response formats:**

`json` (default):
```json
{
  "text": "Hello world, how are you?",
  "usage": {"type": "duration", "seconds": 7}
}
```

`verbose_json`:
```json
{
  "task": "transcribe",
  "language": "en",
  "duration": 7.16,
  "text": "Hello world",
  "words": [
    {"word": "Hello", "start": 0.0, "end": 0.5},
    {"word": "world", "start": 0.5, "end": 1.0}
  ],
  "segments": [
    {"id": 0, "start": 0.0, "end": 1.0, "text": "Hello world"}
  ],
  "usage": {"type": "duration", "seconds": 7}
}
```

`language` is the one requested, or the server's `--language` when the request has none. With auto-detection it is the language the backend detected, or `unknown` if the backend doesn't report one.

`diarized_json`:

This format requires the server to be started with `--diarization`. Requests
made without diarization enabled return HTTP 400 before the audio is processed.

```json
{
  "task": "transcribe",
  "duration": 7.16,
  "text": "A: Hello world\nB: Hi there",
  "segments": [
    {
      "type": "transcript.text.segment",
      "id": "seg_001",
      "start": 0.0,
      "end": 1.0,
      "text": "Hello world",
      "speaker": "A"
    },
    {
      "type": "transcript.text.segment",
      "id": "seg_002",
      "start": 1.1,
      "end": 2.0,
      "text": "Hi there",
      "speaker": "B"
    }
  ],
  "usage": {"type": "duration", "seconds": 7}
}
```

`text`: Plain text response.

`srt` / `vtt`: Subtitle format, with one cue per sentence. A cue also ends at a
pause of more than 2 seconds, and a sentence of more than 84 characters or 7
seconds is split over several cues.

When no speech is detected, the endpoint still returns the schema selected by
`response_format`. JSON formats contain empty text and segment or word arrays
where applicable. Text and SRT responses are empty, while VTT contains its
`WEBVTT` header.

Text can still be buffered when the file ends, such as words after the last
audio the diarization covered. It is added at the end of `text`. In
`verbose_json`, `srt` and `vtt` it is one last segment that runs to the end of
the file. If the last subtitle cue already reaches the end of the file after
rounding, the buffered words appear in that cue instead. `diarized_json` has
no segment for them, because their speaker is unknown.

### GET /v1/models

List the currently loaded model.

```bash
curl http://localhost:8000/v1/models
```

### GET /health

Server health check.

```bash
curl http://localhost:8000/health
```

---

## Deepgram-Compatible WebSocket API

### WS /v1/listen

Compatibility-oriented subset of Deepgram's Live Transcription WebSocket.
To use it from Pipecat or LiveKit Agents, see [integrations.md](integrations.md).
The adapter is verified with `deepgram-sdk==7.8.1`. Install that version and use
only the parameters and messages documented below.

```bash
pip install deepgram-sdk==7.8.1
```

```python
from deepgram import AsyncDeepgramClient
from deepgram.environment import DeepgramClientEnvironment

environment = DeepgramClientEnvironment(
    base="http://localhost:8000",
    production="ws://localhost:8000",
    agent="ws://localhost:8000",
    agent_rest="http://localhost:8000",
)
# Use the WLK API token here when the server was started with --api-token.
deepgram = AsyncDeepgramClient(api_key="unused", environment=environment)

async with deepgram.listen.v1.connect(
    model="nova-3",
    language="en",
    encoding="linear16",
    sample_rate=16000,
    channels=1,
    interim_results=True,
    endpointing=300,
    utterance_end_ms=1000,
    vad_events=True,
) as connection:
    await connection.send_media(pcm_audio)
    message = await connection.recv()
    await connection.send_close_stream()
```

**Supported Query Parameters:**

- `language`: per-session source language. A region-tagged value such as
  `en-US` or `pt_BR` selects its language (`en`, `pt`); the region is kept
  only for backends that resolve it themselves (`nemotron-mlx-asr`, `nemotron-onnx`).
  `multi` selects automatic language detection, and results then carry
  `languages` when the backend reports the language it detected. A malformed
  tag is rejected when the connection opens
- `context`: WLK extension for per-session terminology, names, or phrase-list
  text used as decoder context
- `model`: accepted for SDK compatibility; the server's configured WLK backend
  remains authoritative
- `encoding=linear16`: select raw signed 16-bit PCM input; requires
  `sample_rate=16000`
- `encoding=mulaw`: select 8 kHz G.711 mu-law telephony input (Twilio,
  Telnyx); requires `sample_rate=8000`. The session upsamples it to 16 kHz PCM
- `encoding=alaw`: select 8 kHz G.711 A-law telephony input, which European
  carriers send; requires `sample_rate=8000` and is upsampled the same way
- `sample_rate=16000`: WLK's fixed input sample rate for raw PCM
- `channels=1`: mono input; this is the only supported channel count
- `interim_results=true|false`: emit revisable `is_final=false` hypotheses;
  defaults to `false`
- `endpointing=false|N`: disable pause endpoints or set a positive silence
  threshold in milliseconds; defaults to 10 ms
- `utterance_end_ms=N`: enable the independent finalized-word gap detector;
  requires `interim_results=true` and accepts integers from 1000 to 5000
- `vad_events=true|false`: emit `SpeechStarted` on VAD speech transitions;
  defaults to `false`

With `--smart-turn`, the [end-of-turn model](#end-of-turn-detection) replaces the
`endpointing` duration; `endpointing=false` still disables pause endpoints.

Numeric endpointing and `vad_events=true` require the server's VAC to be enabled.
Endpointing uses submitted audio timestamps, not wall-clock time, and is
independent from `--pause-segmentation-seconds`. A pause endpoint emits
`speech_final=true` once. `UtteranceEnd` uses its own timer after the last word of
a final result and is deduplicated for that word timestamp.

**Client Messages:**
- Binary audio frames
- `{"type": "KeepAlive"}`: keep the connection alive without advancing audio time
- `{"type": "Finalize"}`: commit the pending hypothesis now and keep the
  session open
- `{"type": "CloseStream"}`: drain pending audio, receive final Results and
  summary Metadata, then close

`Finalize` is queued after the available PCM. With linear16 input the server
drains complete samples before queuing the flush. With encoded input, FFmpeg
can still hold earlier audio when the flush is queued. Use linear16 when turn
boundaries need to follow submitted samples. Each request is answered by exactly one `Results` message with
`is_final=true` and `from_finalize=true`; its transcript is empty when nothing
was pending. The answer never sets `speech_final`: a pause endpoint is still
reported separately. With diarization enabled the answer waits for speaker
attribution. If the flush has not completed 2 seconds after the request, the
answer is sent with what is available and the remaining words follow as
ordinary final results.

`Finalize` ends the current utterance for the ASR backend. Under LocalAgreement
the next words are decoded without the audio that precedes them. Send it at a
pause, as voice-agent frameworks do after their own end-of-turn detection; in
the middle of a word it splits that word. Send `CloseStream` when the audio is complete. An empty binary
frame is rejected and is not treated as EOF.

**Server Messages:**
- `Metadata`: request metadata and the final stream summary
- `Results`: revisable or immutable transcript ranges with independent
  `is_final` and `speech_final` flags
- `UtteranceEnd`: finalized-word gap reached when configured
- `SpeechStarted`: VAD speech begins when `vad_events=true`

Final results contain whole words. When a backend emits one word over several
tokens, they are published as a single word spanning those tokens. The last word
of the transcript stays interim until the next word starts, a pause endpoint is
reached, or the stream closes.

**Limitations vs Deepgram:**
- Self-hosted authentication uses the optional WLK API token rather than a
  Deepgram project key
- Native ASR token timestamps are preserved when available; multi-word source
  tokens fall back to interpolation within their token span
- `confidence` is the backend's word probability when it provides one
  (LocalAgreement with `faster-whisper` or `whisper`) and 0.0 otherwise. The
  result-level value is the mean over its words, or 0.0 if any word has none
- Channel-specific finalization is not supported

---

## Deepgram Flux-Compatible WebSocket API

### WS /v2/listen

Conversation turns for voice agents, in the protocol of
[Deepgram Flux](https://developers.deepgram.com/docs/flux/quickstart). `/v1/listen`
sends transcripts and leaves the turns to the client. Here the server sends the
turns, so the agent can prepare its answer before the caller's turn is over. The
Flux plugins of LiveKit Agents and Pipecat connect to it unmodified, see
[integrations.md](integrations.md#turns-from-the-server).

```text
ws://localhost:8000/v2/listen?model=flux-general-en&encoding=linear16&sample_rate=16000
    &eager_eot_threshold=0.5&eot_threshold=0.85
```

**Query parameters:**

| Parameter | Default | Description |
|---|---|---|
| `encoding` | `linear16` | `linear16`, `mulaw` or `alaw`, mono |
| `sample_rate` | required | 8000, 16000, 24000, 44100 or 48000 with `linear16`; 8000 otherwise |
| `model` | none | `flux-general-en`, with or without a version, sets the session language to English, `flux-general-multi` to `language_hint` or to language detection. Anything else keeps the server's language. The transcription is always done by the server's own backend |
| `language_hint` | none | One value sets the session language. With several, the backend detects it |
| `eot_threshold` | 0.7 | Confidence that ends a turn, 0.5 to 1 |
| `eager_eot_threshold` | none | Confidence that announces a likely end, 0.3 to 0.9, not above `eot_threshold`. Without it there is no `EagerEndOfTurn` and no `TurnResumed` |
| `eot_timeout_ms` | 5000 | Ends a turn after a pause this long, whatever the confidence, 500 to 60000. A noise without words also ends it, after 5 s or this long if it is longer |
| `keyterm` | none | A phrase to expect, repeatable. The [live vocabulary](#live-vocabulary) of the session |

Other parameters of Flux are accepted and ignored.

**Server messages** carry a `sequence_id`. After `Connected`, each `TurnInfo` has
the `event`, the `turn_index`, the whole `transcript` of the turn so far, its
`words`, and the `end_of_turn_confidence`:

| `event` | Meaning | What an agent does |
|---|---|---|
| `StartOfTurn` | The first words of a turn were transcribed. A noise without words does not start one | Stop speaking |
| `Update` | New words, or 0.25 s of audio since the last message | |
| `EagerEndOfTurn` | The turn is probably over | Start preparing the answer |
| `TurnResumed` | It was not: the transcript has changed | Drop that answer |
| `EndOfTurn` | The turn is over. The transcript is the one of the last `EagerEndOfTurn`, if there is one. It is empty if the backend withdrew the words that started the turn. `trigger` is `model`, `timeout` or `manual` | Answer |

**Client messages:** binary audio, and JSON messages:
- `{"type": "ForceEndTurn"}` ends the turn with the words said so far, once they
  are transcribed. Send it at a pause: the rest of a word it cuts is lost.
- `{"type": "Configure", "thresholds": {...}, "keyterms": [...]}` changes either
  during the session, answered by `ConfigureSuccess` or `ConfigureFailure`.
- `{"type": "CloseStream"}` ends the session. A turn still open gets a last
  `Update`, and no `EndOfTurn`.

**The confidence** is the probability that nothing more is coming, given how long
the pause has lasted and, with [`--smart-turn`](#end-of-turn-detection), how the
turn sounded. It was fitted on 1,392 recordings of spoken banking requests
([MInDS-14](https://huggingface.co/datasets/PolyAI/minds14): British English,
German, Spanish, Italian), then checked on 813 others, in American English and
French. There, among the moments with a confidence between 0.8 and 0.9, nothing
more came in 86 % of the cases.

On these 813 calls, a pause is "cut" when the caller went on but the turn had
already ended. "Starts" and "ends" are the mean pause before the agent can prepare
its answer, and before it can speak, without transcription time:

| | Cut | Starts | Ends | Answers dropped |
|---|---|---|---|---|
| 500 ms silence | 391 | 0.50 s | 0.50 s | 0 |
| 1 s silence | 128 | 1.00 s | 1.00 s | 0 |
| `eager_eot_threshold=0.5`, `eot_threshold=0.85` | 158 | 0.27 s | 0.87 s | 502 for 971 turns |
| the same with `--smart-turn` | 127 | 0.27 s | 0.86 s | 374 for 940 turns |

An answer that takes 0.6 s to prepare is thus ready when the turn ends. These
callers often pause to think; expect fewer cuts in a fluent conversation.

**Differences from Deepgram:**
- Words reach the client once the backend has transcribed them, so a slow backend
  delays every event.
- `confidence` is 0.0 for the words of a backend that reports none.
- `languages` is sent for `flux-general-multi`, and is empty when the backend does
  not report the language it detected.
- The language cannot change during a session.
- The VAC is required, `--diarization` is refused, and `opus` is not supported.

---

## OpenAI Realtime-Compatible WebSocket API

### WS /v1/realtime

Transcription sessions of the OpenAI Realtime API. Clients built for realtime
transcription with `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` or `whisper-1`
connect by pointing their base URL at WLK. The endpoint is verified with
`openai[realtime]==3.65.0`; see [integrations.md](integrations.md#openai-realtime-clients)
for a client example.

The server accepts three client shapes on the same path:

- GA: `session.update` with `session.type = "transcription"`, the shape of the
  current SDK (`client.realtime.connect(extra_query={"intent": "transcription"})`).
- Beta: `transcription_session.update`, sent by clients that connect with the
  `OpenAI-Beta: realtime=v1` header (`client.beta.realtime.connect`). The header
  selects beta server events from the first one.
- vLLM: `session.update` with a top-level `model`, as sent by clients written for
  vLLM's Voxtral realtime endpoint. Audio is then 16 kHz PCM16, and the server
  answers with `transcription.delta` and `transcription.done`.

`intent` and `model` in the URL are accepted and ignored: every session is a
transcription session. Authentication uses the WLK API token as
`Authorization: Bearer`, which is how OpenAI clients send their API key.

**Session configuration** (GA field, beta field):

- `audio.input.format`, `input_audio_format`: `audio/pcm` at 24000 Hz (`pcm16`),
  `audio/pcmu` (`g711_ulaw`) or `audio/pcma` (`g711_alaw`). 24 kHz PCM is
  resampled to 16 kHz; G.711 is decoded from 8 kHz and upsampled. Defaults to
  24 kHz PCM
- `audio.input.transcription`, `input_audio_transcription`:
  - `language` selects the session language; a region tag such as `en-US` selects
    its language. `languages` with one entry does the same, and with several
    entries requests language detection. An unsupported language is answered
    with an `error` event and the previous settings stay in effect
  - `prompt` and `keywords` become the session decoder context, as `context`
    does on the other endpoints. Backends without context support reject them
  - `model` and `delay` are accepted and reported back; the server's backend
    decides the model
- `audio.input.turn_detection`, `turn_detection`: `server_vad` (the default when
  the server's VAC is enabled) or `null`. `silence_duration_ms` (default 500) is
  the pause that ends a turn; `threshold` and `prefix_padding_ms` are reported
  back but WLK's VAC decides speech. `semantic_vad` uses the
  [end-of-turn model](#end-of-turn-detection) when the server runs with
  `--smart-turn`, and otherwise behaves like `server_vad` with a 500 ms pause.
  Turn detection requires the VAC
- `noise_reduction`, `include` and other fields are accepted and ignored;
  `session.updated` reports them as `null`

Audio format, language, prompt and turn detection are fixed once the first
audio is appended; changing them afterwards is answered with an `error` event
(`session_update_after_audio`).

**Client events:**

- `input_audio_buffer.append`: base64 audio in the session format
- `input_audio_buffer.commit`: close the current item. Its text is completed
  once the pending hypothesis is flushed (at most 2 seconds later); text decoded
  after that belongs to the next item. A commit with no audio since the last
  one is answered with `input_audio_buffer_commit_empty`. vLLM clients commit
  once to start, which is ignored, and with `final: true` to finish
- `input_audio_buffer.clear`: drop the text of the audio appended since the last
  commit and answer `input_audio_buffer.cleared`
- `session.update`, `transcription_session.update`: answered with
  `session.updated` or `transcription_session.updated`

Any other event, such as `response.create` or `conversation.item.create`, is
answered with an `error` event (`unsupported_event`) and the session stays open.
Binary frames and invalid JSON also get an `error` event.

**Server events:**

- `session.created` (beta: `transcription_session.created`) on connect, then
  `session.updated` (beta: `transcription_session.updated`)
- `input_audio_buffer.speech_started` and `input_audio_buffer.speech_stopped`
  with server VAD. `speech_started` announces the `item_id` of the turn;
  `speech_stopped` follows the pause that ends it, with `audio_end_ms` at the
  start of that pause
- `input_audio_buffer.committed` with `item_id` and `previous_item_id`, after a
  VAD turn end or a client commit
- `conversation.item.added` (beta: `conversation.item.created`): a user message
  item with one `input_audio` content part whose transcript is `null`
- `conversation.item.input_audio_transcription.delta`: `item_id`,
  `content_index: 0` and the text that was just finalized
- `conversation.item.input_audio_transcription.completed`: the item's
  transcript, with `usage` of type `duration`
- `conversation.item.done` (GA only): the item with its transcript
- `input_audio_buffer.cleared`
- `error`: `{"type", "code", "message", "param", "event_id"}`, where `event_id`
  is the client event that caused it. Pipeline failures are sent with type
  `server_error` and close the connection with code 1011

Per item, deltas are append-only: text is sent only once it can no longer be
revised, and the concatenation of an item's deltas equals its `completed`
transcript. WLK transcribes while the user speaks, so deltas usually arrive
before `input_audio_buffer.committed`. OpenAI documents that order for its
streaming models; clients should key deltas by `item_id`.

**Differences from OpenAI:**

- The server's backend and model decide the transcript; `model` is not checked
- No `logprobs`, no diarization segments, no noise reduction
- A turn whose speech produced no text stays open and merges into the next turn
- Punctuation that the backend adds to the last word of a turn after the turn
  ended is dropped, since that item is already completed
- `input_audio_buffer.clear` cannot unsend deltas of the cleared audio that were
  already delivered; the cleared item is never committed or completed
- The session closes after `--session-idle-timeout` seconds without a client
  event, with an `error` event (`session_idle_timeout`) and close code 1001

---

## End-of-Turn Detection

A fixed silence cuts people who pause to think, or makes everyone wait. With
`--smart-turn`, [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3)
listens to the last 8 seconds of the turn once the VAC has heard 200 ms of pause:

- the turn sounds finished: it ends right away, once its words are transcribed;
- it does not: it stays open until the pause lasts 1 second.

The model is an 8 MB download, covers 23 languages and runs on CPU once per
pause. It applies to `/v1/listen` sessions with endpointing enabled, and to
`/v1/realtime` sessions that ask for `semantic_vad`. There, `eagerness` sets the
longest pause: `high` 0.8 s, `medium` or `auto` 1 s, `low` 2 s. These are shorter
than OpenAI's. On `/v2/listen`, the model makes the
[confidence](#ws-v2listen) of the end of a turn more precise.

Pauses are measured on the audio received, so clients must keep sending audio
while nobody speaks. A `/v1/listen` stream that closes during an open pause
delivers its last words with `speech_final=false`.

Measured on recordings of spoken banking requests
([MInDS-14](https://huggingface.co/datasets/PolyAI/minds14)) that were not used
to choose the settings. "Cut" counts the pauses after which the caller went on
but the turn had already ended; some of them follow a complete sentence. "Wait"
is the mean pause, as the VAC measures it, before the last turn ends, without
transcription time.

| | 500 ms silence | `--smart-turn` |
|---|---|---|
| English, 313 calls | 140 cuts, 0.50 s wait | 70 cuts, 0.60 s wait |
| French, 289 calls | 133 cuts, 0.50 s wait | 132 cuts, 0.43 s wait |

---

## Wyoming Speech-to-Text

`--wyoming-uri tcp://127.0.0.1:10300` also serves the
[Wyoming protocol](https://github.com/OHF-Voice/wyoming) used by Home Assistant,
Rhasspy and wyoming-satellite. The listener runs in the server process next to
the HTTP API and shares its loaded model. Each connection gets its own session.
See [integrations.md](integrations.md#home-assistant-wyoming) for Home Assistant.

**Wyoming has no authentication, and `--api-token` does not apply to it.**
Anyone who can reach the port can use the model. Bind it to localhost, or to an
interface that only trusted hosts can reach.

Events follow Wyoming 1.12:

- `describe` is answered with `info`: one `asr` program, `whisperlivekit`, with
  the configured model, the languages it accepts,
  `supports_transcript_streaming: true` and `requires_external_vad: true` (the
  client decides when the utterance ends).
- `transcribe` (optional) selects the session language with `language`, like
  `?language=` on `/asr`. Language tags are matched case-insensitively.
  Backends such as Nemotron that resolve regions receive the full tag
  (e.g. `ko-KR`). Other backends receive the primary language (e.g. `ko`).
  `auto` requests detection. A language the backend does not support is
  answered with an `error` event and the connection closes. `name` is ignored.
- `audio-start`, `audio-chunk`, `audio-stop` carry raw PCM. 16 kHz 16-bit mono
  is used as is. Other rates (8 to 192 kHz), sample widths (1 to 4 bytes) and
  channel counts are mixed down to mono and resampled to 16 kHz.
- While audio arrives the server sends `transcript-start`, then
  `transcript-chunk` with the whole transcript so far each time it changes.
  After `audio-stop` it sends the final `transcript` (`text`, and `language`
  when known), then `transcript-stop`, and closes the connection. Clients that
  do not stream wait for `transcript` and ignore the other events.
- `ping` is answered with `pong`.
- Unsupported audio, a malformed event, overload and decoder failures are sent
  as an `error` event with `text` and `code`.

Wyoming connections are limited to `--max-concurrent-sessions` (counted
separately from WebSocket sessions) and closed after `--session-idle-timeout`
seconds without an event.

---

## CLI

### `wlk` / `wlk serve`

Start the transcription server.

```bash
wlk                                    # Start with defaults
wlk --backend voxtral --model base     # Specific backend
wlk serve --port 9000 --lan fr         # Explicit serve command
```

### `wlk listen`

Live microphone transcription. Requires `sounddevice` (`pip install sounddevice`).

```bash
wlk listen                             # Transcribe from microphone
wlk listen --backend voxtral           # Use specific backend
wlk listen --language fr               # Force French
wlk listen --diarization               # With speaker identification
wlk listen -o transcript.txt           # Save to file on exit
```

Committed lines print as they are finalized. The current buffer (partial transcription) is shown in gray and updates in-place. Press Ctrl+C to stop; remaining audio is flushed before exit.

### `wlk run`

Auto-pull model if not downloaded, then start the server.

```bash
wlk run voxtral                        # Pull voxtral + start server
wlk run large-v3                       # Pull large-v3 + start server
wlk run faster-whisper:base            # Specific backend + model
wlk run qwen3-vllm-metal:0.6b          # Qwen3-ASR on Apple Silicon
wlk run qwen3-streaming:0.6b --lan en  # Qwen3-ASR through HF Transformers
wlk run canary --lan auto              # Canary-1b-v2 through NeMo
wlk run cohere --lan pl --pcm-input    # Local Cohere Transcribe 2, Polish
wlk run voxtral --lan fr --port 9000   # Extra server options passed through
```

### `wlk transcribe`

Transcribe audio files offline (no server needed). SRT and VTT cues are the same as in the REST API. If a file ends with buffered text but no finalized speech lines, SRT and VTT output use a single cue spanning the file. Otherwise the unstable buffered text is left out.

With `--diarization`, the last words of a file can come after the last audio the diarization covered. They are added at the end of the text. In SRT, VTT and `verbose_json` they are one last cue or segment that runs to the end of the file, with `"speaker": null` in `verbose_json` because the speaker is unknown. If the new cue's start and end round to the same millisecond, its words appear in the previous cue.

```bash
wlk transcribe audio.wav                          # Plain text output
wlk transcribe --format srt audio.wav             # SRT subtitles
wlk transcribe --format json audio.wav             # JSON output
wlk transcribe --backend voxtral audio.wav         # Specific backend
wlk transcribe --model large-v3 --language fr *.wav # Multiple files
wlk transcribe --output result.srt --format srt audio.wav
```

With `--format verbose_json`, a single input produces one JSON object. Multiple inputs produce an array of objects in input order, both on stdout and with `--output`. `language` is the `--language` given, or `en` for a `.en` model. With auto-detection it is the language the backend detected, or `unknown` if the backend doesn't report one.

### `wlk bench`

Benchmark speed (RTF) and accuracy (WER) on standard test audio.

```bash
wlk bench                              # Benchmark with defaults
wlk bench --backend faster-whisper     # Specific backend
wlk bench --model large-v3             # Larger model
wlk bench --json results.json          # Export results
```

Install the test extra with `pip install 'whisperlivekit[test]'` to download test audio from LibriSpeech on first run. Reports WER (Word Error Rate) and RTF (Real-Time Factor: processing time / audio duration).

### `wlk diagnose`

Run pipeline diagnostics on an audio file. Feeds audio through the full pipeline while probing internal backend state at regular intervals. Produces a timeline, flags anomalies, and prints health checks. The real-time factor (RTF) divides elapsed time from the start of playback through the final flush by the audio duration. It includes playback delays and excludes model loading.

```bash
wlk diagnose audio.wav                        # Diagnose with default backend
wlk diagnose audio.wav --backend voxtral      # Diagnose specific backend
wlk diagnose --speed 0 --probe-interval 1     # Instant feed, probe every 1s
wlk diagnose                                   # Use built-in test sample
```

Useful for debugging issues like: no output appearing, slow transcription, stuck pipelines, or generate thread errors.

### `wlk models`

List available backends, installation status, and downloaded models.

```bash
wlk models
```

### `wlk pull`

Download models for offline use.

```bash
wlk pull base                      # Download for best available backend
wlk pull faster-whisper:large-v3   # Specific backend + model
wlk pull whisper:large-v3-turbo    # .pt checkpoint for the whisper backend
wlk pull voxtral                   # Voxtral HF model
wlk pull qwen3-vllm-metal:0.6b    # Qwen3-ASR vLLM Metal 0.6B
```

For standard Whisper sizes, a pull that includes faster-whisper or mlx-whisper also
downloads the matching Whisper `.pt` checkpoint. The default SimulStreaming policy needs
it for decoding. The checkpoint takes extra disk space and is shared with the
Whisper backend. Use `wlk rm whisper:<size>` to remove it separately.

### `wlk rm`

Delete downloaded models to free disk space.

```bash
wlk rm base                        # Delete base model
wlk rm voxtral                     # Delete Voxtral model
wlk rm faster-whisper:large-v3     # Delete specific backend model
```

### `wlk check`

Verify system dependencies (Python, ffmpeg, torch, etc.).

### `wlk version`

Print the installed version.

### Python Client (OpenAI SDK)

WhisperLiveKit's REST API is compatible with the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

with open("audio.wav", "rb") as f:
    result = client.audio.transcriptions.create(
        model="whisper-base",  # ignored, uses server's backend
        file=f,
        response_format="verbose_json",
    )
print(result.text)
```

### Programmatic Python API

For direct in-process usage without a server:

```python
import asyncio
from whisperlivekit import TranscriptionEngine, AudioProcessor

async def transcribe(audio_path):
    engine = TranscriptionEngine(model_size="base", lan="en")
    # ... use AudioProcessor for full pipeline control
```

Or use the TestHarness for simpler usage:

```python
import asyncio
from whisperlivekit import TestHarness

async def main():
    async with TestHarness(model_size="base", lan="en") as h:
        await h.feed("audio.wav", speed=0)
        result = await h.finish()
        print(result.text)

asyncio.run(main())
```

---

## WebSocket Streaming API

Both streaming routes share a server-configured session limit (64 per
application/worker by default). When full, the server rejects the WebSocket
upgrade with HTTP 503 before creating a processor or decoder; a client over its
own share (`--max-sessions-per-client`) gets HTTP 429. Retry after an existing
session ends. An invalid or missing API token is refused with HTTP 401. With an
ASGI server that lacks the WebSocket denial extension, all three are HTTP 403. Native `/asr` also closes with code 1001 after 60 seconds
waiting for its next audio frame by default; ping/pong frames do not reset this
timer. The settings are documented in [configuration](configuration.md).

This section describes the WebSocket API for clients that want to stream audio and receive real-time transcription results from a WhisperLiveKit server.

---

## Connection

### Endpoint

```
ws://<host>:<port>/asr
```

### Query Parameters

| Parameter  | Type   | Default  | Description |
|------------|--------|----------|-------------|
| `language` | string | _(none)_ | Per-session language override. ISO 639-1 code (e.g. `fr`, `en`) or `"auto"` for automatic detection. When omitted, uses the server-wide language setting. Multiple sessions with different languages work concurrently. |
| `context` | string | _(none)_ | Terminology, names, or phrase-list text used as decoder context for this session. Maximum 1000 characters. |
| `mode`     | string | `"full"` | Output mode. `"full"` sends complete state on every update. `"diff"` sends incremental diffs after an initial snapshot. |
| `words`    | bool   | `false`  | `true` adds the [words and their times](#word-times) to every speech line. A value other than `true` or `false` is refused with close code 4400. |

Example:
```
ws://localhost:8000/asr?language=fr&context=WhisperLiveKit%2C+Qwen3-ASR&mode=diff
```

### Connection Flow

1. Client opens a WebSocket connection to `/asr`.
2. Server accepts the connection and immediately sends a **config message**.
3. Client streams binary audio frames to the server.
4. Server sends transcription updates as JSON messages.
5. Client sends empty bytes (`b""`) to signal end of audio.
6. Server finishes processing remaining audio and sends a **ready_to_stop** message.
7. Server closes the completed session normally (code 1000), after the final
   result. The idle timeout does not interrupt this final drainage.

---

## Server to Client Messages

### Config Message

Sent once, immediately after the connection is accepted.

```json
{
  "type": "config",
  "useAudioWorklet": true,
  "mode": "full",
  "context": {
    "supported": true,
    "maxCharacters": 1000,
    "backend": "faster-whisper"
  },
  "vocabulary": {
    "supported": false,
    "maxPhrases": 2000,
    "phraseIds": true
  }
}
```

| Field             | Type   | Description |
|-------------------|--------|-------------|
| `type`            | string | Always `"config"`. |
| `useAudioWorklet` | bool   | `true` when the server expects PCM s16le 16kHz mono input (started with `--pcm-input`). `false` when the server expects encoded audio (decoded server-side via FFmpeg). |
| `mode`            | string | `"full"` or `"diff"`, echoing the requested mode. |
| `context`         | object | Decoder-context capability for the configured backend. |
| `words`           | bool   | `true` when the session asked for `words=true`; absent otherwise. |
| `vocabulary`      | object | Whether the backend takes a [live vocabulary](#live-vocabulary), how many phrases, and that they can have [identifiers](#phrase-identifiers). |

### Transcription Update (full mode)

Sent repeatedly as audio is processed. This message has **no `type` field**.

```json
{
  "status": "active_transcription",
  "lines": [
    {
      "speaker": 1,
      "text": "Hello world, how are you?",
      "start": "0:00:00",
      "end": "0:00:03"
    },
    {
      "speaker": 2,
      "text": "I am fine, thanks.",
      "start": "0:00:04",
      "end": "0:00:06",
      "translation": "Je vais bien, merci.",
      "detected_language": "en"
    }
  ],
  "buffer_transcription": "And you",
  "buffer_diarization": "",
  "buffer_translation": "",
  "remaining_time_transcription": 1.2,
  "remaining_time_diarization": 0.5
}
```

| Field                          | Type   | Description |
|--------------------------------|--------|-------------|
| `status`                       | string | `"active_transcription"` during normal operation. `"no_audio_detected"` when no speech has been detected yet. |
| `lines`                        | array  | Committed transcription segments. Each update sends the **full list** of all committed lines (not incremental). |
| `buffer_transcription`         | string | Ephemeral transcription text not yet committed to a line. Displayed in real time but overwritten on every update. |
| `buffer_diarization`           | string | Ephemeral text waiting for speaker attribution. |
| `buffer_translation`           | string | Ephemeral translation text for the current buffer. |
| `translation_error`            | string | MT unavailable/incomplete message; empty after recovery. Transcription can continue. |
| `remaining_time_transcription` | float  | Seconds of audio waiting to be transcribed (processing lag). |
| `remaining_time_diarization`   | float  | Seconds of audio waiting for speaker diarization. |
| `error`                        | string | Only present when an error occurred (e.g. FFmpeg failure). |

The server drains final updates before closing, including when decoding finishes
while a previous WebSocket response is being sent.

An ASR or diarization exception during decoding or EOF terminates the session with
`status: "error"`. Keep the text already confirmed before that error; the session
did not complete successfully. `wlk bench` retains such a sample as failed and
excludes it from WER/CER and compute summaries.

#### Line Object

Each element in `lines` has the following shape:

| Field               | Type   | Presence    | Description |
|---------------------|--------|-------------|-------------|
| `speaker`           | int    | Always      | Speaker ID. Normally `1`, `2`, `3`, etc. The special value `-2` indicates a silence segment. When diarization is disabled, defaults to `1`. |
| `text`              | string | Always      | The transcribed text for this segment. `null` for silence segments. |
| `start`             | string | Always      | Start timestamp formatted as `H:MM:SS` (e.g. `"0:00:03"`). |
| `end`               | string | Always      | End timestamp formatted as `H:MM:SS`. |
| `translation`       | string | Conditional | Present only when translation is enabled and available for this line. |
| `detected_language` | string | Conditional | Present only when language detection produced a result for this line (e.g. `"en"`). |
| `words`             | array  | Conditional | Present on speech lines when the session asked for `words=true`. See [Word times](#word-times). |
| `mentions`          | array  | Conditional | Present when the line says a phrase that the client listed with an `id`. See [Phrase identifiers](#phrase-identifiers). |

#### Word times

With `words=true`, every speech line also lists its words, in the shape of the
REST `verbose_json` format:

```json
{
  "speaker": 1,
  "text": " Hello, plantable seed.",
  "start": "0:00:00.20",
  "end": "0:00:02.00",
  "words": [
    {"word": "Hello,", "start": 0.2, "end": 0.62},
    {"word": "plantable", "start": 0.9, "end": 1.52},
    {"word": "seed.", "start": 1.6, "end": 1.9}
  ]
}
```

- `start` and `end` are seconds from the start of the stream, on the same clock
  as the line.
- Punctuation is attached to its word. When the backend times it as a token of
  its own, it does not count for the times of the word.
- Entries follow the tokens of the backend. Text written without spaces, such as
  Chinese or Japanese, gets one entry per token. A backend that commits whole
  phrases gives one entry per phrase.
- While a line is still growing, its last word can too: `plant` can become
  `plantable` in the next update. Replace the words of a line together with the
  line.
- Only confirmed text has words. `buffer_transcription` and
  `buffer_diarization` do not, and silence lines have no `words` field.
- The times are only as precise as the backend. Whisper and forced aligners
  place each word. Some backends spread the words evenly over the audio they
  decoded, and so does the server for a hypothesis that is still unconfirmed when
  the stream ends. These estimates are not marked. The words are in text order,
  but neighbours can overlap, and a word can start slightly before the previous
  one.

Words make a line several times larger, and in full mode every update carries
all lines again. For long sessions prefer `mode=diff`, which keeps the last 300
seconds on the server unless `--retention-seconds` says otherwise.

### Snapshot (diff mode)

When `mode=diff`, the first transcription message is always a snapshot containing the full state. It has the same fields as a full-mode transcription update, plus metadata fields.

```json
{
  "type": "snapshot",
  "seq": 1,
  "status": "active_transcription",
  "lines": [ ... ],
  "buffer_transcription": "",
  "buffer_diarization": "",
  "buffer_translation": "",
  "remaining_time_transcription": 0.0,
  "remaining_time_diarization": 0.0
}
```

| Field  | Type   | Description |
|--------|--------|-------------|
| `type` | string | `"snapshot"`. |
| `seq`  | int    | Monotonically increasing sequence number, starting at 1. |
| _(remaining fields)_ | | Same as a full-mode transcription update. |

### Diff (diff mode)

All messages after the initial snapshot are diffs.

```json
{
  "type": "diff",
  "seq": 4,
  "status": "active_transcription",
  "n_lines": 5,
  "lines_pruned": 1,
  "new_lines": [
    {
      "speaker": 1,
      "text": "This is a new line.",
      "start": "0:00:12",
      "end": "0:00:14"
    }
  ],
  "buffer_transcription": "partial text",
  "buffer_diarization": "",
  "buffer_translation": "",
  "remaining_time_transcription": 0.3,
  "remaining_time_diarization": 0.1
}
```

| Field                          | Type   | Presence    | Description |
|--------------------------------|--------|-------------|-------------|
| `type`                         | string | Always      | `"diff"`. |
| `seq`                          | int    | Always      | Sequence number. |
| `status`                       | string | Always      | Same as full mode. |
| `n_lines`                      | int    | Always      | Total number of lines the client should have after applying this diff. Use this to verify sync. |
| `lines_pruned`                 | int    | Conditional | Number of lines to remove from the **front** of the client's line list. Only present when > 0. |
| `new_lines`                    | array  | Conditional | New and changed lines. After pruning, they replace everything after the first `n_lines - len(new_lines)` lines of the client's line list. Only present when there are new or changed lines. |
| `buffer_transcription`         | string | Always      | Replaces the previous buffer value. |
| `buffer_diarization`           | string | Always      | Replaces the previous buffer value. |
| `buffer_translation`           | string | Always      | Replaces the previous buffer value. |
| `translation_error`            | string | Always      | Replaces the MT error message; empty clears a prior error. |
| `remaining_time_transcription` | float  | Always      | Replaces the previous value. |
| `remaining_time_diarization`   | float  | Always      | Replaces the previous value. |
| `error`                        | string | Conditional | Only present on error. |

### Ready to Stop

Sent after all audio has been processed (i.e., after the client sent the end-of-audio signal and the server finished processing the remaining audio).

```json
{
  "type": "ready_to_stop"
}
```

---

## Client to Server Messages

### Audio Frames

Send binary WebSocket frames containing audio data.

**When `useAudioWorklet` is `true` (server started with `--pcm-input`):**
- PCM signed 16-bit little-endian, 16 kHz, mono (`s16le`).
- Any chunk size works. A typical chunk is 0.5 seconds (16,000 bytes).

**When `useAudioWorklet` is `false`:**
- Raw encoded audio bytes (any format FFmpeg can decode: WAV, MP3, FLAC, OGG, etc.).
- The server pipes these bytes through FFmpeg for decoding.

### Vocabulary

Send a text frame, at any time, with the phrases the user is likely to say next:

```json
{"type": "vocabulary", "phrases": ["Export as CSV", "Quentin Fuxa", "README.md"]}
```

The server answers with the number of phrases it kept, and the number it ignored: those
longer than 100 characters or without a letter or digit, and those after the first 2000:

```json
{"type": "vocabulary", "phrases": 3, "ignored": 0}
```

An entry can also be an object with an identifier of the client's own, which the server
gives back when the phrase is said: see [Phrase identifiers](#phrase-identifiers). Both
kinds can be in the same list.

```json
{"type": "vocabulary", "phrases": ["README.md", {"text": "Quentin Fuxa", "id": "contact-42"}]}
```

An `id` is a string of at most 100 characters, or an integer below 2^53. A
list with another one, or with one that holds half of an emoji, is refused. Entries with the
same text count as one phrase, which keeps its first 50 identifiers; the others are counted
in `ignored`.

Each message replaces the previous one; an empty list clears it. See
[Live Vocabulary](#live-vocabulary). A message the server cannot apply is answered
with `{"type": "error", "error": "..."}` and the session goes on.

### End-of-Audio Signal

Send an empty binary frame (`b""`) to tell the server that no more audio will follow. The server will finish processing any remaining audio and then send a `ready_to_stop` message.

---

## Diff Protocol: Client Reconstruction

Clients using `mode=diff` must maintain a local list of lines and apply diffs incrementally.

### Algorithm

```python
def reconstruct_state(msg, lines):
    """Apply a snapshot or diff message to a local lines list.

    Args:
        msg: The parsed JSON message from the server.
        lines: The client's mutable list of line objects.

    Returns:
        A full-state dict with all fields.
    """
    if msg["type"] == "snapshot":
        lines.clear()
        lines.extend(msg.get("lines", []))
        return msg

    # Apply diff
    n_pruned = msg.get("lines_pruned", 0)
    if n_pruned > 0:
        del lines[:n_pruned]

    # A line that changed is sent again in new_lines, so drop the old copy.
    new_lines = msg.get("new_lines", [])
    del lines[msg["n_lines"] - len(new_lines):]
    lines.extend(new_lines)

    # Volatile fields are replaced wholesale
    state = {
        "status": msg.get("status", ""),
        "lines": lines[:],
        "buffer_transcription": msg.get("buffer_transcription", ""),
        "buffer_diarization": msg.get("buffer_diarization", ""),
        "buffer_translation": msg.get("buffer_translation", ""),
        "translation_error": msg.get("translation_error", ""),
        "remaining_time_transcription": msg.get("remaining_time_transcription", 0),
        "remaining_time_transcription_processing": msg.get("remaining_time_transcription_processing", 0),
        "remaining_time_transcription_policy": msg.get("remaining_time_transcription_policy", 0),
        "remaining_time_diarization": msg.get("remaining_time_diarization", 0),
    }
    if msg.get("error"):
        state["error"] = msg["error"]
    return state
```

### Verification

After applying a diff, check that `len(lines) == msg["n_lines"]`. A mismatch indicates the client fell out of sync and should reconnect.

---

## Silence Representation

Silence segments are represented as lines with `speaker` set to `-2`. Their
`text` is `null` with diarization and an empty string without diarization, so
clients should identify them by `speaker`:

```json
{
  "speaker": -2,
  "text": null,
  "start": "0:00:10",
  "end": "0:00:12"
}
```

Silence segments are generated when a VAD pause is longer than
`--pause-segmentation-seconds`, which defaults to 5 seconds. The qualifying pause
creates one stable line boundary without changing word text or timestamps, both
with and without diarization. Use `--pause-segmentation-seconds 0` to disable these
boundaries. The boundary is committed after the pause ends, when speech resumes
or end of input is received; an in-progress pause is not added to `lines`. The
native `/asr` WebSocket uses the server-wide setting. The
Deepgram-compatible `/v1/listen` endpoint instead keeps its per-session
`endpointing` timer separate from these native output lines.

---

## Per-Session Language

The `language` query parameter creates an isolated language context for the session using `SessionASRProxy`. The proxy temporarily overrides the shared ASR backend's language during transcription calls, protected by a lock. This means:

- Each WebSocket session can transcribe in a different language.
- Sessions are thread-safe and do not interfere with each other.
- Pass `"auto"` to use automatic language detection for the session regardless of the server-wide setting.

## Live Vocabulary

A session can be told which phrases to expect: names, product words, or everything
written on the page the user looks at. The list can be replaced at any time, for
instance at every page, and **changing it encodes no audio again**. Send the whole page:
up to 2000 phrases, without sorting them.

It works with Whisper (the default), Nemotron and TinyASR. The `config` message says
whether the server's backend supports it.

| Model | How the phrases act |
|---|---|
| Nemotron | The decoder favors them. Words that look like one are then compared with it on the audio that is already encoded, all candidates at once. |
| Whisper, SimulStreaming | The decoder favors them. Its cache is untouched. |
| Whisper, LocalAgreement, and TinyASR | They decode the open sentence again at each step. Each time, they are reminded of the few phrases that look like what they just wrote. |

Names of files, paths and addresses are then written as listed, whatever the model:
"slash home slash user slash test dot vsix" becomes `/home/user/test.vsix`, and "the
secret docx" becomes `secret.docx`. Only when it was dictated, that is when its
punctuation or its file extension was said: "I read the file. Name it" stays as it is
on a page that has `file.name`.

Phrases given to every session come from a file, one per line:

```bash
wlk --language en --pcm-input --vocabulary names.txt
```

A client adds its own with the [`vocabulary` message](#vocabulary), on top of them:

- **The Chrome extension** of this repository reads the page on screen, and sends its
  phrases again when they change.
- **An agent** that drives a browser can use the same script,
  [`page_phrases.js`](../whisperlivekit/web/page_phrases.js), for example with
  Playwright: `page.evaluate(script)` returns the list. It reads what the page shows,
  never what is being typed in it: fields, passwords and message editors are left out.
- **In Python**, call `AudioProcessor.set_vocabulary(phrases)`.

What to expect:

- The new list applies to the audio not transcribed yet. Committed text does not change.
- Words that a phrase may still correct, or that may start a dictated name, are sent as
  `buffer_transcription` first. Nemotron commits about 0.25 s later than without a list,
  and a name being dictated waits up to 0.5 s after the speaker stops.
- A phrase is written as listed when speech does not tell its spelling, such as
  `README.md` or `WhisperLiveKit`. `Settings` keeps the case that the sentence needs.

Measured on 43 spoken tasks of
[Talk2AgentBench](https://huggingface.co/datasets/tterumiimurett1/Talk2AgentBench) that name
something written on the user's screen, through the whole pipeline. The phrases of that
screen are lost among 1000 ordinary macOS labels:

| Model | Phrases recognized, without a list | With the page | WER |
|---|---|---|---|
| Whisper small, SimulStreaming | 74% | 90% | 9.5% to 9.7% |
| Whisper small, LocalAgreement | 61% | 83% | 10.3% to 9.0% |
| Nemotron Unified, on the CPU | 74% | 87% | 10.3% to 9.7% |
| TinyASR | 65% | 74% | 11.8% to 10.7% |

TinyASR keeps few phrases at a time: with the phrases of the screen alone, it reaches 90%.

Nemotron Unified on other recordings, each with its own list:

| Recordings | Listed phrases recognized | WER |
|---|---|---|
| [Contextual Earnings-22](https://huggingface.co/datasets/argmaxinc/contextual-earnings22) test split, 772 clips of earnings calls | 47% to 72% | 22.5% to 20.9% |
| FLEURS, 137 French sentences, with the proper names of all of them | 69% to 88% | 9.7% to 9.7% |

On an M5 MacBook, a new list of 1000 phrases takes 15 ms to read. With it, Nemotron
computes for 20 ms per second of speech after its encoder, instead of 6 ms.

### Phrase Identifiers

A client knows what its phrases stand for: a contact, a product, a file, a command, a
button. It can give each one an identifier of its own in the
[`vocabulary` message](#vocabulary), and does not have to search the transcript for it:

```json
{"type": "vocabulary", "phrases": [
  {"text": "Ada Martin", "id": "contact-7"},
  {"text": "Ada Martin", "id": "contact-31"},
  {"text": "Atlas", "id": "product-2"},
  {"text": "Atlas Pro", "id": "product-3"}
]}
```

The lines that say one of them then have its identifier, in the order of the text:

```json
{
  "speaker": 1,
  "text": " Send the atlas pro quote to Ada Martin.",
  "start": "0:00:00.40",
  "end": "0:00:02.90",
  "mentions": [
    {"phrase": "Atlas Pro", "ids": ["product-3"], "start": 0.82, "end": 1.44},
    {"phrase": "Ada Martin", "ids": ["contact-7", "contact-31"], "start": 2.1, "end": 2.8}
  ]
}
```

- Several `ids` mean that several entries have this name. The server does not choose:
  only the client can tell, or ask.
- The longest phrase wins: "atlas pro" does not name `Atlas`, even if `Atlas Pro` is in the
  list without an `id`.
- Case does not matter, nor does a space inside of a name: "whisper live kit" names
  `WhisperLiveKit`, "l'atlas" names `Atlas`. What makes another name does: `C`, `C++` and
  `C#`, or `1.5`, `1 5` and `15`, so "10 000" does not name `10000`. A Latin accent more or less is accepted when no phrase is
  written the same way: "Jose" names `José`, unless `Jose` is in the list too.
- A name does not go on after a comma or the end of a sentence, unless the phrase has one
  there: "ask Ada, Martin is away" does not name `Ada Martin`. List both spellings of a name
  that is often written with a comma, such as `Washington, D.C.` Words joined by a slash or a
  hyphen are one word: "Atlas-based" does not name `Atlas`.
- Nothing is guessed from a word that looks like a phrase: what the model misheard, and the
  vocabulary did not correct, names nothing. Neither does a number written in another way,
  such as "version two" for `Version 2`.
- Chinese, Japanese and Thai do not mark their words, so a short name is also found inside of
  a longer word: 京都 in 東京都, unless 東京都 is in the list.
- A mention says that the phrase was said, not what the user wants of it: "not Atlas, Atlas
  Pro" mentions both.
- With diarization, a phrase split between two speakers is on neither line.
- Only confirmed text has mentions. While a phrase may go on, its mention can change:
  `Atlas` becomes `Atlas Pro`. It no longer does after the end of the sentence, or once
  2 seconds without speech separate it from the next words.
- A phrase is looked up in the list in effect when its first word was confirmed. A later list
  does not change the mentions already sent.
- `start` and `end` are seconds from the start of the stream, as in [Word times](#word-times).

One thing can have several phrases with the same `id`, such as a full name and a nickname.
An `id` can be a database key, a path, or what finds a button again in a page. In Python,
`AudioProcessor.set_vocabulary` takes the same objects.

## Per-Session Decoder Context

The native and Deepgram-compatible WebSockets accept `context`; the
OpenAI-compatible REST endpoint uses its standard `prompt` form field. The value
is isolated per session and limited to 1000 characters.

- LocalAgreement prepends the context to its rolling committed-transcript prompt
  on every inference.
- SimulStreaming adds it to a per-session copy of the static prompt, so it does
  not scroll out as audio advances.
- Whisper, Faster-Whisper, MLX Whisper, OpenAI API, and SimulStreaming support
  this conditioning. FunASR, Canary, Cohere, Qwen3, and Voxtral currently do not expose
  a compatible prompt slot; requesting context with them returns HTTP 400 or a
  WebSocket error with close code 4400 before audio processing starts.

Context influences decoding but does not guarantee that a phrase will appear.
N-best hypotheses, external scorer hooks, and public confidence streams remain
separate capabilities and are not introduced by this option.
