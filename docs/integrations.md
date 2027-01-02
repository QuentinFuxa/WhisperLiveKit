# Talk with a language model

Give WhisperLiveKit a language model, and it answers what you say, in text:

```bash
ollama pull llama3.2
wlk --model base --llm-model llama3.2
```

Open http://localhost:8000 and talk. The page shows your words as they are
recognized and the answer as it is written. The model answers when you pause and
stops when you speak again. A switch at the top goes back to plain transcription.
With a local model, neither the audio nor the text leaves the machine.

Any server with an OpenAI-compatible chat completions API works. Name it with
`--llm-url`, and put its key, if it needs one, in `WLK_LLM_API_KEY`:

| Server | `--llm-url` |
|---|---|
| Ollama | `http://localhost:11434/v1` (the default) |
| vLLM | `http://localhost:8000/v1`, with WLK or vLLM on another `--port` |
| llama.cpp | `http://localhost:8080/v1` |

Some advice:

- A model that thinks before it answers makes you wait. Turn it off with
  `--llm-options`: `'{"reasoning_effort": "none"}'` on Ollama,
  `'{"chat_template_kwargs": {"enable_thinking": false}}'` on vLLM for Qwen3.
- Give `--language` when you know it. A language is hard to recognize in a short
  first sentence.
- `--llm-instructions` says what the assistant is for.

Your own application gets the same conversation from `/v1/realtime`, with an
OpenAI client:

```python
import asyncio
import base64

from openai import AsyncOpenAI  # pip install "openai[realtime]"


async def talk(microphone) -> None:  # yields 24 kHz s16le mono chunks
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="unused")
    async with client.realtime.connect(model="any") as conn:
        await conn.session.update(session={
            "type": "realtime",
            "output_modalities": ["text"],
            "instructions": "You help people choose a book.",
        })

        async def send() -> None:
            async for chunk in microphone:
                await conn.input_audio_buffer.append(audio=base64.b64encode(chunk).decode())

        sending = asyncio.create_task(send())
        async for event in conn:
            if event.type == "conversation.item.input_audio_transcription.completed":
                print("\nYou:", event.transcript)
            elif event.type == "response.output_text.delta":
                print(event.delta, end="", flush=True)
            elif event.type == "response.done" and event.response.status == "cancelled":
                print(" [interrupted]")
        await sending
```

The model can also act, by calling functions of your application: see
[Tools](API.md#tools). The events and the limits are in
[API.md](API.md#conversations-with-a-language-model).

# Voice-agent frameworks

Pipecat and LiveKit Agents each ship a Deepgram speech-to-text plugin that
accepts a custom base URL. Pointed at `/v1/listen`, the unmodified plugin uses
WhisperLiveKit as the speech-to-text stage of a voice agent. There, WLK only
transcribes: turn-taking, the LLM and speech synthesis stay with the framework.

The protocol behind these plugins is described in
[API.md](API.md#deepgram-compatible-websocket-api).

## Server

```bash
wlk --model base --language en
```

- Keep the VAC enabled, which is the default. Pause endpoints (`speech_final`)
  and `SpeechStarted` depend on it, and both plugins request them.
- Do not pass `--diarization`. Final results would wait for speaker attribution,
  which delays every turn.
- Both plugins send 16 kHz mono `linear16` audio, the only raw format WLK
  accepts.
- When the server runs with `--api-token`, give that token to the plugin as its
  `api_key`. Otherwise the key is not checked and any non-empty string works.

## Pipecat

```python
from pipecat.services.deepgram.stt import DeepgramSTTService

stt = DeepgramSTTService(
    api_key="unused",
    base_url="ws://localhost:8000",
    sample_rate=16000,
)
```

Pipecat sends `Finalize` when its own VAD reports the end of speech and closes
the user turn on the final result marked `from_finalize`. The pipeline therefore
needs a VAD in front of the service, as it does with Deepgram.

## LiveKit Agents

```python
from livekit.plugins import deepgram

stt = deepgram.STT(
    api_key="unused",
    base_url="http://localhost:8000/v1/listen",
)
```

The plugin defaults apply as they are: `language="en-US"` selects `en`,
`endpointing_ms=25` and `vad_events=True` drive the start and end of speech
events from WLK's VAC.

## Differences from Deepgram

- `model` and the formatting options the plugins send (`punctuate`,
  `smart_format`, `filler_words`, `numerals`, `profanity_filter`, `no_delay`)
  are accepted and ignored. The server's backend and model decide the output.
- `language` selects the session language of the configured backend; a region
  tag such as `en-US` is reduced to its language, and `multi` requests language
  detection. A language the backend does not support closes the session.
- `confidence` is the backend's word probability where one exists
  (LocalAgreement with `faster-whisper` or `whisper`) and `0.0` otherwise.
  `languages` is sent only for `language=multi`, when the backend reports the
  language it detected.
- Endpointing comes from WLK's VAC on the submitted audio, not from a model
  trained for turn detection.

## Checking a setup

`scripts/smoke_voice_agents.py` runs both stock plugins against a running
server. It plays a clip as two user turns on one connection per framework and
fails if a turn produced no final text, was not closed, or made the client
reconnect:

```bash
wlk --model tiny --language en --port 8000 &
uv run --script scripts/smoke_voice_agents.py \
    --url ws://127.0.0.1:8000 --audio path/to/16khz_mono.wav
```

The frameworks are declared inside the script and resolved by `uv` in their own
environment; they are not WhisperLiveKit dependencies. The script pins the
versions it was last checked against: `pipecat-ai` 1.17.0 with `deepgram-sdk`
7.21.0, and `livekit-agents` with `livekit-plugins-deepgram` 1.9.1.

## OpenAI Realtime clients

`/v1/realtime` serves OpenAI Realtime transcription sessions, so code written for
`gpt-4o-transcribe` over the Realtime API runs against WLK by changing the base
URL. The protocol and its differences from OpenAI are described in
[API.md](API.md#openai-realtime-compatible-websocket-api).

```python
import asyncio
import base64

from openai import AsyncOpenAI  # pip install "openai[realtime]"


async def transcribe(pcm24k: bytes) -> None:
    # Use the WLK API token as api_key when the server runs with --api-token.
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="unused")
    async with client.realtime.connect(extra_query={"intent": "transcription"}) as conn:
        await conn.session.update(session={
            "type": "transcription",
            "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": "gpt-4o-transcribe", "language": "en"},
                "turn_detection": {"type": "server_vad", "silence_duration_ms": 500},
            }},
        })
        for offset in range(0, len(pcm24k), 4800):  # 100 ms chunks of 24 kHz s16le mono
            await conn.input_audio_buffer.append(
                audio=base64.b64encode(pcm24k[offset:offset + 4800]).decode()
            )
            await asyncio.sleep(0.1)
        async for event in conn:
            if event.type == "conversation.item.input_audio_transcription.delta":
                print(event.delta, end="", flush=True)
            elif event.type == "conversation.item.input_audio_transcription.completed":
                print()
```

With server VAD each pause of `silence_duration_ms` closes a conversation item.
With `"turn_detection": None`, send `conn.input_audio_buffer.commit()` to close
one. Telephony audio can be sent as `audio/pcmu` or `audio/pcma` at 8 kHz.

## Home Assistant (Wyoming)

Home Assistant's Wyoming integration can use WhisperLiveKit as the
speech-to-text engine of its voice assistants, in place of
wyoming-faster-whisper. The protocol is described in
[API.md](API.md#wyoming-speech-to-text).

1. Start WhisperLiveKit with a Wyoming listener. When Home Assistant runs on the
   same machine:

   ```bash
   wlk --model small --language en --wyoming-uri tcp://127.0.0.1:10300
   ```

   When it runs on another machine, bind the address of the network interface
   Home Assistant reaches, for example `--wyoming-uri tcp://192.168.1.20:10300`.
   Wyoming has no authentication: anyone who can reach that port can use the
   model, so keep it on a trusted network and do not forward it to the internet.
2. In Home Assistant, open **Settings > Devices & services > Add integration**,
   choose **Wyoming Protocol**, and enter the host and port (`10300`) of the
   WhisperLiveKit machine.
3. Open **Settings > Voice assistants**, select an assistant, and choose
   `whisperlivekit` as its speech-to-text engine and the language to use.

Home Assistant sends 16 kHz 16-bit mono audio and detects the end of the voice
command itself. The language it selects is sent with each request and is
applied to that request only, so assistants in different languages can share
one server. The languages offered are those of the configured backend and
model: a `.en` model offers only English.

# MCP server for LLM agents

`wlk mcp` runs a [Model Context Protocol](https://modelcontextprotocol.io)
server over stdio, so an MCP client (Claude Desktop, Claude Code, Cursor, or any
other) can transcribe files and follow live audio on your machine. With a local
backend, audio does not leave the machine.

```bash
pip install "whisperlivekit[mcp,listen]"   # listen adds microphone capture
wlk mcp --model base --language en
```

The command takes the same model options as the server (`--backend`, `--model`,
`--language`, `--diarization`, ...). The model loads on the first tool call and
stays loaded for the life of the process. The client starts the process itself;
you do not run it in a terminal. stdout carries the protocol, and logs go to
stderr (`--log-level`, default `WARNING`).

## Client configuration

Claude Desktop, in `claude_desktop_config.json` (Settings, Developer, Edit
Config). The app does not see your shell `PATH`, so give the absolute path that
`which wlk` prints:

```json
{
  "mcpServers": {
    "wlk": {
      "command": "/absolute/path/to/wlk",
      "args": ["mcp", "--model", "base", "--language", "en"]
    }
  }
}
```

Claude Code:

```bash
claude mcp add wlk -- wlk mcp --model base --language en
```

Cursor, in `~/.cursor/mcp.json` (all projects) or `.cursor/mcp.json` (one
project), with the same `mcpServers` block as Claude Desktop.

## Tools

| Tool | Result |
|---|---|
| `transcribe_file(path, language=None, format="text")` | Transcript of a local audio or video file. `format` is `text` (one line per segment), `json` (segments with word timestamps in seconds), `srt` or `vtt`. |
| `listen_start(source="microphone", language=None)` | Starts a background session and returns its `session_id`. `source` is `microphone` (default input device) or the absolute path of an audio file played in real time, which lets you test an agent without a microphone. |
| `listen_read(session_id, cursor=0)` | Lines committed after `cursor`, `next_cursor`, the `unstable` tail and the session `status`. |
| `listen_stop(session_id)` | Flushes the remaining audio and returns the complete transcript with every line. |
| `list_models()` | Backends, the model catalog with download status, and the model this server uses. |

`language` overrides the server language for one call; `auto` detects it.

`listen_read` contract: committed lines are final. They are never edited or
removed, and a client that passes each `next_cursor` to the next call receives
every line exactly once, in order. Reading again from an older cursor returns
the same lines unchanged. `unstable` holds the words not yet committed; it is
replaced on every call, and its words appear in `lines` once committed. When the
pipeline revises words it already returned (punctuation, a corrected word), the
returned lines keep their first version; `transcribe_file` reflects the final
one.

With `--diarization`, text output prefixes each line with `Speaker N:` and json
and listen lines carry the speaker number. Speaker attribution delays commits.

## File access

`transcribe_file` and file sources only read regular files under the allowed
directories, given with `--allow-dir DIR` (repeatable). Without the option the
allowed directory is your home directory. Paths must be absolute (`~` is
expanded), and symlinks are resolved before the check, so a link cannot point
outside the allowed directories. Narrow the default if the agent processes
untrusted content:

```bash
claude mcp add wlk -- wlk mcp --model base --allow-dir ~/Recordings
```

## Microphone

Microphone capture needs the `listen` extra. On macOS the permission belongs to
the application that starts the server: Claude Desktop, Cursor, or the terminal
running Claude Code. Without it, macOS may deliver silence instead of an error,
which shows up as an empty transcript.
