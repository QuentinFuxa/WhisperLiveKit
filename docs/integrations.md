# Voice-agent frameworks

Pipecat and LiveKit Agents each ship a Deepgram speech-to-text plugin that
accepts a custom base URL. Pointed at `/v1/listen`, the unmodified plugin uses
WhisperLiveKit as the speech-to-text stage of a voice agent. WLK only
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
