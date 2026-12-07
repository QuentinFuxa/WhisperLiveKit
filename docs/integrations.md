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
