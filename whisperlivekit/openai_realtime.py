"""OpenAI Realtime API transcription sessions for WhisperLiveKit.

``WS /v1/realtime`` speaks the transcription subset of the Realtime API in its
GA shape (``session.update`` with ``session.type = "transcription"``), its beta
shape (``transcription_session.update``, sent with ``OpenAI-Beta: realtime=v1``)
and the vLLM realtime dialect (``session.update`` with a top-level ``model``,
answered with ``transcription.delta`` and ``transcription.done``).

When the server has a language model, a GA ``session.type = "realtime"`` also
gets text answers to each turn; see ``realtime_responses``.

Final text comes from the Deepgram adapter, which already turns WLK snapshots
into immutable word ranges, VAD pause endpoints and flush answers. Each final
range becomes an append-only transcription delta of the open conversation item.
"""

import asyncio
import base64
import binascii
import json
import logging
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Optional

from fastapi import WebSocket, WebSocketDisconnect

from whisperlivekit.asr_capabilities import declared_capabilities
from whisperlivekit.audio_formats import G711Upsampler, Pcm24kTo16kResampler
from whisperlivekit.deepgram_compat import (
    _FINALIZE_TIMEOUT_S,
    DeepgramAdapter,
    DeepgramOptions,
    _FinalizeTimeout,
    _join_source_fragments,
    _normalize_language,
    _StreamFailure,
)
from whisperlivekit.realtime_responses import CLIENT_EVENTS as _CONVERSATION_EVENTS
from whisperlivekit.realtime_responses import ClientError as _ClientError
from whisperlivekit.realtime_responses import (
    Conversation,
    check_text_only,
    has_words,
    origin_allowed,
    parse_instructions,
    parse_max_output_tokens,
)
from whisperlivekit.realtime_responses import new_id as _new_id
from whisperlivekit.timed_objects import AudioStreamEvent

logger = logging.getLogger(__name__)

_DEFAULT_SILENCE_MS = 500
_SERVER_VAD_DEFAULTS = {
    "type": "server_vad",
    "threshold": 0.5,
    "prefix_padding_ms": 300,
    "silence_duration_ms": _DEFAULT_SILENCE_MS,
}
_GA_FORMATS = {"audio/pcm": "pcm16", "audio/pcmu": "g711_ulaw", "audio/pcma": "g711_alaw"}
_GA_FORMAT_OBJECTS = {
    "pcm16": {"type": "audio/pcm", "rate": 24000},
    "g711_ulaw": {"type": "audio/pcmu"},
    "g711_alaw": {"type": "audio/pcma"},
}
_TRANSCRIPTION_FIELDS = ("model", "language", "languages", "prompt", "keywords", "delay")
_BYTES_PER_SECOND = 16000 * 2
# An answer to half a question is worse than a late one: only a stuck backend gets there.
_CONVERSATION_FLUSH_TIMEOUT_S = 60.0
_NOT_AN_ITEM_START = " \t\n.,;:!?…。，、！？"


def _converter(audio_format: str) -> Optional[Callable[[bytes], bytes]]:
    """The session's input conversion to 16 kHz PCM, or None to pass PCM through."""
    if audio_format == "pcm16":
        return Pcm24kTo16kResampler().convert
    if audio_format == "g711_ulaw":
        return G711Upsampler("mulaw").convert
    if audio_format == "g711_alaw":
        return G711Upsampler("alaw").convert
    return None


@dataclass(frozen=True)
class _Settings:
    """Effective session configuration, as reported back to the client."""

    audio_format: str = "pcm16"
    transcription: dict = field(default_factory=dict)
    turn_detection: Optional[dict] = None

    @property
    def endpointing_ms(self) -> Optional[int]:
        if self.turn_detection is None:
            return None
        return self.turn_detection.get("silence_duration_ms") or _DEFAULT_SILENCE_MS

    def session_language(self, *, keep_region: bool) -> Optional[str]:
        language = self.transcription.get("language")
        languages = self.transcription.get("languages")
        if not language and languages:
            language = languages[0] if len(languages) == 1 else "multi"
        try:
            return _normalize_language(language, keep_region=keep_region)
        except ValueError as exc:
            raise _ClientError(str(exc), param="transcription.language") from exc

    @property
    def context(self) -> Optional[str]:
        keywords = ", ".join(self.transcription.get("keywords") or [])
        parts = [part for part in (self.transcription.get("prompt"), keywords) if part]
        return "\n".join(parts) or None


def _parse_transcription(value: Any, param: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise _ClientError("Transcription settings must be an object or null.", param=param)
    parsed = {name: value[name] for name in _TRANSCRIPTION_FIELDS if value.get(name) is not None}
    for name in ("model", "language", "prompt", "delay"):
        if name in parsed and not isinstance(parsed[name], str):
            raise _ClientError(f"{name} must be a string.", param=f"{param}.{name}")
    for name in ("languages", "keywords"):
        if name in parsed and not (
            isinstance(parsed[name], list) and all(isinstance(item, str) for item in parsed[name])
        ):
            raise _ClientError(f"{name} must be a list of strings.", param=f"{param}.{name}")
    return parsed


def _parse_turn_detection(value: Any, param: str) -> Optional[dict]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise _ClientError("turn_detection must be an object or null.", param=param)
    kind = value.get("type") or "server_vad"
    if kind not in {"server_vad", "semantic_vad"}:
        raise _ClientError("turn_detection.type must be server_vad or semantic_vad.", param=f"{param}.type")
    parsed = dict(_SERVER_VAD_DEFAULTS) if kind == "server_vad" else {}
    parsed.update({key: item for key, item in value.items() if item is not None})
    parsed["type"] = kind
    silence = parsed.get("silence_duration_ms")
    if silence is not None and (isinstance(silence, bool) or not isinstance(silence, int) or silence <= 0):
        raise _ClientError(
            "silence_duration_ms must be a positive integer.",
            param=f"{param}.silence_duration_ms",
        )
    return parsed


@dataclass
class _Item:
    id: str
    previous_id: Optional[str] = None
    fragments: list = field(default_factory=list)
    transcript: str = ""
    seconds: float = 0.0
    discard: bool = False


class _Relay:
    """Stands in for the Deepgram adapter's WebSocket and hands its messages back."""

    def __init__(self, handler: Callable[[dict], Awaitable[None]]) -> None:
        self._handler = handler

    async def send_json(self, message: dict) -> None:
        await self._handler(message)


class RealtimeTranscriptAdapter(DeepgramAdapter):
    """Map Deepgram final ranges, endpoints and flush answers to realtime items.

    ``dialect`` is ``ga``, ``beta`` or ``vllm``. A conversation item opens on VAD
    speech or on its first text, receives one delta per final range, and closes
    on a VAD endpoint or a client commit. Deltas never revise sent text, so an
    item's deltas concatenate to its completed transcript.
    """

    def __init__(
        self,
        send: Callable[..., Awaitable[None]],
        options: DeepgramOptions,
        config: Any = None,
        *,
        dialect: str = "ga",
        tokens_carry_spacing: bool = False,
        conversation: Optional[Conversation] = None,
    ) -> None:
        super().__init__(
            _Relay(self._on_deepgram_message),
            options,
            config,
            tokens_carry_spacing=tokens_carry_spacing,
        )
        self._send = send
        self.dialect = dialect
        self._conversation = conversation
        self._current: Optional[_Item] = None
        self._committing: deque[_Item] = deque()
        self._previous_item_id: Optional[str] = None
        self._last_pause_start: Optional[float] = None
        self._flushed_pause_start: Optional[float] = None
        self.wants_flush = False
        self.buffer_start = 0.0

    def _result_message(self, words, *, transcript=None, **kwargs) -> dict:
        message = super()._result_message(words, transcript=transcript, **kwargs)
        # The source text keeps the spacing between ranges that the stripped
        # Deepgram transcript drops.
        message["_fragments"] = [
            str(word.get("_source_text") or word.get("punctuated_word") or "") for word in words
        ] or ([transcript] if transcript else [])
        return message

    async def process_stream_event(self, event: AudioStreamEvent) -> None:
        if event.kind == "silence_started":
            self._last_pause_start = event.timestamp
        await super().process_stream_event(event)

    async def _evaluate_pause(self, pause) -> None:
        await super()._evaluate_pause(pause)
        if pause.endpointed and self._conversation is not None and not self._committing:
            if self._current is None or not self._current.transcript:
                await self._conversation.noise_ended()
        # A backend may hold the words of a short turn, e.g. until it knows the
        # language. The turn is over: without them, it would only end at the next one.
        if (
            pause.transcription_ready
            and not pause.endpointed
            and self._pause_is_due(pause)
            and self._latest_buffer.strip()
            and self._flushed_pause_start != pause.start
        ):
            self._flushed_pause_start = pause.start
            self.wants_flush = True

    def has_open_item(self) -> bool:
        return self._current is not None

    def _open_item(self) -> _Item:
        self._current = _Item(_new_id("item"))
        return self._current

    async def _on_deepgram_message(self, message: dict) -> None:
        kind = message.get("type")
        if kind == "SpeechStarted":
            if self._conversation is not None:
                await self._conversation.speech_started()
            if self._current is None:
                item = self._open_item()
                await self._send(
                    "input_audio_buffer.speech_started",
                    audio_start_ms=int(round(float(message["timestamp"]) * 1000)),
                    item_id=item.id,
                )
            return
        if kind != "Results" or not message.get("is_final"):
            return
        fragments = message.get("_fragments") or []
        if message.get("from_finalize"):
            if self._committing:
                item = self._committing.popleft()
                await self._append(item, fragments)
                await self._complete(item)
            return
        item = self._committing[0] if self._committing else self._current
        if not message["channel"]["alternatives"][0]["words"] and (item is None or not item.transcript):
            # Punctuation that reached a word of an already completed item.
            fragments = []
        if fragments:
            await self._append(item or self._open_item(), fragments)
        if message.get("speech_final") and not self._committing and self._current is not None:
            if self._current.transcript:
                await self._end_turn(message)

    async def _append(self, item: _Item, fragments: list) -> None:
        if item.discard or not fragments:
            return
        # Closing punctuation decoded after a turn ended belongs to the previous item.
        transcript = _join_source_fragments(item.fragments + fragments).lstrip(_NOT_AN_ITEM_START)
        if not transcript.startswith(item.transcript):
            logger.error("Realtime transcript of item %s would revise sent text; dropping the range.", item.id)
            return
        item.fragments.extend(fragments)
        delta = transcript[len(item.transcript):]
        if not delta:
            return
        item.transcript = transcript
        if self.dialect == "vllm":
            await self._send("transcription.delta", delta=delta)
        else:
            await self._send(
                "conversation.item.input_audio_transcription.delta",
                item_id=item.id,
                content_index=0,
                delta=delta,
            )

    def _item_payload(self, item: _Item, transcript: Optional[str]) -> dict:
        return {
            "id": item.id,
            "object": "realtime.item",
            "type": "message",
            "status": "completed",
            "role": "user",
            "content": [{"type": "input_audio", "transcript": transcript}],
        }

    async def _announce_commit(self, item: _Item) -> None:
        if self._conversation is not None:
            item.previous_id = self._conversation.add_speech(item.id)
        else:
            item.previous_id = self._previous_item_id
            self._previous_item_id = item.id
        if self.dialect == "vllm":
            return
        await self._send(
            "input_audio_buffer.committed",
            previous_item_id=item.previous_id,
            item_id=item.id,
        )
        await self._send(
            "conversation.item.created" if self.dialect == "beta" else "conversation.item.added",
            previous_item_id=item.previous_id,
            item=self._item_payload(item, None),
        )

    async def _complete(self, item: _Item) -> None:
        if item.discard:
            return
        if self.dialect == "vllm":
            await self._send("transcription.done", text=item.transcript, usage=None)
            return
        await self._send(
            "conversation.item.input_audio_transcription.completed",
            item_id=item.id,
            content_index=0,
            transcript=item.transcript,
            usage={"type": "duration", "seconds": round(max(0.0, item.seconds), 3)},
        )
        if self.dialect == "ga":
            await self._send(
                "conversation.item.done",
                previous_item_id=item.previous_id,
                item=self._item_payload(item, item.transcript),
            )
        if self._conversation is not None:
            await self._conversation.transcribed(item.id, item.transcript)

    async def _end_turn(self, message: dict) -> None:
        item, self._current = self._current, None
        words = message["channel"]["alternatives"][0]["words"]
        end = self._last_pause_start
        if end is None or end < self.buffer_start:
            end = float(words[-1]["end"]) if words else self._audio_time
        item.seconds = end - self.buffer_start
        self.buffer_start = end
        await self._send(
            "input_audio_buffer.speech_stopped",
            audio_end_ms=int(round(end * 1000)),
            item_id=item.id,
        )
        await self._announce_commit(item)
        await self._complete(item)
        if self._conversation is not None and has_words(item.transcript):
            await self._conversation.turn_ended()

    async def commit(self, audio_time: float, *, discard: bool = False) -> int:
        """Close the open item at a client commit or clear; returns the flush reference.

        Text that arrives before the flush answer belongs to this item. A
        discarded item (``input_audio_buffer.clear``) swallows that text.
        """
        async with self._lock:
            item = self._current or _Item(_new_id("item"))
            self._current = None
            item.discard = discard
            item.seconds = audio_time - self.buffer_start
            self.buffer_start = audio_time
            self._committing.append(item)
            if not discard:
                await self._announce_commit(item)
            return self.begin_finalize()


async def handle_openai_realtime_websocket(
    websocket: WebSocket,
    transcription_engine: Any,
    config: Any,
) -> None:
    """Handle one OpenAI Realtime-compatible transcription WebSocket session."""
    await _RealtimeSession(websocket, transcription_engine, config).run()


class _RealtimeSession:
    def __init__(self, websocket: WebSocket, transcription_engine: Any, config: Any) -> None:
        self.websocket = websocket
        self.engine = transcription_engine
        self.config = config
        self.vac = bool(getattr(config, "vac", True))
        self.beta = "realtime=v1" in (websocket.headers.get("openai-beta") or "").lower()
        self.vllm = False
        self.session_id = _new_id("sess")
        self.settings = _Settings(turn_detection=dict(_SERVER_VAD_DEFAULTS) if self.vac else None)
        self.processor: Any = None
        self.adapter: Optional[RealtimeTranscriptAdapter] = None
        self.conversation: Optional[Conversation] = None
        self.convert: Optional[Callable[[bytes], bytes]] = None
        self.appended_seconds = 0.0
        self.event_queue: asyncio.Queue = asyncio.Queue()
        self.failures: asyncio.Queue = asyncio.Queue()
        self.tasks: set[asyncio.Task] = set()

    async def send(self, event_type: str, **fields: Any) -> None:
        await self.websocket.send_json({"type": event_type, "event_id": _new_id("event"), **fields})

    async def send_error(
        self,
        message: str,
        *,
        code: Optional[str] = None,
        param: Optional[str] = None,
        client_event_id: Optional[str] = None,
        error_type: str = "invalid_request_error",
    ) -> None:
        if self.vllm:
            await self.websocket.send_json({"type": "error", "error": message, "code": code})
            return
        await self.send(
            "error",
            error={
                "type": error_type,
                "code": code,
                "message": message,
                "param": param,
                "event_id": client_event_id,
            },
        )

    def _session_payload(self) -> dict:
        settings = self.settings
        transcription = settings.transcription or None
        if self.beta:
            return {
                "id": self.session_id,
                "object": "realtime.transcription_session",
                "input_audio_format": settings.audio_format,
                "input_audio_transcription": transcription and {
                    key: transcription.get(key) for key in ("model", "language", "prompt")
                },
                "turn_detection": settings.turn_detection,
                "input_audio_noise_reduction": None,
                "include": None,
                "modalities": ["text"],
            }
        payload = {
            "type": "transcription",
            "object": "realtime.transcription_session",
            "id": self.session_id,
            "audio": {
                "input": {
                    "format": _GA_FORMAT_OBJECTS.get(settings.audio_format),
                    "transcription": transcription,
                    "noise_reduction": None,
                    "turn_detection": settings.turn_detection,
                }
            },
            "include": None,
        }
        if self.conversation is not None:
            payload.update(
                type="realtime",
                object="realtime.session",
                model=self.conversation.model,
                output_modalities=["text"],
                instructions=self.conversation.instructions,
                max_output_tokens=self.conversation.max_output_tokens or "inf",
                tools=[],
            )
        return payload

    async def send_session(self, suffix: str) -> None:
        if self.beta:
            await self.send(f"transcription_session.{suffix}", session=self._session_payload())
            return
        extra = {}
        if suffix == "created":
            # vLLM realtime clients read the session id and creation time here.
            extra = {"id": self.session_id, "created": int(time.time())}
        await self.send(f"session.{suffix}", session=self._session_payload(), **extra)

    def _keep_region(self) -> bool:
        return declared_capabilities(
            getattr(self.config, "backend", ""), getattr(self.config, "asr_model", "")
        ).resolves_language_region

    async def _apply(self, settings: _Settings) -> None:
        """Validate new settings and build their session processor before any audio."""
        if settings.turn_detection is not None and not self.vac:
            raise _ClientError(
                "Turn detection needs the server's voice activity detection; "
                "start WhisperLiveKit without --no-vac or set turn_detection to null.",
                param="turn_detection",
            )
        if self.adapter is not None:
            effective = (
                settings.audio_format,
                settings.session_language(keep_region=self._keep_region()),
                settings.context,
                settings.endpointing_ms,
            )
            current = (
                self.settings.audio_format,
                self.settings.session_language(keep_region=self._keep_region()),
                self.settings.context,
                self.settings.endpointing_ms,
            )
            if effective != current:
                raise _ClientError(
                    "Audio format, transcription language, prompt and turn detection "
                    "cannot change after audio has been appended.",
                    code="session_update_after_audio",
                )
            self.settings = settings
            return
        processor = self._build_processor(settings)
        old, self.processor, self.settings = self.processor, processor, settings
        if old is not None:
            await old.cleanup()

    def _build_processor(self, settings: _Settings) -> Any:
        from whisperlivekit.audio_processor import AudioProcessor

        try:
            return AudioProcessor(
                transcription_engine=self.engine,
                language=settings.session_language(keep_region=self._keep_region()),
                mode="full",
                stream_event_queue=self.event_queue,
                pcm_input=True,
                context=settings.context,
            )
        except ValueError as exc:
            raise _ClientError(str(exc), param="transcription") from exc

    async def update_session(self, session: Any, *, beta: bool) -> None:
        if not isinstance(session, dict):
            raise _ClientError("session must be an object.", param="session")
        settings = self.settings
        if beta:
            if "input_audio_format" in session:
                audio_format = session["input_audio_format"]
                if audio_format not in {"pcm16", "g711_ulaw", "g711_alaw"}:
                    raise _ClientError(
                        "input_audio_format must be pcm16, g711_ulaw or g711_alaw.",
                        param="session.input_audio_format",
                    )
                settings = replace(settings, audio_format=audio_format)
            if "input_audio_transcription" in session:
                settings = replace(settings, transcription=_parse_transcription(
                    session["input_audio_transcription"], "session.input_audio_transcription"
                ))
            if "turn_detection" in session:
                settings = replace(settings, turn_detection=_parse_turn_detection(
                    session["turn_detection"], "session.turn_detection"
                ))
        else:
            conversation = self._conversation_for(session)
            audio = session.get("audio") or {}
            audio_input = audio.get("input") if isinstance(audio, dict) else None
            if not isinstance(audio_input, dict):
                audio_input = {}
            if "format" in audio_input:
                audio_format = audio_input["format"] or {}
                kind = audio_format.get("type") if isinstance(audio_format, dict) else None
                if kind not in _GA_FORMATS:
                    raise _ClientError(
                        "audio.input.format.type must be audio/pcm, audio/pcmu or audio/pcma.",
                        param="session.audio.input.format.type",
                    )
                if kind == "audio/pcm" and audio_format.get("rate", 24000) != 24000:
                    raise _ClientError(
                        "audio/pcm input must be 24000 Hz.",
                        param="session.audio.input.format.rate",
                    )
                settings = replace(settings, audio_format=_GA_FORMATS[kind])
            if "transcription" in audio_input:
                settings = replace(settings, transcription=_parse_transcription(
                    audio_input["transcription"], "session.audio.input.transcription"
                ))
            if "turn_detection" in audio_input:
                settings = replace(settings, turn_detection=_parse_turn_detection(
                    audio_input["turn_detection"], "session.audio.input.turn_detection"
                ))
            if conversation is not None:
                await self._update_conversation(conversation, session, settings)
                return
        await self._apply(settings)
        await self.send_session("updated")

    def _conversation_for(self, session: dict) -> Optional[Conversation]:
        """The conversation that a ``session.update`` configures, or None to only transcribe."""
        current = "transcription" if self.conversation is None else "realtime"
        kind = session.get("type", current)
        if kind not in ("transcription", "realtime"):
            raise _ClientError('session.type must be "transcription" or "realtime".', param="session.type")
        if kind == "transcription" and self.conversation is None:
            return None
        if kind != current and (self.conversation is not None or self.adapter is not None):
            raise _ClientError(
                "session.type cannot change once the session has started.", param="session.type"
            )
        if self.conversation is not None:
            return self.conversation
        if self.beta:
            raise _ClientError(
                "Conversations use the GA protocol; connect without the OpenAI-Beta header.",
                param="session.type",
            )
        if not getattr(self.config, "llm_model", None):
            raise _ClientError(
                "This server has no language model to answer with: start WhisperLiveKit with "
                '--llm-model, or set session.type to "transcription".',
                param="session.type",
            )
        if not origin_allowed(self.websocket, self.config):
            raise _ClientError(
                "Pages of this origin may not use the language model; add it to --cors-origins.",
                code="origin_not_allowed",
                param="session.type",
            )
        return Conversation(self.send, self.config)

    async def _update_conversation(
        self, conversation: Conversation, session: dict, settings: _Settings
    ) -> None:
        check_text_only(session, "session")
        instructions, max_output_tokens = conversation.instructions, conversation.max_output_tokens
        if session.get("instructions") is not None:
            instructions = parse_instructions(session["instructions"], "session")
        if "max_output_tokens" in session:
            max_output_tokens = parse_max_output_tokens(session["max_output_tokens"], "session")
        turn_detection = settings.turn_detection
        if turn_detection is not None:
            turn_detection = {"create_response": True, "interrupt_response": True, **turn_detection}
            for name in ("create_response", "interrupt_response"):
                if not isinstance(turn_detection[name], bool):
                    raise _ClientError(
                        f"{name} must be a boolean.", param=f"session.audio.input.turn_detection.{name}"
                    )
            conversation_flags = (turn_detection["create_response"], turn_detection["interrupt_response"])
            settings = replace(settings, turn_detection=turn_detection)
        else:
            conversation_flags = (False, False)
        await self._apply(settings)
        conversation.instructions = instructions
        conversation.max_output_tokens = max_output_tokens
        conversation.answers_turns, conversation.interruptible = conversation_flags
        self.conversation = conversation
        await self.send_session("updated")

    async def update_vllm_session(self, event: dict) -> None:
        if not self.vllm and self.adapter is None:
            # These clients send 16 kHz audio even after a refused update.
            self.settings = _Settings(audio_format="pcm16_16k")
        self.vllm = True
        transcription = _parse_transcription(
            {name: event.get(name) for name in ("model", "language", "prompt")}, "session"
        )
        await self._apply(_Settings(audio_format="pcm16_16k", transcription=transcription))

    async def _start(self) -> None:
        if self.adapter is not None:
            return
        if self.processor is None:
            self.processor = self._build_processor(self.settings)
        settings = self.settings
        self.adapter = RealtimeTranscriptAdapter(
            self.send,
            DeepgramOptions(
                language=None,
                interim_results=False,
                vad_events=settings.turn_detection is not None,
                endpointing_ms=settings.endpointing_ms,
                utterance_end_ms=None,
            ),
            self.config,
            dialect="vllm" if self.vllm else "beta" if self.beta else "ga",
            # Segment text is the plain concatenation of token text, so a backend
            # with an empty separator puts the word boundaries on its tokens.
            tokens_carry_spacing=getattr(self.processor, "sep", None) == "",
            conversation=self.conversation,
        )
        self.convert = _converter(settings.audio_format)
        results = await self.processor.create_tasks()
        for coroutine in (self._consume_results(results), self._consume_events()):
            self.tasks.add(asyncio.create_task(coroutine))

    async def _consume_results(self, results: Any) -> None:
        try:
            async for response in results:
                if getattr(response, "error", "") or getattr(response, "status", "") == "error":
                    await self.failures.put(getattr(response, "error", "") or "Transcription failed.")
                    return
                await self.event_queue.put(response)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Realtime transcription result stream failed")
            await self.failures.put("Transcription result stream failed.")

    async def _consume_events(self) -> None:
        try:
            while True:
                event = await self.event_queue.get()
                if isinstance(event, _StreamFailure):
                    await self.failures.put(event.description)
                    return
                if isinstance(event, AudioStreamEvent):
                    await self.adapter.process_stream_event(event)
                elif isinstance(event, _FinalizeTimeout):
                    await self.adapter.expire_finalize(event.ref)
                else:
                    await self.adapter.process_update(event)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Realtime ordered event consumer failed")
            await self.failures.put("Transcription event stream failed.")

    async def _flush(self, ref: int, *, turn_over: bool = False) -> None:
        if await self.processor.request_flush(ref=ref, turn_over=turn_over):
            async def expire_later() -> None:
                await asyncio.sleep(
                    _FINALIZE_TIMEOUT_S if self.conversation is None else _CONVERSATION_FLUSH_TIMEOUT_S
                )
                await self.event_queue.put(_FinalizeTimeout(ref))

            timer = asyncio.create_task(expire_later())
            self.tasks.add(timer)
            timer.add_done_callback(self.tasks.discard)
        else:
            await self.event_queue.put(_FinalizeTimeout(ref))

    async def append(self, event: dict) -> None:
        audio = event.get("audio")
        if not isinstance(audio, str):
            raise _ClientError("audio must be a base64 string.", param="audio")
        try:
            data = base64.b64decode(audio, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise _ClientError("audio is not valid base64.", param="audio") from exc
        await self._start()
        pcm = self.convert(data) if self.convert else data
        if pcm:
            self.appended_seconds += len(pcm) / _BYTES_PER_SECOND
            await self.processor.process_audio(pcm)
            if self.adapter.wants_flush:
                self.adapter.wants_flush = False
                # The request comes from a late decode: someone may be speaking again.
                if self.processor.current_silence:
                    await self.processor.request_flush()

    async def commit(self) -> None:
        if self.adapter is None or self.appended_seconds <= self.adapter.buffer_start:
            raise _ClientError(
                "Error committing input audio buffer: the buffer is empty.",
                code="input_audio_buffer_commit_empty",
            )
        # Push-to-talk, or the end of a recording. Without a conversation, a client may
        # also commit at regular intervals, in the middle of a sentence.
        await self._flush(
            await self.adapter.commit(self.appended_seconds), turn_over=self.conversation is not None
        )

    async def clear(self) -> None:
        if self.adapter is not None and (
            self.adapter.has_open_item() or self.appended_seconds > self.adapter.buffer_start
        ):
            await self._flush(await self.adapter.commit(self.appended_seconds, discard=True))
        await self.send("input_audio_buffer.cleared")

    async def handle_client_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "input_audio_buffer.append":
            await self.append(event)
        elif kind == "session.update" and "session" not in event and "model" in event:
            await self.update_vllm_session(event)
        elif kind == "session.update":
            await self.update_session(event.get("session"), beta=False)
        elif kind == "transcription_session.update":
            self.beta = True
            await self.update_session(event.get("session"), beta=True)
        elif kind == "input_audio_buffer.commit":
            # vLLM clients commit once to start and again with final=true to finish.
            if not self.vllm or event.get("final"):
                await self.commit()
        elif kind == "input_audio_buffer.clear":
            await self.clear()
        elif kind in _CONVERSATION_EVENTS and self.conversation is not None:
            await self.conversation.handle(event)
        elif kind in _CONVERSATION_EVENTS and getattr(self.config, "llm_model", None):
            raise _ClientError(
                f'{kind} needs a conversation: send session.update with session.type "realtime" first.',
                code="unsupported_event",
                param="type",
            )
        elif isinstance(kind, str) and kind:
            raise _ClientError(
                f"WhisperLiveKit realtime sessions only transcribe audio; {kind} is not supported.",
                code="unsupported_event",
                param="type",
            )
        else:
            raise _ClientError("Client events must be JSON objects with a type.", code="invalid_event")

    async def run(self) -> None:
        idle_timeout = float(getattr(self.config, "session_idle_timeout", 60.0) or 0) or None
        try:
            await self.websocket.accept()
            logger.info("OpenAI Realtime-compatible WebSocket opened")
            await self.send_session("created")
            while True:
                receive_task = asyncio.create_task(self.websocket.receive())
                failure_task = asyncio.create_task(self.failures.get())
                done, pending = await asyncio.wait(
                    (receive_task, failure_task),
                    timeout=idle_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if failure_task in done:
                    await self.send_error(failure_task.result(), code="transcription_failed", error_type="server_error")
                    await self.websocket.close(code=1011, reason="transcription failed")
                    return
                if not done:
                    if self.conversation is not None and self.conversation.active:
                        continue
                    await self.send_error(
                        "No client event was received before the session idle timeout.",
                        code="session_idle_timeout",
                    )
                    await self.websocket.close(code=1001, reason="session idle timeout")
                    return
                message = receive_task.result()
                if message.get("type") == "websocket.disconnect":
                    return
                text = message.get("text")
                if text is None:
                    await self.send_error(
                        "Send audio as base64 in input_audio_buffer.append events, not binary frames.",
                        code="invalid_event",
                    )
                    continue
                try:
                    event = json.loads(text)
                except json.JSONDecodeError:
                    await self.send_error("Client events must be valid JSON.", code="invalid_json")
                    continue
                if not isinstance(event, dict):
                    await self.send_error("Client events must be JSON objects.", code="invalid_event")
                    continue
                try:
                    await self.handle_client_event(event)
                except _ClientError as exc:
                    client_event_id = event.get("event_id")
                    await self.send_error(
                        str(exc),
                        code=exc.code,
                        param=exc.param,
                        client_event_id=client_event_id if isinstance(client_event_id, str) else None,
                    )
        except WebSocketDisconnect:
            logger.info("OpenAI Realtime-compatible WebSocket disconnected")
        except Exception:
            logger.exception("OpenAI Realtime-compatible WebSocket failed")
            with suppress(Exception):
                await self.send_error(
                    getattr(self.processor, "overload_error", None) or "Internal transcription error.",
                    code="server_error",
                    error_type="server_error",
                )
            with suppress(Exception):
                await self.websocket.close(code=1011, reason="internal error")
        finally:
            for task in list(self.tasks):
                task.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)
            if self.conversation is not None:
                await self.conversation.close()
            if self.processor is not None:
                await self.processor.cleanup()
            logger.info("OpenAI Realtime-compatible WebSocket cleaned up")
