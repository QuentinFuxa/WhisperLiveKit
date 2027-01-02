"""Deepgram Flux compatibility: conversation turns for voice agents, on ``/v2/listen``.

Where ``/v1/listen`` sends transcripts and leaves the turns to the client, this protocol
sends turns. Words start a turn (``StartOfTurn``), so a cough does not interrupt the agent.
A pause that may end it announces the transcript early (``EagerEndOfTurn``), so the agent can
prepare its answer while the server makes sure. Then the turn is confirmed (``EndOfTurn``) or
goes on with other words (``TurnResumed``).
"""

import asyncio
import json
import logging
import uuid
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Any, Awaitable, Callable, Optional

from fastapi import WebSocket, WebSocketDisconnect

from whisperlivekit.asr_capabilities import declared_capabilities
from whisperlivekit.audio_formats import G711Upsampler, PcmTo16kResampler
from whisperlivekit.deepgram_compat import (
    _compose_transcript,
    _extract_update,
    _join_source_fragments,
    _normalize_language,
    _span_to_words,
)
from whisperlivekit.smart_turn import TurnDetector, end_of_turn_confidence
from whisperlivekit.timed_objects import AudioStreamEvent, FrontData

logger = logging.getLogger(__name__)

_ENGLISH_MODEL = "flux-general-en"
_MULTILINGUAL_MODEL = "flux-general-multi"
_PCM_RATES = (8000, 16000, 24000, 44100, 48000)
_UPDATE_SECONDS = 0.25
# A voice that brings no word for this long is a noise: a television, a crowd, a fan.
_WORDLESS_SECONDS = 5.0
_STREAM_DONE = object()


class _ClientError(Exception):
    """A request the session cannot honor."""


@dataclass(frozen=True)
class FluxOptions:
    """What one connection asked for."""

    model: str = ""
    language: Optional[str] = None
    language_hints: tuple[str, ...] = ()
    encoding: str = "linear16"
    sample_rate: int = 16000
    eot_threshold: float = 0.7
    eager_eot_threshold: Optional[float] = None
    eot_timeout_ms: int = 5000
    keyterms: tuple[str, ...] = ()

    @classmethod
    def from_query_params(cls, params: Any, *, keep_language_region: bool = False) -> "FluxOptions":
        """Read a Starlette ``QueryParams``, where keyterm and language_hint may repeat."""
        model = params.get("model") or ""
        hints = tuple(params.getlist("language_hint"))
        if model.startswith(_ENGLISH_MODEL):
            if hints:
                raise _ClientError(f"language_hint needs model={_MULTILINGUAL_MODEL}.")
            language: Optional[str] = "en"
        elif len(hints) == 1:
            try:
                language = _normalize_language(hints[0], keep_region=keep_language_region)
            except ValueError as exc:
                raise _ClientError(str(exc)) from exc
        else:
            language = "auto" if hints or model.startswith(_MULTILINGUAL_MODEL) else None

        encoding = params.get("encoding") or "linear16"
        rates = _PCM_RATES if encoding == "linear16" else (8000,)
        if encoding not in {"linear16", "mulaw", "alaw"}:
            raise _ClientError("encoding must be linear16, mulaw or alaw.")
        rate = params.get("sample_rate") or ""
        if rate not in map(str, rates):
            raise _ClientError(f"sample_rate must be {' or '.join(map(str, rates))} with encoding={encoding}.")
        return cls(
            model=model,
            language=language,
            language_hints=hints,
            encoding=encoding,
            sample_rate=int(rate),
            keyterms=tuple(params.getlist("keyterm")),
        ).with_thresholds({
            name: params[name]
            for name in ("eot_threshold", "eager_eot_threshold", "eot_timeout_ms")
            if name in params
        })

    def with_thresholds(self, values: Any) -> "FluxOptions":
        if not isinstance(values, dict):
            raise _ClientError("thresholds must be an object.")
        limits = {
            "eot_threshold": (float, 0.5, 1.0),
            "eager_eot_threshold": (float, 0.3, 0.9),
            "eot_timeout_ms": (int, 500, 60000),
        }
        changes: dict[str, Any] = {}
        for name, raw in values.items():
            if name not in limits:
                raise _ClientError(f"Unknown threshold: {name}.")
            if raw is None:
                continue
            kind, low, high = limits[name]
            try:
                changes[name] = value = kind(raw)
            except (TypeError, ValueError, OverflowError):
                value = None
            if value is None or not low <= value <= high:
                raise _ClientError(f"{name} must be between {low} and {high}.")
        options = replace(self, **changes)
        if options.eager_eot_threshold is not None and options.eager_eot_threshold > options.eot_threshold:
            raise _ClientError("eager_eot_threshold must not be above eot_threshold.")
        return options

    @property
    def multilingual(self) -> bool:
        return self.model.startswith(_MULTILINGUAL_MODEL)

    def thresholds(self) -> dict[str, Any]:
        values = {"eot_threshold": self.eot_threshold, "eot_timeout_ms": self.eot_timeout_ms}
        if self.eager_eot_threshold is not None:
            values["eager_eot_threshold"] = self.eager_eot_threshold
        return values

    def converter(self) -> Optional[Callable[[bytes], bytes]]:
        """The conversion of the client's audio to 16 kHz PCM, or None when it already is."""
        if self.encoding != "linear16":
            return G711Upsampler(self.encoding).convert
        return PcmTo16kResampler(self.sample_rate).convert if self.sample_rate != 16000 else None


@dataclass
class _Pause:
    start: float
    end: Optional[float] = None
    # How many words of the session come before the pause, once they are all transcribed.
    words: Optional[int] = None
    probability: Optional[float] = None


def _says_something(transcript: str) -> bool:
    return any(character.isalnum() for character in transcript)


class FluxAdapter:
    """Turns WLK snapshots and sample-clock events into Flux messages.

    One task drives it, in the order of the session's event queue.
    """

    def __init__(
        self,
        send: Callable[[dict[str, Any]], Awaitable[None]],
        options: FluxOptions,
        *,
        tokens_carry_spacing: bool = False,
    ) -> None:
        self._send_json = send
        self.options = options
        self.tokens_carry_spacing = tokens_carry_spacing
        self.request_id = str(uuid.uuid4())
        self._sequence_id = 0
        self.turn_index = 0

        self._words: list[dict[str, Any]] = []
        self._buffer = ""
        # Words that belong to finished turns.
        self._cursor = 0
        self._speaking = False
        # The transcript announced by EagerEndOfTurn, until the turn ends or goes on.
        self._eager: Optional[str] = None
        self._pauses: dict[float, _Pause] = {}

        self._audio_time = 0.0
        self._window_start = 0.0
        self._transcript = ""
        self._transcript_time = 0.0
        self._sent_time = 0.0

    async def send(self, message_type: str, **fields: Any) -> None:
        sequence_id = self._sequence_id
        self._sequence_id += 1
        await self._send_json({
            "type": message_type, "request_id": self.request_id, "sequence_id": sequence_id, **fields,
        })

    async def process_update(self, update: FrontData) -> None:
        words, self._buffer, _, _ = _extract_update(
            update, tokens_carry_spacing=self.tokens_carry_spacing
        )
        if words:
            self._forget_pruned(words)
            self._words = words
        await self._advance()

    def _forget_pruned(self, words: list[dict[str, Any]]) -> None:
        """With --retention-seconds the oldest words go away: count from the ones that stay."""
        pruned = 0
        while pruned < self._cursor and self._words[pruned]["start"] < words[0]["start"]:
            pruned += 1
        self._cursor -= pruned
        for pause in self._pauses.values():
            if pause.words is not None:
                pause.words -= pruned

    async def process_stream_event(self, event: AudioStreamEvent) -> None:
        self._audio_time = max(self._audio_time, event.timestamp)
        if event.kind == "silence_started":
            self._pauses[event.timestamp] = _Pause(start=event.timestamp)
        elif event.kind == "speech_started":
            for pause in self._pauses.values():
                if pause.end is None:
                    pause.end = event.timestamp
        elif event.timestamp in self._pauses:
            pause = self._pauses[event.timestamp]
            if event.kind == "silence_transcription_ready":
                pause.words = len(self._words)
            elif event.kind == "pause_judged":
                pause.probability = event.probability
        await self._advance()

    def stalled(self) -> bool:
        """A turn is open, and the VAD still hears something, but no word comes any more."""
        limit = max(self.options.eot_timeout_ms / 1000.0, _WORDLESS_SECONDS)
        return self._speaking and self._audio_time - self._transcript_time >= limit

    async def end_turn(self, trigger: str) -> None:
        """End the turn with the words transcribed so far, once the pending ones were flushed."""
        if trigger == "timeout" and not self.stalled():
            return
        self._transcript_time = self._audio_time
        words, transcript = self._open_turn(len(self._words))
        if self._speaking or _says_something(transcript):
            await self._send_end_of_turn(words, transcript, trigger)
        elif trigger == "manual":
            await self.send(
                "Warning", code="FORCE_END_TURN_NO_ACTIVE_TURN", description="No turn is in progress."
            )

    async def _advance(self) -> None:
        sequence_id = self._sequence_id
        words, transcript = self._open_turn()
        changed = transcript != self._transcript
        if changed:
            self._transcript, self._transcript_time = transcript, self._audio_time
        if self._eager is not None and transcript != self._eager:
            await self._send_resumed(words, transcript)
        for pause in list(self._pauses.values()):
            if not await self._settle(pause):
                break
            del self._pauses[pause.start]

        words, transcript = self._open_turn()
        if not self._speaking and _says_something(transcript):
            await self._send_turn("StartOfTurn", words, transcript)
            self._speaking = True
        elif self._sequence_id == sequence_id and (
            changed or self._audio_time - self._sent_time >= _UPDATE_SECONDS
        ):
            await self._send_turn("Update", words, transcript)

    async def _settle(self, pause: _Pause) -> bool:
        """Decide what a pause means for the turn. True once nothing more can come of it."""
        over = pause.end is not None
        if pause.words is None or (self._buffer.strip() and not over):
            return False
        if not over:
            # Nobody has spoken since, whatever the times of the words say.
            pause.words = len(self._words)
        words, transcript = self._open_turn(pause.words)
        spoken = _says_something(transcript)
        if not spoken and not self._speaking:
            return over
        confidence = self._confidence(pause)
        seconds = (pause.end if over else self._audio_time) - pause.start
        if confidence >= self.options.eot_threshold or seconds * 1000 >= self.options.eot_timeout_ms:
            trigger = "model" if confidence >= self.options.eot_threshold else "timeout"
            await self._send_end_of_turn(words, transcript, trigger, confidence)
            return True
        eager = self.options.eager_eot_threshold
        if spoken and not over and self._eager is None and eager is not None and confidence >= eager:
            await self._start_if_needed(words, transcript)
            await self._send_turn("EagerEndOfTurn", words, transcript, confidence)
            self._eager = transcript
        return over

    def _confidence(self, pause: Optional[_Pause]) -> float:
        if pause is None:
            return 0.0
        end = pause.end if pause.end is not None else self._audio_time
        return end_of_turn_confidence(end - pause.start, pause.probability)

    def _open_turn(self, until: Optional[int] = None) -> tuple[list[dict[str, Any]], str]:
        """Words and transcript of the turn, up to word ``until``, or with the provisional end."""
        words = self._words[self._cursor:until]
        transcript = _compose_transcript(words)
        if until is None and self._buffer.strip():
            transcript = _join_source_fragments([transcript, self._buffer])
            start = words[-1]["end"] if words else self._window_start
            words = words + _span_to_words(self._buffer, start, max(start, self._audio_time), 0)
        return words, transcript

    async def _start_if_needed(self, words: list[dict[str, Any]], transcript: str) -> None:
        if not self._speaking:
            await self._send_turn("StartOfTurn", words, transcript)
            self._speaking = True

    async def _send_resumed(self, words: list[dict[str, Any]], transcript: str) -> None:
        self._eager = None
        await self._send_turn("TurnResumed", words, transcript)

    async def _send_end_of_turn(
        self, words: list[dict[str, Any]], transcript: str, trigger: str, confidence: Optional[float] = None
    ) -> None:
        await self._start_if_needed(words, transcript)
        if self._eager is not None and transcript != self._eager:
            # An agent may answer the announced transcript without reading this one again.
            await self._send_resumed(words, transcript)
        await self._send_turn("EndOfTurn", words, transcript, confidence, trigger=trigger)
        self._cursor += len(words)
        self.turn_index += 1
        self._speaking = False
        self._eager = None
        self._window_start = self._audio_time

    async def _send_turn(
        self,
        event: str,
        words: list[dict[str, Any]],
        transcript: str,
        confidence: Optional[float] = None,
        **fields: Any,
    ) -> None:
        if confidence is None:
            pause = next(reversed(self._pauses.values()), None)
            confidence = self._confidence(pause if pause and pause.end is None else None)
        if self.options.multilingual:
            languages = Counter(word["_language"] for word in words if word.get("_language"))
            fields["languages"] = [language for language, _ in languages.most_common()]
            fields["languages_hinted"] = list(self.options.language_hints)
        self._sent_time = self._audio_time
        await self.send(
            "TurnInfo",
            event=event,
            turn_index=self.turn_index,
            audio_window_start=round(self._window_start, 3),
            audio_window_end=round(self._audio_time, 3),
            transcript=transcript,
            words=[
                {
                    "word": word["punctuated_word"],
                    "confidence": word["confidence"],
                    "start": word["start"],
                    "end": word["end"],
                }
                for word in words
            ],
            end_of_turn_confidence=round(confidence, 4),
            **fields,
        )


@dataclass(frozen=True)
class _Failure:
    description: str
    code: str = "INTERNAL_SERVER_ERROR"
    close_code: int = 1011


@dataclass(frozen=True)
class _Flushed:
    ref: Optional[int]


class _FluxSession:
    """One connection. A single task sends every message, so their order is the queue's."""

    def __init__(self, websocket: WebSocket, engine: Any, config: Any) -> None:
        self.websocket = websocket
        self.engine = engine
        self.config = config
        self.events: asyncio.Queue[Any] = asyncio.Queue()
        # Audio and flushes go in one at a time: both move the sample clock.
        self.input_lock = asyncio.Lock()
        # What asked for each flush in progress.
        self.flushes: dict[int, str] = {}
        self.last_flush = 0
        self.tasks: set[asyncio.Task] = set()
        self.processor: Any = None
        self.adapter = FluxAdapter(websocket.send_json, FluxOptions())

    async def run(self) -> None:
        await self.websocket.accept()
        try:
            try:
                ignored = self._prepare()
            except (_ClientError, ValueError) as exc:
                await self._fail("INVALID_REQUEST", str(exc), 4400)
                return
            results = await self.processor.create_tasks()
            await self.adapter.send("Connected")
            if ignored:
                await self.adapter.send("Warning", code="KEYTERMS_IGNORED", description=ignored)
            pump = self._spawn(self._pump(results))
            consumer = self._spawn(self._consume())
            receiver = self._spawn(self._receive(pump, consumer))
            await asyncio.wait((receiver, consumer), return_when=asyncio.FIRST_COMPLETED)
            if receiver.done() or consumer.result():
                await receiver
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("Flux-compatible WebSocket failed")
            description = getattr(self.processor, "overload_error", None) or "Internal transcription error."
            with suppress(Exception):
                await self._fail("INTERNAL_SERVER_ERROR", description, 1011)
        finally:
            for task in list(self.tasks):
                task.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)
            if self.processor is not None:
                await self.processor.cleanup()

    def _spawn(self, coroutine: Any) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def _fail(self, code: str, description: str, close_code: int) -> None:
        await self.adapter.send("Error", code=code, description=description)
        await self.websocket.close(code=close_code, reason=code)

    def _prepare(self) -> str:
        """Build the session from the query. Returns why the key terms are ignored, if they are."""
        from whisperlivekit.audio_processor import AudioProcessor

        if not getattr(self.config, "vac", True):
            raise _ClientError("Turns need the voice activity detection: start the server without --no-vac.")
        if getattr(self.config, "diarization", False):
            # The last words of a turn would wait for their speaker until somebody speaks again.
            raise _ClientError("Turns cannot wait for speaker labels: start the server without --diarization.")
        options = FluxOptions.from_query_params(
            self.websocket.query_params,
            keep_language_region=declared_capabilities(
                getattr(self.config, "backend", ""), getattr(self.config, "asr_model", "")
            ).resolves_language_region,
        )
        self.processor = AudioProcessor(
            transcription_engine=self.engine,
            language=options.language,
            mode="full",
            stream_event_queue=self.events,
            pcm_input=True,
        )
        if getattr(self.engine, "smart_turn", None) is not None:
            # The confidence of this session ends the turns, not the model's answer alone.
            self.processor.turn_detector = TurnDetector(
                self.engine.smart_turn, options.eot_timeout_ms / 1000.0, threshold=1.0
            )
        self.convert = options.converter()
        self.adapter.options = options
        # Segment text is the plain concatenation of token text, so a backend
        # with an empty separator puts the word boundaries on its tokens.
        self.adapter.tokens_carry_spacing = getattr(self.processor, "sep", None) == ""
        if options.keyterms:
            try:
                self.processor.set_vocabulary(list(options.keyterms))
            except ValueError as exc:
                self.adapter.options = replace(options, keyterms=())
                return str(exc)
        return ""

    async def _pump(self, results: Any) -> None:
        try:
            async for response in results:
                if getattr(response, "error", "") or getattr(response, "status", "") == "error":
                    await self.events.put(_Failure(getattr(response, "error", "") or "Transcription failed."))
                    return
                await self.events.put(response)
        except Exception:
            logger.exception("Flux transcription result stream failed")
            await self.events.put(_Failure("Transcription result stream failed."))

    async def _consume(self) -> bool:
        """Send until the stream is done. False when the session failed, once the client is told."""
        while True:
            event = await self.events.get()
            if event is _STREAM_DONE:
                for ref in list(self.flushes):
                    await self._end_flushed_turn(ref)
                return True
            if isinstance(event, _Failure):
                await self._fail(event.code, event.description, event.close_code)
                return False
            turn = self.adapter.turn_index
            if isinstance(event, _Flushed):
                await self._end_flushed_turn(event.ref)
            elif isinstance(event, dict):
                await self._control(event)
            elif not isinstance(event, AudioStreamEvent):
                await self.adapter.process_update(event)
            elif event.kind == "flush_complete":
                await self._end_flushed_turn(event.ref)
            else:
                await self.adapter.process_stream_event(event)
            detector = getattr(self.processor, "turn_detector", None)
            if detector is not None and self.adapter.turn_index != turn:
                detector.turn_ended()
            if self.adapter.stalled() and not self.flushes:
                await self._flush("timeout")

    async def _flush(self, trigger: str) -> None:
        """Have the pending words transcribed. The turn ends when they are."""
        self.last_flush = ref = self.last_flush + 1
        self.flushes[ref] = trigger
        async with self.input_lock:
            accepted = await self.processor.request_flush(ref=ref)
        if not accepted:
            await self.events.put(_Flushed(ref))

    async def _end_flushed_turn(self, ref: Optional[int]) -> None:
        trigger = self.flushes.pop(ref, None)
        if trigger is not None:
            await self.adapter.end_turn(trigger)

    async def _control(self, message: dict[str, Any]) -> None:
        if message.get("type") == "Configure":
            try:
                options = self._configured(message)
            except (_ClientError, ValueError) as exc:
                await self.adapter.send("ConfigureFailure", code="INVALID_CONFIGURE", description=str(exc))
                return
            self.adapter.options = options
            hints = {"language_hints": list(options.language_hints)} if options.multilingual else {}
            await self.adapter.send(
                "ConfigureSuccess",
                thresholds=options.thresholds(),
                keyterms=list(options.keyterms),
                **hints,
            )
        else:
            await self.adapter.send(
                "Warning", code="UNKNOWN_MESSAGE", description=f"Ignored a message of type {message.get('type')}."
            )

    def _configured(self, message: dict[str, Any]) -> FluxOptions:
        options = self.adapter.options
        if message.get("thresholds") is not None:
            options = options.with_thresholds(message["thresholds"])
        hints = message.get("language_hints")
        if hints is not None and hints != list(options.language_hints):
            raise _ClientError("The language cannot change during a session: open another one.")
        keyterms = message.get("keyterms")
        if keyterms is not None and keyterms != list(options.keyterms):
            self.processor.set_vocabulary(keyterms)
            options = replace(options, keyterms=tuple(keyterms))
        return options

    async def _receive(self, pump: asyncio.Task, consumer: asyncio.Task) -> None:
        idle = float(getattr(self.config, "session_idle_timeout", 60.0) or 0) or None
        while True:
            try:
                message = await asyncio.wait_for(self.websocket.receive(), idle)
            except asyncio.TimeoutError:
                await self.events.put(_Failure(
                    f"No audio was received for {idle:g} seconds.", "SESSION_IDLE_TIMEOUT", 1001
                ))
                await consumer
                return
            if message.get("type") == "websocket.disconnect":
                return
            if message.get("bytes"):
                audio = message["bytes"]
                pcm = self.convert(audio) if self.convert else audio
                if pcm:
                    async with self.input_lock:
                        await self.processor.process_audio(pcm)
                continue
            try:
                control = json.loads(message.get("text") or "")
            except json.JSONDecodeError:
                control = None
            if not isinstance(control, dict):
                control = {"type": "invalid JSON"}
            if control.get("type") == "CloseStream":
                # The protocol leaves an open turn open: its words come in a last Update.
                async with self.input_lock:
                    await self.processor.process_audio(b"")
                await pump
                await self.events.put(_STREAM_DONE)
                await consumer
                with suppress(RuntimeError):
                    await self.websocket.close(code=1000)
                return
            if control.get("type") == "ForceEndTurn":
                await self._flush("manual")
            else:
                await self.events.put(control)


async def handle_deepgram_flux_websocket(websocket: WebSocket, transcription_engine: Any, config: Any) -> None:
    """Handle one Flux-compatible WebSocket session."""
    await _FluxSession(websocket, transcription_engine, config).run()
