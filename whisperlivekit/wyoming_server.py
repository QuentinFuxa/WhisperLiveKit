"""Wyoming speech-to-text service for Home Assistant and other Wyoming clients.

A Wyoming event is a JSON header line, optionally followed by extra JSON data
(``data_length``) and a binary payload (``payload_length``). Each connection
transcribes one utterance (``audio-start``, ``audio-chunk``..., ``audio-stop``)
with its own ``AudioProcessor`` on the shared ``TranscriptionEngine``, streams
``transcript-chunk`` events with the transcript so far, then answers with
``transcript`` and ``transcript-stop`` and closes, like wyoming-faster-whisper.
"""

import asyncio
import json
import logging
import math
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Optional
from urllib.parse import urlparse

import numpy as np

from whisperlivekit.asr_capabilities import declared_capabilities
from whisperlivekit.processing_queue import PipelineClosed, PipelineOverloaded
from whisperlivekit.timed_objects import join_buffers, join_texts

logger = logging.getLogger(__name__)

# Wyoming release whose event semantics this server follows: transcript-chunk
# carries the whole transcript so far (changed in 1.11.0).
PROTOCOL_VERSION = "1.12.0"

_TARGET_RATE = 16000
_MAX_HEADER_BYTES = 64 * 1024
_MAX_DATA_BYTES = 1024 * 1024
_MAX_PAYLOAD_BYTES = 8 * 1024 * 1024
_MIN_RATE = 8000
_MAX_RATE = 192000
_MAX_CHANNELS = 16
_WHISPER_BACKENDS = frozenset({"auto", "whisper", "faster-whisper", "mlx-whisper", "openai-api"})
_ATTRIBUTION = {"name": "WhisperLiveKit", "url": "https://github.com/QuentinFuxa/WhisperLiveKit"}


class WyomingProtocolError(Exception):
    """The peer sent bytes that do not form a Wyoming event."""


def parse_wyoming_uri(uri: str) -> tuple[str, int]:
    """Return (host, port) for a ``tcp://HOST:PORT`` URI."""
    parsed = urlparse(uri)
    try:
        port = parsed.port
    except ValueError:
        port = None
    if parsed.scheme != "tcp" or not parsed.hostname or port is None:
        raise ValueError(f"Wyoming URI must look like tcp://HOST:PORT, got {uri!r}.")
    return parsed.hostname, port


def _length(header: dict, name: str, limit: int) -> int:
    value = header.get(name)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= limit:
        raise WyomingProtocolError(f"{name} must be an integer between 0 and {limit}.")
    return value


async def read_event(reader: asyncio.StreamReader) -> Optional[tuple[str, dict, bytes]]:
    """Read one event as (type, data, payload), or None when the peer closed."""
    try:
        line = await reader.readuntil(b"\n")
    except asyncio.IncompleteReadError as exc:
        if exc.partial.strip():
            raise WyomingProtocolError("Connection closed inside an event header.") from exc
        return None
    except asyncio.LimitOverrunError as exc:
        raise WyomingProtocolError("Event header is too long.") from exc
    try:
        header = json.loads(line)
    except ValueError as exc:
        raise WyomingProtocolError("Event header is not valid JSON.") from exc
    if not isinstance(header, dict) or not isinstance(header.get("type"), str):
        raise WyomingProtocolError("Event header must be a JSON object with a string type.")
    data = header.get("data") or {}
    if not isinstance(data, dict):
        raise WyomingProtocolError("Event data must be a JSON object.")
    data_length = _length(header, "data_length", _MAX_DATA_BYTES)
    payload_length = _length(header, "payload_length", _MAX_PAYLOAD_BYTES)
    try:
        if data_length:
            try:
                extra = json.loads(await reader.readexactly(data_length))
            except ValueError as exc:
                raise WyomingProtocolError("Event data is not valid JSON.") from exc
            if not isinstance(extra, dict):
                raise WyomingProtocolError("Event data must be a JSON object.")
            data = {**data, **extra}
        payload = await reader.readexactly(payload_length) if payload_length else b""
    except asyncio.IncompleteReadError:
        return None
    return header["type"], data, payload


async def write_event(
    writer: asyncio.StreamWriter,
    event_type: str,
    data: Optional[dict] = None,
    payload: bytes = b"",
) -> None:
    header: dict[str, Any] = {"type": event_type, "version": PROTOCOL_VERSION}
    data_bytes = b""
    if data:
        data_bytes = json.dumps(data, ensure_ascii=False).encode("utf-8")
        header["data_length"] = len(data_bytes)
    if payload:
        header["payload_length"] = len(payload)
    line = json.dumps(header, ensure_ascii=False).encode("utf-8") + b"\n"
    # One write call keeps events from concurrent tasks from interleaving.
    writer.write(line + data_bytes + payload)
    await writer.drain()


class _Resampler:
    """Stateful band-limited (Kaiser-windowed sinc) resampler for mono float audio."""

    _ZERO_CROSSINGS = 16
    _ROLLOFF = 0.94
    _BETA = 8.6
    _MAX_TABLE_PHASES = 2048

    def __init__(self, in_rate: int, out_rate: int):
        common = math.gcd(in_rate, out_rate)
        self.up = out_rate // common
        self.down = in_rate // common
        self.cutoff = self._ROLLOFF * min(1.0, out_rate / in_rate)
        self.half = math.ceil(self._ZERO_CROSSINGS / self.cutoff)
        self.offsets = np.arange(-self.half + 1, self.half + 1)
        # Left zero padding: the first outputs see silence before the stream.
        self.buffer = np.zeros(self.half)
        self.buffer_start = -self.half
        self.next_output = 0
        self.total_input = 0
        self.table = None
        if self.up <= self._MAX_TABLE_PHASES:
            phases = np.arange(self.up)[:, None] / self.up
            self.table = self._weights(phases - self.offsets[None, :])

    def _weights(self, distance: np.ndarray) -> np.ndarray:
        window = np.i0(self._BETA * np.sqrt(np.clip(1.0 - (distance / self.half) ** 2, 0.0, 1.0)))
        return self.cutoff * np.sinc(self.cutoff * distance) * window / np.i0(self._BETA)

    def process(self, samples: np.ndarray, final: bool = False) -> np.ndarray:
        self.buffer = np.concatenate([self.buffer, samples])
        self.total_input += len(samples)
        available = self.buffer_start + len(self.buffer)
        stop = -(-((available - self.half) * self.up) // self.down)
        if final:
            self.buffer = np.concatenate([self.buffer, np.zeros(self.half)])
            stop = -(-(self.total_input * self.up) // self.down)
        if stop <= self.next_output:
            return np.zeros(0)
        outputs = np.arange(self.next_output, stop, dtype=np.int64) * self.down
        base = outputs // self.up
        phase = outputs % self.up
        index = (base - self.buffer_start)[:, None] + self.offsets[None, :]
        if self.table is not None:
            weights = self.table[phase]
        else:
            weights = self._weights((phase / self.up)[:, None] - self.offsets[None, :])
        result = (self.buffer[index] * weights).sum(axis=1)
        self.next_output = stop
        keep_from = (stop * self.down) // self.up - self.half + 1 - self.buffer_start
        if keep_from > 0:
            self.buffer = self.buffer[keep_from:]
            self.buffer_start += keep_from
        return result


class PcmConverter:
    """Convert interleaved little-endian PCM to 16 kHz mono s16le, across chunks."""

    def __init__(self, rate: Any, width: Any, channels: Any):
        for name, value in (("rate", rate), ("width", width), ("channels", channels)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"Audio {name} must be an integer.")
        if not _MIN_RATE <= rate <= _MAX_RATE:
            raise ValueError(f"Audio rate {rate} Hz is not supported ({_MIN_RATE}-{_MAX_RATE} Hz).")
        if width not in (1, 2, 3, 4):
            raise ValueError(f"Audio width {width} is not supported (1-4 bytes per sample).")
        if not 1 <= channels <= _MAX_CHANNELS:
            raise ValueError(f"Audio channels {channels} is not supported (1-{_MAX_CHANNELS}).")
        self.format = (rate, width, channels)
        self._frame_bytes = width * channels
        self._pending = b""
        self._resampler = _Resampler(rate, _TARGET_RATE) if rate != _TARGET_RATE else None

    @classmethod
    def from_event_data(cls, data: dict) -> "PcmConverter":
        return cls(data.get("rate"), data.get("width"), data.get("channels"))

    def _decode(self, frames: bytes) -> np.ndarray:
        width = self.format[1]
        if width == 1:
            samples = (np.frombuffer(frames, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        elif width == 2:
            samples = np.frombuffer(frames, dtype="<i2") / 32768.0
        elif width == 3:
            raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            packed = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
            samples = ((packed << 8) >> 8) / 8388608.0
        else:
            samples = np.frombuffer(frames, dtype="<i4") / 2147483648.0
        channels = self.format[2]
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return samples

    @staticmethod
    def _encode(samples: np.ndarray) -> bytes:
        return np.clip(np.rint(samples * 32768.0), -32768, 32767).astype("<i2").tobytes()

    def convert(self, audio: bytes) -> bytes:
        if self.format == (_TARGET_RATE, 2, 1) and not self._pending and len(audio) % 2 == 0:
            return audio
        audio = self._pending + audio
        usable = len(audio) - len(audio) % self._frame_bytes
        self._pending = audio[usable:]
        if not usable:
            return b""
        samples = self._decode(audio[:usable])
        if self._resampler is not None:
            samples = self._resampler.process(samples)
        return self._encode(samples)

    def flush(self) -> bytes:
        """Return the resampler tail; a trailing partial frame is dropped."""
        self._pending = b""
        if self._resampler is None:
            return b""
        return self._encode(self._resampler.process(np.zeros(0), final=True))


def supported_languages(config: Any) -> list[str]:
    """Languages advertised in ``info`` and accepted by ``transcribe``."""
    backend = getattr(config, "backend", "auto")
    lan = getattr(config, "lan", "auto") or "auto"
    if backend == "cohere":
        from whisperlivekit.config import COHERE_LANGUAGES
        return sorted(COHERE_LANGUAGES)
    if backend == "funasr":
        from whisperlivekit.config import FUNASR_LANGUAGES
        return sorted(FUNASR_LANGUAGES - {"auto"})
    if backend == "nemotron-onnx":
        from whisperlivekit.asr_onnx import PROMPTS
        return sorted({name.split("-")[0] for name in PROMPTS})
    if backend == "canary":
        from whisperlivekit.canary_backend import CANARY_LANGS
        return sorted(CANARY_LANGS)
    if backend in _WHISPER_BACKENDS and str(getattr(config, "model_size", "")).endswith(".en"):
        return ["en"]
    if backend not in _WHISPER_BACKENDS and lan != "auto":
        return [lan]
    from whisperlivekit.whisper.tokenizer import LANGUAGES
    return sorted(LANGUAGES)


def session_language(raw: Any, languages: list[str], *, keep_region: bool) -> Optional[str]:
    """Map a ``transcribe`` language to the AudioProcessor language, or raise ValueError."""
    if raw is None or not str(raw).strip():
        return None
    value = str(raw).strip().replace("_", "-")
    if value.lower() == "auto":
        return "auto"
    primary = value.split("-", 1)[0].lower()
    supported = {language.replace("_", "-").lower() for language in languages}
    if primary not in supported and value.lower() not in supported:
        raise ValueError(f"Language {raw!r} is not supported by this server.")
    return value if keep_region and "-" in value else primary


def build_info(config: Any, languages: list[str]) -> dict:
    """Data of the ``info`` event: one ASR program with one model."""
    try:
        wlk_version = version("whisperlivekit")
    except PackageNotFoundError:
        wlk_version = None
    backend = getattr(config, "backend", "auto")
    model = str(getattr(config, "model_size", "") or backend)
    return {
        "asr": [{
            "name": "whisperlivekit",
            "description": "WhisperLiveKit streaming speech-to-text",
            "attribution": _ATTRIBUTION,
            "installed": True,
            "version": wlk_version,
            "supports_transcript_streaming": True,
            "requires_external_vad": True,
            "models": [{
                "name": model,
                "description": f"{model} ({backend} backend)",
                "attribution": _ATTRIBUTION,
                "installed": True,
                "version": wlk_version,
                "languages": languages,
            }],
        }],
    }


def _transcript_text(front_data: Any, sep: str = " ") -> tuple[str, Optional[str]]:
    """Whole transcript of a snapshot, including text still held in a buffer.

    ``sep`` is the separator of the backend's tokens (``AudioProcessor.sep``).
    """
    parts = []
    language = None
    for line in getattr(front_data, "lines", None) or []:
        if getattr(line, "speaker", None) == -2 or not getattr(line, "text", None):
            continue
        parts.append(line.text)
        language = language or getattr(line, "detected_language", None)
    # Words after the last audio the diarization covered, then the unstable hypothesis.
    parts.append(join_buffers(
        getattr(front_data, "buffer_diarization", "") or "",
        getattr(front_data, "buffer_transcription", "") or "",
        sep,
    ))
    return join_texts(parts), language


class _Connection:
    """One Wyoming client connection; at most one utterance."""

    def __init__(self, server: "WyomingServer", reader, writer):
        self.server = server
        self.reader = reader
        self.writer = writer
        self.language: Optional[str] = None
        self.processor = None
        self.results_task: Optional[asyncio.Task] = None
        self.converter: Optional[PcmConverter] = None
        self.samples = 0
        self.text = ""
        self.detected_language: Optional[str] = None
        self.failure: Optional[str] = None

    async def write(self, event_type: str, data: Optional[dict] = None) -> None:
        await write_event(self.writer, event_type, data)

    async def error(self, text: str, code: str) -> None:
        logger.warning("Wyoming request failed (%s): %s", code, text)
        with suppress(ConnectionError, RuntimeError):
            await self.write("error", {"text": text, "code": code})

    async def run(self) -> None:
        idle_timeout = float(getattr(self.server.config, "session_idle_timeout", 0) or 0) or None
        try:
            while True:
                async with asyncio.timeout(idle_timeout):
                    event = await read_event(self.reader)
                if event is None or not await self.handle(*event):
                    return
        except WyomingProtocolError as exc:
            await self.error(str(exc), "protocol-error")
        except TimeoutError:
            logger.info("Closing idle Wyoming connection")
        except ConnectionError:
            logger.info("Wyoming client disconnected")
        finally:
            if self.results_task is not None:
                self.results_task.cancel()
                await asyncio.gather(self.results_task, return_exceptions=True)
            if self.processor is not None:
                await self.processor.cleanup()

    async def handle(self, event_type: str, data: dict, payload: bytes) -> bool:
        """Handle one event; False closes the connection."""
        if event_type == "describe":
            await self.write("info", self.server.info)
        elif event_type == "ping":
            await self.write("pong", {"text": data.get("text")})
        elif event_type == "transcribe":
            if self.processor is not None:
                return True
            try:
                self.language = session_language(
                    data.get("language"),
                    self.server.languages,
                    keep_region=self.server.keep_region,
                )
            except ValueError as exc:
                await self.error(str(exc), "unsupported-language")
                return False
        elif event_type == "audio-start":
            if self.processor is None:
                return await self.start(data)
        elif event_type == "audio-chunk":
            if self.processor is None and not await self.start(data):
                return False
            return await self.feed(data, payload)
        elif event_type == "audio-stop":
            await self.finish()
            return False
        return True

    async def start(self, data: dict) -> bool:
        from whisperlivekit.audio_processor import AudioProcessor

        try:
            self.converter = PcmConverter.from_event_data(data)
        except ValueError as exc:
            await self.error(str(exc), "unsupported-audio")
            return False
        try:
            self.processor = AudioProcessor(
                transcription_engine=self.server.engine,
                language=self.language,
                pcm_input=True,
            )
        except ValueError as exc:
            await self.error(str(exc), "invalid-session")
            return False
        results = await self.processor.create_tasks()
        language = self._language()
        await self.write("transcript-start", {"language": language} if language else None)
        self.results_task = asyncio.create_task(self.consume(results))
        return True

    def _language(self) -> Optional[str]:
        if self.language and self.language != "auto":
            return self.language
        if self.detected_language:
            return self.detected_language
        lan = getattr(self.server.config, "lan", "auto")
        return lan if self.language is None and lan and lan != "auto" else None

    async def consume(self, results) -> None:
        try:
            async for front_data in results:
                if getattr(front_data, "status", "") == "error" or getattr(front_data, "error", ""):
                    self.failure = getattr(front_data, "error", "") or "Transcription failed."
                    return
                text, language = _transcript_text(front_data, getattr(self.processor, "sep", " "))
                self.detected_language = language or self.detected_language
                if text and text != self.text:
                    self.text = text
                    await self.write("transcript-chunk", {"text": text})
        except asyncio.CancelledError:
            raise
        except ConnectionError:
            self.failure = "Client disconnected."
        except Exception:
            logger.exception("Wyoming transcription result stream failed")
            self.failure = "Transcription result stream failed."

    async def _process(self, pcm: bytes) -> bool:
        if not pcm:
            return True
        try:
            await self.processor.process_audio(pcm)
        except (PipelineClosed, PipelineOverloaded) as exc:
            await self.error(getattr(self.processor, "overload_error", None) or str(exc), "transcription-failed")
            return False
        self.samples += len(pcm) // 2
        return True

    async def feed(self, data: dict, payload: bytes) -> bool:
        if self.results_task.done():
            await self.error(self.failure or "Transcription stopped.", "transcription-failed")
            return False
        chunk_format = (data.get("rate"), data.get("width"), data.get("channels"))
        if chunk_format != self.converter.format:
            try:
                converter = PcmConverter.from_event_data(data)
            except ValueError as exc:
                await self.error(str(exc), "unsupported-audio")
                return False
            if not await self._process(self.converter.flush()):
                return False
            self.converter = converter
        return await self._process(self.converter.convert(payload))

    async def finish(self) -> None:
        if self.processor is None:
            await self.write("transcript", {"text": ""})
            return
        if not await self._process(self.converter.flush()):
            return
        try:
            await self.processor.process_audio(b"")
        except (PipelineClosed, PipelineOverloaded) as exc:
            await self.error(getattr(self.processor, "overload_error", None) or str(exc), "transcription-failed")
            return
        try:
            async with asyncio.timeout(max(30.0, 2.5 * self.samples / _TARGET_RATE)):
                await self.results_task
        except TimeoutError:
            self.failure = "Transcription did not finish in time."
        if self.failure:
            await self.error(self.failure, "transcription-failed")
            return
        transcript = {"text": self.text}
        language = self._language()
        if language:
            transcript["language"] = language
        logger.info("Wyoming transcript: %s", self.text)
        await self.write("transcript", transcript)
        await self.write("transcript-stop")


class WyomingServer:
    """Wyoming TCP listener sharing one TranscriptionEngine."""

    def __init__(self, engine: Any, config: Any):
        self.engine = engine
        self.config = config
        self.languages = supported_languages(config)
        self.keep_region = declared_capabilities(
            getattr(config, "backend", ""), getattr(config, "asr_model", "")
        ).resolves_language_region
        self.info = build_info(config, self.languages)
        self.max_connections = int(getattr(config, "max_concurrent_sessions", 64))
        self.connections: set[asyncio.Task] = set()
        self._server = None

    async def start(self, uri: str) -> int:
        """Start listening and return the bound port."""
        host, port = parse_wyoming_uri(uri)
        self._server = await asyncio.start_server(self._client, host, port, limit=_MAX_HEADER_BYTES)
        logger.info("Wyoming speech-to-text listening on %s", uri)
        if host not in ("localhost", "127.0.0.1", "::1"):
            logger.warning("Wyoming has no authentication: anyone who can reach %s can use it.", uri)
        return self._server.sockets[0].getsockname()[1]

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        try:
            if len(self.connections) >= self.max_connections:
                logger.warning("Wyoming connection rejected: maximum concurrent sessions reached")
                with suppress(ConnectionError):
                    await write_event(
                        writer, "error", {"text": "Maximum concurrent sessions reached.", "code": "busy"}
                    )
                return
            self.connections.add(task)
            await _Connection(self, reader, writer).run()
        except Exception:
            logger.exception("Wyoming connection failed")
        finally:
            self.connections.discard(task)
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    async def close(self) -> None:
        if self._server is None:
            return
        self._server.close()
        for task in list(self.connections):
            task.cancel()
        await asyncio.gather(*self.connections, return_exceptions=True)
        await self._server.wait_closed()
        self._server = None
