"""Model Context Protocol server: ``wlk mcp``.

Exposes file transcription, live listening and the model catalog as MCP tools
over stdio. One ``TranscriptionEngine`` is loaded on first use and shared by
every call; each transcription or listening session gets its own
``AudioProcessor``.

stdout carries the MCP protocol. Logging goes to stderr, and while the stdio
transport runs the SDK points file descriptor 1 at stderr so stray output from
libraries cannot corrupt the stream.
"""

import argparse
import asyncio
import json
import logging
import re
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Optional, Protocol, Sequence

from whisperlivekit.timed_objects import Segment, reported_language

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2
CHUNK_SECONDS = 0.5
FINISH_TIMEOUT = 120.0
FORMATS = ("text", "json", "srt", "vtt")
INSTALL_HINT = (
    "wlk mcp needs the MCP Python SDK (mcp>=2.3). Install it with:\n"
    "  pip install 'whisperlivekit[mcp]'      (add the listen extra for microphone input)\n"
    "  uv sync --extra mcp                    (from a source checkout)"
)


class ToolInputError(Exception):
    """A request the caller can fix; reported to the model as a tool error."""


# ---------------------------------------------------------------------------
# Path restriction
# ---------------------------------------------------------------------------

def resolve_allowed_dirs(dirs: Optional[Sequence[str]]) -> list[Path]:
    """Resolve the readable roots; the home directory when none are given."""
    roots = []
    for raw in dirs or [str(Path.home())]:
        root = Path(raw).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"--allow-dir {raw} is not a directory")
        roots.append(root)
    return roots


def resolve_allowed_path(path: str, allowed_dirs: Sequence[Path]) -> Path:
    """Return the real path of a regular file inside an allowed root.

    Symlinks are resolved before the check, so a link inside an allowed
    directory cannot point outside it.
    """
    requested = Path(path).expanduser()
    if not requested.is_absolute():
        raise ToolInputError(f"Use an absolute path (got {path!r}).")
    real = requested.resolve()
    if not any(real.is_relative_to(root) for root in allowed_dirs):
        roots = ", ".join(str(root) for root in allowed_dirs)
        raise ToolInputError(
            f"{path} is outside the directories this server may read ({roots}). "
            "Restart the server with --allow-dir to allow another directory."
        )
    if not real.is_file():
        raise ToolInputError(f"{path} does not exist or is not a regular file.")
    return real


# ---------------------------------------------------------------------------
# Committed transcript with an exactly-once cursor
# ---------------------------------------------------------------------------

def _last_word_start(text: str) -> int:
    """Index where the last whitespace-delimited word of ``text`` begins."""
    stripped = text.rstrip()
    for index in range(len(stripped) - 1, -1, -1):
        if stripped[index].isspace():
            return index
    return 0


def _span_times(line: Segment, start: int, end: int) -> tuple[float, float]:
    """Audio times of the characters ``[start, end)`` of ``line.text``."""
    tokens = getattr(line, "tokens", None)
    if tokens and "".join(token.text for token in tokens) == line.text:
        position = 0
        first = last = None
        for token in tokens:
            token_end = position + len(token.text)
            if token_end > start and position < end and token.text.strip():
                if first is None:
                    first = token.start
                last = token.end
            position = token_end
        if first is not None:
            return first, last
    return line.start or 0.0, line.end or 0.0


def _speaker(line: Segment) -> int:
    return 1 if line.speaker in (None, -1) else int(line.speaker)


class CommittedTranscript:
    """Turn successive full pipeline snapshots into an append-only line log.

    Snapshots resend the whole transcript, and the last line keeps growing
    while speech continues. The committed text of all lines is treated as one
    stream: only text past what was already logged is kept, so an entry is
    never repeated or rewritten. The last word of the open line is held back (a
    later token may still extend it) and reported as unstable until the line
    closes or the stream ends. New text is numbered into entries when read, one
    entry per transcript line touched since the previous read.
    """

    def __init__(self) -> None:
        self.lines: list[dict[str, Any]] = []
        self.unstable = ""
        self._logged = ""
        self._fragments: list[tuple[int, str, float, float, int]] = []

    def update(self, front: Any, final: bool = False) -> None:
        shown = [line for line in front.lines if line.text or line.speaker == -2]
        pieces: list[tuple[Segment, str]] = []
        held = ""
        for index, line in enumerate(shown):
            if line.speaker == -2 or not line.text:
                continue
            text = line.text
            if not final and index == len(shown) - 1:
                cut = _last_word_start(text)
                text, held = text[:cut], text[cut:]
            pieces.append((line, text))
        pending = (front.buffer_diarization or "") + (front.buffer_transcription or "")
        if final and pending.strip():
            last_end = next((line.end for line in reversed(shown) if line.end is not None), 0.0)
            speaker = pieces[-1][0].speaker if pieces else -1
            pieces.append((Segment(start=last_end, end=last_end, text=pending, speaker=speaker), pending))

        committed = "".join(text for _, text in pieces)
        boundaries = {0}
        for _, text in pieces:
            boundaries.add(max(boundaries) + len(text))
        done = self._resume_offset(committed, boundaries)
        if done >= len(committed):
            self.unstable = "" if final else " ".join((held + pending).split())
            return
        offset = 0
        for key, (line, text) in enumerate(pieces):
            low = offset
            offset += len(text)
            if offset <= done:
                continue
            chunk = text[max(low, done) - low:]
            body = chunk.strip()
            if not body:
                continue
            start = len(text) - len(chunk.lstrip())
            begin, end = _span_times(line, start, start + len(body))
            self._fragments.append((key, chunk, begin, end, _speaker(line)))
        self._logged = committed
        self.unstable = "" if final else " ".join((held + pending).split())

    def _resume_offset(self, committed: str, boundaries: set[int]) -> int:
        """Offset in ``committed`` where text not yet logged begins."""
        logged = self._logged
        end = len(logged)
        if committed.startswith(logged) and (
            end in boundaries or end == len(committed) or committed[end].isspace()
        ):
            return end
        # Text already returned was revised (a word replaced, punctuation
        # attached). Returned lines stay as they were: skip as many words as
        # were already logged and continue after them.
        logger.debug("Pipeline revised text that was already returned; keeping the returned version.")
        skip = len(logged.split())
        if skip == 0:
            return 0
        for index, word in enumerate(re.finditer(r"\S+", committed)):
            if index == skip - 1:
                return word.end()
        return len(committed)

    def _number_fragments(self) -> None:
        groups: list[list[tuple[int, str, float, float, int]]] = []
        for fragment in self._fragments:
            if groups and groups[-1][0][0] == fragment[0]:
                groups[-1].append(fragment)
            else:
                groups.append([fragment])
        for group in groups:
            self.lines.append({
                "seq": len(self.lines) + 1,
                "text": "".join(fragment[1] for fragment in group).strip(),
                "start": round(group[0][2], 2),
                "end": round(max(fragment[3] for fragment in group), 2),
                "speaker": group[-1][4],
            })
        self._fragments = []

    def read(self, cursor: int) -> tuple[list[dict[str, Any]], int]:
        """Entries after ``cursor`` and the cursor to pass next time."""
        if cursor < 0:
            raise ToolInputError("cursor must be 0 or a next_cursor value returned earlier.")
        self._number_fragments()
        return [dict(line) for line in self.lines[cursor:]], len(self.lines)

    @property
    def text(self) -> str:
        self._number_fragments()
        return " ".join(line["text"] for line in self.lines)


# ---------------------------------------------------------------------------
# Audio sources for live listening
# ---------------------------------------------------------------------------

class AudioSource(Protocol):
    """Live PCM: s16le, 16 kHz, mono."""

    label: str

    async def open(self) -> None: ...

    def chunks(self) -> AsyncIterator[bytes]: ...

    def stop(self) -> None: ...


class MicrophoneSource:
    """Default input device through sounddevice (the ``listen`` extra)."""

    label = "microphone"

    def __init__(self) -> None:
        self._stream = None
        self._queue: Optional[asyncio.Queue] = None

    async def open(self) -> None:
        try:
            import numpy as np
            import sounddevice as sd
        except (ImportError, OSError) as exc:
            raise ToolInputError(
                f"Microphone capture is unavailable ({exc}). "
                "Install it with: pip install 'whisperlivekit[listen]'"
            ) from None
        loop = asyncio.get_running_loop()
        self._queue = queue = asyncio.Queue()

        def callback(indata, frames, time_info, status):
            pcm = np.clip(indata[:, 0] * 32767, -32768, 32767).astype(np.int16).tobytes()
            loop.call_soon_threadsafe(queue.put_nowait, pcm)

        try:
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=int(SAMPLE_RATE * CHUNK_SECONDS),
                callback=callback,
            )
            self._stream.start()
        except Exception as exc:
            raise ToolInputError(
                f"Could not open the microphone: {exc}. Check that an input device is "
                "connected and that the MCP client app has microphone permission."
            ) from None

    async def chunks(self) -> AsyncIterator[bytes]:
        while True:
            pcm = await self._queue.get()
            if pcm is None:
                return
            yield pcm

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._queue is not None:
            self._queue.put_nowait(None)


class FileSource:
    """An audio file played at ``speed`` times real time, as if it were live."""

    def __init__(self, path: Path, speed: float = 1.0) -> None:
        self.label = str(path)
        self._path = path
        self._speed = speed
        self._pcm = b""
        self._stopped = asyncio.Event()

    async def open(self) -> None:
        from whisperlivekit.test_harness import load_audio_pcm
        try:
            self._pcm = await asyncio.to_thread(load_audio_pcm, str(self._path))
        except RuntimeError as exc:
            raise ToolInputError(f"Could not decode {self._path}: {exc}") from None

    async def chunks(self) -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        started = loop.time()
        step = int(SAMPLE_RATE * CHUNK_SECONDS) * 2
        offset = 0
        while offset < len(self._pcm) and not self._stopped.is_set():
            end = min(offset + step, len(self._pcm))
            if self._speed > 0:
                delay = started + end / BYTES_PER_SECOND / self._speed - loop.time()
                if delay > 0:
                    try:
                        await asyncio.wait_for(self._stopped.wait(), delay)
                        return
                    except asyncio.TimeoutError:
                        pass
            yield self._pcm[offset:end]
            offset = end

    def stop(self) -> None:
        self._stopped.set()


# ---------------------------------------------------------------------------
# Sessions and the shared engine
# ---------------------------------------------------------------------------

class ListenSession:
    """One live source feeding one AudioProcessor."""

    def __init__(self, session_id: str, source: AudioSource, processor: Any) -> None:
        self.session_id = session_id
        self.source = source
        self.processor = processor
        self.transcript = CommittedTranscript()
        self.audio_seconds = 0.0
        self.error = ""
        self._pump_task: Optional[asyncio.Task] = None
        self._collect_task: Optional[asyncio.Task] = None

    @property
    def status(self) -> str:
        if self.error:
            return "error"
        if self._collect_task is not None and self._collect_task.done():
            return "finished"
        return "listening"

    async def start(self) -> None:
        results = await self.processor.create_tasks()
        self._collect_task = asyncio.create_task(self._collect(results))
        self._pump_task = asyncio.create_task(self._pump())

    async def _pump(self) -> None:
        try:
            async for pcm in self.source.chunks():
                await self.processor.process_audio(pcm)
                self.audio_seconds += len(pcm) / BYTES_PER_SECOND
            await self.processor.process_audio(b"")
        except Exception as exc:
            logger.exception("Listening session %s stopped feeding audio", self.session_id)
            self.error = self.error or f"Audio feed failed: {exc}"

    async def _collect(self, results: AsyncIterator[Any]) -> None:
        last = None
        async for front in results:
            if front.status == "error":
                self.error = front.error or "Transcription pipeline failed"
                return
            self.transcript.update(front)
            last = front
        if last is not None:
            self.transcript.update(last, final=True)

    async def stop(self) -> None:
        self.source.stop()
        try:
            if self._pump_task is not None:
                await self._pump_task
            if self._collect_task is not None and not self.error:
                async with asyncio.timeout(FINISH_TIMEOUT):
                    await asyncio.shield(self._collect_task)
        except TimeoutError:
            self.error = "The pipeline did not finish within the time limit; the transcript may be incomplete."
        finally:
            await self.processor.cleanup()
            if self._collect_task is not None and not self._collect_task.done():
                self._collect_task.cancel()
                await asyncio.gather(self._collect_task, return_exceptions=True)


ProcessorFactory = Callable[[Optional[str]], Awaitable[Any]]
SourceFactory = Callable[[str], AudioSource]


class WLKService:
    """State shared by the MCP tools: the engine, path policy and sessions."""

    def __init__(
        self,
        config: Any,
        allowed_dirs: Sequence[Path],
        *,
        processor_factory: Optional[ProcessorFactory] = None,
        source_factory: Optional[SourceFactory] = None,
    ) -> None:
        self.config = config
        self.allowed_dirs = list(allowed_dirs)
        self._processor_factory = processor_factory or self._engine_processor
        self._source_factory = source_factory or self._default_source
        self._engine = None
        self._engine_lock = asyncio.Lock()
        self.sessions: dict[str, ListenSession] = {}

    async def _engine_processor(self, language: Optional[str]) -> Any:
        from whisperlivekit.audio_processor import AudioProcessor
        from whisperlivekit.core import TranscriptionEngine

        async with self._engine_lock:
            if self._engine is None:
                logger.info("Loading the transcription engine")
                self._engine = await asyncio.to_thread(TranscriptionEngine, config=self.config)
        return AudioProcessor(transcription_engine=self._engine, language=language, pcm_input=True)

    def _default_source(self, source: str) -> AudioSource:
        if source == "microphone":
            return MicrophoneSource()
        return FileSource(resolve_allowed_path(source, self.allowed_dirs))

    async def transcribe_file(self, path: str, language: Optional[str], fmt: str) -> str:
        from whisperlivekit.test_harness import load_audio_pcm

        if fmt not in FORMATS:
            raise ToolInputError(f"format must be one of {', '.join(FORMATS)}.")
        real = resolve_allowed_path(path, self.allowed_dirs)
        try:
            pcm = await asyncio.to_thread(load_audio_pcm, str(real))
        except RuntimeError as exc:
            raise ToolInputError(f"Could not decode {path}: {exc}") from None
        processor = await self._processor_factory(language or None)
        try:
            results = await processor.create_tasks()
            final = None

            async def collect() -> None:
                nonlocal final
                async for front in results:
                    if front.status == "error":
                        raise RuntimeError(front.error or "Transcription pipeline failed")
                    final = front

            collector = asyncio.create_task(collect())
            step = int(SAMPLE_RATE * CHUNK_SECONDS) * 2
            try:
                for offset in range(0, len(pcm), step):
                    if collector.done():
                        break
                    await processor.process_audio(pcm[offset:offset + step])
                await processor.process_audio(b"")
                async with asyncio.timeout(FINISH_TIMEOUT):
                    await collector
            except (RuntimeError, TimeoutError) as exc:
                collector.cancel()
                await asyncio.gather(collector, return_exceptions=True)
                raise ToolInputError(f"Transcription failed: {exc or 'timed out'}") from None
        finally:
            await processor.cleanup()
        duration = len(pcm) / BYTES_PER_SECOND
        diarized = bool(getattr(self.config, "diarization", False))
        return format_transcript(final, fmt, duration, language or getattr(self.config, "lan", None), diarized, sep=getattr(processor, "sep", " "))

    async def listen_start(self, source: str, language: Optional[str]) -> ListenSession:
        audio = self._source_factory(source)
        # Load the model before opening the source, so capture starts when
        # listen_start returns rather than during the first model load.
        processor = await self._processor_factory(language or None)
        session = ListenSession(uuid.uuid4().hex[:12], audio, processor)
        try:
            await audio.open()
            await session.start()
        except BaseException:
            audio.stop()
            await processor.cleanup()
            raise
        self.sessions[session.session_id] = session
        return session

    def session(self, session_id: str) -> ListenSession:
        try:
            return self.sessions[session_id]
        except KeyError:
            raise ToolInputError(
                f"Unknown session_id {session_id!r}; it was never started or was already stopped."
            ) from None

    async def listen_stop(self, session_id: str) -> ListenSession:
        session = self.session(session_id)
        del self.sessions[session_id]
        await session.stop()
        return session

    async def aclose(self) -> None:
        for session_id in list(self.sessions):
            await self.listen_stop(session_id)


# ---------------------------------------------------------------------------
# Output formats and catalog
# ---------------------------------------------------------------------------

def format_transcript(front: Any, fmt: str, duration: float, language: Optional[str], diarized: bool, sep: str = " ") -> str:
    """Render the final snapshot of a file transcription.

    ``sep`` is the separator of the backend's tokens (``AudioProcessor.sep``).
    """
    from whisperlivekit.cli import _format_subtitle
    from whisperlivekit.test_harness import TestState
    from whisperlivekit.tokens_alignment import TokensAlignment

    lines = [line for line in (front.lines if front else []) if line.speaker != -2 and line.text]
    tail = " ".join(((front.buffer_diarization + front.buffer_transcription) if front else "").split())
    if fmt in ("srt", "vtt"):
        return _format_subtitle(TestState.from_front_data(front) if front else TestState(), fmt, duration)
    if fmt == "text":
        if diarized:
            rows = [f"Speaker {_speaker(line)}: {line.text.strip()}" for line in lines]
        else:
            rows = [line.text.strip() for line in lines]
        return "\n".join(rows + ([tail] if tail else []))
    segments = []
    for line in lines:
        words = [
            {"word": word.text, "start": round(word.start, 2), "end": round(word.end, 2)}
            for word in TokensAlignment.words(line.tokens or [], sep)
        ]
        segments.append({
            "start": round(line.start, 2),
            "end": round(line.end, 2),
            "speaker": _speaker(line),
            "text": line.text.strip(),
            "words": words,
        })
    text = " ".join([segment["text"] for segment in segments] + ([tail] if tail else []))
    return json.dumps(
        {
            "text": text,
            "language": reported_language(language, (line.detected_language for line in lines)),
            "duration": round(duration, 2),
            "segments": segments,
        },
        ensure_ascii=False,
    )


def model_catalog(config: Any, engine_loaded: bool) -> dict[str, Any]:
    """Backends and models from the ``wlk models`` catalog, as data."""
    from whisperlivekit import cli

    downloaded = cli._scan_downloaded_models()
    backends = [
        {
            "id": backend["id"],
            "description": backend["description"],
            "installed": cli._is_installed(backend),
            "compatible": cli._check_platform(backend),
            "streaming": backend.get("streaming", "chunk"),
            "install": backend["install"],
        }
        for backend in cli.BACKENDS
    ]
    models = []
    for entry in cli.MODEL_CATALOG:
        if not cli._model_supported_on_platform(entry):
            continue
        models.append({
            **{key: entry[key] for key in ("name", "family", "params", "disk", "languages") if key in entry},
            "downloaded": cli._model_is_downloaded(entry, downloaded),
            "backend": cli._best_backend_for_model(entry),
        })
    return {
        "server": {
            "backend": getattr(config, "backend", "auto"),
            "model": getattr(config, "model_size", None),
            "language": getattr(config, "lan", "auto"),
            "loaded": engine_loaded,
        },
        "backends": backends,
        "models": models,
    }


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

INSTRUCTIONS = """\
Speech-to-text by WhisperLiveKit with the model this server was started with.
Use transcribe_file for recordings on disk. To follow live audio, call
listen_start, then poll listen_read with the next_cursor it returns, then
listen_stop. The first call loads the model and can take a while."""


def build_server(service: WLKService):
    """Create the MCP server exposing ``service``."""
    from typing import Annotated

    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from pydantic import Field

    @asynccontextmanager
    async def lifespan(_server):
        try:
            yield {}
        finally:
            await service.aclose()

    server = MCPServer("whisperlivekit", instructions=INSTRUCTIONS, lifespan=lifespan)

    def tool_errors(fn):
        async def wrapper(*args, **kwargs):
            try:
                return await fn(*args, **kwargs)
            except ToolInputError as exc:
                raise ToolError(str(exc)) from None
        return wrapper

    Language = Annotated[
        Optional[str],
        Field(description="Language code such as 'en' or 'fr', or 'auto' to detect it. "
                          "Default: the language the server was started with."),
    ]

    @server.tool()
    async def transcribe_file(
        path: Annotated[str, Field(description="Absolute path of a local audio or video file.")],
        language: Language = None,
        format: Annotated[str, Field(description="'text' (one line per segment), 'json' (segments "
                                                 "with word timestamps in seconds), 'srt' or 'vtt'.")] = "text",
    ) -> str:
        """Transcribe a local audio or video file (any format ffmpeg reads) with the server's model.

        Only files under the directories the server allows can be read. Takes
        roughly the time the model needs to process the audio, plus model
        loading on the first call.
        """
        return await tool_errors(service.transcribe_file)(path, language, format)

    @server.tool()
    async def listen_start(
        source: Annotated[str, Field(description="'microphone' for the default input device, or the "
                                                 "absolute path of an audio file to play in real time "
                                                 "as if it were live.")] = "microphone",
        language: Language = None,
    ) -> dict[str, Any]:
        """Start transcribing live audio in the background and return a session_id.

        Audio is captured and transcribed until listen_stop is called (or the
        file source ends). Read the transcript with listen_read while it runs.
        """
        session = await tool_errors(service.listen_start)(source, language)
        return {"session_id": session.session_id, "source": session.source.label, "status": session.status}

    @server.tool()
    async def listen_read(
        session_id: Annotated[str, Field(description="Value returned by listen_start.")],
        cursor: Annotated[int, Field(description="0 on the first call, then the next_cursor of the "
                                                 "previous listen_read.")] = 0,
    ) -> dict[str, Any]:
        """Return transcript lines committed since `cursor`, plus the current unstable text.

        Contract: `lines` holds every committed line with seq > cursor, in order.
        Committed lines are final: they are never edited or removed, and passing
        each response's `next_cursor` to the next call returns every line exactly
        once. A line holds the text committed since the previous read for one
        stretch of speech, so consecutive lines may continue the same sentence.
        `unstable` is the not yet committed tail of the speech; it is replaced on
        every call and its words reappear in `lines` once committed. Each line has
        `seq`, `text`, `start`/`end` (seconds from the session start) and
        `speaker`. `status` is listening, finished (file source ended) or error.
        """
        def read():
            session = service.session(session_id)
            lines, next_cursor = session.transcript.read(cursor)
            result = {
                "session_id": session_id,
                "status": session.status,
                "lines": lines,
                "next_cursor": next_cursor,
                "unstable": session.transcript.unstable,
                "audio_seconds": round(session.audio_seconds, 2),
            }
            if session.error:
                result["error"] = session.error
            return result

        try:
            return read()
        except ToolInputError as exc:
            raise ToolError(str(exc)) from None

    @server.tool()
    async def listen_stop(
        session_id: Annotated[str, Field(description="Value returned by listen_start.")],
    ) -> dict[str, Any]:
        """Stop a listening session and return its complete transcript.

        Flushes the remaining audio, so the result includes the final words and
        every committed line, also those already returned by listen_read. The
        session_id is invalid afterwards.
        """
        session = await tool_errors(service.listen_stop)(session_id)
        result = {
            "session_id": session_id,
            "transcript": session.transcript.text,
            "lines": session.transcript.read(0)[0],
            "audio_seconds": round(session.audio_seconds, 2),
        }
        if session.error:
            result["error"] = session.error
        return result

    @server.tool()
    async def list_models() -> dict[str, Any]:
        """List ASR backends (installed or not) and the model catalog with download status.

        `server` describes the model this server uses; changing it means
        restarting the server with other --backend/--model flags.
        """
        return await asyncio.to_thread(model_catalog, service.config, service._engine is not None)

    return server


def _add_mcp_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--allow-dir",
        action="append",
        default=None,
        metavar="DIR",
        help="Directory whose files transcribe_file and file sources may read. Repeatable. "
             "Symlinks are resolved before the check. Default: your home directory.",
    )


def parse_cli(argv: Sequence[str]) -> tuple[Any, list[Path], str]:
    """Server configuration, readable roots and log level for ``wlk mcp``."""
    from whisperlivekit.parse_args import build_parser, parse_args

    full = build_parser()
    full.prog = "wlk mcp"
    full.description = (
        "Run a Model Context Protocol server over stdio. It takes the same model "
        "options as the transcription server (--host and --port are unused)."
    )
    full.set_defaults(log_level="WARNING")
    _add_mcp_arguments(full)
    namespace = full.parse_args(argv)

    own = argparse.ArgumentParser(add_help=False)
    _add_mcp_arguments(own)
    mcp_options, server_argv = own.parse_known_args(argv)
    if (namespace.retention_seconds or 0) > 0:
        # Pruned history would break the listen_read cursor and listen_stop.
        full.error("--retention-seconds is not supported by wlk mcp")
    try:
        allowed = resolve_allowed_dirs(mcp_options.allow_dir)
    except ValueError as exc:
        full.error(str(exc))
    return parse_args(server_argv), allowed, namespace.log_level


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    config, allowed, log_level = parse_cli(argv)
    try:
        import mcp.server.mcpserver  # noqa: F401
    except ImportError:
        print(INSTALL_HINT, file=sys.stderr)
        return 1

    logging.basicConfig(
        stream=sys.stderr,
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    service = WLKService(config, allowed)
    print(f"WhisperLiveKit MCP server on stdio, readable roots: {', '.join(map(str, allowed))}", file=sys.stderr)
    build_server(service).run("stdio")
    return 0
