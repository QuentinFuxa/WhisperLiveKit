"""`wlk mcp`: listen cursor contract, path restriction and output formats.

The pipeline is replaced by a scripted processor that yields the snapshots a
real AudioProcessor sends (full transcript every time, growing last line,
revisions of committed text), so the tests pin the contract exposed to agents.
"""

import asyncio
import json
import sys
import wave
from pathlib import Path

import pytest

from whisperlivekit.mcp_server import (
    INSTALL_HINT,
    ToolInputError,
    WLKService,
    format_transcript,
    resolve_allowed_dirs,
    resolve_allowed_path,
)
from whisperlivekit.timed_objects import ASRToken, FrontData, Segment, SilentSegment


def _line(*words, start=0.0, step=0.5, speaker=-1):
    tokens = [ASRToken(start + i * step, start + (i + 1) * step, f" {w}") for i, w in enumerate(words)]
    segment = Segment.from_tokens(tokens)
    segment.speaker = speaker
    return segment


def _front(*lines, buffer=""):
    return FrontData(status="active_transcription", lines=list(lines), buffer_transcription=buffer)


class ScriptedProcessor:
    """Yields one scripted snapshot per audio chunk, then the final one at EOF."""

    def __init__(self, snapshots, final):
        self._snapshots = list(snapshots)
        self._final = final
        self._queue = asyncio.Queue()
        self.consumed = 0
        self.cleaned = False
        self.chunks = 0

    async def create_tasks(self):
        async def results():
            while True:
                item = await self._queue.get()
                if item is None:
                    yield self._final
                    return
                yield item
                self.consumed += 1

        return results()

    async def process_audio(self, pcm):
        if not pcm:
            await self._queue.put(None)
            return
        self.chunks += 1
        if self._snapshots:
            await self._queue.put(self._snapshots.pop(0))

    async def cleanup(self):
        self.cleaned = True


class PushSource:
    label = "test-source"

    def __init__(self):
        self.queue = asyncio.Queue()

    async def open(self):
        pass

    async def chunks(self):
        while (pcm := await self.queue.get()) is not None:
            yield pcm

    def stop(self):
        self.queue.put_nowait(None)


# Ask not what [your -> you're] country can do[,] for you ask what
SNAPSHOTS = [
    _front(_line("Ask", "not", "what"), buffer=" your"),
    _front(_line("Ask", "not", "what", "your", "country"), buffer=" can"),
    _front(_line("Ask", "not", "what", "your", "country", "can", "do"), SilentSegment(start=3.5, end=6.0)),
    # Revisions of returned text: a word replaced and punctuation attached.
    _front(
        _line("Ask", "not", "what", "you're", "country", "can", "do,"),
        SilentSegment(start=3.5, end=6.0),
        _line("for", "you", start=6.0),
        buffer=" ask",
    ),
]
FINAL = _front(
    _line("Ask", "not", "what", "you're", "country", "can", "do,"),
    SilentSegment(start=3.5, end=6.0),
    _line("for", "you", "ask", start=6.0),
    buffer=" what",
)
EXPECTED_WORDS = "Ask not what your country can do for you ask what".split()


async def _until(predicate, timeout=5.0):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


def _service(tmp_path, processor=None, source=None):
    async def processor_factory(language):
        return processor

    return WLKService(
        config=None,
        allowed_dirs=[tmp_path.resolve()],
        processor_factory=processor_factory,
        source_factory=lambda _source: source,
    )


@pytest.mark.asyncio
async def test_listen_read_returns_each_committed_line_once_and_never_rewrites(tmp_path):
    processor = ScriptedProcessor(SNAPSHOTS, FINAL)
    source = PushSource()
    service = _service(tmp_path, processor, source)
    session = await service.listen_start("microphone", None)

    received, history, cursor = [], [], 0
    for step in range(len(SNAPSHOTS)):
        source.queue.put_nowait(b"\0\0" * 8000)
        await _until(lambda: processor.consumed > step)
        lines, cursor = session.transcript.read(cursor)
        received.extend(lines)
        history.append((cursor, session.transcript.unstable))

    # The open line's last word is held back as unstable until it can no longer change.
    assert history[0] == (1, "what your")
    assert history[1] == (2, "country can")
    assert history[3][1] == "you ask"
    # Re-reading from an old cursor returns the same lines, unchanged.
    again, _ = session.transcript.read(0)
    assert again == received

    stopped = await service.listen_stop(session.session_id)
    final_lines, final_cursor = stopped.transcript.read(cursor)
    received.extend(final_lines)

    assert [line["seq"] for line in received] == list(range(1, final_cursor + 1))
    # Revised words keep their returned form; text committed between two reads
    # of the same transcript line comes back as one entry ("you ask").
    assert [line["text"] for line in received] == ["Ask not", "what your", "country can do", "for", "you ask", "what"]
    assert stopped.transcript.text.split() == EXPECTED_WORDS
    assert stopped.transcript.unstable == ""
    assert processor.cleaned
    assert session.session_id not in service.sessions
    # Times come from the tokens of each returned span.
    assert received[0]["start"] == 0.0 and received[0]["end"] == 1.0
    assert received[3]["start"] == 6.0


@pytest.mark.asyncio
async def test_listen_stop_unknown_session_is_a_tool_input_error(tmp_path):
    service = _service(tmp_path)
    with pytest.raises(ToolInputError, match="Unknown session_id"):
        await service.listen_stop("nope")


def test_path_restriction_resolves_symlinks_and_rejects_outside_paths(tmp_path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    inside_file = allowed / "a.wav"
    secret = outside / "secret.wav"
    inside_file.write_bytes(b"x")
    secret.write_bytes(b"x")
    (allowed / "link.wav").symlink_to(secret)
    (allowed / "dirlink").symlink_to(outside, target_is_directory=True)
    roots = resolve_allowed_dirs([str(allowed)])

    assert resolve_allowed_path(str(inside_file), roots) == inside_file.resolve()
    for path in (secret, allowed / "link.wav", allowed / "dirlink" / "secret.wav", allowed / ".." / "outside" / "secret.wav"):
        with pytest.raises(ToolInputError, match="outside the directories"):
            resolve_allowed_path(str(path), roots)
    with pytest.raises(ToolInputError, match="absolute path"):
        resolve_allowed_path("a.wav", roots)
    with pytest.raises(ToolInputError, match="not a regular file"):
        resolve_allowed_path(str(allowed), roots)
    with pytest.raises(ToolInputError, match="not a regular file"):
        resolve_allowed_path(str(allowed / "missing.wav"), roots)


def test_default_readable_root_is_home():
    assert resolve_allowed_dirs(None) == [Path.home().resolve()]


def _write_wav(path, seconds=1.0):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * int(16000 * seconds))


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", ["text", "json", "srt", "vtt"])
async def test_transcribe_file_formats(tmp_path, fmt):
    audio = tmp_path / "talk.wav"
    _write_wav(audio)
    final = _front(
        _line("Hello", "world.", start=0.0),
        SilentSegment(start=1.0, end=2.0),
        _line("Second", "line", start=2.0),
    )
    processor = ScriptedProcessor([], final)
    service = _service(tmp_path, processor)

    out = await service.transcribe_file(str(audio), "en", fmt)

    assert processor.chunks == 2 and processor.cleaned
    if fmt == "text":
        assert out == "Hello world.\nSecond line"
    elif fmt == "json":
        data = json.loads(out)
        assert data["text"] == "Hello world. Second line"
        assert data["language"] == "en" and data["duration"] == 1.0
        assert [s["text"] for s in data["segments"]] == ["Hello world.", "Second line"]
        assert data["segments"][1]["words"] == [
            {"word": "Second", "start": 2.0, "end": 2.5},
            {"word": "line", "start": 2.5, "end": 3.0},
        ]
    elif fmt == "srt":
        assert out.splitlines()[:3] == ["1", "00:00:00,000 --> 00:00:01,000", " Hello world."]
        assert "2\n00:00:02,000 --> 00:00:03,000\n Second line" in out
    else:
        assert out.startswith("WEBVTT\n")
        assert "00:00:02.000 --> 00:00:03.000\n Second line" in out


@pytest.mark.parametrize(
    "requested, detected, reported",
    [("auto", "fr", "fr"), (None, "fr", "fr"), ("auto", None, "unknown"), ("de", "fr", "de")],
)
def test_transcript_json_reports_the_language_used(requested, detected, reported):
    front = _front(Segment.from_tokens([ASRToken(0.0, 1.0, "bonjour", detected_language=detected)]))

    data = json.loads(format_transcript(front, "json", 1.0, requested, diarized=False))

    assert data["language"] == reported


@pytest.mark.asyncio
async def test_transcribe_file_json_returns_whole_words(tmp_path):
    """Under SimulStreaming, punctuation and the rest of a word are tokens of their own."""
    audio = tmp_path / "talk.wav"
    _write_wav(audio)
    tokens = [
        ASRToken(0.0, 0.2, " "), ASRToken(1.0, 1.5, "plant"), ASRToken(1.5, 1.8, "able"), ASRToken(1.8, 2.6, "."),
    ]
    japanese = [ASRToken(3.0 + i, 4.0 + i, text) for i, text in enumerate(["です", "。", "AI", "は", "20", "26", "年"])]
    processor = ScriptedProcessor([], _front(Segment.from_tokens(tokens), Segment.from_tokens(japanese)))
    processor.sep = ""

    out = await _service(tmp_path, processor).transcribe_file(str(audio), "en", "json")

    first, second = json.loads(out)["segments"]
    assert first["words"] == [{"word": "plantable.", "start": 1.0, "end": 1.8}]
    assert [word["word"] for word in second["words"]] == ["です", "。", "AI", "は", "2026", "年"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", ["srt", "vtt"])
async def test_transcribe_file_subtitles_keep_text_without_finalized_lines(tmp_path, fmt):
    # A short clip can end with only buffered text; the CLI already turns it into one cue
    audio = tmp_path / "short.wav"
    _write_wav(audio, seconds=1.0)
    service = _service(tmp_path, ScriptedProcessor([], _front(buffer=" hello world ")))

    out = await service.transcribe_file(str(audio), "en", fmt)

    sep = "," if fmt == "srt" else "."
    assert f"00:00:00{sep}000 --> 00:00:01{sep}000\nhello world\n" in out


@pytest.mark.asyncio
async def test_transcribe_file_rejects_bad_requests_before_loading_a_model(tmp_path):
    audio = tmp_path / "talk.wav"
    _write_wav(audio)

    async def no_processor(language):
        raise AssertionError("the model must not be loaded")

    service = WLKService(None, [tmp_path.resolve() / "sub"], processor_factory=no_processor)
    with pytest.raises(ToolInputError, match="outside the directories"):
        await service.transcribe_file(str(audio), None, "text")
    with pytest.raises(ToolInputError, match="format must be one of"):
        await service.transcribe_file(str(audio), None, "docx")


def test_missing_sdk_prints_install_hint(monkeypatch, capsys):
    from whisperlivekit import mcp_server

    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)
    assert mcp_server.main(["--model", "tiny"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert INSTALL_HINT in captured.err


# ---------------------------------------------------------------------------
# Through the MCP SDK client
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_tools_through_in_memory_mcp_client(tmp_path):
    pytest.importorskip("mcp.server.mcpserver")
    from mcp import Client

    from whisperlivekit.mcp_server import build_server

    processor = ScriptedProcessor(SNAPSHOTS, FINAL)
    source = PushSource()
    service = _service(tmp_path, processor, source)

    async with Client(build_server(service)) as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}
        assert tools == {"transcribe_file", "listen_start", "listen_read", "listen_stop", "list_models"}

        started = await client.call_tool("listen_start", {})
        session_id = started.structured_content["session_id"]

        received, cursor = [], 0
        for step in range(len(SNAPSHOTS)):
            source.queue.put_nowait(b"\0\0" * 8000)
            await _until(lambda: processor.consumed > step)
            result = (await client.call_tool("listen_read", {"session_id": session_id, "cursor": cursor})).structured_content
            assert result["status"] == "listening"
            received.extend(result["lines"])
            cursor = result["next_cursor"]

        stopped = (await client.call_tool("listen_stop", {"session_id": session_id})).structured_content
        assert stopped["transcript"].split() == EXPECTED_WORDS
        assert stopped["lines"][:len(received)] == received

        missing = await client.call_tool("listen_read", {"session_id": session_id})
        assert missing.is_error and "Unknown session_id" in missing.content[0].text

        denied = await client.call_tool("transcribe_file", {"path": "/etc/hosts"})
        assert denied.is_error and "outside the directories" in denied.content[0].text


@pytest.mark.asyncio
async def test_stdio_server_lists_models_without_loading_one(tmp_path):
    pytest.importorskip("mcp.server.mcpserver")
    from mcp import Client, StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", "from whisperlivekit.cli import main; main()", "mcp", "--model", "tiny",
              "--allow-dir", str(tmp_path)],
    )
    async with Client(params) as client:
        result = await client.call_tool("list_models", {})
    catalog = result.structured_content
    assert catalog["server"]["model"] == "tiny"
    assert catalog["server"]["loaded"] is False
    assert any(model["name"] == "tiny" for model in catalog["models"])
    assert any(backend["id"] == "faster-whisper" for backend in catalog["backends"])


@pytest.mark.parametrize("system,machine,apple", [
    ("Linux", "x86_64", False),
    ("Darwin", "x86_64", False),
    ("Darwin", "arm64", True),
])
def test_model_catalog_respects_backend_platform(monkeypatch, system, machine, apple):
    from whisperlivekit import cli
    from whisperlivekit.mcp_server import model_catalog

    monkeypatch.setattr(cli.platform, "system", lambda: system)
    monkeypatch.setattr(cli.platform, "machine", lambda: machine)
    monkeypatch.setattr(cli, "_scan_downloaded_models", lambda: {})
    monkeypatch.setattr(cli, "_model_is_downloaded", lambda *_: False)
    monkeypatch.setattr(cli, "_is_installed", lambda _: False)
    names = {m["name"] for m in model_catalog(None, False)["models"]}
    assert {"tiny", "voxtral", "cohere:nano"} <= names
    for model in ("mlx-audio-asr", "cohere-mlx", "nemotron-mlx-asr", "voxtral-mlx", "mlx-qwen3-asr:0.6b"):
        assert (model in names) == apple
