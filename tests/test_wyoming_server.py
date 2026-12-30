"""Wyoming speech-to-text protocol over real TCP sockets."""

import asyncio
import importlib
import json
import socket
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pytest

import whisperlivekit.audio_processor as audio_processor_module
from whisperlivekit.timed_objects import ASRToken, FrontData, Segment, SpeakerSegment, State
from whisperlivekit.tokens_alignment import TokensAlignment
from whisperlivekit.wyoming_server import PcmConverter, WyomingServer, session_language


def _line(text):
    return Segment(start=0.0, end=1.0, text=text, speaker=-1)


class FakeProcessor:
    """Publishes an interim hypothesis after the first chunk and a final line at EOF."""

    instances = []
    final = FrontData(lines=[_line(" hello world")])

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.processed = []
        self.cleanup_called = False
        self.updates = asyncio.Queue()
        type(self).instances.append(self)

    async def create_tasks(self):
        async def results():
            while (update := await self.updates.get()) is not None:
                yield update

        return results()

    async def process_audio(self, data):
        self.processed.append(data)
        if not data:
            await self.updates.put(type(self).final)
            await self.updates.put(None)
        elif len(self.processed) == 1:
            await self.updates.put(FrontData(buffer_transcription=" hello"))

    async def cleanup(self):
        self.cleanup_called = True


class FailingProcessor(FakeProcessor):
    final = FrontData(status="error", error="decoder crashed")


def _config(**overrides):
    values = dict(
        backend="whisper", lan="auto", model_size="tiny",
        session_idle_timeout=60.0, max_concurrent_sessions=64,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@asynccontextmanager
async def _serve(monkeypatch, processor=FakeProcessor, **config):
    processor.instances = []
    monkeypatch.setattr(audio_processor_module, "AudioProcessor", processor)
    server = WyomingServer(object(), _config(**config))
    port = await server.start("tcp://127.0.0.1:0")
    try:
        yield port
    finally:
        await server.close()


async def _send(writer, event_type, data=None, payload=b""):
    header = {"type": event_type}
    body = json.dumps(data).encode() if data is not None else b""
    if body:
        header["data_length"] = len(body)
    if payload:
        header["payload_length"] = len(payload)
    writer.write(json.dumps(header).encode() + b"\n" + body + payload)
    await writer.drain()


async def _receive_until_closed(reader):
    events = []
    async with asyncio.timeout(5):
        while line := await reader.readline():
            header = json.loads(line)
            data = header.get("data") or {}
            if header.get("data_length"):
                data.update(json.loads(await reader.readexactly(header["data_length"])))
            if header.get("payload_length"):
                await reader.readexactly(header["payload_length"])
            events.append((header["type"], data))
    return events


def _pcm(seconds, rate=16000, channels=1):
    t = np.arange(int(seconds * rate)) / rate
    tone = np.rint(0.3 * 32767 * np.sin(2 * np.pi * 440 * t)).astype("<i2")
    return np.repeat(tone[:, None], channels, axis=1).tobytes()


@pytest.mark.asyncio
async def test_home_assistant_client_gets_streamed_and_final_transcript(monkeypatch):
    wyoming = pytest.importorskip("wyoming")
    from wyoming.asr import Transcribe, Transcript, TranscriptChunk, TranscriptStart
    from wyoming.audio import AudioChunk, AudioStart, AudioStop
    from wyoming.client import AsyncTcpClient
    from wyoming.info import Describe, Info

    audio = _pcm(0.5)
    async with _serve(monkeypatch) as port:
        async with AsyncTcpClient("127.0.0.1", port) as client:
            await client.write_event(Describe().event())
            info = Info.from_event(await client.read_event())
        program = info.asr[0]
        assert program.supports_transcript_streaming
        assert program.installed and program.models[0].name == "tiny"
        assert {"en", "fr", "de"} <= set(program.models[0].languages)

        # The same sequence as Home Assistant's wyoming stt platform.
        async with AsyncTcpClient("127.0.0.1", port) as client:
            await client.write_event(Transcribe(language="en").event())
            await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
            for offset in range(0, len(audio), 3200):
                chunk = AudioChunk(rate=16000, width=2, channels=1, audio=audio[offset:offset + 3200])
                await client.write_event(chunk.event())
            await client.write_event(AudioStop().event())
            events = []
            while (event := await asyncio.wait_for(client.read_event(), 5)) is not None:
                events.append(event)

    assert [event.type for event in events] == [
        "transcript-start", "transcript-chunk", "transcript-chunk", "transcript", "transcript-stop",
    ]
    assert TranscriptStart.from_event(events[0]).language == "en"
    # Each chunk is the whole transcript so far (wyoming >= 1.11).
    assert [TranscriptChunk.from_event(event).text for event in events[1:3]] == ["hello", "hello world"]
    transcript = Transcript.from_event(events[3])
    assert (transcript.text, transcript.language) == ("hello world", "en")
    assert wyoming.__version__

    processor = FakeProcessor.instances[0]
    assert processor.kwargs["language"] == "en"
    assert processor.kwargs["pcm_input"] is True
    assert b"".join(processor.processed) == audio
    assert processor.processed[-1] == b""
    assert processor.cleanup_called


def _diarized_snapshot(words, speakers, pending=""):
    """Last snapshot of a diarized session; words are (text, start, end)."""
    state = State(
        new_tokens=[ASRToken(start=start, end=end, text=text) for text, start, end in words],
        new_diarization=[SpeakerSegment(start=start, end=end, speaker=n) for n, start, end in speakers],
    )
    alignment = TokensAlignment(state, SimpleNamespace(diarization=True), "")
    alignment.update()
    lines, buffer_diarization, _ = alignment.get_lines(diarization=True, audio_time=words[-1][2])
    return FrontData(lines=lines, buffer_diarization=buffer_diarization, buffer_transcription=pending)


@pytest.mark.asyncio
@pytest.mark.parametrize(("final", "expected"), [
    # Diarization stopped at 1.95 s: the last words never got a speaker.
    (
        _diarized_snapshot(
            [(" Hello", 0.0, 0.5), (" there.", 0.5, 0.9), (" How", 1.0, 1.4), (" are", 1.4, 1.9),
             (" you", 2.0, 2.3)],
            [(0, 0.0, 0.95), (1, 0.95, 1.95)],
            pending=" today?",
        ),
        "Hello there. How are you today?",
    ),
    # Some backends start a line without a leading space.
    (
        FrontData(lines=[_line("Hello there."), _line("How are")], buffer_transcription="you?"),
        "Hello there. How are you?",
    ),
    # Scripts written without spaces must not gain any.
    (
        _diarized_snapshot(
            [("你好。", 0.0, 0.9), ("再", 1.0, 1.4), ("见", 2.0, 2.3)],
            [(0, 0.0, 0.95), (1, 0.95, 1.95)],
        ),
        "你好。再见",
    ),
])
async def test_transcript_keeps_words_without_a_speaker_and_word_spacing(monkeypatch, final, expected):
    monkeypatch.setattr(FakeProcessor, "final", final)
    async with _serve(monkeypatch) as port:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await _send(writer, "audio-chunk", {"rate": 16000, "width": 2, "channels": 1}, _pcm(0.1))
        await _send(writer, "audio-stop")
        events = await _receive_until_closed(reader)
        writer.close()

    assert events[-3:] == [
        ("transcript-chunk", {"text": expected}),
        ("transcript", {"text": expected}),
        ("transcript-stop", {}),
    ]


@pytest.mark.asyncio
async def test_other_audio_formats_reach_the_processor_as_16k_mono(monkeypatch):
    audio = _pcm(1.0, rate=48000, channels=2)
    async with _serve(monkeypatch) as port:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await _send(writer, "audio-start", {"rate": 48000, "width": 2, "channels": 2})
        for offset in range(0, len(audio), 1922):  # odd sizes split frames across chunks
            await _send(writer, "audio-chunk", {"rate": 48000, "width": 2, "channels": 2},
                        audio[offset:offset + 1922])
        await _send(writer, "audio-stop")
        events = await _receive_until_closed(reader)
        writer.close()

    assert events[-2:] == [("transcript", {"text": "hello world"}), ("transcript-stop", {})]
    pcm = b"".join(FakeProcessor.instances[0].processed)
    assert len(pcm) == 16000 * 2
    received = np.frombuffer(pcm, dtype="<i2")[800:-800]
    spectrum = np.abs(np.fft.rfft(received))
    assert np.fft.rfftfreq(len(received), 1 / 16000)[np.argmax(spectrum)] == pytest.approx(440, abs=2)


def test_resampling_is_independent_of_chunk_boundaries_and_rejects_aliases():
    rate = 44100
    t = np.arange(rate) / rate
    signal = 0.4 * np.sin(2 * np.pi * 1000 * t) + 0.4 * np.sin(2 * np.pi * 12000 * t)
    data = np.rint(signal * 32767).astype("<i2").tobytes()

    whole = PcmConverter(rate, 2, 1)
    expected = whole.convert(data) + whole.flush()
    chunked = PcmConverter(rate, 2, 1)
    pieces = [chunked.convert(data[i:i + 1001]) for i in range(0, len(data), 1001)]
    assert b"".join(pieces) + chunked.flush() == expected

    out = np.frombuffer(expected, dtype="<i2") / 32768
    assert len(out) == 16000
    spectrum = np.abs(np.fft.rfft(out * np.hanning(len(out))))
    freqs = np.fft.rfftfreq(len(out), 1 / 16000)
    tone = spectrum[np.abs(freqs - 1000) < 20].max()
    alias = spectrum[np.abs(freqs - 4000) < 20].max()  # where 12 kHz folds at 16 kHz
    assert alias < tone * 1e-3

    with pytest.raises(ValueError, match="rate"):
        PcmConverter(4000, 2, 1)
    with pytest.raises(ValueError, match="width"):
        PcmConverter(16000, 5, 1)


def test_nemotron_accepts_advertised_language_region():
    config = _config(backend="mlx-audio-asr", lan="ko-KR", asr_model="mlx-community/nemotron-3.5-asr-streaming-0.6b")
    server = WyomingServer(None, config)
    languages = server.info["asr"][0]["models"][0]["languages"]
    assert languages == ["ko-KR"]
    assert session_language(languages[0], server.languages, keep_region=server.keep_region) == "ko-KR"
    with pytest.raises(ValueError, match="not supported"):
        session_language("ko-KP", server.languages, keep_region=server.keep_region)


@pytest.mark.asyncio
async def test_unsupported_language_fails_the_request_not_the_server(monkeypatch):
    async with _serve(monkeypatch) as port:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await _send(writer, "transcribe", {"language": "klingon"})
        await _send(writer, "audio-start", {"rate": 16000, "width": 2, "channels": 1})
        events = await _receive_until_closed(reader)
        writer.close()
        assert [event_type for event_type, _ in events] == ["error"]
        assert events[0][1]["code"] == "unsupported-language"
        assert FakeProcessor.instances == []

        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await _send(writer, "transcribe", {"language": "en-US"})
        await _send(writer, "audio-chunk", {"rate": 16000, "width": 2, "channels": 1}, _pcm(0.1))
        await _send(writer, "audio-stop")
        await _receive_until_closed(reader)
        writer.close()
    assert FakeProcessor.instances[0].kwargs["language"] == "en"


@pytest.mark.asyncio
async def test_failures_are_reported_as_wyoming_errors(monkeypatch):
    async with _serve(monkeypatch, processor=FailingProcessor) as port:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await _send(writer, "audio-chunk", {"rate": 16000, "width": 2, "channels": 1}, _pcm(0.1))
        await _send(writer, "audio-stop")
        events = await _receive_until_closed(reader)
        writer.close()
        assert events[-1] == ("error", {"text": "decoder crashed", "code": "transcription-failed"})
        assert FailingProcessor.instances[0].cleanup_called

        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"not json\n")
        events = await _receive_until_closed(reader)
        writer.close()
        assert events[0][1]["code"] == "protocol-error"

        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await _send(writer, "audio-start", {"rate": 16000, "width": 7, "channels": 1})
        events = await _receive_until_closed(reader)
        writer.close()
        assert events[0][1]["code"] == "unsupported-audio"


@pytest.mark.asyncio
async def test_connection_limit_and_disconnect_cleanup(monkeypatch):
    async with _serve(monkeypatch, max_concurrent_sessions=1) as port:
        first_reader, first_writer = await asyncio.open_connection("127.0.0.1", port)
        await _send(first_writer, "audio-chunk", {"rate": 16000, "width": 2, "channels": 1}, _pcm(0.1))
        assert json.loads(await first_reader.readline())["type"] == "transcript-start"

        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        events = await _receive_until_closed(reader)
        writer.close()
        assert events == [("error", {"text": "Maximum concurrent sessions reached.", "code": "busy"})]

        first_writer.close()
        async with asyncio.timeout(5):
            while not FakeProcessor.instances[0].cleanup_called:
                await asyncio.sleep(0.01)


def test_wyoming_uri_starts_listener_with_the_http_server(monkeypatch):
    from fastapi.testclient import TestClient

    from whisperlivekit.config import WhisperLiveKitConfig

    monkeypatch.setattr(sys, "argv", ["host-program"])
    server = importlib.reload(importlib.import_module("whisperlivekit.basic_server"))
    monkeypatch.setattr(server, "TranscriptionEngine", lambda **kwargs: SimpleNamespace(
        args=kwargs["config"], asr=None,
    ))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = server.create_app(WhisperLiveKitConfig(wyoming_uri=f"tcp://127.0.0.1:{port}"))
    with TestClient(app):
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
            conn.sendall(b'{"type": "describe"}\n')
            header = json.loads(conn.makefile("rb").readline())
    assert header["type"] == "info"
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
