"""OpenAI Realtime API transcription sessions on /v1/realtime."""

import asyncio
import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest

from whisperlivekit.deepgram_compat import DeepgramOptions
from whisperlivekit.openai_realtime import (
    RealtimeTranscriptAdapter,
    handle_openai_realtime_websocket,
)
from whisperlivekit.timed_objects import ASRToken, AudioStreamEvent, FrontData, Segment, Silence

_CONFIG = SimpleNamespace(vac=True, backend="fake", session_idle_timeout=60.0)


def _token(start, end, text):
    return ASRToken(start=start, end=end, text=text)


def _line(*tokens):
    line = Segment.from_tokens(list(tokens))
    line.speaker = -1
    return line


class EventLog:
    def __init__(self):
        self.events = []

    async def __call__(self, event_type, **fields):
        self.events.append({"type": event_type, **fields})

    def types(self):
        return [event["type"] for event in self.events]

    def of(self, event_type):
        return [event for event in self.events if event["type"] == event_type]


def _adapter(log, *, server_vad, dialect="ga"):
    options = DeepgramOptions(
        language=None,
        interim_results=False,
        vad_events=server_vad,
        endpointing_ms=500 if server_vad else None,
        utterance_end_ms=None,
    )
    return RealtimeTranscriptAdapter(log, options, dialect=dialect)


async def _pause(adapter, start, until):
    await adapter.process_stream_event(AudioStreamEvent("silence_started", start))
    await adapter.process_stream_event(AudioStreamEvent("silence_transcription_ready", start))
    await adapter.process_stream_event(AudioStreamEvent("audio_advanced", until))


def _deltas_by_item(log):
    joined = {}
    for event in log.of("conversation.item.input_audio_transcription.delta"):
        joined[event["item_id"]] = joined.get(event["item_id"], "") + event["delta"]
    return joined


@pytest.mark.asyncio
async def test_server_vad_turns_stream_append_only_deltas_that_add_up_to_the_transcript():
    log = EventLog()
    adapter = _adapter(log, server_vad=True)
    hello = _token(0.2, 0.5, " Hello")
    wor = _token(0.5, 0.8, " wor")
    world = _token(0.5, 0.9, " world.")
    how = _token(2.1, 2.4, " How")
    are = _token(2.4, 2.6, " are")
    you = _token(2.6, 2.9, " you?")

    await adapter.process_stream_event(AudioStreamEvent("speech_started", 0.2))
    await adapter.process_update(FrontData(lines=[_line(hello)]))
    await adapter.process_update(FrontData(lines=[_line(hello, wor)]))
    # The mutable last word is revised before it can be final.
    await adapter.process_update(FrontData(lines=[_line(hello, world)]))
    await _pause(adapter, 1.0, 1.6)
    await adapter.process_stream_event(AudioStreamEvent("speech_started", 2.1))
    await adapter.process_update(FrontData(lines=[_line(hello, world), _line(how, are)]))
    await adapter.process_update(FrontData(lines=[_line(hello, world), _line(how, are, you)]))
    await _pause(adapter, 3.0, 3.6)

    assert log.types() == [
        "input_audio_buffer.speech_started",
        "conversation.item.input_audio_transcription.delta",
        "conversation.item.input_audio_transcription.delta",
        "input_audio_buffer.speech_stopped",
        "input_audio_buffer.committed",
        "conversation.item.added",
        "conversation.item.input_audio_transcription.completed",
        "conversation.item.done",
        "input_audio_buffer.speech_started",
        "conversation.item.input_audio_transcription.delta",
        "conversation.item.input_audio_transcription.delta",
        "input_audio_buffer.speech_stopped",
        "input_audio_buffer.committed",
        "conversation.item.added",
        "conversation.item.input_audio_transcription.completed",
        "conversation.item.done",
    ]
    first, second = log.of("input_audio_buffer.speech_started")
    assert (first["audio_start_ms"], second["audio_start_ms"]) == (200, 2100)
    assert [event["audio_end_ms"] for event in log.of("input_audio_buffer.speech_stopped")] == [1000, 3000]
    completed = log.of("conversation.item.input_audio_transcription.completed")
    assert [event["transcript"] for event in completed] == ["Hello world.", "How are you?"]
    assert all("wor " not in event["delta"] for event in log.of(
        "conversation.item.input_audio_transcription.delta"
    ))
    deltas = _deltas_by_item(log)
    assert {event["item_id"]: event["transcript"] for event in completed} == deltas
    assert [event["item_id"] for event in completed] == [first["item_id"], second["item_id"]]
    committed = log.of("input_audio_buffer.committed")
    assert [event["previous_item_id"] for event in committed] == [None, first["item_id"]]
    done = log.of("conversation.item.done")
    assert done[1]["item"]["content"] == [{"type": "input_audio", "transcript": "How are you?"}]
    assert completed[0]["usage"] == {"type": "duration", "seconds": 1.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("after_silence_line", [False, True])
async def test_punctuation_arriving_after_a_turn_closed_does_not_start_the_next_item(after_silence_line):
    log = EventLog()
    adapter = _adapter(log, server_vad=True)
    well = _token(0.2, 0.6, " Well")
    question = _token(0.7, 0.75, "?")
    yes = _token(2.0, 2.3, " Yes")
    # Behind a silence line, the late "?" joins the next word instead of the last one.
    gap = [Silence(start=0.6, end=2.0)] if after_silence_line else []

    await adapter.process_stream_event(AudioStreamEvent("speech_started", 0.2))
    await adapter.process_update(FrontData(lines=[_line(well)]))
    await _pause(adapter, 0.7, 1.3)
    await adapter.process_update(FrontData(lines=[_line(well), *gap, _line(question)]))
    await adapter.process_stream_event(AudioStreamEvent("speech_started", 2.0))
    await adapter.process_update(FrontData(lines=[_line(well), *gap, _line(question, yes)]))
    ref = await adapter.commit(2.5)
    await adapter.process_stream_event(AudioStreamEvent("flush_complete", 2.5, ref=ref))

    completed = log.of("conversation.item.input_audio_transcription.completed")
    assert [event["transcript"] for event in completed] == ["Well", "Yes"]
    assert _deltas_by_item(log) == {event["item_id"]: event["transcript"] for event in completed}


@pytest.mark.asyncio
async def test_late_punctuation_and_split_words_keep_deltas_append_only():
    log = EventLog()
    adapter = _adapter(log, server_vad=False)
    plant = _token(0.0, 0.3, " plant")
    able = _token(0.3, 0.5, "able")
    period = _token(0.5, 0.55, ".")
    next_word = _token(1.0, 1.3, " Next")

    await adapter.process_update(FrontData(lines=[_line(plant)]))
    await adapter.process_update(FrontData(lines=[_line(plant, able)]))
    await adapter.process_update(FrontData(lines=[_line(plant, able, period)]))
    await adapter.process_update(FrontData(lines=[_line(plant, able, period, next_word)]))
    ref = await adapter.commit(1.5)
    await adapter.process_stream_event(AudioStreamEvent("flush_complete", 1.5, ref=ref))

    (completed,) = log.of("conversation.item.input_audio_transcription.completed")
    assert completed["transcript"] == _deltas_by_item(log)[completed["item_id"]]
    assert completed["transcript"].replace(" ", "") == "plantable.Next"


@pytest.mark.asyncio
async def test_manual_commit_closes_the_item_once_its_flush_is_answered():
    log = EventLog()
    adapter = _adapter(log, server_vad=False)
    hello = _token(0.1, 0.5, " hello")
    world = _token(0.6, 0.9, " world")
    again = _token(1.2, 1.5, " again")

    await adapter.process_update(FrontData(lines=[_line(hello)]))
    await adapter.process_update(FrontData(lines=[_line(hello, world)]))
    ref = await adapter.commit(1.0)
    assert log.types() == [
        "conversation.item.input_audio_transcription.delta",
        "input_audio_buffer.committed",
        "conversation.item.added",
    ]
    item_id = log.of("input_audio_buffer.committed")[0]["item_id"]

    await adapter.process_stream_event(AudioStreamEvent("flush_complete", 1.0, ref=ref))
    await adapter.process_update(FrontData(lines=[_line(hello, world, again)]))
    second = await adapter.commit(2.0)
    await adapter.process_stream_event(AudioStreamEvent("flush_complete", 2.0, ref=second))

    completed = log.of("conversation.item.input_audio_transcription.completed")
    assert [(event["item_id"] == item_id, event["transcript"]) for event in completed] == [
        (True, "hello world"),
        (False, "again"),
    ]
    assert _deltas_by_item(log) == {event["item_id"]: event["transcript"] for event in completed}
    assert log.of("input_audio_buffer.committed")[1]["previous_item_id"] == item_id
    assert [event["usage"]["seconds"] for event in completed] == [1.0, 1.0]
    assert not log.of("input_audio_buffer.speech_started")


@pytest.mark.asyncio
async def test_clear_drops_text_of_the_cleared_audio():
    log = EventLog()
    adapter = _adapter(log, server_vad=False)
    noise = _token(0.1, 0.4, " uh")
    hello = _token(1.1, 1.4, " hello")

    ref = await adapter.commit(1.0, discard=True)
    await adapter.process_update(FrontData(lines=[_line(noise)]))
    await adapter.process_stream_event(AudioStreamEvent("flush_complete", 1.0, ref=ref))
    await adapter.process_update(FrontData(lines=[_line(noise, hello)]))
    ref = await adapter.commit(2.0)
    await adapter.process_stream_event(AudioStreamEvent("flush_complete", 2.0, ref=ref))

    (completed,) = log.of("conversation.item.input_audio_transcription.completed")
    assert completed["transcript"] == "hello"
    assert "uh" not in "".join(event.get("delta", "") for event in log.events)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dialect", "expected"),
    [
        (
            "beta",
            [
                "input_audio_buffer.committed",
                "conversation.item.created",
                "conversation.item.input_audio_transcription.delta",
                "conversation.item.input_audio_transcription.completed",
            ],
        ),
        ("vllm", ["transcription.delta", "transcription.done"]),
    ],
)
async def test_item_events_follow_the_client_dialect(dialect, expected):
    log = EventLog()
    adapter = _adapter(log, server_vad=False, dialect=dialect)
    hello = _token(0.1, 0.5, " hello")

    await adapter.process_update(FrontData(lines=[_line(hello)]))
    ref = await adapter.commit(1.0)
    await adapter.process_stream_event(AudioStreamEvent("flush_complete", 1.0, ref=ref))

    assert log.types() == expected
    if dialect == "vllm":
        assert log.events[-1]["text"] == "hello"


class RecordingWebSocket:
    def __init__(self, incoming=(), headers=None):
        self.headers = headers or {}
        self.query_params = {}
        self.incoming = asyncio.Queue()
        for message in incoming:
            self.incoming.put_nowait(message)
        self.sent = []
        self.closed = None

    async def accept(self):
        pass

    async def send_json(self, message):
        self.sent.append(message)

    async def receive(self):
        return await self.incoming.get()

    async def close(self, code=1000, reason=None):
        self.closed = (code, reason)


def _text(event):
    return {"type": "websocket.receive", "text": json.dumps(event)}


_DISCONNECT = {"type": "websocket.disconnect"}


class FakeProcessor:
    """Commits a scripted word on each flush, like AudioProcessor.request_flush."""

    instances = []
    words = [" hello", " world"]

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.sep = " "
        self.processed = []
        self.flushes = asyncio.Queue()
        self.cleaned_up = False
        type(self).instances.append(self)

    async def create_tasks(self):
        events = self.kwargs["stream_event_queue"]

        async def results():
            tokens = []
            while True:
                ref = await self.flushes.get()
                end = len(tokens) * 0.5
                tokens.append(_token(end, end + 0.5, self.words[len(tokens) % len(self.words)]))
                yield FrontData(lines=[_line(*tokens)])
                await events.put(AudioStreamEvent("flush_complete", end + 0.5, ref=ref))

        return results()

    async def process_audio(self, data):
        assert data, "an empty frame would end the stream"
        self.processed.append(data)

    async def request_flush(self, ref=None, *, turn_over=False):
        await self.flushes.put(ref)
        return True

    async def cleanup(self):
        self.cleaned_up = True


@pytest.fixture
def fake_processor(monkeypatch):
    from whisperlivekit import audio_processor as audio_processor_module

    FakeProcessor.instances = []
    monkeypatch.setattr(audio_processor_module, "AudioProcessor", FakeProcessor)
    return FakeProcessor


def _append(pcm):
    return _text({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()})


async def _run_until(websocket, predicate, config=_CONFIG):
    session = asyncio.create_task(handle_openai_realtime_websocket(websocket, object(), config))
    async with asyncio.timeout(5):
        while not predicate(websocket.sent):
            await asyncio.sleep(0.005)
    websocket.incoming.put_nowait(_DISCONNECT)
    await asyncio.wait_for(session, timeout=5)


def _types(sent):
    return [event["type"] for event in sent]


@pytest.mark.asyncio
async def test_session_reports_its_configuration_and_converts_24khz_audio(fake_processor):
    websocket = RecordingWebSocket([
        _text({
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "transcription": {"model": "gpt-4o-transcribe", "language": "fr", "prompt": "WhisperLiveKit"},
                        "turn_detection": None,
                    }
                },
            },
        }),
        _append(b"\x00\x00" * 2400),
    ])

    await _run_until(websocket, lambda sent: fake_processor.instances and fake_processor.instances[-1].processed)

    created, updated = websocket.sent[:2]
    assert created["type"] == "session.created"
    assert created["session"]["type"] == "transcription"
    assert created["session"]["audio"]["input"]["turn_detection"]["type"] == "server_vad"
    assert updated["type"] == "session.updated"
    audio_input = updated["session"]["audio"]["input"]
    assert audio_input["format"] == {"type": "audio/pcm", "rate": 24000}
    assert audio_input["transcription"]["model"] == "gpt-4o-transcribe"
    assert audio_input["turn_detection"] is None
    processor = fake_processor.instances[-1]
    assert processor.kwargs["language"] == "fr"
    assert processor.kwargs["context"] == "WhisperLiveKit"
    assert processor.kwargs["pcm_input"] is True
    # 100 ms at 24 kHz becomes 100 ms at 16 kHz.
    assert len(processor.processed[0]) == 1600 * 2
    assert processor.cleaned_up


@pytest.mark.asyncio
async def test_unsupported_and_invalid_events_get_errors_without_closing(fake_processor):
    websocket = RecordingWebSocket([
        _text({"type": "response.create", "event_id": "evt_1"}),
        _text({"type": "input_audio_buffer.commit"}),
        {"type": "websocket.receive", "bytes": b"\x00\x00"},
        {"type": "websocket.receive", "text": "not json"},
        _text({"type": "session.update", "session": {"type": "realtime"}}),
        _text({"type": "input_audio_buffer.append", "audio": "%%%"}),
        _text({"type": "input_audio_buffer.clear"}),
    ])

    await _run_until(websocket, lambda sent: "input_audio_buffer.cleared" in _types(sent))

    errors = [event["error"] for event in websocket.sent if event["type"] == "error"]
    assert [error["code"] for error in errors] == [
        "unsupported_event",
        "input_audio_buffer_commit_empty",
        "invalid_event",
        "invalid_json",
        "invalid_value",
        "invalid_value",
    ]
    assert errors[0]["event_id"] == "evt_1"
    assert errors[0]["type"] == "invalid_request_error"
    assert errors[4]["param"] == "session.type"
    assert websocket.closed is None


@pytest.mark.asyncio
async def test_settings_are_fixed_once_audio_flows(fake_processor):
    update = {
        "type": "session.update",
        "session": {"type": "transcription", "audio": {"input": {"format": {"type": "audio/pcmu"}}}},
    }
    websocket = RecordingWebSocket([
        _text(update),
        _append(b"\xff" * 80),
        _text(update),
        _text({**update, "session": {"type": "transcription", "audio": {"input": {"turn_detection": None}}}}),
    ])

    await _run_until(websocket, lambda sent: any(event["type"] == "error" for event in sent))

    assert _types(websocket.sent) == ["session.created", "session.updated", "session.updated", "error"]
    assert websocket.sent[-1]["error"]["code"] == "session_update_after_audio"
    # 10 ms of 8 kHz mu-law silence becomes 10 ms of 16 kHz PCM.
    assert fake_processor.instances[-1].processed == [b"\x00" * 320]


@pytest.mark.asyncio
async def test_beta_header_selects_the_beta_session_shape(fake_processor):
    websocket = RecordingWebSocket(
        [
            _text({
                "type": "transcription_session.update",
                "session": {
                    "input_audio_format": "g711_alaw",
                    "input_audio_transcription": {"model": "whisper-1", "language": "de"},
                    "turn_detection": {"type": "server_vad", "silence_duration_ms": 800},
                },
            }),
        ],
        headers={"openai-beta": "realtime=v1"},
    )

    await _run_until(websocket, lambda sent: len(sent) == 2)

    created, updated = websocket.sent
    assert created["type"] == "transcription_session.created"
    assert updated["type"] == "transcription_session.updated"
    assert updated["session"]["input_audio_format"] == "g711_alaw"
    assert updated["session"]["input_audio_transcription"] == {
        "model": "whisper-1", "language": "de", "prompt": None,
    }
    assert updated["session"]["turn_detection"]["silence_duration_ms"] == 800
    assert fake_processor.instances[-1].kwargs["language"] == "de"


@pytest.mark.asyncio
async def test_turn_detection_requires_vac(fake_processor):
    config = SimpleNamespace(vac=False, backend="fake", session_idle_timeout=60.0)
    websocket = RecordingWebSocket([
        _text({
            "type": "session.update",
            "session": {"type": "transcription", "audio": {"input": {"turn_detection": {"type": "server_vad"}}}},
        }),
    ])

    await _run_until(websocket, lambda sent: len(sent) == 2, config=config)

    assert websocket.sent[0]["session"]["audio"]["input"]["turn_detection"] is None
    assert websocket.sent[1]["type"] == "error"
    assert websocket.sent[1]["error"]["param"] == "turn_detection"


@pytest.mark.asyncio
async def test_vllm_realtime_clients_get_transcription_delta_and_done(fake_processor):
    websocket = RecordingWebSocket([
        _text({"type": "session.update", "model": "mistralai/Voxtral-Mini-4B-Realtime-2602"}),
        _text({"type": "input_audio_buffer.commit"}),
        _append(b"\x01\x00" * 1600),
        _text({"type": "input_audio_buffer.commit", "final": True}),
    ])

    await _run_until(websocket, lambda sent: "transcription.done" in _types(sent))

    assert websocket.sent[0]["type"] == "session.created"
    assert websocket.sent[0]["id"].startswith("sess_")
    assert _types(websocket.sent)[1:] == ["transcription.delta", "transcription.done"]
    assert websocket.sent[-1]["text"] == "hello"
    # vLLM sends 16 kHz PCM, which passes through unchanged.
    assert fake_processor.instances[-1].processed == [b"\x01\x00" * 1600]


@pytest.mark.asyncio
async def test_session_update_without_session_or_model_keeps_ga_dialect(fake_processor):
    websocket = RecordingWebSocket([
        _text({"type": "session.update", "language": "en", "event_id": "evt_1"}),
        _text({"type": "unsupported.event", "event_id": "evt_2"}),
    ])

    await _run_until(websocket, lambda sent: len(sent) == 3)

    assert websocket.sent[1]["error"] == {
        "type": "invalid_request_error",
        "code": "invalid_value",
        "message": "session must be an object.",
        "param": "session",
        "event_id": "evt_1",
    }
    assert websocket.sent[2]["error"]["code"] == "unsupported_event"
    assert websocket.sent[2]["error"]["event_id"] == "evt_2"


@pytest.mark.asyncio
async def test_vllm_client_with_a_refused_language_still_gets_its_transcript(fake_processor):
    websocket = RecordingWebSocket([
        _text({"type": "session.update", "model": "voxtral", "language": "en-!!!"}),
        _text({"type": "input_audio_buffer.commit"}),
        _append(b"\x01\x00" * 1600),
        _text({"type": "input_audio_buffer.commit", "final": True}),
    ])

    await _run_until(websocket, lambda sent: "transcription.done" in _types(sent))

    assert _types(websocket.sent)[1:] == ["error", "transcription.delta", "transcription.done"]
    # vLLM's error event carries its message as a string.
    assert websocket.sent[1]["error"].startswith("language must be")
    assert fake_processor.instances[-1].processed == [b"\x01\x00" * 1600]


@pytest.mark.asyncio
async def test_idle_session_is_closed(fake_processor):
    config = SimpleNamespace(vac=True, backend="fake", session_idle_timeout=0.05)
    websocket = RecordingWebSocket()

    await asyncio.wait_for(handle_openai_realtime_websocket(websocket, object(), config), timeout=5)

    assert websocket.sent[-1]["error"]["code"] == "session_idle_timeout"
    assert websocket.closed == (1001, "session idle timeout")


async def _serve(app):
    import socket

    import uvicorn

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    task = asyncio.create_task(server.serve(sockets=[listener]))
    for _ in range(200):
        if server.started:
            break
        await asyncio.sleep(0.01)
    assert server.started
    return server, task, listener, listener.getsockname()[1]


async def _stop(server, task, listener):
    server.should_exit = True
    await asyncio.wait_for(task, timeout=5)
    listener.close()


def _realtime_app():
    from fastapi import FastAPI, WebSocket

    app = FastAPI()

    @app.websocket("/v1/realtime")
    async def realtime(websocket: WebSocket):
        await handle_openai_realtime_websocket(websocket, object(), _CONFIG)

    return app


def _speech_pcm24():
    t = np.arange(4800) / 24000
    return (3000 * np.sin(2 * np.pi * 220 * t)).astype("<i2").tobytes()


@pytest.mark.asyncio
async def test_openai_sdk_parses_every_ga_event_into_its_typed_model(fake_processor):
    pytest.importorskip("websockets")
    openai = pytest.importorskip("openai")
    from openai.types.realtime import RealtimeServerEvent
    from pydantic import TypeAdapter

    validator = TypeAdapter(RealtimeServerEvent)
    server, task, listener, port = await _serve(_realtime_app())
    client = openai.AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="unused")
    raw_events = []
    try:
        async with client.realtime.connect(extra_query={"intent": "transcription"}) as connection:
            await connection.session.update(session={
                "type": "transcription",
                "audio": {"input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": {"model": "gpt-4o-transcribe", "language": "en"},
                    "turn_detection": None,
                }},
            })
            await connection.input_audio_buffer.append(audio=base64.b64encode(_speech_pcm24()).decode())
            await connection.input_audio_buffer.commit()
            await connection.input_audio_buffer.append(audio=base64.b64encode(_speech_pcm24()).decode())
            await connection.input_audio_buffer.commit()
            await connection.send({"type": "response.create"})
            completed = 0
            while completed < 2 or "error" not in _types(raw_events):
                raw = await asyncio.wait_for(connection.recv_bytes(), timeout=5)
                event = connection.parse_event(raw)
                assert type(event).__module__.startswith("openai.types.realtime")
                raw_events.append(json.loads(raw))
                completed += event.type == "conversation.item.input_audio_transcription.completed"
    finally:
        await _stop(server, task, listener)

    for raw in raw_events:
        validator.validate_python(raw)
    types = _types(raw_events)
    assert types[:2] == ["session.created", "session.updated"]
    assert types.count("input_audio_buffer.committed") == 2
    assert types.count("conversation.item.added") == 2
    assert types.count("conversation.item.done") == 2
    transcripts = [
        event["transcript"] for event in raw_events
        if event["type"] == "conversation.item.input_audio_transcription.completed"
    ]
    assert transcripts == ["hello", "world"]
    (error,) = [event["error"] for event in raw_events if event["type"] == "error"]
    assert error["code"] == "unsupported_event"


@pytest.mark.asyncio
async def test_openai_sdk_beta_client_receives_beta_events(fake_processor):
    openai = pytest.importorskip("openai")
    from openai.types.beta.realtime import RealtimeServerEvent
    from pydantic import TypeAdapter

    validator = TypeAdapter(RealtimeServerEvent)
    server, task, listener, port = await _serve(_realtime_app())
    client = openai.AsyncOpenAI(
        api_key="unused",
        base_url=f"http://127.0.0.1:{port}/v1",
        websocket_base_url=f"ws://127.0.0.1:{port}/v1",
    )
    raw_events = []
    try:
        async with client.beta.realtime.connect(
            model="gpt-4o-transcribe", extra_query={"intent": "transcription"}
        ) as connection:
            await connection.transcription_session.update(session={
                "input_audio_format": "pcm16",
                "input_audio_transcription": {"model": "gpt-4o-transcribe"},
                "turn_detection": None,
            })
            await connection.input_audio_buffer.append(audio=base64.b64encode(_speech_pcm24()).decode())
            await connection.input_audio_buffer.commit()
            while not raw_events or raw_events[-1]["type"] != (
                "conversation.item.input_audio_transcription.completed"
            ):
                raw = await asyncio.wait_for(connection.recv_bytes(), timeout=5)
                raw_events.append(json.loads(raw))
    finally:
        await _stop(server, task, listener)

    assert _types(raw_events) == [
        "transcription_session.created",
        "transcription_session.updated",
        "input_audio_buffer.committed",
        "conversation.item.created",
        "conversation.item.input_audio_transcription.delta",
        "conversation.item.input_audio_transcription.completed",
    ]
    # The beta SDK has no model for transcription_session.created, and its
    # session model requires a REST-only client_secret; the others validate.
    for raw in raw_events[2:]:
        validator.validate_python(raw)
