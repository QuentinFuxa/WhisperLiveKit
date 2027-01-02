"""Answers of a language model on /v1/realtime, against a real chat completion server."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from tests.test_openai_realtime import (  # noqa: F401 (fake_processor is a fixture)
    _DISCONNECT,
    EventLog,
    RecordingWebSocket,
    _append,
    _line,
    _pause,
    _serve,
    _stop,
    _text,
    _token,
    fake_processor,
)
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.deepgram_compat import DeepgramOptions
from whisperlivekit.openai_realtime import (
    RealtimeTranscriptAdapter,
    _RealtimeSession,
    handle_openai_realtime_websocket,
)
from whisperlivekit.realtime_responses import ChatClient, ClientError, Conversation, has_words, origin_allowed
from whisperlivekit.timed_objects import AudioStreamEvent, FrontData

_REALTIME = {"type": "session.update", "session": {
    "type": "realtime",
    "output_modalities": ["text"],
    "instructions": "Be brief.",
    "audio": {"input": {"turn_detection": None}},
}}


class FakeLLM:
    """``answers`` holds, per request, the text chunks or deltas; None leaves the answer unfinished."""

    def __init__(self):
        self.answers = []
        self.requests = []
        self.headers = []
        self.hung_up = asyncio.Event()
        self.url = None

    async def complete(self, request: Request):
        self.requests.append(await request.json())
        self.headers.append(request.headers)
        answer = self.answers.pop(0)
        if isinstance(answer, int):
            return JSONResponse({"error": {"message": "secret detail"}}, status_code=answer)

        async def stream():
            for text in answer:
                if text is None:
                    try:
                        await asyncio.sleep(30)
                    finally:
                        self.hung_up.set()
                if text == "<cut>":
                    return
                # As vLLM does: characters such as U+2028 are not escaped.
                # Half an emoji only exists escaped.
                delta = text if isinstance(text, dict) else {"content": text}
                chunk = {"choices": [{"delta": delta, "finish_reason": None}]}
                escaped = json.dumps(chunk, ensure_ascii="\\ud" in repr(text))
                yield f"data: {escaped}\n\n"
            yield 'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'

        return StreamingResponse(stream(), media_type="text/event-stream")


@asynccontextmanager
async def _llm():
    llm = FakeLLM()
    app = FastAPI()
    app.post("/v1/chat/completions")(llm.complete)
    server, task, listener, port = await _serve(app)
    llm.url = f"http://127.0.0.1:{port}/v1"
    try:
        yield llm
    finally:
        await _stop(server, task, listener)


def _config(url="http://127.0.0.1:9/v1", **options):
    return WhisperLiveKitConfig(llm_model="tiny-chat", llm_url=url, **options)


@asynccontextmanager
async def _session(config, *, headers=None):
    """A client whose ``ask(event)`` sends and ``until(type)`` returns the next such event."""
    websocket = RecordingWebSocket(headers=headers)
    session = asyncio.create_task(handle_openai_realtime_websocket(websocket, object(), config))
    read = 0

    async def until(event_type):
        nonlocal read
        async with asyncio.timeout(5):
            while True:
                while read < len(websocket.sent):
                    read += 1
                    if websocket.sent[read - 1]["type"] == event_type:
                        return websocket.sent[read - 1]
                await asyncio.sleep(0.005)

    def ask(event):
        websocket.incoming.put_nowait(event if "text" in event else _text(event))

    try:
        yield SimpleNamespace(ask=ask, until=until, sent=websocket.sent)
    finally:
        websocket.incoming.put_nowait(_DISCONNECT)
        await asyncio.wait_for(session, timeout=5)


@pytest.mark.asyncio
async def test_openai_sdk_holds_a_conversation(fake_processor):  # noqa: F811
    openai = pytest.importorskip("openai")
    from fastapi import WebSocket
    from openai.types.realtime import RealtimeServerEvent
    from pydantic import TypeAdapter

    validator = TypeAdapter(RealtimeServerEvent)
    async with _llm() as llm:
        llm.answers = [["Hi", " there\u2028friend."], ["Bye."]]
        config = _config(llm.url, llm_api_key="key", llm_options={"temperature": 0})
        app = FastAPI()

        @app.websocket("/v1/realtime")
        async def realtime(websocket: WebSocket):
            await handle_openai_realtime_websocket(websocket, object(), config)

        server, task, listener, port = await _serve(app)
        client = openai.AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="unused")
        raw_events = []
        try:
            async with client.realtime.connect(model="any") as connection:
                await connection.session.update(session=_REALTIME["session"])
                for turn in (1, 2):
                    await connection.input_audio_buffer.append(
                        audio=json.loads(_append(b"\0\0" * 4800)["text"])["audio"]
                    )
                    # The transcript only comes after the commit; the answer waits for it.
                    await connection.input_audio_buffer.commit()
                    await connection.response.create()
                    while [event["type"] for event in raw_events].count("response.done") < turn:
                        raw = json.loads(await asyncio.wait_for(connection.recv_bytes(), timeout=5))
                        validator.validate_python(raw)
                        raw_events.append(raw)
        finally:
            await _stop(server, task, listener)

    types = [event["type"] for event in raw_events]
    assert "error" not in types
    assert raw_events[1]["session"]["model"] == "tiny-chat"
    first = types.index("response.created")
    answer = [kind for kind in types[first:types.index("response.done") + 1] if "input_audio" not in kind]
    assert [kind for kind in answer if kind.startswith("response.")] == [
        "response.created",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.done",
    ]
    done = [event["response"] for event in raw_events if event["type"] == "response.done"]
    assert [response["status"] for response in done] == ["completed", "completed"]
    assert done[0]["output"][0]["content"] == [{"type": "output_text", "text": "Hi there\u2028friend."}]
    # Each item names the one before it, spoken or answered.
    added = [event for event in raw_events if event["type"] == "conversation.item.added"]
    assert [event["item"]["role"] for event in added] == ["user", "assistant", "user", "assistant"]
    assert [event["previous_item_id"] for event in added] == [None] + [event["item"]["id"] for event in added[:-1]]
    assert llm.requests[1] == {
        "temperature": 0,
        "model": "tiny-chat",
        "stream": True,
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "Hi there\u2028friend."},
            {"role": "user", "content": "world"},
        ],
    }
    assert llm.headers[0]["authorization"] == "Bearer key"


@pytest.mark.asyncio
async def test_speaking_again_stops_the_answer_and_the_model():
    async with _llm() as llm:
        llm.answers = [["Once upon", None], ["Sure."]]
        log = EventLog()
        conversation = Conversation(log, _config(llm.url))
        options = DeepgramOptions(
            language=None, interim_results=False, vad_events=True, endpointing_ms=500, utterance_end_ms=None
        )
        adapter = RealtimeTranscriptAdapter(log, options, conversation=conversation)

        async def wait_for(event_type, count=1):
            async with asyncio.timeout(5):
                while len(log.of(event_type)) < count:
                    await asyncio.sleep(0.005)

        try:
            story = _line(_token(0.2, 0.9, " Story"))
            await adapter.process_stream_event(AudioStreamEvent("speech_started", 0.2))
            await adapter.process_update(FrontData(lines=[story]))
            await _pause(adapter, 1.0, 1.6)
            await wait_for("response.output_text.delta")

            await adapter.process_stream_event(AudioStreamEvent("speech_started", 2.0))
            await asyncio.wait_for(llm.hung_up.wait(), timeout=5)
            # The client knows that the answer stopped before the new turn starts.
            assert log.types()[-2:] == ["response.done", "input_audio_buffer.speech_started"]
            response = log.of("response.done")[0]["response"]
            assert response["status"] == "cancelled"
            assert response["status_details"]["reason"] == "turn_detected"
            assert response["output"][0]["status"] == "incomplete"

            await adapter.process_update(FrontData(lines=[story, _line(_token(2.1, 2.5, " Stop"))]))
            await _pause(adapter, 2.6, 3.2)
            await wait_for("response.done", 2)
        finally:
            await conversation.close()

    assert [message["content"] for message in llm.requests[1]["messages"][1:]] == ["Story", "Once upon", "Stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("noise", ["silent", "annotated", "committed"])
async def test_an_answer_cut_by_a_noise_is_written_again_and_speech_still_stops_it(noise):
    async with _llm() as llm:
        llm.answers = [["Once upon", None], ["Once more", None]]
        log = EventLog()
        conversation = Conversation(log, _config(llm.url))
        options = DeepgramOptions(
            language=None, interim_results=False, vad_events=True, endpointing_ms=500, utterance_end_ms=None
        )
        adapter = RealtimeTranscriptAdapter(log, options, conversation=conversation)
        conversation.add_speech("item_question")
        await conversation.transcribed("item_question", "Story")

        async def deltas(count):
            async with asyncio.timeout(5):
                while len(log.of("response.output_text.delta")) < count:
                    await asyncio.sleep(0.005)

        try:
            await conversation.turn_ended()
            await deltas(1)
            await adapter.process_stream_event(AudioStreamEvent("speech_started", 0.2))
            (cut,) = log.of("response.done")
            if noise == "committed":  # before the end of the pause
                ref = await adapter.commit(0.5)
                await adapter.process_stream_event(AudioStreamEvent("flush_complete", 0.5, ref=ref))
                await _pause(adapter, 0.6, 1.2)
            else:
                if noise == "annotated":
                    await adapter.process_update(FrontData(lines=[_line(_token(0.2, 0.4, " [coughs]"))]))
                await _pause(adapter, 0.4, 1.0)
            await deltas(2)
            assert log.of("conversation.item.deleted")[0]["item_id"] == cut["response"]["output"][0]["id"]
            # The unfinished answer is not part of the question any more.
            assert llm.requests[1] == llm.requests[0]

            await adapter.process_stream_event(AudioStreamEvent("speech_started", 2.0))
            assert [event["response"]["status"] for event in log.of("response.done")] == ["cancelled"] * 2
        finally:
            await conversation.close()


@pytest.mark.asyncio
async def test_words_that_are_still_being_decoded_are_not_a_noise():
    async with _llm() as llm:
        llm.answers = [["Once upon", None]]
        log = EventLog()
        conversation = Conversation(log, _config(llm.url))
        options = DeepgramOptions(
            language=None, interim_results=False, vad_events=True, endpointing_ms=500, utterance_end_ms=None
        )
        adapter = RealtimeTranscriptAdapter(log, options, conversation=conversation)
        try:
            await conversation.turn_ended()
            async with asyncio.timeout(5):
                while not log.of("response.output_text.delta"):
                    await asyncio.sleep(0.005)
            await adapter.process_stream_event(AudioStreamEvent("speech_started", 2.0))
            await adapter.process_stream_event(AudioStreamEvent("silence_started", 2.6))
            await adapter.process_stream_event(AudioStreamEvent("audio_advanced", 3.3))
            ref = await adapter.commit(3.3)
            await adapter.process_update(FrontData(lines=[_line(_token(2.1, 2.5, " Stop"))]))
            await adapter.process_stream_event(AudioStreamEvent("silence_transcription_ready", 2.6))
            await adapter.process_stream_event(AudioStreamEvent("flush_complete", 3.3, ref=ref))
            await conversation.noise_ended()  # a later noise does not bring the old answer back either
            assert log.of("conversation.item.deleted") == []
            assert not conversation.active
        finally:
            await conversation.close()


@pytest.mark.parametrize("transcript, spoken", [
    ("[coughs]", False), ("Coughing] (", False), ("(speaking in foreign language).", False), ("", False),
    ("[coughs] Stop.", True), ("Call (555) now", True), ("停", True),
])
def test_an_annotation_is_not_something_that_was_said(transcript, spoken):
    assert has_words(transcript) is spoken


@pytest.mark.asyncio
async def test_a_character_cut_in_two_and_a_url_with_a_query():
    async with _llm() as llm:
        llm.answers = [["Hi \ud83d", "\ude00\ud83d"]]
        client = ChatClient(_config(llm.url + "/?api-version=1"))
        conversation_options = {"max_output_tokens": None, "tools": [], "tool_choice": "auto"}
        try:
            text = "".join([text async for text, _, _ in client.stream([], conversation_options)])
        finally:
            await client.close()
    assert text == "Hi 😀"


@pytest.mark.asyncio
async def test_cancelling_an_answer_keeps_the_turn_that_waits_behind_it():
    async with _llm() as llm:
        llm.answers = [["Fine."]]
        log = EventLog()
        conversation = Conversation(log, _config(llm.url))
        try:
            await conversation.turn_ended()
            await conversation.turn_ended()  # interrupt_response is off: the second turn queues
            await conversation.handle({"type": "response.cancel"})
            async with asyncio.timeout(5):
                while len(log.of("response.done")) < 2:
                    await asyncio.sleep(0.005)
        finally:
            await conversation.close()
    # Cancelled before its first step, the first answer is still reported.
    assert [event["response"]["status"] for event in log.of("response.done")] == ["cancelled", "completed"]
    assert len(log.of("response.created")) == 2


@pytest.mark.asyncio
async def test_context_first_answers_in_parts_and_silence():
    async with _llm() as llm:
        llm.answers = [[[{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "Paris."}]], [3]]
        log = EventLog()
        conversation = Conversation(log, _config(llm.url))

        async def answer():
            count = len(log.of("response.done"))
            await conversation.handle({"type": "response.create"})
            async with asyncio.timeout(5):
                while len(log.of("response.done")) == count:
                    await asyncio.sleep(0.005)
            return log.of("response.done")[-1]["response"]

        try:
            with pytest.raises(ClientError):
                await conversation.handle({
                    "type": "conversation.item.create", "previous_item_id": ["root"],
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "?"}]},
                })
            for text, after in (("And you?", None), ("Hi.", "root")):
                await conversation.handle({
                    "type": "conversation.item.create", "previous_item_id": after,
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
                })
            assert (await answer())["output"][0]["content"][0]["text"] == "Paris."
            assert llm.requests[0]["messages"][1]["content"] == "Hi.\nAnd you?"
            assert (await answer())["status"] == "failed"

            # Someone pressed the button and said nothing.
            conversation.add_speech("item_silent")
            await conversation.transcribed("item_silent", "")
            silent = await answer()
            assert (silent["status"], silent["output"]) == ("completed", [])
            assert len(llm.requests) == 2
        finally:
            await conversation.close()


@pytest.mark.asyncio
async def test_a_turn_whose_words_are_held_back_asks_for_them():
    options = DeepgramOptions(
        language=None, interim_results=False, vad_events=True, endpointing_ms=500, utterance_end_ms=None
    )
    log = EventLog()
    adapter = RealtimeTranscriptAdapter(log, options)
    await adapter.process_stream_event(AudioStreamEvent("speech_started", 0.2))
    await adapter.process_update(FrontData(buffer_transcription=" Bonjour"))
    await _pause(adapter, 1.0, 1.3)
    assert not adapter.wants_flush
    await adapter.process_stream_event(AudioStreamEvent("audio_advanced", 1.6))
    assert adapter.wants_flush

    await adapter.process_update(FrontData(lines=[_line(_token(0.2, 0.9, " Bonjour"))]))
    await adapter.process_stream_event(AudioStreamEvent("flush_complete", 1.6))
    (completed,) = log.of("conversation.item.input_audio_transcription.completed")
    assert completed["transcript"] == "Bonjour"


@pytest.mark.asyncio
@pytest.mark.parametrize("silence, flushes", [(None, 0), (object(), 1)])
async def test_a_late_decode_does_not_flush_the_next_sentence(fake_processor, silence, flushes):  # noqa: F811
    session = _RealtimeSession(RecordingWebSocket(), object(), _config())
    try:
        await session.append({"audio": "AAAA"})
        session.processor.current_silence = silence
        session.adapter.wants_flush = True
        await session.append({"audio": "AAAA"})
        assert session.processor.flushes.qsize() == flushes
        assert not session.adapter.wants_flush
    finally:
        for task in session.tasks:
            task.cancel()


@pytest.mark.asyncio
async def test_a_failed_answer_is_reported_and_the_session_goes_on(fake_processor, caplog):  # noqa: F811
    async with _llm() as llm:
        llm.answers = [500, ["Half", "<cut>"], ["Fine."]]
        async with _session(_config(llm.url)) as client:
            client.ask(_REALTIME)
            client.ask({"type": "conversation.item.create", "item": {
                "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}],
            }})
            results = []
            for _ in range(3):
                client.ask({"type": "response.create"})
                results.append((await client.until("response.done"))["response"])

    assert [response["status"] for response in results] == ["failed", "failed", "completed"]
    assert results[0]["status_details"]["error"]["message"] == "The language model server answered HTTP 500."
    assert results[1]["output"][0]["content"][0]["text"] == "Half"
    # What the LLM server said is for the operator only.
    assert "secret detail" in caplog.text
    assert "secret detail" not in json.dumps(client.sent)

    async with _session(_config()) as client:
        client.ask(_REALTIME)
        client.ask({"type": "response.create"})
        response = (await client.until("response.done"))["response"]
    assert response["status_details"]["error"]["message"] == "The language model server cannot be reached."


@pytest.mark.asyncio
async def test_one_answer_at_a_time_and_cancel(fake_processor):  # noqa: F811
    async with _llm() as llm:
        llm.answers = [["Once upon", None]]
        # The idle timeout is for clients that left, not for those that wait for an answer.
        async with _session(_config(llm.url, session_idle_timeout=0.2)) as client:
            client.ask(_REALTIME)
            client.ask({"type": "response.cancel"})
            assert (await client.until("error"))["error"]["code"] == "response_cancel_not_active"
            client.ask({"type": "response.create"})
            await client.until("response.output_text.delta")
            client.ask({"type": "response.create"})
            assert (await client.until("error"))["error"]["code"] == "conversation_already_has_active_response"
            await asyncio.sleep(0.4)
            client.ask({"type": "response.cancel"})
            response = (await client.until("response.done"))["response"]
            assert response["status_details"] == {"type": "cancelled", "reason": "client_cancelled"}
            await asyncio.wait_for(llm.hung_up.wait(), timeout=5)


_LIGHT = {"type": "function", "name": "light", "description": "Switch a light.", "parameters": {
    "type": "object", "properties": {"room": {"type": "string"}}, "required": ["room"],
}}


def _call(index, arguments, *, name=None, call_id=None):
    return {"tool_calls": [{"index": index, "id": call_id, "function": {"name": name, "arguments": arguments}}]}


@pytest.mark.asyncio
async def test_the_model_calls_tools_and_answers_with_their_results(fake_processor):  # noqa: F811
    pytest.importorskip("openai")
    from openai.types.realtime import RealtimeServerEvent
    from pydantic import TypeAdapter

    async with _llm() as llm:
        # Two calls in pieces, as vLLM sends them, then a whole one, as Ollama does, then the answer.
        llm.answers = [
            ["One moment.", _call(0, "", name="light", call_id="a"), _call(0, '{"room": "ki'), _call(0, 'tchen"}'),
             _call(1, '{"room": "hall"}', name="light", call_id="b")],
            [_call(0, "", name="time", call_id="a")],
            ["Both are on."],
        ]
        async with _session(_config(llm.url)) as client:
            client.ask({"type": "session.update", "session": {
                **_REALTIME["session"], "tools": [_LIGHT, {"type": "function", "name": "time"}],
            }})
            client.ask({"type": "conversation.item.create", "item": {
                "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Lights!"}],
            }})
            client.ask({"type": "response.create", "response": {"tool_choice": "required"}})
            output = (await client.until("response.done"))["response"]["output"]
            assert [item["type"] for item in output] == ["message", "function_call", "function_call"]
            assert [json.loads(item["arguments"])["room"] for item in output[1:]] == ["kitchen", "hall"]

            # Someone speaks before the second result is there.
            for item in (
                {"type": "function_call_output", "call_id": "a", "output": "on"},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Quick!"}]},
            ):
                client.ask({"type": "conversation.item.create", "item": item})
            client.ask({"type": "response.create"})
            (again,) = (await client.until("response.done"))["response"]["output"]
            assert again["arguments"] == "{}"
            assert again["call_id"] not in ("a", "b")  # this server counts from "a" in each answer

            for call_id, result in (("b", "on"), (again["call_id"], "noon")):
                client.ask({"type": "conversation.item.create", "item": {
                    "type": "function_call_output", "call_id": call_id, "output": result,
                }})
            client.ask({"type": "response.create", "response": {"tool_choice": "none"}})
            assert (await client.until("response.done"))["response"]["status"] == "completed"
            client.ask({"type": "conversation.item.create", "item": {
                "type": "function_call_output", "call_id": "unknown", "output": "on",
            }})
            assert (await client.until("error"))["error"]["param"] == "item.call_id"

    validator = TypeAdapter(RealtimeServerEvent)
    for event in client.sent:
        validator.validate_python(event)
    first, second, third = llm.requests
    assert first["tool_choice"] == "required"
    assert first["tools"][0] == {"type": "function", "function": {k: v for k, v in _LIGHT.items() if k != "type"}}
    assert "tool_choice" not in second and "tools" not in third

    def shape(request):
        return [(m["role"], m["content"], [c["id"] for c in m.get("tool_calls", [])]) for m in request["messages"][1:]]

    assert shape(second) == [
        ("user", "Lights!", []), ("assistant", "One moment.", ["a"]), ("tool", "on", []),
        ("assistant", "", ["b"]), ("tool", "No result yet.", []), ("assistant", "...", []), ("user", "Quick!", []),
    ]
    # The late result is where the model reads what is new.
    assert shape(third) == [
        ("user", "Lights!", []), ("assistant", "One moment.", ["a"]), ("tool", "on", []),
        ("assistant", "...", []), ("user", "Quick!", []),
        ("assistant", "", [again["call_id"]]), ("tool", "noon", []), ("assistant", "", ["b"]), ("tool", "on", []),
    ]


@pytest.mark.asyncio
async def test_a_call_that_is_cut_or_broken_is_never_run():
    async with _llm() as llm:
        half = _call(0, '{"room": ', name="light", call_id="a")
        llm.answers = [[half, None], [half], [_call(0, "{}", name="delete_everything")], ["Fine."]]
        log = EventLog()
        conversation = Conversation(log, _config(llm.url))
        conversation.options = {**conversation.options, "tools": [_LIGHT]}
        try:
            for attempt, status in enumerate(("cancelled", "failed", "failed", "completed"), 1):
                await conversation.handle({"type": "response.create"})
                async with asyncio.timeout(5):
                    if status == "cancelled":
                        while not log.of("response.function_call_arguments.delta"):
                            await asyncio.sleep(0.005)
                        await conversation.speech_started()
                    while len(log.of("response.done")) < attempt:
                        await asyncio.sleep(0.005)
                assert log.of("response.done")[-1]["response"]["status"] == status
        finally:
            await conversation.close()
    assert log.of("response.function_call_arguments.done") == []
    assert log.of("response.output_item.done")[0]["item"]["status"] == "incomplete"
    assert [message["role"] for message in llm.requests[-1]["messages"]] == ["system"]


@pytest.mark.asyncio
async def test_calls_without_ids_a_cut_emoji_and_a_silent_press(fake_processor, monkeypatch):  # noqa: F811
    monkeypatch.setattr(fake_processor, "words", ["", ""])
    async with _llm() as llm:
        llm.answers = [
            [_call(None, '{"room": "\ud83d', name="light"), _call(None, '\ude00"}', name="light"),
             _call(None, "", name="light"), _call(None, "{}", name="light"), _call(None, "", name="time")],
            ["Done."],
        ]
        async with _session(_config(llm.url)) as client:
            client.ask({"type": "session.update", "session": {
                **_REALTIME["session"], "tools": [_LIGHT, {"type": "function", "name": "time"}],
                "tool_choice": "required",
            }})
            client.ask({"type": "response.create"})
            output = (await client.until("response.done"))["response"]["output"]
            assert [item["arguments"] for item in output] == ['{"room": "😀"}', "{}", "{}"]
            for item in output:
                # A client that cuts a long result can cut an emoji.
                client.ask({"text": json.dumps({"type": "conversation.item.create", "item": {
                    "type": "function_call_output", "call_id": item["call_id"], "output": "on \ud83d",
                }})})
            client.ask({"type": "conversation.item.create", "previous_item_id": "root", "item": {
                "type": "function_call_output", "call_id": output[0]["call_id"], "output": "on",
            }})
            assert (await client.until("error"))["error"]["param"] == "previous_item_id"
            client.ask(_append(b"\0\0" * 4800))
            client.ask({"type": "input_audio_buffer.commit"})
            # The answer does not need other tools.
            client.ask({"type": "response.create", "response": {"tools": []}})
            assert (await client.until("response.done"))["response"]["output"][0]["content"][0]["text"] == "Done."
    assert [message["role"] for message in llm.requests[1]["messages"]] == [
        "system", "user", *["assistant", "tool"] * 3,
    ]
    assert llm.requests[1]["messages"][3]["content"] == "on ?"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "headers", "session", "param"),
    [
        (WhisperLiveKitConfig(), None, {}, "session.type"),
        (_config(), {"origin": "https://evil.example", "host": "localhost:8000"}, {}, "session.type"),
        (_config(), None, {"output_modalities": ["audio"]}, "session.output_modalities"),
        (_config(), None, {"tools": [{"type": "mcp"}]}, "session.tools"),
        (_config(), None, {"tool_choice": {"type": "function", "name": "f"}}, "session.tool_choice"),
    ],
)
async def test_conversations_that_cannot_work_are_refused(fake_processor, config, headers, session, param):  # noqa: F811
    async with _session(config, headers=headers) as client:
        client.ask({"type": "session.update", "session": {"type": "realtime", **session}})
        assert (await client.until("error"))["error"]["param"] == param
        client.ask({"type": "response.create"})
        assert (await client.until("error"))["error"]["code"] == "unsupported_event"


@pytest.mark.asyncio
@pytest.mark.parametrize(("origin", "allowed"), [("http://localhost:8000", ""), ("https://app.example", "https://app.example")])
async def test_the_page_of_the_server_and_allowed_origins_can_talk(fake_processor, origin, allowed):  # noqa: F811
    headers = {"origin": origin, "host": "localhost:8000"}
    async with _session(_config(cors_origins=allowed), headers=headers) as client:
        client.ask({"type": "session.update", "session": {"type": "realtime"}})
        session = (await client.until("session.updated"))["session"]
    assert session["type"] == "realtime"
    assert session["audio"]["input"]["turn_detection"]["create_response"] is True


def test_only_pages_of_this_server_may_use_the_model():
    def allowed(origin, host, client="127.0.0.1", **options):
        headers = {"host": host, **({"origin": origin} if origin else {})}
        websocket = SimpleNamespace(headers=headers, client=SimpleNamespace(host=client))
        return origin_allowed(websocket, _config(**options))

    assert allowed(None, "localhost:8000")
    assert allowed("http://localhost:8000", "localhost:8000")
    assert allowed("https://wlk.example", "wlk.example", client="203.0.113.7")
    assert not allowed("http://localhost:3000", "localhost:8000")
    # The name of another site, made to point to this machine.
    assert not allowed("http://evil.example:8000", "evil.example:8000")
    assert allowed("http://evil.example:8000", "localhost:8000", api_token="secret")


def test_the_page_offers_the_conversation_only_with_a_language_model():
    from whisperlivekit import get_inline_ui_html, parse_args

    assert 'id="messages"' not in get_inline_ui_html()
    page = get_inline_ui_html("a<b")
    assert page.count('id="messages"') == page.count('name="mode" value="conversation"') == 1
    assert "a&lt;b" in page
    assert "class RealtimeSocket" in page

    config = parse_args(["--llm-model", "qwen3", "--llm-options", '{"reasoning_effort": "none"}'])
    assert config.llm_url == "http://localhost:11434/v1"
    assert config.llm_options == {"reasoning_effort": "none"}
