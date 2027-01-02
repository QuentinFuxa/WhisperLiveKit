"""Conversation turns on /v2/listen, from words and pauses to the messages of the protocol."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from starlette.datastructures import QueryParams

from whisperlivekit import audio_processor as audio_processor_module
from whisperlivekit.deepgram_flux import FluxAdapter, FluxOptions, _ClientError, handle_deepgram_flux_websocket
from whisperlivekit.smart_turn import end_of_turn_confidence
from whisperlivekit.timed_objects import ASRToken, AudioStreamEvent, FrontData, Segment

EAGER = FluxOptions(eot_threshold=0.85, eager_eot_threshold=0.5)


class Call:
    """A caller whose words and pauses reach the adapter as the pipeline sends them."""

    def __init__(self, options=EAGER):
        self.sent = []
        self.tokens = []
        self.adapter = FluxAdapter(self._send, options)

    async def _send(self, message):
        self.sent.append(message)

    async def event(self, kind, timestamp, **fields):
        await self.adapter.process_stream_event(AudioStreamEvent(kind, timestamp, **fields))

    async def say(self, text, start, buffer=""):
        for index, word in enumerate(text.split()):
            self.tokens.append(ASRToken(start + index * 0.2, start + index * 0.2 + 0.2, f" {word}"))
        line = Segment(start=0.0, end=start + 1, text="", tokens=list(self.tokens), speaker=1)
        await self.adapter.process_update(FrontData(lines=[line], buffer_transcription=buffer))

    async def pause(self, start, *, probability=None, until=None):
        await self.event("silence_started", start)
        if probability is not None:
            await self.event("pause_judged", start, probability=probability)
        await self.event("silence_transcription_ready", start)
        if until is not None:
            await self.event("audio_advanced", until)

    def turns(self):
        return [
            (message["event"], message["turn_index"], message["transcript"])
            for message in self.sent
            if message["type"] == "TurnInfo" and message["event"] != "Update"
        ]


@pytest.mark.asyncio
async def test_a_draft_is_announced_then_dropped_or_confirmed():
    call = Call()
    await call.event("speech_started", 0.1)
    await call.say("", 0.1, buffer=" I would")
    await call.say("I would like", 0.2)
    await call.pause(1.0, probability=0.9, until=1.4)
    await call.event("speech_started", 1.5)
    await call.say("a joint account.", 1.6)
    await call.pause(2.5, probability=0.99, until=2.9)
    await call.event("audio_advanced", 4.0)
    await call.event("speech_started", 5.0)
    await call.say("Thanks", 5.0)

    assert call.turns() == [
        ("StartOfTurn", 0, "I would"),
        ("EagerEndOfTurn", 0, "I would like"),
        ("TurnResumed", 0, "I would like a joint account."),
        ("EagerEndOfTurn", 0, "I would like a joint account."),
        ("EndOfTurn", 0, "I would like a joint account."),
        ("StartOfTurn", 1, "Thanks"),
    ]
    assert [message["sequence_id"] for message in call.sent] == list(range(len(call.sent)))
    end = next(message for message in call.sent if message.get("trigger"))
    assert end["trigger"] == "model" and end["end_of_turn_confidence"] >= 0.85
    assert [word["word"] for word in end["words"]] == ["I", "would", "like", "a", "joint", "account."]
    assert end["words"][-1]["end"] == pytest.approx(2.2)


@pytest.mark.asyncio
async def test_noise_neither_starts_a_turn_nor_drops_a_draft():
    call = Call()
    await call.event("speech_started", 0.0)
    await call.say("", 0.0, buffer=" ...")
    await call.pause(0.5, until=8.0)
    assert call.turns() == []

    await call.event("speech_started", 8.0)
    await call.say("Yes", 8.0)
    await call.pause(8.5, until=9.0)
    await call.event("speech_started", 9.1)
    await call.pause(9.2, until=9.9)
    assert [event for event, _, _ in call.turns()] == ["StartOfTurn", "EagerEndOfTurn"]
    await call.event("audio_advanced", 10.5)
    assert call.turns()[2:] == [("EndOfTurn", 0, "Yes")]


@pytest.mark.asyncio
async def test_words_transcribed_late_still_end_their_turn_at_the_pause():
    call = Call()
    await call.event("speech_started", 0.0)
    await call.event("silence_started", 1.0)
    await call.event("speech_started", 4.0)
    # Backends place words up to a few tenths of a second late.
    await call.say("Goodbye", 1.1)
    await call.event("silence_transcription_ready", 1.0)
    await call.say("Wait", 4.1)

    assert call.turns() == [
        ("StartOfTurn", 0, "Goodbye"),
        ("EndOfTurn", 0, "Goodbye"),
        ("StartOfTurn", 1, "Wait"),
    ]


@pytest.mark.asyncio
async def test_a_word_that_follows_the_draft_replaces_it_once():
    call = Call()
    await call.event("speech_started", 0.0)
    await call.say("Fifteen thousand", 0.1)
    await call.pause(0.8, probability=0.9, until=1.2)
    await call.say("euros", 0.6)
    for step in range(25, 40):
        await call.event("audio_advanced", step / 20)

    assert call.turns() == [
        ("StartOfTurn", 0, "Fifteen thousand"),
        ("EagerEndOfTurn", 0, "Fifteen thousand"),
        ("TurnResumed", 0, "Fifteen thousand euros"),
        ("EagerEndOfTurn", 0, "Fifteen thousand euros"),
        ("EndOfTurn", 0, "Fifteen thousand euros"),
    ]


@pytest.mark.asyncio
async def test_a_turn_times_out_when_the_microphone_hears_no_more_words():
    call = Call(FluxOptions(eot_timeout_ms=500))
    await call.event("speech_started", 0.0)
    await call.say("Hello", 0.5)
    # A slow backend, or a long word: the caller may still be speaking.
    await call.event("audio_advanced", 4.9)
    assert not call.adapter.stalled()
    await call.event("audio_advanced", 5.1)
    assert call.adapter.stalled()
    await call.adapter.end_turn("timeout")
    assert call.turns()[-1] == ("EndOfTurn", 0, "Hello")
    assert call.sent[-1]["trigger"] == "timeout"
    assert not call.adapter.stalled()


@pytest.mark.asyncio
@pytest.mark.parametrize("forced", [True, False])
async def test_a_turn_ends_even_if_its_only_word_is_withdrawn(forced):
    call = Call()
    await call.event("speech_started", 0.0)
    await call.say("", 0.0, buffer=" Yeah.")
    await call.say("", 0.0)
    if forced:
        await call.adapter.end_turn("manual")
    else:
        await call.pause(0.5, until=3.0)
    assert call.turns() == [("StartOfTurn", 0, "Yeah."), ("EndOfTurn", 0, "")]


@pytest.mark.asyncio
async def test_turns_go_on_when_the_server_forgets_the_oldest_words():
    call = Call()
    for turn in range(4):
        start = 10.0 * turn
        # As --retention-seconds=15 does.
        call.tokens = [token for token in call.tokens if token.start >= start - 15]
        await call.event("speech_started", start)
        await call.say(f"Turn number {turn}", start)
        await call.pause(start + 1, until=start + 4)
    ends = [transcript for event, _, transcript in call.turns() if event == "EndOfTurn"]
    assert ends == [f"Turn number {turn}" for turn in range(4)]


def test_confidence_grows_with_the_pause_and_with_the_model():
    for probability in (None, 0.05, 0.99):
        values = [end_of_turn_confidence(seconds, probability) for seconds in (0, 0.2, 0.5, 1, 3)]
        assert values[0] == 0 and values == sorted(values) and values[-1] < 1
    assert end_of_turn_confidence(0.5, 0.0) < end_of_turn_confidence(0.5) < end_of_turn_confidence(0.5, 1.0)


AUDIO = "encoding=linear16&sample_rate=16000"


@pytest.mark.parametrize(("query", "expected"), [
    (f"model=flux-general-en&{AUDIO}", {"language": "en", "eager_eot_threshold": None}),
    (f"model=flux-general-en-v1.5&{AUDIO}", {"language": "en"}),
    (f"model=flux-general-multi&{AUDIO}", {"language": "auto"}),
    (f"model=flux-general-multi&language_hint=fr&{AUDIO}", {"language": "fr"}),
    (f"model=flux-general-multi&language_hint=fr&language_hint=en&{AUDIO}", {"language": "auto"}),
    (AUDIO, {"language": None}),
    (f"{AUDIO}&keyterm=Ada&keyterm=Lo+ve&eager_eot_threshold=0.4&eot_timeout_ms=700",
     {"keyterms": ("Ada", "Lo ve"), "eager_eot_threshold": 0.4, "eot_timeout_ms": 700}),
    ("encoding=mulaw&sample_rate=8000", {"encoding": "mulaw", "sample_rate": 8000}),
])
def test_queries_of_the_stock_clients(query, expected):
    options = FluxOptions.from_query_params(QueryParams(query))
    assert {name: getattr(options, name) for name in expected} == expected


@pytest.mark.parametrize(("query", "message"), [
    ("encoding=linear16", "sample_rate"),
    ("encoding=opus&sample_rate=16000", "encoding"),
    ("encoding=mulaw&sample_rate=16000", "sample_rate"),
    (f"model=flux-general-en&language_hint=fr&{AUDIO}", "language_hint"),
    (f"{AUDIO}&eot_threshold=0.2", "between"),
    (f"{AUDIO}&eot_threshold=nan", "between"),
    (f"{AUDIO}&eot_timeout_ms=1e999", "between"),
    (f"{AUDIO}&eager_eot_threshold=0.9", "above"),
])
def test_queries_the_server_cannot_honor(query, message):
    with pytest.raises(_ClientError, match=message):
        FluxOptions.from_query_params(QueryParams(query))


class FakeProcessor:
    """Answers the audio ``b"word"`` with that word."""

    sep = " "
    takes_vocabulary = True

    def __init__(self, *, stream_event_queue, **settings):
        type(self).last = self
        self.settings = settings
        self.events = stream_event_queue
        self.results = asyncio.Queue()
        self.tokens = []
        self.vocabulary = None

    async def create_tasks(self):
        async def results():
            while (update := await self.results.get()) is not None:
                if isinstance(update, AudioStreamEvent):
                    await self.events.put(update)
                else:
                    yield update

        return results()

    async def process_audio(self, pcm):
        if pcm == b"too much":
            self.overload_error = "Transcription backlog did not clear."
            raise RuntimeError("queue closed")
        if pcm:
            self.tokens.append(ASRToken(len(self.tokens), len(self.tokens) + 0.5, f" {pcm.decode()}"))
            line = Segment(start=0.0, end=1.0, text="", tokens=list(self.tokens), speaker=1)
            await self.results.put(FrontData(lines=[line]))
        else:
            await self.results.put(None)

    async def request_flush(self, ref=None):
        # After the words that came before it, as the pipeline does.
        await self.results.put(AudioStreamEvent("flush_complete", 0.0, ref=ref))
        return True

    def set_vocabulary(self, phrases):
        if not self.takes_vocabulary:
            raise ValueError("This server's backend takes no vocabulary.")
        self.vocabulary = phrases

    async def cleanup(self):
        self.results = None


class FakeWebSocket:
    def __init__(self, query, *incoming):
        self.query_params = QueryParams(query)
        self.incoming = list(incoming)
        self.sent = []
        self.closed = None

    async def accept(self):
        pass

    async def receive(self):
        if not self.incoming:
            await asyncio.Event().wait()
        message = self.incoming.pop(0)
        if isinstance(message, bytes):
            return {"type": "websocket.receive", "bytes": message}
        return {"type": "websocket.receive", "text": json.dumps(message)}

    async def send_json(self, message):
        self.sent.append(message)

    async def close(self, code=1000, reason=None):
        self.closed = code


async def _session(monkeypatch, query, *incoming, **config):
    monkeypatch.setattr(audio_processor_module, "AudioProcessor", FakeProcessor)
    websocket = FakeWebSocket(query, *incoming)
    await asyncio.wait_for(handle_deepgram_flux_websocket(
        websocket, SimpleNamespace(smart_turn=None), SimpleNamespace(**{"vac": True, "backend": "fake", **config})
    ), 5)
    return websocket


@pytest.mark.asyncio
async def test_a_session_forces_turns_reconfigures_and_closes_on_an_open_turn(monkeypatch):
    websocket = await _session(
        monkeypatch,
        f"model=flux-general-en&{AUDIO}&keyterm=Ada",
        {"type": "ForceEndTurn"},
        b"hello", {"type": "ForceEndTurn"},
        {"type": "Configure", "thresholds": {"eager_eot_threshold": 0.4, "eot_threshold": None},
         "keyterms": ["Grace"], "language_hints": None},
        {"type": "Configure", "thresholds": {"eot_threshold": 0.3}},
        {"type": "Configure", "language_hints": ["fr"]},
        b"again", {"type": "CloseStream"},
    )

    assert websocket.closed == 1000
    assert FakeProcessor.last.settings["language"] == "en"
    assert FakeProcessor.last.vocabulary == ["Grace"]
    turns = [message for message in websocket.sent if message["type"] == "TurnInfo"]
    assert [(turn["event"], turn["transcript"], turn.get("trigger")) for turn in turns] == [
        ("StartOfTurn", "hello", None),
        ("EndOfTurn", "hello", "manual"),
        ("StartOfTurn", "again", None),
    ]
    others = [message for message in websocket.sent if message["type"] != "TurnInfo"]
    assert sorted((message["type"], message.get("code")) for message in others[1:]) == [
        ("ConfigureFailure", "INVALID_CONFIGURE"),
        ("ConfigureFailure", "INVALID_CONFIGURE"),
        ("ConfigureSuccess", None),
        ("Warning", "FORCE_END_TURN_NO_ACTIVE_TURN"),
    ]
    assert others[0]["type"] == "Connected"
    success = next(message for message in others if message["type"] == "ConfigureSuccess")
    assert success["thresholds"] == {"eot_threshold": 0.7, "eager_eot_threshold": 0.4, "eot_timeout_ms": 5000}
    assert success["keyterms"] == ["Grace"]


@pytest.mark.asyncio
async def test_a_turn_forced_just_before_the_end_of_the_stream_still_ends(monkeypatch):
    websocket = await _session(monkeypatch, AUDIO, b"bye", {"type": "ForceEndTurn"}, {"type": "CloseStream"})
    assert [message.get("event") for message in websocket.sent] == [None, "StartOfTurn", "EndOfTurn"]
    assert websocket.closed == 1000


@pytest.mark.asyncio
async def test_a_session_says_what_it_cannot_do(monkeypatch):
    refused = await _session(monkeypatch, "encoding=opus&sample_rate=16000")
    assert refused.sent[0]["type"] == "Error" and refused.closed == 4400
    no_vac = await _session(monkeypatch, AUDIO, vac=False)
    assert "no-vac" in no_vac.sent[0]["description"] and no_vac.closed == 4400
    diarization = await _session(monkeypatch, AUDIO, diarization=True)
    assert "diarization" in diarization.sent[0]["description"] and diarization.closed == 4400
    idle = await _session(monkeypatch, AUDIO, session_idle_timeout=0.01)
    assert idle.sent[-1]["code"] == "SESSION_IDLE_TIMEOUT" and idle.closed == 1001

    overloaded = await _session(monkeypatch, AUDIO, b"too much")
    assert "backlog" in overloaded.sent[-1]["description"] and overloaded.closed == 1011

    monkeypatch.setattr(FakeProcessor, "takes_vocabulary", False)
    no_keyterms = await _session(monkeypatch, f"{AUDIO}&keyterm=Ada", {"type": "CloseStream"})
    assert [message["type"] for message in no_keyterms.sent] == ["Connected", "Warning"]
