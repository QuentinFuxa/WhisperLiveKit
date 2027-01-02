"""HTTP/WebSocket contracts, export formats, and request cleanup."""

import asyncio
import importlib
import json
import sys
from types import SimpleNamespace

import pytest


def _import_basic_server(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["whisperlivekit-server"])
    return importlib.import_module("whisperlivekit.basic_server")


@pytest.mark.asyncio
async def test_native_websocket_passes_context_and_advertises_capability(monkeypatch):
    from fastapi import WebSocketDisconnect
    from starlette.websockets import WebSocketState

    basic_server = _import_basic_server(monkeypatch)
    processor_kwargs = []
    cleaned = []

    class RecordingSocket:
        application_state = WebSocketState.CONNECTED
        client_state = WebSocketState.CONNECTED
        query_params = {
            "language": "fr",
            "context": "WhisperLiveKit, Qwen3-ASR",
        }
        headers = {}

        def __init__(self):
            self.sent = []
            self.accepted = False

        async def accept(self):
            self.accepted = True

        async def send_json(self, message):
            self.sent.append(message)

        async def receive(self):
            return {"type": "websocket.disconnect", "code": 1000}

        async def close(self, code, **kwargs):
            self.closed = code

    class EmptyProcessor:
        def __init__(self, **kwargs):
            processor_kwargs.append(kwargs)

        async def create_tasks(self):
            async def results():
                if False:
                    yield None

            return results()

        async def cleanup(self):
            cleaned.append(True)

    asr = SimpleNamespace(backend_choice="faster-whisper")
    monkeypatch.setattr(
        basic_server,
        "transcription_engine",
        SimpleNamespace(
            args=SimpleNamespace(
                backend="faster-whisper",
                backend_policy="localagreement",
            ),
            asr=asr,
        ),
    )
    monkeypatch.setattr(basic_server, "_API_TOKEN", None)
    monkeypatch.setattr(basic_server, "AudioProcessor", EmptyProcessor)
    websocket = RecordingSocket()

    await basic_server.websocket_endpoint(websocket)

    assert websocket.accepted
    assert processor_kwargs[0]["language"] == "fr"
    assert processor_kwargs[0]["context"] == "WhisperLiveKit, Qwen3-ASR"
    config_message = next(m for m in websocket.sent if m["type"] == "config")
    assert config_message["context"] == {
        "supported": True,
        "maxCharacters": 1000,
        "backend": "faster-whisper",
    }
    assert cleaned == [True]

    async def fail_startup(self):
        raise RuntimeError("model failed during startup")
    monkeypatch.setattr(EmptyProcessor, "create_tasks", fail_startup)
    failed = RecordingSocket()
    await basic_server.websocket_endpoint(failed)
    assert failed.closed == 1011
    assert failed.sent[-1]["type"] == "error"
    assert cleaned == [True, True]

    async def disconnect_during_accept(self):
        raise WebSocketDisconnect()
    monkeypatch.setattr(RecordingSocket, "accept", disconnect_during_accept)
    await basic_server.websocket_endpoint(RecordingSocket())
    assert cleaned == [True, True, True]


@pytest.mark.asyncio
async def test_openai_rest_rejects_unsupported_context_before_expensive_work(
    monkeypatch,
):
    basic_server = _import_basic_server(monkeypatch)
    expensive_calls = []

    class UnreadUpload:
        async def read(self, size=-1):
            expensive_calls.append("read")
            return b"encoded audio"

    async def forbidden_conversion(audio_bytes):
        expensive_calls.append("convert")
        return audio_bytes

    class ForbiddenAudioProcessor:
        def __init__(self, **kwargs):
            expensive_calls.append("asr")

    monkeypatch.setattr(
        basic_server,
        "transcription_engine",
        SimpleNamespace(
            args=SimpleNamespace(
                backend="qwen3-streaming",
                backend_policy="simulstreaming",
            ),
            asr=SimpleNamespace(),
        ),
    )
    monkeypatch.setattr(basic_server, "_API_TOKEN", None)
    monkeypatch.setattr(basic_server, "_convert_to_pcm", forbidden_conversion)
    monkeypatch.setattr(basic_server, "AudioProcessor", ForbiddenAudioProcessor)

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await basic_server.create_transcription(
            request=SimpleNamespace(headers={}),
            file=UnreadUpload(),
            model="ignored",
            language="en",
            prompt="must not be ignored",
            response_format="json",
            timestamp_granularities=None,
        )

    assert exc_info.value.status_code == 400
    assert "not supported by backend 'qwen3-streaming'" in exc_info.value.detail
    assert expensive_calls == []


def test_openai_rest_diarized_json_preserves_speaker_labels(monkeypatch):
    basic_server = _import_basic_server(monkeypatch)

    front_data = SimpleNamespace(
        to_dict=lambda: {
            "lines": [
                {"text": "hello", "start": "0:00:00.00", "end": "0:00:02.10", "speaker": 1},
                {"text": "", "start": "0:00:02.10", "end": "0:00:05.10", "speaker": -2},
                {"text": "hi", "start": "0:00:05.10", "end": "0:00:06.00", "speaker": 2},
            ]
        }
    )

    payload = basic_server._format_openai_response(front_data, "diarized_json", "en", 6.0)

    assert payload == {
        "task": "transcribe",
        "duration": 6.0,
        "text": "A: hello\nB: hi",
        "segments": [
            {
                "type": "transcript.text.segment",
                "id": "seg_001",
                "start": 0.0,
                "end": 2.1,
                "text": "hello",
                "speaker": "A",
            },
            {
                "type": "transcript.text.segment",
                "id": "seg_002",
                "start": 5.1,
                "end": 6.0,
                "text": "hi",
                "speaker": "B",
            },
        ],
        "usage": {
            "type": "duration",
            "seconds": 6,
        },
    }


def test_openai_rest_verbose_json_shape_remains_without_speaker(monkeypatch):
    basic_server = _import_basic_server(monkeypatch)

    front_data = SimpleNamespace(
        to_dict=lambda: {
            "lines": [
                {"text": "hello world", "start": "0:00:00.00", "end": "0:00:02.00", "speaker": 1},
            ]
        }
    )

    payload = basic_server._format_openai_response(front_data, "verbose_json", "en", 2.0)

    assert payload["segments"] == [
        {
            "id": 0,
            "start": 0.0,
            "end": 2.0,
            "text": "hello world",
        }
    ]
    assert "speaker" not in payload["segments"][0]
    assert payload["usage"] == {
        "type": "duration",
        "seconds": 2,
    }


def test_openai_rest_verbose_json_uses_real_asr_token_timestamps(monkeypatch):
    """verbose_json should emit real per-word timestamps from ASRToken, not fabricated."""
    from whisperlivekit.timed_objects import ASRToken, FrontData, Segment

    basic_server = _import_basic_server(monkeypatch)

    tokens = [
        ASRToken(start=0.0, end=0.5, text="hello"),
        ASRToken(start=0.5, end=1.2, text="world"),
        ASRToken(start=1.2, end=2.0, text="there"),
    ]
    seg = Segment(start=0.0, end=2.0, text="hello world there", speaker=1, tokens=tokens)
    front_data = FrontData(lines=[seg])

    payload = basic_server._format_openai_response(front_data, "verbose_json", "en", 2.0)

    assert payload["words"] == [
        {"word": "hello", "start": 0.0, "end": 0.5},
        {"word": "world", "start": 0.5, "end": 1.2},
        {"word": "there", "start": 1.2, "end": 2.0},
    ]


def test_openai_rest_verbose_json_returns_whole_words(monkeypatch):
    """Under SimulStreaming, punctuation and the rest of a word are tokens of their own."""
    from fastapi.testclient import TestClient

    from whisperlivekit.config import WhisperLiveKitConfig
    from whisperlivekit.timed_objects import ASRToken, FrontData, Segment

    basic_server = _import_basic_server(monkeypatch)
    tokens = [
        ASRToken(0.0, 0.4, " A"), ASRToken(0.4, 0.9, " plant"), ASRToken(0.9, 1.2, "able"),
        ASRToken(1.2, 1.6, " seed"), ASRToken(1.6, 1.7, ","), ASRToken(1.7, 2.0, " $3"),
        ASRToken(2.0, 2.4, ".50"), ASRToken(2.4, 2.5, "."),
    ]

    class Processor:
        sep = ""

        def __init__(self, **kwargs):
            pass

        async def create_tasks(self):
            async def results():
                yield FrontData(lines=[Segment.from_tokens(tokens)])
            return results()

        async def process_audio(self, data):
            pass

        async def cleanup(self):
            pass

    async def pcm(audio_bytes):
        return bytes(32000 * 3)

    monkeypatch.setattr(basic_server, "AudioProcessor", Processor)
    monkeypatch.setattr(basic_server, "_convert_to_pcm", pcm)
    client = TestClient(basic_server.create_app(WhisperLiveKitConfig()))
    body = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"audio")},
        data={"response_format": "verbose_json"},
    ).json()

    assert body["text"] == "A plantable seed, $3.50."
    assert body["words"] == [
        {"word": "A", "start": 0.0, "end": 0.4},
        {"word": "plantable", "start": 0.4, "end": 1.2},
        {"word": "seed,", "start": 1.2, "end": 1.6},
        {"word": "$3.50.", "start": 1.7, "end": 2.4},
    ]


def test_openai_rest_verbose_json_falls_back_to_interpolation_without_tokens(monkeypatch):
    """When Segment.tokens is None, verbose_json falls back to interpolated timestamps."""
    from whisperlivekit.timed_objects import FrontData, Segment

    basic_server = _import_basic_server(monkeypatch)

    seg = Segment(start=0.0, end=2.0, text="hello world", speaker=1, tokens=None)
    front_data = FrontData(lines=[seg])

    payload = basic_server._format_openai_response(front_data, "verbose_json", "en", 2.0)

    # Two words, evenly distributed across 2 seconds
    assert payload["words"] == [
        {"word": "hello", "start": 0.0, "end": 1.0},
        {"word": "world", "start": 1.0, "end": 2.0},
    ]


def test_openai_rest_keeps_words_after_the_last_diarized_audio(monkeypatch):
    """Words that never got a speaker stay in a buffer and must reach every format."""
    from whisperlivekit.timed_objects import ASRToken, FrontData, SpeakerSegment, State
    from whisperlivekit.tokens_alignment import TokensAlignment

    basic_server = _import_basic_server(monkeypatch)

    state = State(
        new_tokens=[
            ASRToken(start=0.0, end=0.5, text="Hello"),
            ASRToken(start=0.5, end=0.9, text=" there"),
            ASRToken(start=1.0, end=1.4, text=" and"),
            ASRToken(start=1.4, end=1.8, text=" goodbye"),
        ],
        new_diarization=[SpeakerSegment(start=0.0, end=0.95, speaker=0)],
    )
    alignment = TokensAlignment(state, SimpleNamespace(diarization=True), "")
    alignment.update()
    lines, buffer_diarization, _ = alignment.get_lines(diarization=True, audio_time=2.0)
    front_data = FrontData(lines=lines, buffer_diarization=buffer_diarization)

    def render(response_format):
        return basic_server._format_openai_response(front_data, response_format, "en", 2.0)

    assert render("text") == "Hello there and goodbye"
    assert render("json")["text"] == "Hello there and goodbye"
    assert render("srt") == (
        "1\n00:00:00,000 --> 00:00:00,900\nHello there\n\n"
        "2\n00:00:00,900 --> 00:00:02,000\nand goodbye\n"
    )
    assert render("vtt").count(" --> ") == 2

    verbose = render("verbose_json")
    assert verbose["text"] == "Hello there and goodbye"
    assert [word["word"] for word in verbose["words"]] == ["Hello", "there", "and", "goodbye"]
    assert verbose["segments"][-1] == {"id": 1, "start": 0.9, "end": 2.0, "text": "and goodbye"}

    # No speaker is invented for the unattributed words.
    diarized = render("diarized_json")
    assert diarized["text"] == "A: Hello there\nand goodbye"
    assert [segment["text"] for segment in diarized["segments"]] == ["Hello there"]


@pytest.mark.parametrize(
    ("fmt", "duration", "expected"),
    [
        ("srt", 2.0, "1\n00:00:00,500 --> 00:00:02,000\nHello there\n"),
        ("vtt", 2.004, "WEBVTT\n\n00:00:00.500 --> 00:00:02.000\nHello there\n"),
    ],
)
def test_openai_rest_keeps_buffered_words_in_the_last_cue_when_no_time_remains(
    monkeypatch, fmt, duration, expected
):
    from whisperlivekit.timed_objects import FrontData, Segment

    basic_server = _import_basic_server(monkeypatch)
    front_data = FrontData(
        lines=[Segment(start=0.5, end=2.0, text="Hello", speaker=1)],
        buffer_transcription=" there",
    )

    assert basic_server._format_openai_response(front_data, fmt, "en", duration) == expected


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [
        (
            "srt",
            "1\n00:00:00,000 --> 00:00:01,500\nHow are you?\n\n"
            "2\n00:00:01,500 --> 00:00:02,500\nFine, thanks.\n",
        ),
        (
            "vtt",
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHow are you?\n\n"
            "00:00:01.500 --> 00:00:02.500\nFine, thanks.\n",
        ),
    ],
)
def test_subtitles_have_one_cue_per_sentence(monkeypatch, fmt, expected):
    """A line runs until a pause or a speaker change, which can take minutes."""
    from whisperlivekit.cli import _format_subtitle
    from whisperlivekit.test_harness import TestState
    from whisperlivekit.timed_objects import ASRToken, FrontData, Segment

    basic_server = _import_basic_server(monkeypatch)
    words = [" How", " are", " you?", " Fine,", " thanks."]
    tokens = [ASRToken(start=i / 2, end=(i + 1) / 2, text=word) for i, word in enumerate(words)]
    front_data = FrontData(lines=[Segment.from_tokens(tokens)])

    assert basic_server._format_openai_response(front_data, fmt, "en", 2.5) == expected
    assert _format_subtitle(TestState.from_front_data(front_data), fmt, duration=2.5) == expected


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        # A sentence of less than a second shares its cue with the next one.
        (
            [(0, " Yes."), (0.5, " We"), (1, " can."), (1.5, " (Now"), (2, " go.)"), (2.5, " Good.")],
            [(0, 1.5, "Yes. We can."), (1.5, 2.5, "(Now go.)"), (2.5, 3, "Good.")],
        ),
        # A pause too short to end the line. A cue shows for at least a second.
        ([(0, " Wait"), (4, " here")], [(0, 1, "Wait"), (4, 4.5, "here")]),
        # Punctuation that is a word of its own stays with the word before it.
        (
            [(0, " Ça"), (0.5, " va"), (1, " ?"), (3, " Oui"), (3.5, ".")],
            [(0, 1, "Ça va ?"), (3, 4, "Oui.")],
        ),
        (
            [(0, "元気"), (0.5, "です"), (1, "か"), (1.5, "。"), (2, "はい"), (2.5, "。")],
            [(0, 1.5, "元気ですか。"), (2, 3, "はい。")],
        ),
        # 20 seconds and 200 characters without a sentence mark.
        (
            [(i / 2, " word") for i in range(40)],
            [
                (0, 6.5, " ".join(["word"] * 13)),
                (6.5, 13, " ".join(["word"] * 13)),
                (13, 20, " ".join(["word"] * 14)),
            ],
        ),
    ],
)
def test_subtitle_cues_of_one_line(words, expected):
    from whisperlivekit.timed_objects import ASRToken, Segment
    from whisperlivekit.tokens_alignment import TokensAlignment

    line = Segment.from_tokens([ASRToken(start=start, end=start + 0.5, text=text) for start, text in words])
    cues = TokensAlignment.subtitle_cues(line.start, line.end, line.text, line.tokens)

    assert [(cue.start, cue.end, cue.text) for cue in cues] == expected


@pytest.mark.parametrize(
    ("before", "after", "transcript"),
    [
        ([" Good", " morning", "."], [" Let", " us", " start", "."], "Good morning. Let us start."),
        (["Good", " morning."], ["(laughs)", " Yes"], "Good morning. (laughs) Yes"),
        (["こんにちは", "。"], ["元気", "です", "か", "。"], "こんにちは。元気ですか。"),
    ],
)
def test_transcript_spacing_across_a_pause(monkeypatch, before, after, transcript):
    """Whisper words carry their own leading space, so lines must not add a second one."""
    from whisperlivekit.cli import _final_text
    from whisperlivekit.mcp_server import format_transcript
    from whisperlivekit.test_harness import TestState
    from whisperlivekit.timed_objects import ASRToken, FrontData, Silence, State
    from whisperlivekit.tokens_alignment import TokensAlignment

    basic_server = _import_basic_server(monkeypatch)
    state = State(
        new_tokens=[
            *(ASRToken(start=i, end=i + 1, text=text) for i, text in enumerate(before)),
            Silence(start=10, end=20, has_ended=True),
            *(ASRToken(start=20 + i, end=21 + i, text=text) for i, text in enumerate(after)),
        ],
    )
    alignment = TokensAlignment(state, SimpleNamespace(diarization=False), "")
    alignment.update()
    lines, _, _ = alignment.get_lines(audio_time=30)
    front_data = FrontData(lines=lines)

    assert basic_server._format_openai_response(front_data, "text", "en", 30) == transcript
    assert basic_server._format_openai_response(front_data, "json", "en", 30)["text"] == transcript
    assert json.loads(format_transcript(front_data, "json", 30, "en", False))["text"] == transcript
    assert _final_text(TestState.from_front_data(front_data)) == transcript


@pytest.mark.parametrize(
    ("sep", "waiting", "hypothesis", "transcript"),
    [
        # SimulStreaming can decode a word over two steps.
        ("", " a plant", "able seed", "Hello. a plantable seed"),
        # Voxtral sends its pending words without a leading space.
        (" ", " a plantable", "seed", "Hello. a plantable seed"),
    ],
)
def test_transcript_spacing_between_the_two_buffers(monkeypatch, sep, waiting, hypothesis, transcript):
    from whisperlivekit.mcp_server import format_transcript
    from whisperlivekit.timed_objects import ASRToken, FrontData, Segment
    from whisperlivekit.wyoming_server import _transcript_text

    basic_server = _import_basic_server(monkeypatch)
    front_data = FrontData(
        lines=[Segment.from_tokens([ASRToken(0.0, 1.0, " Hello.")])],
        buffer_diarization=waiting,
        buffer_transcription=hypothesis,
    )

    assert basic_server._format_openai_response(front_data, "text", "en", 3, sep=sep) == transcript
    assert json.loads(format_transcript(front_data, "json", 3, "en", False, sep=sep))["text"] == transcript
    assert _transcript_text(front_data, sep)[0] == transcript


def test_openai_rest_keeps_text_without_finalized_lines(monkeypatch):
    from whisperlivekit.timed_objects import FrontData

    basic_server = _import_basic_server(monkeypatch)
    front_data = FrontData(buffer_transcription=" hi there")

    assert basic_server._format_openai_response(front_data, "json", "en", 1.2)["text"] == "hi there"
    assert basic_server._format_openai_response(front_data, "srt", "en", 1.2) == (
        "1\n00:00:00,000 --> 00:00:01,200\nhi there\n"
    )


def test_openai_rest_diarized_json_rejects_when_diarization_disabled(monkeypatch):
    """diarized_json without diarization enabled should raise 400, not fake speaker labels."""
    basic_server = _import_basic_server(monkeypatch)

    front_data = SimpleNamespace(
        to_dict=lambda: {
            "lines": [
                {"text": "hello", "start": "0:00:00.00", "end": "0:00:02.00", "speaker": 1},
            ]
        }
    )

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        basic_server._format_openai_response(
            front_data, "diarized_json", "en", 2.0, diarization_enabled=False
        )
    assert exc_info.value.status_code == 400
    assert "diarization" in exc_info.value.detail.lower()


@pytest.mark.asyncio
async def test_openai_rest_rejects_diarized_json_before_expensive_work(monkeypatch):
    basic_server = _import_basic_server(monkeypatch)
    expensive_calls = []

    class UnreadUpload:
        async def read(self, size=-1):
            expensive_calls.append("read")
            return b"encoded audio"

    async def forbidden_conversion(audio_bytes):
        expensive_calls.append("convert")
        return audio_bytes

    class ForbiddenAudioProcessor:
        def __init__(self, **kwargs):
            expensive_calls.append("asr")

    monkeypatch.setattr(basic_server, "_API_TOKEN", None)
    monkeypatch.setattr(basic_server.config, "diarization", False)
    monkeypatch.setattr(basic_server, "_convert_to_pcm", forbidden_conversion)
    monkeypatch.setattr(basic_server, "AudioProcessor", ForbiddenAudioProcessor)

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await basic_server.create_transcription(
            request=SimpleNamespace(headers={}),
            file=UnreadUpload(),
            model="ignored",
            language="en",
            prompt="",
            response_format="diarized_json",
            timestamp_granularities=None,
        )

    assert exc_info.value.status_code == 400
    assert expensive_calls == []


@pytest.mark.asyncio
async def test_openai_rest_rejects_unknown_response_format_before_expensive_work(monkeypatch):
    basic_server = _import_basic_server(monkeypatch)
    expensive_calls = []

    class UnreadUpload:
        async def read(self, size=-1):
            expensive_calls.append("read")
            return b"encoded audio"

    async def forbidden_conversion(audio_bytes):
        expensive_calls.append("convert")
        return audio_bytes

    class ForbiddenAudioProcessor:
        def __init__(self, **kwargs):
            expensive_calls.append("asr")

    monkeypatch.setattr(basic_server, "_API_TOKEN", None)
    monkeypatch.setattr(basic_server, "_convert_to_pcm", forbidden_conversion)
    monkeypatch.setattr(basic_server, "AudioProcessor", ForbiddenAudioProcessor)

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await basic_server.create_transcription(
            request=SimpleNamespace(headers={}),
            file=UnreadUpload(),
            model="ignored",
            language="en",
            prompt="",
            response_format="xml",
            timestamp_granularities=None,
        )

    assert exc_info.value.status_code == 400
    assert "Unsupported response_format='xml'" in exc_info.value.detail
    assert expensive_calls == []


@pytest.mark.parametrize(
    ("response_format", "expected_body"),
    [
        (
            "json",
            {
                "text": "",
                "usage": {"type": "duration", "seconds": 1},
            },
        ),
        (
            "verbose_json",
            {
                "task": "transcribe",
                "language": "en",
                "duration": 1.0,
                "text": "",
                "words": [],
                "segments": [],
                "usage": {"type": "duration", "seconds": 1},
            },
        ),
        (
            "diarized_json",
            {
                "task": "transcribe",
                "duration": 1.0,
                "text": "",
                "segments": [],
                "usage": {"type": "duration", "seconds": 1},
            },
        ),
        ("text", ""),
        ("srt", ""),
        ("vtt", "WEBVTT\n"),
    ],
)
@pytest.mark.asyncio
async def test_openai_rest_empty_result_uses_requested_formatter(
    monkeypatch,
    response_format,
    expected_body,
):
    from whisperlivekit.timed_objects import FrontData

    basic_server = _import_basic_server(monkeypatch)
    formatted_inputs = []
    processor_kwargs = []
    real_formatter = basic_server._format_openai_response

    class EncodedUpload:
        async def read(self, size=-1):
            return b"encoded audio"

    class EmptyResults:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    class EmptyAudioProcessor:
        def __init__(self, **kwargs):
            processor_kwargs.append(kwargs)
            self.is_pcm_input = False

        async def create_tasks(self):
            return EmptyResults()

        async def process_audio(self, audio_bytes):
            pass

        async def cleanup(self):
            pass

    async def fake_conversion(audio_bytes):
        assert audio_bytes == b"encoded audio"
        return b"\0" * 32_000

    def tracking_formatter(*args, **kwargs):
        formatted_inputs.append(args[0])
        return real_formatter(*args, **kwargs)

    monkeypatch.setattr(basic_server, "_API_TOKEN", None)
    monkeypatch.setattr(basic_server.config, "diarization", True)
    monkeypatch.setattr(basic_server, "_convert_to_pcm", fake_conversion)
    monkeypatch.setattr(basic_server, "AudioProcessor", EmptyAudioProcessor)
    monkeypatch.setattr(basic_server, "_format_openai_response", tracking_formatter)

    response = await basic_server.create_transcription(
        request=SimpleNamespace(headers={}),
        file=EncodedUpload(),
        model="ignored",
        language="en",
        prompt="WhisperLiveKit, Qwen3-ASR",
        response_format=response_format,
        timestamp_granularities=None,
    )

    assert len(formatted_inputs) == 1
    assert processor_kwargs[0]["context"] == "WhisperLiveKit, Qwen3-ASR"
    assert isinstance(formatted_inputs[0], FrontData)
    assert formatted_inputs[0].lines == []
    if isinstance(expected_body, dict):
        assert json.loads(response.body) == expected_body
    else:
        assert response.body.decode() == expected_body


@pytest.mark.parametrize(
    "server, requested, detected, reported",
    [
        ("auto", None, "fr", "fr"),
        (None, None, "fr", "fr"),
        ("de", None, None, "de"),
        ("de", "auto", "fr", "fr"),
        ("de", "auto", None, "unknown"),
        ("de", "es", "fr", "es"),
    ],
)
def test_openai_rest_verbose_json_reports_the_language_used(monkeypatch, server, requested, detected, reported):
    from fastapi.testclient import TestClient

    from whisperlivekit.config import WhisperLiveKitConfig
    from whisperlivekit.timed_objects import ASRToken, FrontData, Segment

    basic_server = _import_basic_server(monkeypatch)

    class Processor:
        def __init__(self, **kwargs):
            pass

        async def create_tasks(self):
            async def results():
                yield FrontData(lines=[
                    Segment(start=0.0, end=1.0, speaker=-2),
                    Segment.from_tokens([ASRToken(1.0, 2.0, "bonjour", detected_language=detected)]),
                ])
            return results()

        async def process_audio(self, data):
            pass

        async def cleanup(self):
            pass

    async def pcm(audio_bytes):
        return bytes(32000 * 2)

    monkeypatch.setattr(basic_server, "AudioProcessor", Processor)
    monkeypatch.setattr(basic_server, "_convert_to_pcm", pcm)
    client = TestClient(basic_server.create_app(WhisperLiveKitConfig(lan=server)))
    data = {"response_format": "verbose_json"}
    if requested:
        data["language"] = requested
    body = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"audio")}, data=data).json()

    assert body["language"] == reported


def test_openai_rest_json_includes_duration_usage(monkeypatch):
    basic_server = _import_basic_server(monkeypatch)

    front_data = SimpleNamespace(
        to_dict=lambda: {
            "lines": [
                {"text": "hello world", "start": "0:00:00.00", "end": "0:00:02.00", "speaker": 1},
            ]
        }
    )

    payload = basic_server._format_openai_response(front_data, "json", "en", 2.4)

    assert payload == {
        "text": "hello world",
        "usage": {
            "type": "duration",
            "seconds": 2,
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["startup", "feed", "cancel", "timeout", "result"])
async def test_rest_request_always_releases_its_pipeline(monkeypatch, failure):
    from fastapi import HTTPException

    from whisperlivekit.timed_objects import FrontData

    server = _import_basic_server(monkeypatch)
    started = asyncio.Event()
    cleaned = []
    collectors = []

    class Processor:
        def __init__(self, **kwargs):
            assert kwargs["pcm_input"] is True

        async def create_tasks(self):
            if failure == "startup":
                raise RuntimeError("startup failed")
            async def results():
                collectors.append(asyncio.current_task())
                if failure == "result":
                    yield FrontData(status="error", error="backend failed")
                else:
                    await asyncio.Event().wait()
            return results()

        async def process_audio(self, data):
            started.set()
            if failure == "feed":
                raise RuntimeError("feed failed")
            if failure != "result":
                await asyncio.Event().wait()

        async def cleanup(self):
            cleaned.append(True)

    async def convert(_): return bytes(3200)
    async def read(size): return b"encoded"
    monkeypatch.setattr(server, "AudioProcessor", Processor)
    monkeypatch.setattr(server, "_convert_to_pcm", convert)
    monkeypatch.setattr(server, "_API_TOKEN", None)
    monkeypatch.setattr(server.config, "rest_timeout", 0.05)
    request = asyncio.create_task(server.create_transcription(
        SimpleNamespace(headers={}), SimpleNamespace(read=read), model="",
        language="en", prompt="", response_format="json", timestamp_granularities=None,
    ))
    if failure == "cancel":
        await asyncio.wait_for(started.wait(), 2)
        request.cancel()
    expected = asyncio.CancelledError if failure == "cancel" else (RuntimeError, HTTPException)
    with pytest.raises(expected) as error:
        await request
    if failure in ("timeout", "result"):
        assert error.value.status_code == (408 if failure == "timeout" else 500)
    assert cleaned == [True]
    assert all(task.done() for task in collectors)


def test_rest_upload_is_decoded_completely_or_rejected(monkeypatch, tmp_path):
    """Many recorders write the index of an M4A, MP4 or MOV file last, after the audio."""
    import io
    import shutil
    import subprocess
    import wave

    from fastapi.testclient import TestClient

    from whisperlivekit.config import WhisperLiveKitConfig
    from whisperlivekit.core import TranscriptionEngine

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required for REST audio conversion")
    # Noise barely compresses, so the file is larger than ffmpeg's read buffer.
    recording = tmp_path / "recording.m4a"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "anoisesrc=duration=5:sample_rate=16000:seed=1",
                    "-c:a", "alac", str(recording)], check=True)
    encoded = recording.read_bytes()
    assert encoded.index(b"mdat") < encoded.index(b"moov")
    empty = io.BytesIO()
    with wave.open(empty, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", None))

    server = _import_basic_server(monkeypatch)
    # The real pipeline without a model: this is about the conversion and the response.
    monkeypatch.setattr(TranscriptionEngine, "_instance", None)
    monkeypatch.setattr(TranscriptionEngine, "_initialized", False)
    with TestClient(server.create_app(WhisperLiveKitConfig(transcription=False, vac=False))) as client:
        def upload(data):
            return client.post("/v1/audio/transcriptions", files={"file": ("recording", data)},
                               data={"response_format": "verbose_json"})

        response = upload(encoded)
        assert response.status_code == 200
        assert response.json()["duration"] == 5
        # A recording that broke off or has no samples is an error, not an empty transcript.
        assert upload(encoded[:encoded.index(b"moov")]).status_code == 400
        assert upload(empty.getvalue()).status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("container", ["wav", "mov"])
async def test_audio_conversion_reaps_process_on_cancel_and_output_limit(monkeypatch, tmp_path, container):
    import shutil
    import subprocess
    import tempfile

    from fastapi import HTTPException

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required for subprocess lifecycle scenario")
    server = _import_basic_server(monkeypatch)
    real_exec = asyncio.create_subprocess_exec
    processes = []
    async def record_exec(*args, **kwargs):
        process = await real_exec(*args, **kwargs)
        processes.append(process)
        return process
    monkeypatch.setattr(asyncio, "create_subprocess_exec", record_exec)
    # A real WAV conversion, followed by the same request over the decoded cap.
    import io
    import wave
    wav = io.BytesIO()
    with wave.open(wav, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(bytes(3200))
    upload = wav.getvalue()
    if container == "mov":
        # Its index comes last, so it is decoded from a temporary copy.
        movie = tmp_path / "audio.mov"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-c", "copy", str(movie)], input=upload, check=True)
        upload = movie.read_bytes()
    copies = tmp_path / "copies"
    copies.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(copies))
    assert len(await server._convert_to_pcm(upload)) == 3200
    monkeypatch.setattr(server, "_MAX_AUDIO_BYTES", 100)
    with pytest.raises(HTTPException) as error:
        await server._convert_to_pcm(upload)
    assert error.value.status_code == 413
    # Replace the decoder command with a process that never completes. Exercise
    # real pipes and cancellation, without relying on a particular codec's speed.
    async def stalled_exec(*args, **kwargs):
        return await record_exec(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", stalled_exec)
    task = asyncio.create_task(server._convert_to_pcm(upload))
    async with asyncio.timeout(2):
        while len(processes) < 3:
            await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(process.returncode is not None for process in processes)
    assert not list(copies.iterdir())


def test_embedded_apps_keep_authentication_and_cors_separate(monkeypatch, caplog):
    from fastapi.testclient import TestClient

    from whisperlivekit.config import WhisperLiveKitConfig

    # Server import must ignore the embedding program's argv.
    monkeypatch.setattr(sys, "argv", ["host-program", "--unrelated-option"])
    server = importlib.reload(importlib.import_module("whisperlivekit.basic_server"))
    monkeypatch.setattr(server, "TranscriptionEngine", lambda **kwargs: SimpleNamespace(
        args=kwargs["config"], asr=None,
    ))
    for token, origin in (("first", "https://first.example"), ("second", "https://second.example")):
        app = server.create_app(WhisperLiveKitConfig(api_token=token, cors_origins=origin))
        with TestClient(app, raise_server_exceptions=True) as client:
            response = client.options("/v1/audio/transcriptions", headers={
                "Origin": origin, "Access-Control-Request-Method": "POST",
            })
            assert response.headers["access-control-allow-origin"] == origin
            assert client.options("/v1/audio/transcriptions", headers={
                "Origin": "https://untrusted.example", "Access-Control-Request-Method": "POST",
            }).status_code == 400
            files = {"file": ("audio.wav", b"encoded")}
            caplog.clear()
            assert client.post("/v1/audio/transcriptions", files=files).status_code == 401
            assert "invalid or missing API token (client=testclient)" in caplog.text
            response = client.post("/v1/audio/transcriptions", files=files,
                                   headers={"Authorization": f"Bearer {token}"},
                                   data={"response_format": "xml"})
            assert response.status_code == 400
            assert "Unsupported response_format" in response.json()["detail"]


def test_non_ascii_api_token_is_rejected_with_401_not_a_server_error(monkeypatch, caplog):
    from fastapi.testclient import TestClient
    from starlette.testclient import WebSocketDenialResponse

    from whisperlivekit.config import WhisperLiveKitConfig

    monkeypatch.setattr(sys, "argv", ["host-program"])
    server = importlib.reload(importlib.import_module("whisperlivekit.basic_server"))
    monkeypatch.setattr(server, "TranscriptionEngine", lambda **kwargs: SimpleNamespace(
        args=kwargs["config"], asr=None,
    ))
    app = server.create_app(WhisperLiveKitConfig(api_token="s3cret"))
    with TestClient(app, raise_server_exceptions=True) as client:
        files = {"file": ("audio.wav", b"encoded")}
        caplog.clear()
        response = client.post("/v1/audio/transcriptions", files=files,
                               headers=[(b"authorization", "Bearer café".encode("latin-1"))])
        assert response.status_code == 401
        assert "invalid or missing API token" in caplog.text
        for path in ("/asr?token=caf%C3%A9", "/v1/listen?token=caf%C3%A9", "/v2/listen?token=caf%C3%A9",
                     "/v1/realtime?token=caf%C3%A9"):
            with pytest.raises(WebSocketDenialResponse) as denied:
                with client.websocket_connect(path):
                    pass
            # The upgrade itself answers 401, as the REST route does.
            assert denied.value.status_code == 401

    # A configured token with non-ASCII characters still matches itself (sent as ?token=).
    settings = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(config=WhisperLiveKitConfig(api_token="café"))))
    assert server._token_ok("café", settings) is True
    assert server._token_ok("cafe", settings) is False
