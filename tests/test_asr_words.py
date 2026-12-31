"""Word times on native /asr lines (``/asr?words=true``)."""

import json
from types import SimpleNamespace

import pytest

from whisperlivekit.core import TranscriptionEngine
from whisperlivekit.diff_protocol import DiffTracker
from whisperlivekit.test_client import reconstruct_state
from whisperlivekit.timed_objects import (
    ASRToken,
    FrontData,
    Silence,
    SpeakerSegment,
    State,
    Transcript,
)
from whisperlivekit.tokens_alignment import TokensAlignment

# Tokens as SimulStreaming commits them: a word can take two of them, and
# punctuation is a token of its own.
PIECES = [
    ASRToken(0.2, 0.62, " Hello"), ASRToken(0.62, 0.7, ","), ASRToken(0.9, 1.3, " plant"),
    ASRToken(1.3, 1.524, "able"), ASRToken(1.6, 1.9, " seed"), ASRToken(1.9, 2.0, "."),
]


class ScriptedASR:
    """Commits each token once its audio has arrived; the rest stays in the buffer."""

    SAMPLING_RATE = 16000

    def __init__(self, tokens, tail="", sep=""):
        self.asr = SimpleNamespace(sep=sep)
        self.pending = list(tokens)
        self.tail = tail
        self.now = 0.0

    def insert_audio_chunk(self, audio, stream_time):
        self.now = stream_time

    def process_iter(self):
        ready = [token for token in self.pending if token.end <= self.now]
        self.pending = self.pending[len(ready):]
        return ready, self.now

    def get_buffer(self):
        return Transcript(2.0, 3.0, self.tail)

    def start_silence(self):
        return [], self.now

    def end_silence(self, duration, offset):
        pass

    def finish(self):
        return [], self.now


@pytest.fixture
def stream(monkeypatch):
    """Run a session on the real /asr endpoint and pipeline; only the model is scripted."""
    from fastapi.testclient import TestClient

    from whisperlivekit.basic_server import create_app

    monkeypatch.setattr(TranscriptionEngine, "_instance", None)
    monkeypatch.setattr(TranscriptionEngine, "_initialized", False)
    engine = TranscriptionEngine(transcription=False, vac=False, pcm_input=True)
    engine.args.transcription = True

    def run(query, tokens=PIECES, tail="", sep=""):
        monkeypatch.setattr(
            "whisperlivekit.audio_processor.online_factory",
            lambda *args, **kwargs: ScriptedASR(tokens, tail, sep),
        )
        messages = []
        with TestClient(create_app(engine.config)) as client:
            with client.websocket_connect(f"/asr{query}") as ws:
                messages.append(ws.receive_json())
                if messages[0]["type"] == "error":
                    return messages, ws.receive()
                for _ in range(6):
                    ws.send_bytes(bytes(16000))  # 0.5 s of s16le audio
                ws.send_bytes(b"")
                while messages[-1].get("type") != "ready_to_stop":
                    messages.append(ws.receive_json())
        return messages, None

    return run


def _final_lines(messages, mode):
    if mode == "full":
        return messages[-2]["lines"]
    lines = []
    for message in messages[1:-1]:
        reconstruct_state(message, lines)
    return lines


@pytest.mark.parametrize("mode", ["full", "diff"])
def test_words_are_sent_when_the_session_asks_for_them(stream, mode):
    messages, _ = stream(f"?mode={mode}&words=true")

    assert messages[0]["words"] is True
    (line,) = _final_lines(messages, mode)
    assert line["text"] == " Hello, plantable seed."
    assert line["words"] == [
        {"word": "Hello,", "start": 0.2, "end": 0.62},
        {"word": "plantable", "start": 0.9, "end": 1.52},
        {"word": "seed.", "start": 1.6, "end": 1.9},
    ]


@pytest.mark.parametrize("query", ["", "?words=false", "?mode=diff"])
def test_messages_are_unchanged_without_the_option(stream, query):
    messages, _ = stream(query)

    assert _final_lines(messages, "diff" if "diff" in query else "full")
    assert '"words"' not in json.dumps(messages)


def test_an_invalid_value_is_refused(stream):
    messages, closed = stream("?words=maybe")

    assert messages == [{"type": "error", "error": "words must be true or false."}]
    assert closed["code"] == 4400


def test_text_recovered_at_the_end_of_the_stream_has_words(stream):
    """The hypothesis has no token times, so its words share its time span evenly."""
    messages, _ = stream("?words=true", tokens=[], tail="two words")

    (line,) = messages[-2]["lines"]
    assert line["words"] == [
        {"word": "two", "start": 2.0, "end": 2.5},
        {"word": "words", "start": 2.5, "end": 3.0},
    ]


def test_a_backend_with_a_space_separator_sends_one_word_per_token(stream):
    """Voxtral does not put a space before the first word of an utterance."""
    tokens = [ASRToken(0.0, 0.5, "Over"), ASRToken(0.5, 1.0, " there."), ASRToken(2.0, 2.5, "Next")]
    messages, _ = stream("?words=true", tokens=tokens, sep=" ")

    (line,) = messages[-2]["lines"]
    assert [w["word"] for w in line["words"]] == ["Over", "there.", "Next"]


def _session(steps, diarization=False, retention_seconds=None):
    """Lines of a session after its updates, checked in full and in diff mode."""
    state = State()
    alignment = TokensAlignment(
        state, SimpleNamespace(diarization=diarization), "", retention_seconds=retention_seconds
    )
    tracker = DiffTracker()
    client_lines = []
    for tokens, speakers in steps:
        state.new_tokens.extend(tokens)
        state.new_diarization.extend(speakers)
        alignment.update()
        lines = alignment.get_lines(diarization=diarization, audio_time=0.0)[0]
        front_data = FrontData(status="active_transcription", lines=lines, word_sep="")
        full = front_data.to_dict()["lines"]
        reconstruct_state(tracker.to_message(front_data), client_lines)
        assert client_lines == full
        for line in full:
            if line["speaker"] == -2:
                assert "words" not in line
            else:
                assert "".join(w["word"] for w in line["words"]) == "".join(line["text"].split())
    return full


def test_words_follow_lines_across_speaker_turns():
    """A word decoded in two pieces stays whole, on the line of its speaker."""
    lines = _session(
        [
            ([ASRToken(0.0, 0.5, " off"), ASRToken(0.5, 0.9, " the"), ASRToken(0.9, 1.4, " co")], []),
            (
                [ASRToken(1.4, 1.8, "ast"), ASRToken(1.8, 3.0, "."), ASRToken(3.1, 3.5, " Yes")],
                [SpeakerSegment(0.0, 1.5, 0), SpeakerSegment(1.5, 4.0, 1)],
            ),
        ],
        diarization=True,
    )

    assert [(line["speaker"], [w["word"] for w in line["words"]]) for line in lines] == [
        (1, ["off", "the", "coast."]),
        (2, ["Yes"]),
    ]
    assert lines[0]["words"][-1] == {"word": "coast.", "start": 0.9, "end": 1.8}


@pytest.mark.parametrize("diarization", [False, True])
def test_words_after_a_long_pause_stay_on_the_stream_clock(diarization):
    pause = Silence(start=1.0, end=7.0, duration=6.0, has_ended=True)
    lines = _session(
        [
            ([ASRToken(0.0, 1.0, " before")], [SpeakerSegment(0.0, 9.0, 0)]),
            ([pause, ASRToken(7.25, 8.0, " after")], []),
        ],
        diarization=diarization,
    )

    assert [line.get("words") for line in lines] == [
        [{"word": "before", "start": 0.0, "end": 1.0}],
        None,
        [{"word": "after", "start": 7.25, "end": 8.0}],
    ]


def test_words_leave_with_the_tokens_pruned_from_an_open_line():
    lines = _session(
        [([ASRToken(float(i), i + 0.5, f" w{i}")], []) for i in range(12)],
        retention_seconds=5.0,
    )

    assert [w["word"] for w in lines[0]["words"]] == lines[0]["text"].split()
    assert lines[0]["words"][0]["start"] >= 5.0


def test_languages_written_without_spaces_get_one_word_per_token():
    lines = _session(
        [([ASRToken(0.0, 0.3, "今日"), ASRToken(0.3, 0.5, "は"), ASRToken(0.5, 0.6, "。")], [])]
    )

    assert [w["word"] for w in lines[0]["words"]] == ["今日", "は", "。"]
