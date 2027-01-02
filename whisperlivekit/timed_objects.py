import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Union

PUNCTUATION_MARKS = {'.', '!', '?', '。', '！', '？'}

def format_time(seconds: float) -> str:
    """Format seconds as H:MM:SS.cc (centisecond precision)."""
    total_cs = int(round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def format_subtitle_timestamp(seconds: float, fmt: str) -> str:
    """Format SRT/VTT timestamps, carrying rounded milliseconds into seconds."""
    total_ms = round(seconds * 1000)
    total_s, ms = divmod(total_ms, 1000)
    total_m, s = divmod(total_s, 60)
    h, m = divmod(total_m, 60)
    sep = "," if fmt == "srt" else "."
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"

@dataclass
class Timed:
    start: Optional[float] = 0
    end: Optional[float] = 0

@dataclass
class TimedText(Timed):
    text: Optional[str] = ''
    speaker: Optional[int] = -1
    detected_language: Optional[str] = None

    def has_punctuation(self) -> bool:
        return any(char in PUNCTUATION_MARKS for char in self.text.strip())

    def ends_sentence(self) -> bool:
        """True when the text ends with a sentence mark, also one before a closing quote or bracket."""
        return self.text.rstrip(" \"'’”»)]」』）】")[-1:] in PUNCTUATION_MARKS

    def is_within(self, other: 'TimedText') -> bool:
        return other.contains_timespan(self)

    def duration(self) -> float:
        return self.end - self.start

    def contains_timespan(self, other: 'TimedText') -> bool:
        return self.start <= other.start and self.end >= other.end

    def __bool__(self) -> bool:
        return bool(self.text)

    def __str__(self) -> str:
        return str(self.text)

@dataclass()
class ASRToken(TimedText):
    probability: Optional[float] = None
    # When the word was spoken, as long as start and end are the times the decoder attended to.
    spoken: Optional[tuple[float, float]] = None
    # The listed phrases that end here, with their identifiers: see ``mentions``.
    mentions: tuple = ()

    def with_offset(self, offset: float) -> "ASRToken":
        """Return a new token with the time offset added."""
        spoken = self.spoken and (self.spoken[0] + offset, self.spoken[1] + offset)
        return ASRToken(self.start + offset, self.end + offset, self.text, self.speaker, detected_language=self.detected_language, probability=self.probability, spoken=spoken)

    def is_silence(self) -> bool:
        return False


@dataclass
class Sentence(TimedText):
    pass

@dataclass
class Transcript(TimedText):
    """
    represents a concatenation of several ASRToken
    """

    @classmethod
    def from_tokens(
        cls,
        tokens: List[ASRToken],
        sep: Optional[str] = None,
        offset: float = 0
    ) -> "Transcript":
        """Collapse multiple ASR tokens into a single transcript span."""
        sep = sep if sep is not None else ' '
        text = sep.join(token.text for token in tokens)
        if tokens:
            start = offset + tokens[0].start
            end = offset + tokens[-1].end
        else:
            start = None
            end = None
        return cls(start, end, text)


@dataclass
class SpeakerSegment(Timed):
    """Represents a segment of audio attributed to a specific speaker.
    No text nor probability is associated with this segment.
    """
    speaker: Optional[int] = -1
    pass

@dataclass
class Translation(TimedText):
    pass


# Languages written without spaces between words (ISO 639 codes and NLLB scripts).
_SPACELESS_LANGUAGES = frozenset({"zh", "cmn", "yue", "ja", "th", "km", "lo", "my", "bo", "dz"})
_SPACELESS_SCRIPTS = frozenset({"jpan", "hans", "hant", "thai", "khmr", "laoo", "mymr", "tibt"})


def is_spaceless_language(language: Optional[str]) -> bool:
    """True for a language code such as ``ja``, ``zh-TW`` or ``jpn_Jpan``."""
    parts = str(language or "").strip().lower().replace("_", "-").split("-")
    return parts[0] in _SPACELESS_LANGUAGES or parts[-1] in _SPACELESS_SCRIPTS


# The same scripts by code point: Thai, Lao, Tibetan, Myanmar, Khmer, kana and Han.
_SPACELESS_CHAR_RE = re.compile(
    "[\u0e00-\u0fff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u31f0-\u31ff"
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f\U00020000-\U000323af]"
)


def is_spaceless_char(char: str) -> bool:
    """True for a character of a script written without spaces between words."""
    return bool(_SPACELESS_CHAR_RE.match(char))


# Punctuation that follows the previous word without a space.
_CLOSING_PUNCTUATION = frozenset(".,!?;:%)]}'’”»…。、！？，：；）」』】")


def spaced_word(word: str) -> str:
    """A word with the space before it, unless its script or its mark takes none.

    Lines join the texts of their tokens as they are, so every word has to carry its
    own space. That includes the first word a backend writes after a pause or a
    buffer trim: it follows the last word of the same line.
    """
    if not word or word[0].isspace() or is_spaceless_char(word[0]) or word[0] in _CLOSING_PUNCTUATION:
        return word
    return " " + word


def join_texts(parts: Iterable[Optional[str]]) -> str:
    """Join the texts of lines and buffers into one transcript with single spaces."""
    text = ""
    for part in parts:
        if not part:
            continue
        # Most backends put the spacing in the text; add it where it is missing.
        if text and part[0] not in _CLOSING_PUNCTUATION and not (
            is_spaceless_char(text[-1]) or is_spaceless_char(part[0])
        ):
            text += " "
        text += part
    return " ".join(text.split())


def join_buffers(buffer_diarization: str, buffer_transcription: str, sep: str) -> str:
    """Join the text waiting for a speaker with the unstable hypothesis that follows it.

    With an empty ``sep`` the tokens carry their own spacing, so the hypothesis
    can start in the middle of a word and must not get a space.
    """
    if sep:
        return join_texts((buffer_diarization, buffer_transcription))
    return join_texts((buffer_diarization + buffer_transcription,))

@dataclass
class HypothesisTail(TimedText):
    """Snapshot of the ASR's unstable hypothesis tail.

    Queued to translation backends that opt in (``wants_hypothesis_tail``)
    so a streaming translator can draft ahead over text the ASR has not
    committed yet. Display backends never see it.
    """
    pass

@dataclass
class Silence():
    start: Optional[float] = None
    end: Optional[float] = None
    duration: Optional[float] = None
    is_starting: bool = False
    has_ended: bool = False

    def compute_duration(self) -> Optional[float]:
        if self.start is None or self.end is None:
            return None
        self.duration = self.end - self.start
        return self.duration

    def is_silence(self) -> bool:
        return True


@dataclass
class Segment(TimedText):
    """Generic contiguous span built from tokens or silence markers."""
    start: Optional[float]
    end: Optional[float]
    text: Optional[str]
    speaker: Optional[str]
    tokens: Optional[List[ASRToken]] = None
    translation: Optional[Translation] = None

    @classmethod
    def from_tokens(
        cls,
        tokens: List[Union[ASRToken, Silence]],
        is_silence: bool = False
    ) -> Optional["Segment"]:
        """Return a normalized segment representing the provided tokens."""
        if not tokens:
            return None

        start_token = tokens[0]
        end_token = tokens[-1]
        if is_silence:
            return cls(
                start=start_token.start,
                end=end_token.end,
                text=None,
                speaker=-2
            )
        else:
            return cls(
                start=start_token.start,
                end=end_token.end,
                text=''.join(token.text for token in tokens),
                speaker=-1,
                tokens=list(tokens),
                detected_language=start_token.detected_language
            )

    def is_silence(self) -> bool:
        """True when this segment represents a silence gap."""
        return self.speaker == -2

    def to_dict(self, word_sep: Optional[str] = None) -> Dict[str, Any]:
        """Serialize the segment for frontend consumption.

        ``word_sep`` is the separator of the backend's tokens
        (``AudioProcessor.sep``). When given, speech lines carry their words.
        """
        _dict: Dict[str, Any] = {
            'speaker': int(self.speaker) if self.speaker != -1 else 1,
            'text': self.text,
            'start': format_time(self.start),
            'end': format_time(self.end),
        }
        if self.translation:
            _dict['translation'] = self.translation
        if self.detected_language:
            _dict['detected_language'] = self.detected_language
        if word_sep is not None and not self.is_silence():
            from whisperlivekit.tokens_alignment import TokensAlignment

            _dict['words'] = TokensAlignment.word_dicts(self.tokens, word_sep)
        if any(token.mentions for token in self.tokens or ()):
            from whisperlivekit.mentions import mentions_of

            mentions = mentions_of(self.tokens)
            if mentions:
                _dict['mentions'] = mentions
        return _dict


@dataclass
class PuncSegment(Segment):
    pass

class SilentSegment(Segment):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.speaker = -2
        self.text = ''


@dataclass
class FrontData():
    status: str = ''
    error: str = ''
    lines: list[Segment] = field(default_factory=list)
    buffer_transcription: str = ''
    buffer_diarization: str = ''
    buffer_translation: str = ''
    remaining_time_transcription: float = 0.
    remaining_time_transcription_processing: float = 0.
    remaining_time_transcription_policy: float = 0.
    remaining_time_diarization: float = 0.
    translation_error: str = ''
    # Separator of the backend's tokens, set when the session asked for words.
    word_sep: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the front-end data payload."""
        _dict: Dict[str, Any] = {
            'status': self.status,
            'lines': [line.to_dict(self.word_sep) for line in self.lines if (line.text or line.speaker == -2)],
            'buffer_transcription': self.buffer_transcription,
            'buffer_diarization': self.buffer_diarization,
            'buffer_translation': self.buffer_translation,
            'remaining_time_transcription': self.remaining_time_transcription,
            'remaining_time_transcription_processing': self.remaining_time_transcription_processing,
            'remaining_time_transcription_policy': self.remaining_time_transcription_policy,
            'remaining_time_diarization': self.remaining_time_diarization,
            'translation_error': self.translation_error,
        }
        if self.error:
            _dict['error'] = self.error
        return _dict

def reported_language(requested: Optional[str], detected: Iterable[Optional[str]]) -> str:
    """The language to report: the requested one or, with auto-detection, the first detected one."""
    if requested not in (None, "", "auto"):
        return requested
    return next(filter(None, detected), "unknown")


@dataclass
class ChangeSpeaker:
    speaker: int
    start: int


@dataclass(eq=False)
class FlushRequest:
    """Queue marker asking the ASR to commit its pending hypothesis.

    Unlike end of stream, the session keeps accepting audio afterwards.
    """

    ref: Optional[int] = None


@dataclass(frozen=True)
class AudioStreamEvent:
    """Sample-clock event exposed to protocol adapters."""

    kind: str
    timestamp: float
    ref: Optional[int] = None
    # On ``pause_judged``, what the end-of-turn model answered.
    probability: Optional[float] = None

@dataclass
class State():
    """Unified state class for audio processing.

    Contains both persistent state (tokens, buffers) and temporary update buffers
    (new_* fields) that are consumed by TokensAlignment.
    """
    # Persistent state
    tokens: List[ASRToken] = field(default_factory=list)
    buffer_transcription: Transcript = field(default_factory=Transcript)
    end_buffer: float = 0.0
    end_transcription_processed: float = 0.0
    end_transcription_committed: float = 0.0
    end_attributed_speaker: float = 0.0
    remaining_time_transcription: float = 0.0
    remaining_time_transcription_processing: float = 0.0
    remaining_time_transcription_policy: float = 0.0
    remaining_time_diarization: float = 0.0

    # Temporary update buffers (consumed by TokensAlignment.update())
    new_tokens: List[Union[ASRToken, Silence]] = field(default_factory=list)
    new_translation: List[Any] = field(default_factory=list)
    new_diarization: List[Any] = field(default_factory=list)
    new_tokens_buffer: List[Any] = field(default_factory=list)  # only when local agreement
    new_translation_buffer: TimedText = field(default_factory=TimedText)
