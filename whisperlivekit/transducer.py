"""A streaming transducer (RNN-T) session, whatever runs its encoder.

A transducer is a large encoder, which turns audio into frames, and two small networks,
which turn frames into text one symbol at a time. The encoder runs where it is fast: on
the GPU with MLX (``asr_mlx_audio``) or on any CPU with ONNX Runtime (``asr_onnx``). The
small networks run here, in NumPy: a symbol costs too little work to be worth a trip to
the GPU, which takes ten times longer.

``RnntOnlineProcessor`` is the session. It needs of its ``asr``:

  ``transducer``           the small networks (``Transducer``)
  ``open_encoder(lang)``   an encoder for one utterance: ``push(audio, final)`` returns
                           arrays of frames, and ``ahead`` holds the frames it encoded
                           after them, with less context
  ``frame_samples``, ``att_context``, ``language_prompt(language)``
  ``executor``             the one thread that runs the model
  ``pieces()``, ``encode_text(text)``  for a vocabulary
"""
from __future__ import annotations

import re
import unicodedata
from collections import deque
from dataclasses import dataclass

import numpy as np

from whisperlivekit.timed_objects import ASRToken, Transcript
from whisperlivekit.vocabulary import (
    MAX_WORDS,
    PhraseIndex,
    PhraseTrie,
    bare,
    keeps_its_spelling,
    piece_trie,
)

SAMPLING_RATE = 16_000

_LANGUAGE_TAG = re.compile(r"<([a-z]{2,3}-[A-Za-z]{2,4})>")
_SPECIAL = {"<unk>", "<pad>", "<s>", "</s>"}

# The region of a language code that several prompts share.
_DEFAULT_REGIONS = {"en": "en-us", "es": "es-es", "fr": "fr-fr", "ja": "ja-jp", "ko": "ko-kr",
                    "pt": "pt-pt", "zh": "zh-cn"}


def prompt_key(language, prompts):
    """The model's prompt for a language code, such as ``fr-FR`` for ``fr``; ``None`` for auto."""
    code = str(language or "auto").strip().replace("_", "-").casefold()
    if code == "auto":
        return None
    keys = {key.casefold(): key for key in prompts}
    primary = code.split("-")[0]
    for wanted in (code, _DEFAULT_REGIONS.get(primary)):
        if wanted in keys:
            return keys[wanted]
    matches = [key for folded, key in keys.items() if folded.split("-")[0] == primary]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"ASR language {language!r} is not supported; available: {', '.join(keys.values())}")


def bpe_encoder(vocabulary):
    """Text to pieces, as SentencePiece does for a BPE model, such as Nemotron Unified: the
    pieces are in the order they were learned, and the earliest pair is joined first.
    Nemotron 3.5 has a unigram model, which needs the scores of its own file."""
    ranks = {piece: rank for rank, piece in enumerate(vocabulary)}

    def encode(text):
        parts = list("▁" + "▁".join(unicodedata.normalize("NFKC", text).split()))
        while len(parts) > 1:
            rank, at = min((ranks.get(parts[i] + parts[i + 1], len(ranks)), i) for i in range(len(parts) - 1))
            if rank == len(ranks):
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        tokens = [ranks.get(part, 0) for part in parts]
        # A run of unknown characters is one unknown symbol.
        return [token for i, token in enumerate(tokens) if token or not i or tokens[i - 1]]

    return encode


def checked_context(context, names):
    """An attention context as a list, one count of encoder frames per name."""
    context = list(context)
    if (len(context) != len(names) or any(value < 0 for value in context)
            or len(names) == 3 and context[1] < 1):
        raise ValueError(
            f"This model needs an attention context of {len(names)} encoder frame "
            f"counts ({', '.join(names)}), got {context}"
        )
    return context


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass(frozen=True)
class DecoderState:
    """Where a greedy decode stands: what the last symbol left behind."""

    token: int
    prediction: np.ndarray  # The prediction network's output, projected for the joint.
    layers: tuple           # One ``(h, c)`` per LSTM layer.
    phrases: tuple = ()     # The listed phrases this text may be the start of.


class Transducer:
    """The prediction and joint networks. Weights are ``(matrix, bias)`` pairs in
    PyTorch's layout; an LSTM layer has one matrix for its input and its state."""

    def __init__(self, vocabulary, *, embedding, layers, encoder, prediction, output,
                 blank_id, max_symbols=10):
        def dense(pair):
            return tuple(np.ascontiguousarray(array, dtype=np.float32) for array in pair)

        self.vocabulary = list(vocabulary)
        self.blank_id = blank_id
        self.max_symbols = max_symbols or 10
        self._embedding = np.asarray(embedding, dtype=np.float32)
        self._layers = [dense(layer) for layer in layers]
        self._encoder, self._prediction, self._output = map(dense, (encoder, prediction, output))
        size = len(self._layers[0][1]) // 4
        silent = tuple((np.zeros(size, np.float32),) * 2 for _ in self._layers)
        self.start = self.advance(DecoderState(blank_id, None, silent), blank_id)

    def text(self, token):
        """What a symbol writes; empty for the special ones."""
        piece = self.vocabulary[token] if token < len(self.vocabulary) else ""
        if piece in _SPECIAL or _LANGUAGE_TAG.fullmatch(piece):
            return ""
        return piece.replace("▁", " ")

    def language(self, token):
        """The language a symbol announces, such as ``fr-FR``."""
        tag = _LANGUAGE_TAG.fullmatch(self.vocabulary[token] if token < len(self.vocabulary) else "")
        return tag and tag[1]

    def project(self, frames):
        """Encoder frames, ready for ``logits``."""
        weight, bias = self._encoder
        return frames @ weight.T + bias

    def advance(self, state, token, phrases=()):
        """The state after ``token``."""
        layers, prediction = self._read([token], [np.stack(layer)[:, None] for layer in state.layers])
        return DecoderState(token, prediction[0], tuple((h[0], c[0]) for h, c in layers), phrases)

    def _read(self, tokens, layers):
        """One step of the prediction network for several texts: ``(layers, predictions)``."""
        x = np.stack([np.zeros(self._embedding.shape[1], np.float32) if token == self.blank_id
                      else self._embedding[token] for token in tokens])
        reached = []
        for (weight, bias), (h, c) in zip(self._layers, layers):
            gates = (np.concatenate([x, h], axis=1) @ weight.T + bias).reshape(len(x), 4, -1)
            enter, keep, leave = (_sigmoid(gates[:, i]) for i in (0, 1, 3))
            c = keep * c + enter * np.tanh(gates[:, 2])
            x = h = leave * np.tanh(c)
            reached.append(np.stack([h, c]))
        weight, bias = self._prediction
        return reached, x @ weight.T + bias

    def logits(self, projected, prediction):
        weight, bias = self._output
        return np.maximum(projected + prediction, 0) @ weight.T + bias

    def decode(self, projected, state, choose=None):
        """Greedy symbols of the frames: ``(frame, token, state before, state after)``."""
        for frame, features in enumerate(projected):
            for _ in range(self.max_symbols):
                logits = self.logits(features, state.prediction)
                token, phrases = int(logits.argmax()), ()
                if token == self.blank_id:
                    break
                if choose:
                    token, phrases = choose(logits, token, state.phrases)
                before, state = state, self.advance(state, token, phrases)
                yield frame, token, before, state

    def log_likelihoods(self, projected, texts, state):
        """log P(tokens | frames) of several texts, each summed over every alignment.

        Texts that sound alike mostly start alike: a beginning is only read once.
        """
        layers = [np.stack(layer)[:, None] for layer in state.layers]
        starts, places, predictions = [()], {(): 0}, [np.stack([state.prediction])]
        for length in range(1, max(map(len, texts)) + 1):
            previous = {start: i for i, start in enumerate(starts)}
            starts = list(dict.fromkeys(tuple(tokens[:length]) for tokens in texts if len(tokens) >= length))
            kept = [previous[start[:-1]] for start in starts]
            layers, prediction = self._read([start[-1] for start in starts], [layer[:, kept] for layer in layers])
            places.update(zip(starts, range(len(places), len(places) + len(starts))))
            predictions.append(prediction)
        logits = self.logits(projected[:, None], np.concatenate(predictions)[None])
        logits -= logits.max(-1, keepdims=True)
        norms = np.log(np.exp(logits).sum(-1))
        found = []
        for tokens in texts:
            path = [places[tuple(tokens[:end])] for end in range(len(tokens) + 1)]
            blanks = logits[:, path, self.blank_id] - norms[:, path]
            emitted = logits[:, path[:-1], tokens] - norms[:, path[:-1]]
            total = np.full(len(tokens) + 1, -np.inf)
            total[0] = 0.0
            for emit, blank in zip(emitted, blanks):
                for i, gain in enumerate(emit):
                    total[i + 1] = np.logaddexp(total[i + 1], total[i] + gain)
                total += blank
            found.append(total[-1])
        return found


class BufferedEncoder:
    """Streams an encoder that needs audio after each chunk and has no cache.

    Every step encodes ``left + chunk + right`` frames of audio again and keeps the
    chunk. ``encode`` takes a list of windows, each at most that long and starting on
    a chunk, and returns the frames of each. The steps are those of NeMo's buffered
    streaming. The frames of the right context are encoded again with the next chunk;
    until then they are in ``ahead``.
    """

    def __init__(self, encode, context, frame_samples):
        self._encode = encode
        self._frame = frame_samples
        self._left, self._chunk, self._right = (frames * frame_samples for frames in context)
        self._samples = np.empty(0, dtype=np.float32)
        self._first = 0  # Position of ``_samples[0]`` in the stream.
        self._next = 0   # Start of the next chunk.
        self.ahead = np.empty((0, 0), dtype=np.float32)

    @property
    def _end(self):
        return self._first + len(self._samples)

    def _window(self, start, end):
        first = max(0, start - self._left)
        return self._samples[first - self._first:end - self._first], (start - first) // self._frame

    def push(self, audio, *, final=False):
        self._samples = np.concatenate([self._samples, audio])
        windows = []
        while self._end > self._next + self._chunk + self._right:
            windows.append(self._window(self._next, self._next + self._chunk + self._right))
            self._next += self._chunk
        frames, count = [], self._chunk // self._frame
        for encoded, (_, left) in zip(self._encode([window for window, _ in windows]) if windows else [], windows):
            frames.append(encoded[left:left + count])
            self.ahead = encoded[left + count:]
        if final and self._end > self._next:
            window, left = self._window(self._next, self._end)
            frames.append(self._encode([window])[0][left:])
            self._next = self._end
        self._samples = self._samples[max(0, self._next - self._left - self._first):]
        self._first = max(self._first, self._next - self._left)
        return [chunk for chunk in frames if len(chunk)]


@dataclass
class _Symbol:
    """An emitted token, and the decoder's state just before it."""

    token: int
    frame: int
    before: DecoderState
    out: ASRToken


class _VocabularyStage:
    """Applies a session's phrases to the symbols of a greedy transducer.

    First, a symbol that continues a phrase gets a bonus. That only settles what the
    model hesitates about, one symbol at a time: "Tunakawa" still comes out for
    "Tsunakawa". So when finished words look like a phrase, the transducer scores
    both on the frames it already has, and the better one is kept. Words wait here
    until they are settled, which takes the next word or ``_PAD`` frames, and the
    client sees them meanwhile as the provisional text.
    """

    # In nats per symbol, from the development split of Contextual Earnings-22.
    _FAVOR = 2.0
    # Emission times are loose: frames to look at on each side of a span.
    _PAD = 3

    def __init__(self, transducer, pieces, encode, phrases):
        self._transducer, self._encode = transducer, encode
        self._trie, self._index = PhraseTrie(phrases, pieces), PhraseIndex(phrases)
        self.restart()

    def restart(self):
        """Forget the utterance, keep the phrases."""
        self._held = []
        self._frames, self._first_frame = None, 0

    def take_over(self, previous):
        """Inherit what an earlier list left undecided."""
        self._held = previous._held
        self._frames, self._first_frame = previous._frames, previous._first_frame

    def hear(self, frames, first_frame):
        """Keep the frames that the held words may need."""
        if self._frames is None or not self._held:
            keep = 0 if self._frames is None else min(self._PAD, len(self._frames))
        else:
            keep = self._first_frame + len(self._frames) - max(
                self._first_frame, self._held[0].frame - self._PAD)
        if keep:
            frames = np.concatenate([self._frames[-keep:], frames])
        self._frames, self._first_frame = frames, first_frame - keep

    def choose(self, logits, token, phrases):
        """The symbol to emit in place of a non-blank ``token``, and the phrases it continues."""
        bonuses = self._trie.bonuses(phrases)
        if bonuses:
            favored = {listed: logits[listed] + bonus for listed, bonus in bonuses.items()}
            best = max(favored, key=favored.get)
            if favored[best] > logits[token]:
                token = best
        return token, self._trie.advance(phrases, token)

    def hold(self, symbol):
        self._held.append(symbol)

    def pending(self):
        return [symbol.out for symbol in self._held]

    def release(self, *, final):
        """The words that no later symbol can change, listed phrases put right."""
        words = []
        for i, symbol in enumerate(self._held):
            if i and not symbol.out.text.startswith(" "):
                words[-1].append(symbol)
            else:
                words.append([symbol])
        heard = 0 if self._frames is None else self._first_frame + len(self._frames)
        settled = len(words)
        if not final and words and words[-1][-1].frame + self._PAD >= heard:
            settled -= 1
        done, first = [], 0
        while first < settled:
            spans = [words[first:last] for last in range(first + 1, min(first + MAX_WORDS, settled) + 1)]
            if not final and any(
                first + len(span) == settled and self._index.may_continue(self._text(span), len(span))
                for span in spans
            ):
                break  # The next words decide.
            gain, span, phrase = max((match for span in spans for match in self._matches(span, words, first)),
                                     key=lambda match: match[0], default=(0.0, None, None))
            if gain <= 0:
                span, phrase = spans[0], None
            done.extend(self._write(span, phrase) if phrase
                        else [symbol.out for word in span for symbol in word])
            first += len(span)
        self._held = [symbol for word in words[first:] for symbol in word]
        return done

    @staticmethod
    def _text(words):
        return "".join(symbol.out.text for word in words for symbol in word)

    def _matches(self, span, words, first):
        """``(gain, span, phrase to write or None to leave the text as it is)``."""
        text = self._text(span)
        phrase = self._index.exact.get(bare(text))
        if phrase is not None:
            respaced = len(phrase.split()) != len(span)
            yield (self._FAVOR * len(self._encode(phrase)), span,
                   phrase if respaced or keeps_its_spelling(phrase) else None)
        phrases = self._index.similar([self._text([word]) for word in span])
        if phrases:
            yield from zip(self._gains(span, words, first, phrases), [span] * len(phrases), phrases)

    def _gains(self, span, words, first, phrases):
        """How much better than the written words each phrase explains the audio."""
        opening = span[0][0]
        start = max(opening.frame - self._PAD, self._first_frame,
                    words[first - 1][-1].frame if first else 0)
        end = span[-1][-1].frame + self._PAD
        if first + len(span) < len(words):
            end = min(end, words[first + len(span)][0].frame)
        frames = self._frames[start - self._first_frame:end + 1 - self._first_frame]
        written = [symbol.token for word in span for symbol in word]
        mark = _closing_mark(self._text(span))
        listed = [self._encode(phrase + mark) for phrase in phrases]
        score, *scores = self._transducer.log_likelihoods(frames, [written, *listed], opening.before)
        return [each - score + self._FAVOR * len(tokens) for each, tokens in zip(scores, listed)]

    def _write(self, span, phrase):
        """A phrase over the time of the words it replaces, one token per word."""
        words = (phrase + _closing_mark(self._text(span))).split()
        start, end = span[0][0].out.start, span[-1][-1].out.end
        step = (end - start) / len(words)
        return [ASRToken(start=start + i * step, end=start + (i + 1) * step, text=" " + word,
                         detected_language=span[0][0].out.detected_language)
                for i, word in enumerate(words)]


def _closing_mark(text):
    return text[-1] if text[-1:] in tuple(".,!?;:") else ""


def phrase_pieces(transducer):
    """The model's pieces as a character trie, special tokens aside."""
    texts = {token: transducer.text(token) for token in range(len(transducer.vocabulary))}
    return piece_trie({token: text for token, text in texts.items() if text})


class RnntOnlineProcessor:
    """Mid-stream RNNT commits: the encoder and decoder states survive between pushes.

    WLK's voice activity controller cuts the audio at every 100 ms pause. Starting
    the model over there costs it the context of the sentence, and with it the
    language: French resumes in English. So a pause reaches the model as silence,
    just enough for the words before it to come out. After a longer pause the model
    does start over: with the language detected automatically, it would miss the
    first sentence of a speaker who answers in another one.

    An utterance opens with the same silence. The controller cuts right at the first
    word, which the models otherwise miss or take for English.

    A chunk is final once the model has heard what follows, a second after it was said.
    The words that follow are read at the same time, with less context. They are mostly
    right, so they are shown as provisional text until the next chunk writes them again.
    They also tell when a chunk ends in the middle of a word: its first half waits.

    Token times are encoder emission times, not forced word alignments.
    """

    SAMPLING_RATE = SAMPLING_RATE
    exact_buffer = True
    _NEW_UTTERANCE_SECONDS = 0.8

    def __init__(self, asr, logfile=None):
        self.asr = asr
        self.transducer = asr.transducer
        self.sep = ""
        self.language = asr.language_prompt(
            asr._session_language if getattr(asr, "_override_language", False)
            else asr.original_language)
        self._frame_sec = asr.frame_samples / self.SAMPLING_RATE
        # A chunk is encoded once its right context is there. The two extra frames
        # cover the cached encoder's chunk (right + 1) and the last mel window.
        self._pause = np.zeros((sum(asr.att_context[1:]) + 2) * asr.frame_samples, dtype=np.float32)
        self._pending = []
        self._audio_end = 0.0
        self._last_text_ends_with_space = False
        self._phrases = self._applied_phrases = ()
        self._vocabulary = None
        self._reset()

    def set_vocabulary(self, phrases):
        """Replace the phrases to expect, from the next symbol on."""
        self._phrases = tuple(phrases)

    def _apply_vocabulary(self):
        if self._applied_phrases is self._phrases:
            return
        previous, self._applied_phrases = self._vocabulary, self._phrases
        self._vocabulary = None
        self._state = DecoderState(self._state.token, self._state.prediction, self._state.layers)
        if self._applied_phrases or (previous and previous.pending()):
            self._vocabulary = _VocabularyStage(
                self.transducer, self.asr.pieces(), self.asr.encode_text, self._applied_phrases)
            if previous:
                self._vocabulary.take_over(previous)

    def _reset(self):
        self._encoder = None
        self._state = self.transducer.start
        self._detected_language = self.language
        self._frame_offset = 0
        self._sent_samples = 0
        self._ahead = ""
        self._half_word = []
        # (stream time, session time) where the two part: the model hears a pause as
        # a fixed length of silence, whatever its duration in the session.
        self._anchors = deque()

    def insert_audio_chunk(self, audio, audio_stream_end_time):
        audio = np.asarray(audio, dtype=np.float32)
        if not len(audio):
            return
        start = max(0.0, audio_stream_end_time - len(audio) / self.SAMPLING_RATE)
        if not self._anchors:
            self._append(self._pause)
            self._anchors.append((0.0, start))
        sent = self._sent_samples / self.SAMPLING_RATE
        heard, heard_start = self._anchors[-1]
        if abs(heard_start + sent - heard - start) > 1e-3:
            self._anchors.append((sent, start))
        self._append(audio.copy())
        self._audio_end = audio_stream_end_time

    def _append(self, audio):
        self._pending.append(audio)
        self._sent_samples += len(audio)

    def _process(self, **boundary):
        return self.asr.executor.submit(self._process_on_model_thread, **boundary).result()

    def _process_on_model_thread(self, *, pause=False, final=False):
        if not self._pending and self._encoder is None:
            return [], self._audio_end
        if self._encoder is None:
            self._encoder = self.asr.open_encoder(self.language)
        audio = np.concatenate(self._pending) if self._pending else np.empty(0, dtype=np.float32)
        self._pending.clear()
        self._apply_vocabulary()
        tokens, chunks = [], self._encoder.push(audio, final=final)
        for frames in chunks:
            tokens.extend(self._decode_chunk(frames))
        if pause or final:
            self._ahead = ""
        elif chunks and len(self._encoder.ahead):
            ahead = self.transducer.project(self._encoder.ahead)
            self._ahead = "".join(self.transducer.text(token) for _, token, _, _ in
                                  self.transducer.decode(ahead, self._state, self._choose))
        if self._vocabulary:
            tokens.extend(self._vocabulary.release(final=pause or final))
            if not self._applied_phrases and not self._vocabulary.pending():
                self._vocabulary = None  # The list was cleared: commit at once again.
        if chunks or pause or final:
            tokens = self._whole_words(self._half_word + tokens)
        # The flag describes the last text handed to the caller, so a call that
        # returns nothing keeps the value the previous call left.
        carried_ends_with_space = self._last_text_ends_with_space
        tokens = self._collapse_space_runs(tokens)
        if pause or final:
            # The model closes an utterance with a standalone '▁' token and opens the
            # next one with a space-prefixed first word. Both encode the same
            # separator, so joining the committed pieces reads 'test.  We'. Keep the
            # next utterance's space and drop this trailing one.
            while tokens and not tokens[-1].text.strip():
                tokens.pop()
            if tokens:
                tokens[-1].text = tokens[-1].text.rstrip()
                # The returned line no longer ends in a space; the next utterance's
                # leading space supplies the separator.
                self._last_text_ends_with_space = False
            else:
                # Trailing silence, or only the closing space token that was just
                # popped: nothing is returned, so the caller's last line is unchanged.
                self._last_text_ends_with_space = carried_ends_with_space
        if final:
            self._reset()
            if self._vocabulary:
                self._vocabulary.restart()
        return tokens, self._audio_end

    def _session_span(self, frame):
        """When a frame was heard. Frames come in order, so passed anchors go."""
        stream_time = frame * self._frame_sec
        while len(self._anchors) > 1 and self._anchors[1][0] <= stream_time:
            self._anchors.popleft()
        heard, start = self._anchors[0]
        # A frame of the silence sent for a pause belongs before the next speech.
        limit = self._anchors[1][1] if len(self._anchors) > 1 else self._audio_end
        start = min(start + stream_time - heard, limit)
        return start, min(start + self._frame_sec, limit)

    def _whole_words(self, tokens):
        """The tokens without the start of a word that the text ahead goes on with."""
        self._half_word = []
        held = self._vocabulary and self._vocabulary.pending()
        if self._ahead and not held and self._ahead[0] not in " .,!?;:":
            start = max((i for i, token in enumerate(tokens) if token.text.startswith(" ")), default=0)
            tokens, self._half_word = tokens[:start], tokens[start:]
        return tokens

    def _collapse_space_runs(self, tokens):
        # The decoder emits a standalone space token and then a space-prefixed word
        # whenever a word starts after a token boundary -- at an utterance start, but
        # also mid-utterance and across decode batches. Joined verbatim that reads
        # 'the.  We'. Collapse each run to exactly one space: the space separates the
        # two words, so dropping all of it would glue them into 'the.We'.
        kept = []
        for token in tokens:
            text = token.text
            if self._last_text_ends_with_space and text.startswith(' '):
                text = text.lstrip(' ')
                token.text = text
            if not text:
                continue
            self._last_text_ends_with_space = text.endswith(' ')
            kept.append(token)
        return kept

    @property
    def _choose(self):
        return self._vocabulary.choose if self._vocabulary else None

    def _decode_chunk(self, frames):
        projected = self.transducer.project(frames)
        if self._vocabulary:
            self._vocabulary.hear(projected, self._frame_offset)
        tokens = []
        for frame, token, before, self._state in self.transducer.decode(
                projected, self._state, self._choose):
            self._detected_language = self.transducer.language(token) or self._detected_language
            text = self.transducer.text(token)
            if not text:
                continue
            start, end = self._session_span(self._frame_offset + frame)
            out = ASRToken(start=start, end=end, text=text, detected_language=self._detected_language)
            if self._vocabulary:
                self._vocabulary.hold(_Symbol(token, self._frame_offset + frame, before, out))
            else:
                tokens.append(out)
        self._frame_offset += len(frames)
        return tokens

    def process_iter(self, is_last=False):
        return self._process(final=is_last)

    def finish(self):
        return self._process(final=True)

    def start_silence(self):
        if self._encoder is None and not self._pending:
            return [], self._audio_end
        self._append(self._pause)
        return self._process(pause=True)

    def new_speaker(self, *args, **kwargs):
        return self.finish()

    def end_silence(self, silence_duration, offset):
        late = self.finish()[0] if silence_duration > self._NEW_UTTERANCE_SECONDS else []
        self._audio_end += silence_duration
        return late  # Symbols that came out in the silence belong before the pause.

    def get_buffer(self):
        """The words that wait for their end or a correction, then those read ahead."""
        held = self._half_word + (self._vocabulary.pending() if self._vocabulary else [])
        text = "".join(token.text for token in held) + self._ahead
        if self._last_text_ends_with_space:
            text = text.lstrip(" ")
        return Transcript(start=held[0].start if held else self._audio_end, end=self._audio_end, text=text)
