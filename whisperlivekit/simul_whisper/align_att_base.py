"""Abstract base class for AlignAtt streaming decoders (PyTorch & MLX)."""
import logging
from abc import ABC, abstractmethod
from bisect import bisect_left
from functools import lru_cache
from itertools import accumulate

from whisperlivekit.timed_objects import ASRToken
from whisperlivekit.vocabulary import MAX_PHRASE_CHARS, PhraseTrie, piece_trie
from whisperlivekit.whisper import DecodingOptions, tokenizer

from .config import AlignAttConfig

DEC_PAD = 50257
# A token is spoken within this distance of the frame it attends to most,
# and starts where this share of its attention in there has passed.
TOKEN_REACH_SECONDS = 0.5
TOKEN_START_SHARE = 0.25
logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _pieces(encoding):
    """What each of Whisper's tokens writes, except the halves of a character."""
    texts = {}
    for token in range(encoding.eot_token if hasattr(encoding, "eot_token") else DEC_PAD - 1):
        try:
            texts[token] = encoding.decode_single_token_bytes(token).decode()
        except (KeyError, UnicodeDecodeError):
            pass
    return piece_trie(texts)


class _Favored:
    """A list of phrases as bonuses on the tokens of the model."""

    def __init__(self, phrases):
        self._phrases, self._trie, self._kept = phrases, None, {}

    def trie(self, encoding):
        if self._trie is None:  # By the first token that needs it: a whole page takes a while.
            self._trie = PhraseTrie(self._phrases, _pieces(encoding))
        return self._trie

    def bonuses(self, under_way, logits):
        """Tokens and their bonuses. Most of the time no phrase is under way: kept on the GPU."""
        if under_way not in self._kept:
            bonuses = self._trie.bonuses(under_way)
            self._kept[under_way] = (logits.new_tensor(list(bonuses), dtype=int),
                                     logits.new_tensor(list(bonuses.values())))
        return self._kept[under_way]


class AttentionStats:
    """Mean and standard deviation of the attention over all tokens of a call.

    Keeps two rows instead of the attention itself.
    """

    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.squares = 0.0

    def update(self, attn):
        """Add the tokens of `attn` (..., tokens, frames), return (mean, std)."""
        count = attn.shape[-2]
        total = self.count + count
        mean = attn.mean(axis=-2, keepdims=True)
        squares = ((attn - mean) ** 2).sum(axis=-2, keepdims=True)
        shift = mean - self.mean
        self.squares = self.squares + squares + shift ** 2 * (self.count * count / total)
        self.mean = self.mean + shift * (count / total)
        self.count = total
        return self.mean, (self.squares / total) ** 0.5


class AlignAttBase(ABC):
    """
    Abstract base class for AlignAtt streaming decoders.

    Provides shared logic for both PyTorch and MLX implementations:
    - Properties (speaker, global_time_offset)
    - Pure-Python methods (warmup, trim_context, refresh_segment, etc.)
    - Template infer() with abstract hooks for tensor-specific operations
    - Post-decode logic (token splitting, timestamped word building)

    Subclasses must implement ~20 abstract methods for tensor-specific ops.
    """

    # === Properties ===

    @property
    def speaker(self):
        return self.state.speaker

    @speaker.setter
    def speaker(self, value):
        self.state.speaker = value

    @property
    def global_time_offset(self):
        return self.state.global_time_offset

    @global_time_offset.setter
    def global_time_offset(self, value):
        self.state.global_time_offset = value

    # === Constructor helpers ===

    def _base_init(self, cfg: AlignAttConfig, model):
        """Common initialization — call from subclass __init__."""
        self.model = model
        self.cfg = cfg
        self.decode_options = DecodingOptions(
            language=cfg.language,
            without_timestamps=True,
            task=cfg.task,
        )
        self.tokenizer_is_multilingual = cfg.tokenizer_is_multilingual
        self.max_text_len = model.dims.n_text_ctx
        if cfg.max_context_tokens is None:
            self.max_context_tokens = self.max_text_len
        else:
            self.max_context_tokens = cfg.max_context_tokens

    def _init_state_common(self, cfg: AlignAttConfig):
        """Common state initialization — call from subclass _init_state."""
        self.create_tokenizer(cfg.language if cfg.language != "auto" else None)
        self.state.tokenizer = self.tokenizer
        self.state.detected_language = cfg.language if cfg.language != "auto" else None
        self.state.global_time_offset = 0.0
        self.state.last_attend_frame = -cfg.rewind_threshold
        self.state.speaker = -1

    # === Shared concrete methods ===

    def warmup(self, audio):
        try:
            self.insert_audio(audio)
            self.infer(is_last=True)
            self.refresh_segment(complete=True)
            logger.info("Model warmed up successfully")
        except Exception as e:
            logger.exception(f"Model warmup failed: {e}")
            # Warmup exercises the exact inference path every session uses:
            # if it fails, every session would silently produce empty
            # captions (seen with the torch 2.13 MLX device mismatch, #383).
            raise RuntimeError(
                "Model warmup inference failed; refusing to serve since "
                f"sessions would produce empty output. Cause: {e}"
            ) from e

    def create_tokenizer(self, language=None):
        self.tokenizer = tokenizer.get_tokenizer(
            multilingual=self.tokenizer_is_multilingual,
            language=language,
            num_languages=self.model.num_languages,
            task=self.decode_options.task,
        )
        self.state.tokenizer = self.tokenizer

    def trim_context(self):
        logger.info("Trimming context")
        c = len(self.state.context.as_token_ids()) - len(self.state.context.prefix_token_ids)
        logger.info(f"Context text: {self.state.context.as_text()}")
        l = sum(t.shape[1] for t in self.state.tokens) + c
        after = 0 if self.cfg.static_init_prompt is None else len(self.cfg.static_init_prompt)
        while c > self.max_context_tokens or l > self.max_text_len - 20:
            t = self.state.context.trim_words(after=after)
            l -= t
            c -= t
            logger.debug(f"len {l}, c {c}, max_context_tokens {self.max_context_tokens}")
            if t == 0:
                break
        logger.info(f"Context after trim: {self.state.context.text} (len: {l})")

    def restart_decoding(self):
        """Forget the decoded tokens, but not the audio."""
        self.init_tokens()
        self.state.last_attend_frame = -self.cfg.rewind_threshold
        self.state.cumulative_time_offset = 0.0
        self.init_context()
        self.state.pending_incomplete_tokens = []
        self.state.pending_incomplete_token_timestamps = []
        self.state.pending_retries = 0

    def refresh_segment(self, complete=False):
        logger.debug("Refreshing segment:")
        self.restart_decoding()
        logger.debug(f"Context: {self.state.context}")
        if not complete and len(self.state.segments) > 2:
            self.state.segments = self.state.segments[-2:]
        else:
            logger.debug("removing all segments.")
            self.state.segments = []
        self.state.log_segments += 1
        if complete and hasattr(self.state, "release_gpu_memory"):
            self.state.release_gpu_memory()

    def segments_len(self):
        return sum(s.shape[0] for s in self.state.segments) / 16000

    def _apply_minseglen(self):
        segments_len = self.segments_len()
        if segments_len < self.cfg.audio_min_len:
            logger.debug("waiting for next segment")
            return False
        return True

    def _clean_cache(self):
        self.state.clean_cache()

    def debug_print_tokens(self, tokens):
        for i in range(min(self.cfg.beam_size, tokens.shape[0])):
            logger.debug(self.tokenizer.decode_with_timestamps(tokens[i].tolist()))

    # === Language detection ===

    def _detect_language_if_needed(self, encoder_feature, force=False):
        if (
            self.cfg.language == "auto"
            and self.state.detected_language is None
            and (force or self.state.first_timestamp)
        ):
            seconds_since_start = self.segments_len() - (self.state.first_timestamp or 0.0)
            if force or seconds_since_start >= 2.0:
                language_tokens, language_probs = self.lang_id(encoder_feature)
                top_lan, p = max(language_probs[0].items(), key=lambda x: x[1])
                logger.info(f"Detected language: {top_lan} with p={p:.4f}")
                self.create_tokenizer(top_lan)
                self.state.last_attend_frame = -self.cfg.rewind_threshold
                self.state.cumulative_time_offset = 0.0
                self.init_tokens()
                self.init_context()
                self.state.detected_language = top_lan
                logger.info(f"Tokenizer language: {self.tokenizer.language}")

    def forget_language(self):
        """Detect the language again on the speech that follows."""
        self.create_tokenizer(None)
        self.state.detected_language = None

    # === Template infer() ===

    def infer(self, is_last=False, force_language=False):
        """Main inference — template method calling abstract hooks for tensor ops."""
        new_segment = True

        if len(self.state.segments) == 0:
            logger.debug("No segments, nothing to do")
            return []
        if not self._apply_minseglen():
            logger.debug(f"applied minseglen {self.cfg.audio_min_len} > {self.segments_len()}.")
            return []

        input_segments = self._concat_segments()
        encoder_feature, content_mel_len = self._encode(input_segments)
        self._evaluate(encoder_feature)

        self._detect_language_if_needed(encoder_feature, force=force_language)
        self.trim_context()
        current_tokens = self._current_tokens()

        fire_detected = self.fire_at_boundary(encoder_feature[:, :content_mel_len, :])

        sum_logprobs = self._init_sum_logprobs()
        completed = False
        token_len_before = current_tokens.shape[1]
        l_absolute_timestamps = []
        token_starts = []
        attention_stats = AttentionStats()

        audio_duration_s = self.segments_len()
        max_tokens = max(50, int(audio_duration_s * 15 * 1.5))
        tokens_produced = 0
        most_attended_frame = None

        while not completed and current_tokens.shape[1] < self.max_text_len:
            tokens_produced += 1
            if tokens_produced > max_tokens:
                logger.warning(
                    f"[Loop Detection] Too many tokens ({tokens_produced}) "
                    f"for {audio_duration_s:.2f}s audio. Breaking."
                )
                current_tokens = current_tokens[:, :token_len_before]
                break

            tokens_for_logits = current_tokens if new_segment else current_tokens[:, -1:]
            logits, cross_attns = self._get_logits_and_cross_attn(
                tokens_for_logits, encoder_feature
            )
            self._evaluate(logits)

            if new_segment and self._check_no_speech(logits):
                break

            logits = logits[:, -1, :]

            if new_segment:
                logits = self._suppress_blank_tokens(logits)
            new_segment = False

            logits = self._apply_token_suppression(logits)
            logits = self._apply_dry_penalty(logits, current_tokens)
            logits = self._favor_phrases(logits, current_tokens)
            current_tokens, completed = self._update_tokens(
                current_tokens, logits, sum_logprobs
            )
            self._evaluate(current_tokens)

            logger.debug(f"Decoding completed: {completed}")
            self.debug_print_tokens(current_tokens)

            attn, token_attn = self._process_cross_attention(
                cross_attns, content_mel_len, attention_stats
            )
            frames_list, most_attended_frame = self._get_attended_frames(attn)

            absolute_timestamps = [
                (frame * 0.02 + self.state.cumulative_time_offset)
                for frame in frames_list
            ]
            l_absolute_timestamps.append(absolute_timestamps[0])
            token_starts.append(self._token_start(token_attn, most_attended_frame))
            logger.debug(f"Absolute timestamps: {absolute_timestamps}")

            if completed:
                current_tokens = current_tokens[:, :-1]
                break

            # Rewind check
            if (
                not is_last
                and self.state.last_attend_frame - most_attended_frame
                > self.cfg.rewind_threshold
            ):
                if current_tokens.shape[1] > 1 and self._is_special_token(current_tokens):
                    logger.debug("omit rewinding from special tokens")
                    self.state.last_attend_frame = most_attended_frame
                else:
                    logger.debug(
                        f"[rewind detected] current: {most_attended_frame}, "
                        f"last: {self.state.last_attend_frame}"
                    )
                    self.state.last_attend_frame = -self.cfg.rewind_threshold
                    current_tokens = self._rewind_tokens()
                    break
            else:
                self.state.last_attend_frame = most_attended_frame

            if content_mel_len - most_attended_frame <= (
                4 if is_last else self.cfg.frame_threshold
            ):
                logger.debug(
                    f"attention reaches the end: {most_attended_frame}/{content_mel_len}"
                )
                current_tokens = current_tokens[:, :-1]
                break

        # Post-decode: split tokens and build timestamped words
        tokens_to_split = self._tokens_to_list(current_tokens, token_len_before)
        token_timestamps = self._normalize_token_timestamps(
            l_absolute_timestamps,
            len(tokens_to_split),
        )
        if self.state.pending_incomplete_tokens:
            logger.debug(
                f"[UTF-8 Fix] Prepending {len(self.state.pending_incomplete_tokens)} "
                f"pending tokens: {self.state.pending_incomplete_tokens}"
            )
            tokens_to_split, token_timestamps = self._prepend_pending_tokens(
                tokens_to_split,
                token_timestamps,
            )
            token_starts = self.state.pending_incomplete_token_starts + token_starts

        new_hypothesis, split_words, split_tokens = self._split_tokens(
            tokens_to_split, fire_detected, is_last
        )

        new_tokens_tensor = self._make_new_tokens_tensor(new_hypothesis)
        self.state.tokens.append(new_tokens_tensor)
        logger.info(f"Output: {self.tokenizer.decode(new_hypothesis)}")

        self._clean_cache()

        if len(l_absolute_timestamps) >= 2 and self.state.first_timestamp is None:
            self.state.first_timestamp = l_absolute_timestamps[0]

        timestamped_words = self._build_timestamped_words(
            split_words, split_tokens, token_timestamps, token_starts
        )
        self._handle_pending_tokens(split_words, split_tokens, token_timestamps, token_starts)

        return timestamped_words

    # === Post-decode shared helpers ===

    def _token_start(self, token_attn, attended_frame):
        """Time at which a token starts.

        The attention peaks later than that, how much later depends on the model.
        """
        reach = round(TOKEN_REACH_SECONDS / 0.02)
        first_frame = max(0, attended_frame - reach)
        passed = list(accumulate(token_attn[first_frame:attended_frame + reach + 1].tolist()))
        frame = first_frame + bisect_left(passed, TOKEN_START_SHARE * passed[-1])
        return frame * 0.02 + self.state.cumulative_time_offset

    def _split_tokens(self, tokens_list, fire_detected, is_last):
        """Split token list into words. Returns (hypothesis, split_words, split_tokens)."""
        if fire_detected or is_last:
            new_hypothesis = tokens_list
            split_words, split_tokens = self.tokenizer.split_to_word_tokens(new_hypothesis)
        else:
            split_words, split_tokens = self.tokenizer.split_to_word_tokens(tokens_list)
            if len(split_words) > 1:
                new_hypothesis = [i for sublist in split_tokens[:-1] for i in sublist]
            else:
                new_hypothesis = []
        return new_hypothesis, split_words, split_tokens

    @staticmethod
    def _normalize_token_timestamps(timestamps, expected_len):
        normalized = [float(ts) for ts in timestamps[:expected_len]]
        if len(normalized) >= expected_len:
            return normalized
        fallback = normalized[-1] if normalized else 0.0
        return normalized + [fallback] * (expected_len - len(normalized))

    def _prepend_pending_tokens(self, tokens_to_split, token_timestamps):
        pending_tokens = list(self.state.pending_incomplete_tokens)
        pending_timestamps = list(
            getattr(self.state, "pending_incomplete_token_timestamps", [])
        )

        if len(pending_timestamps) != len(pending_tokens):
            logger.warning(
                "[UTF-8 Fix] Pending token/timestamp length mismatch: "
                "%d tokens, %d timestamps",
                len(pending_tokens),
                len(pending_timestamps),
            )
            fallback = (
                pending_timestamps[-1]
                if pending_timestamps
                else (token_timestamps[0] if token_timestamps else 0.0)
            )
            if len(pending_timestamps) > len(pending_tokens):
                pending_timestamps = pending_timestamps[:len(pending_tokens)]
            else:
                pending_timestamps.extend(
                    [fallback] * (len(pending_tokens) - len(pending_timestamps))
                )

        return pending_tokens + tokens_to_split, pending_timestamps + token_timestamps

    @staticmethod
    def _word_timestamps(token_timestamps, start_idx, token_count):
        return token_timestamps[start_idx:start_idx + token_count]

    @staticmethod
    def _fallback_timestamp(token_timestamps, idx):
        if not token_timestamps:
            return 0.0
        if idx < len(token_timestamps):
            return token_timestamps[idx]
        return token_timestamps[-1]

    def _build_timestamped_words(
        self, split_words, split_tokens, token_timestamps, token_starts=()
    ):
        """Build list of timestamped ASRToken from split words."""
        MIN_WORD_DURATION = 0.02
        FALLBACK_WORD_DURATION = 0.10

        timestamped_words = []
        timestamp_idx = 0
        replacement_char = "\ufffd"

        for word, word_tokens in zip(split_words, split_tokens):
            word_token_count = len(word_tokens)
            if replacement_char in word:
                cleaned = word.replace(replacement_char, "")
                if not cleaned.strip():
                    logger.debug(f"[UTF-8 Filter] Skipping: {repr(word)}")
                    timestamp_idx += word_token_count
                    continue
                logger.debug(f"[UTF-8 Filter] Cleaned {repr(word)} -> {repr(cleaned)}")
                word = cleaned

            word_timestamps = self._word_timestamps(
                token_timestamps,
                timestamp_idx,
                word_token_count,
            )
            if not word_timestamps:
                logger.warning(
                    "Timestamp index %d out of range, using local fallback",
                    timestamp_idx,
                )
                word_timestamps = [
                    self._fallback_timestamp(token_timestamps, timestamp_idx)
                ]

            start_timestamp = word_timestamps[0]
            next_word_idx = timestamp_idx + word_token_count
            if next_word_idx < len(token_timestamps):
                end_timestamp = token_timestamps[next_word_idx]
            else:
                end_timestamp = word_timestamps[-1] + FALLBACK_WORD_DURATION
            end_timestamp = max(
                end_timestamp,
                start_timestamp + MIN_WORD_DURATION,
            )
            spoken = None
            if token_starts:
                # Up to the start of the next token, but not through a pause.
                spoken_end = min(
                    [word_timestamps[-1] + TOKEN_REACH_SECONDS]
                    + token_starts[next_word_idx:next_word_idx + 1]
                )
                spoken_start = self._fallback_timestamp(token_starts, timestamp_idx)
                spoken = (round(spoken_start, 2), round(spoken_end, 2))
            timestamp_idx += word_token_count

            timestamp_entry = ASRToken(
                start=round(start_timestamp, 2),
                end=round(end_timestamp, 2),
                text=word,
                speaker=self.state.speaker,
                detected_language=self.state.detected_language,
                spoken=spoken,
            ).with_offset(self.state.global_time_offset)
            timestamped_words.append(timestamp_entry)

        return timestamped_words

    def _handle_pending_tokens(
        self, split_words, split_tokens, token_timestamps, token_starts=()
    ):
        """Handle incomplete UTF-8 tokens for next chunk."""
        MAX_PENDING_TOKENS = 10
        MAX_PENDING_RETRIES = 2
        replacement_char = "\ufffd"

        if split_words and replacement_char in split_words[-1]:
            self.state.pending_retries += 1
            if self.state.pending_retries > MAX_PENDING_RETRIES:
                logger.warning(
                    f"[UTF-8 Fix] Dropping {len(split_tokens[-1])} incomplete tokens "
                    f"after {MAX_PENDING_RETRIES} retries (won't resolve)"
                )
                self.state.pending_incomplete_tokens = []
                self.state.pending_incomplete_token_timestamps = []
                self.state.pending_retries = 0
            elif len(split_tokens[-1]) <= MAX_PENDING_TOKENS:
                self.state.pending_incomplete_tokens = split_tokens[-1]
                pending_start_idx = sum(len(tokens) for tokens in split_tokens[:-1])
                pending_timestamps = self._word_timestamps(
                    token_timestamps,
                    pending_start_idx,
                    len(split_tokens[-1]),
                )
                self.state.pending_incomplete_token_timestamps = (
                    self._normalize_token_timestamps(
                        pending_timestamps,
                        len(split_tokens[-1]),
                    )
                )
                self.state.pending_incomplete_token_starts = self._word_timestamps(
                    token_starts,
                    pending_start_idx,
                    len(split_tokens[-1]),
                )
                logger.debug(
                    f"[UTF-8 Fix] Holding {len(self.state.pending_incomplete_tokens)} "
                    f"incomplete tokens for next chunk (retry {self.state.pending_retries})"
                )
            else:
                logger.warning(
                    f"[UTF-8 Fix] Skipping {len(split_tokens[-1])} tokens "
                    f"(exceeds limit of {MAX_PENDING_TOKENS}, likely hallucination)"
                )
                self.state.pending_incomplete_tokens = []
                self.state.pending_incomplete_token_timestamps = []
                self.state.pending_retries = 0
        else:
            self.state.pending_incomplete_tokens = []
            self.state.pending_incomplete_token_timestamps = []
            self.state.pending_retries = 0

    # === Vocabulary ===

    _favored = None

    def set_vocabulary(self, phrases):
        """Replace the phrases to expect, from the next token on. The cache stays as it is."""
        self._favored = _Favored(phrases) if phrases else None

    def _favor_phrases(self, logits, current_tokens):
        """A bonus for the tokens that start or continue a phrase."""
        favored = self._favored  # Another list can come while this one is used.
        if favored is None:
            return logits
        trie = favored.trie(self.tokenizer.encoding)
        for row, written in enumerate(current_tokens[:, -MAX_PHRASE_CHARS:].tolist()):
            under_way = ()
            for token in written:
                under_way = trie.advance(under_way, token)
            tokens, bonuses = favored.bonuses(under_way, logits)
            logits[row] = logits[row].index_add(0, tokens, bonuses)
        return logits

    # === Repetition penalty ===

    def _apply_dry_penalty(self, logits, current_tokens):
        """DRY penalty v0: penalize tokens that would extend a verbatim repetition.
        See https://github.com/oobabooga/text-generation-webui/pull/5677

        Scans the decoded sequence for positions where the current suffix already
        appeared --> for each such match, the token that followed it in the past is
        penalised exponentially with the match length
        """
        eot = self.tokenizer.eot
        seq = current_tokens[0].tolist()
        if len(seq) < 5:
            return logits

        last = seq[-1]
        if last >= eot:
            return logits

        penalties = {}
        for i in range(len(seq) - 2, -1, -1):
            if seq[i] != last:
                continue
            next_tok = seq[i + 1]
            if next_tok >= eot:
                continue

            length = 1
            while length < 50:
                j, k = i - length, len(seq) - 1 - length
                if j < 0 or k <= i:
                    break
                if seq[j] != seq[k] or seq[j] >= eot:
                    break
                length += 1

            if next_tok not in penalties or length > penalties[next_tok]:
                penalties[next_tok] = length

        if penalties:
            max_len = max(penalties.values())
            if max_len >= 4:
                logger.debug(f"[DRY] penalising {len(penalties)} tokens (longest match: {max_len})")
            for tok, length in penalties.items():
                if length >= 2:
                    logits[:, tok] = logits[:, tok] - 1.0 * 2.0 ** (length - 2)

        return logits

    # === Abstract methods — subclass must implement ===

    @abstractmethod
    def _init_state(self, cfg: AlignAttConfig):
        """Initialize per-session decoder state."""
        ...

    @abstractmethod
    def init_tokens(self):
        """Initialize token sequence with framework-specific tensors."""
        ...

    @abstractmethod
    def init_context(self):
        """Initialize context buffer with framework-specific TokenBuffer."""
        ...

    @abstractmethod
    def insert_audio(self, segment=None):
        """Insert audio segment into buffer."""
        ...

    @abstractmethod
    def _current_tokens(self):
        """Build current token tensor for decoding."""
        ...

    @abstractmethod
    def fire_at_boundary(self, feature):
        """Check if we should fire at word boundary."""
        ...

    @abstractmethod
    def lang_id(self, encoder_features):
        """Language detection from encoder features. Returns (tokens, probs)."""
        ...

    @abstractmethod
    def _concat_segments(self):
        """Concatenate audio segments into single array/tensor."""
        ...

    @abstractmethod
    def _encode(self, input_segments):
        """Encode audio. Returns (encoder_feature, content_mel_len)."""
        ...

    @abstractmethod
    def _init_sum_logprobs(self):
        """Create zero sum_logprobs tensor for beam search."""
        ...

    @abstractmethod
    def _get_logits_and_cross_attn(self, tokens, encoder_feature):
        """Get logits and cross-attention from decoder. Returns (logits, cross_attns)."""
        ...

    @abstractmethod
    def _check_no_speech(self, logits):
        """Check no_speech probability at start of segment. Returns True to break."""
        ...

    @abstractmethod
    def _suppress_blank_tokens(self, logits):
        """Suppress blank/EOT tokens at segment start. Returns modified logits."""
        ...

    @abstractmethod
    def _apply_token_suppression(self, logits):
        """Apply general token suppression. Returns modified logits."""
        ...

    @abstractmethod
    def _update_tokens(self, current_tokens, logits, sum_logprobs):
        """Update tokens via decoder. Returns (current_tokens, completed)."""
        ...

    @abstractmethod
    def _process_cross_attention(self, cross_attns, content_mel_len, stats):
        """Normalise the newest token's attention over all tokens in `stats`.

        Returns (attention tensor, plain attention of the newest token).
        """
        ...

    @abstractmethod
    def _get_attended_frames(self, attn):
        """Get most attended frames. Returns (frames_as_python_list, first_frame_int)."""
        ...

    @abstractmethod
    def _is_special_token(self, current_tokens):
        """Check if second-to-last token is a special token (>= DEC_PAD)."""
        ...

    @abstractmethod
    def _rewind_tokens(self):
        """Concatenate state tokens for rewind. Returns token tensor."""
        ...

    @abstractmethod
    def _tokens_to_list(self, current_tokens, start_col):
        """Extract tokens as Python list from start_col onwards."""
        ...

    @abstractmethod
    def _make_new_tokens_tensor(self, hypothesis):
        """Create tensor from hypothesis token list, repeated for beam search."""
        ...

    @abstractmethod
    def _evaluate(self, tensor):
        """Evaluate lazy tensor (mx.eval for MLX, no-op for PyTorch)."""
        ...
