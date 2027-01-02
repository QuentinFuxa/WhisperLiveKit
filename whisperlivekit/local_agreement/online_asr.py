import logging
import sys
from typing import List, Optional, Tuple

import numpy as np

from whisperlivekit.timed_objects import ASRToken, Sentence, Transcript
from whisperlivekit.vocabulary import Vocabulary

logger = logging.getLogger(__name__)

class HypothesisBuffer:
    """
    Buffer to store and process ASR hypothesis tokens.

    It holds:
      - committed_in_buffer: tokens that have been confirmed (committed)
      - buffer: the last hypothesis that is not yet committed
      - new: new tokens coming from the recognizer
    """
    def __init__(self, logfile=sys.stderr, confidence_validation=False):
        self.confidence_validation = confidence_validation
        self.committed_in_buffer: List[ASRToken] = []
        self.buffer: List[ASRToken] = []
        self.new: List[ASRToken] = []
        self.last_committed_time = 0.0
        self.last_committed_word: Optional[str] = None
        self.logfile = logfile

    def insert(self, new_tokens: List[ASRToken], offset: float):
        """
        Insert new tokens (after applying a time offset) and compare them with the
        already committed tokens. Only tokens that extend the committed hypothesis
        are added.
        """
        # Apply the offset to each token.
        new_tokens = [token.with_offset(offset) for token in new_tokens]
        # Only keep tokens that are roughly “new”
        self.new = [token for token in new_tokens if token.start > self.last_committed_time - 0.1]

        if self.new:
            first_token = self.new[0]
            if abs(first_token.start - self.last_committed_time) < 1:
                if self.committed_in_buffer:
                    committed_len = len(self.committed_in_buffer)
                    new_len = len(self.new)
                    # Try to match 1 to 5 consecutive tokens
                    max_ngram = min(min(committed_len, new_len), 5)
                    for i in range(1, max_ngram + 1):
                        committed_ngram = " ".join(token.text for token in self.committed_in_buffer[-i:])
                        new_ngram = " ".join(token.text for token in self.new[:i])
                        if committed_ngram == new_ngram:
                            removed = []
                            for _ in range(i):
                                removed_token = self.new.pop(0)
                                removed.append(repr(removed_token))
                            logger.debug(f"Removing last {i} words: {' '.join(removed)}")
                            break

    def flush(self) -> List[ASRToken]:
        """
        Returns the committed chunk, defined as the longest common prefix
        between the previous hypothesis and the new tokens.
        """
        committed: List[ASRToken] = []
        while self.new:
            current_new = self.new[0]
            if self.confidence_validation and current_new.probability and current_new.probability > 0.95:
                committed.append(current_new)
                self.last_committed_word = current_new.text
                self.last_committed_time = current_new.end
                self.new.pop(0)
                self.buffer.pop(0) if self.buffer else None
            elif not self.buffer:
                break
            elif current_new.text == self.buffer[0].text:
                committed.append(current_new)
                self.last_committed_word = current_new.text
                self.last_committed_time = current_new.end
                self.buffer.pop(0)
                self.new.pop(0)
            else:
                break
        self.buffer = self.new
        self.new = []
        self.committed_in_buffer.extend(committed)
        return committed

    def pop_committed(self, time: float):
        """
        Remove tokens (from the beginning) that have ended before `time`.
        """
        while self.committed_in_buffer and self.committed_in_buffer[0].end <= time:
            self.committed_in_buffer.pop(0)



class OnlineASRProcessor:
    """
    Processes incoming audio in a streaming fashion, calling the ASR system
    periodically, and uses a hypothesis buffer to commit and trim recognized text.

    The processor supports two types of buffer trimming:
      - "sentence": trims at sentence boundaries (using a sentence tokenizer)
      - "segment": trims at fixed segment durations.
    """
    SAMPLING_RATE = 16000
    _MOST_REMINDED = 20

    def __init__(
        self,
        asr,
        logfile=sys.stderr,
    ):
        """
        asr: An ASR system object (for example, a WhisperASR instance) that
             provides a `transcribe` method, a `ts_words` method (to extract tokens),
             a `segments_end_ts` method, and a separator attribute `sep`.
        tokenize_method: A function that receives text and returns a list of sentence strings.
        buffer_trimming: A tuple (option, seconds), where option is either "sentence" or "segment".
        """
        self.asr = asr
        self.tokenize = asr.tokenizer
        self.logfile = logfile
        self.confidence_validation = asr.confidence_validation
        self.global_time_offset = 0.0
        self._vocabulary = Vocabulary()
        self.init()

        self.buffer_trimming_way = asr.buffer_trimming
        self.buffer_trimming_sec = asr.buffer_trimming_sec

        if self.buffer_trimming_way not in ["sentence", "segment"]:
            raise ValueError("buffer_trimming must be either 'sentence' or 'segment'")
        if self.buffer_trimming_sec <= 0:
            raise ValueError("buffer_trimming_sec must be positive")
        elif self.buffer_trimming_sec > 30:
            logger.warning(
                f"buffer_trimming_sec is set to {self.buffer_trimming_sec}, which is very long. It may cause OOM."
            )

    def new_speaker(self, change_speaker) -> Tuple[List[ASRToken], float]:
        """Flush and return the previous speaker's final tokens before reset."""
        tokens, processed_upto = self._last_pass()
        self.init(offset=change_speaker.start)
        return tokens or [], processed_upto

    def _last_pass(self):
        """Decode once more to confirm the last words, as nothing else may come.

        When that pass is the first with a reminder, it can correct them instead. Then the
        correction needs its own confirmation, usually from the kept result.
        """
        tokens, processed_upto = self.process_iter()
        if self._vocabulary and self.transcript_buffer.buffer:
            confirmed, processed_upto = self.process_iter()
            tokens = tokens + confirmed
        return tokens, processed_upto

    def init(self, offset: Optional[float] = None):
        """Initialize or reset the processing buffers."""
        self.audio_buffer = np.array([], dtype=np.float32)
        self._last_decode = None
        self.transcript_buffer = HypothesisBuffer(logfile=self.logfile, confidence_validation=self.confidence_validation)
        self.buffer_time_offset = offset if offset is not None else 0.0
        self.transcript_buffer.last_committed_time = self.buffer_time_offset
        self.committed: List[ASRToken] = []
        self.time_of_last_asr_output = 0.0

    def get_audio_buffer_end_time(self) -> float:
        """Returns the absolute end time of the current audio_buffer."""
        return self.buffer_time_offset + (len(self.audio_buffer) / self.SAMPLING_RATE)

    def insert_audio_chunk(self, audio: np.ndarray, audio_stream_end_time: Optional[float] = None):
        """Append an audio chunk (a numpy array) to the current audio buffer."""
        self.audio_buffer = np.append(self.audio_buffer, audio)

    def start_silence(self):
        if self.audio_buffer.size == 0:
            return [], self.get_audio_buffer_end_time()
        return self._last_pass()

    def end_silence(self, silence_duration: Optional[float], offset: float):
        if not silence_duration or silence_duration <= 0:
            return

        long_silence = silence_duration >= 5
        if not long_silence:
            gap_samples = int(self.SAMPLING_RATE * silence_duration)
            if gap_samples > 0:
                gap_silence = np.zeros(gap_samples, dtype=np.float32)
                self.insert_audio_chunk(gap_silence)
        else:
            self.init(offset=silence_duration + offset)

        self.global_time_offset += silence_duration

    def insert_silence(self, silence_duration, offset):
        """
        Backwards compatibility shim for legacy callers that still use insert_silence.
        """
        self.end_silence(silence_duration, offset)

    def set_vocabulary(self, phrases):
        """Replace the phrases to expect, from the next pass over the buffer on."""
        self._vocabulary = Vocabulary(phrases)

    def _reminder(self) -> str:
        """The phrases that the last pass may have misheard, for the prompt of the next.

        A prompt holds 224 tokens, and Whisper repeats what it reads there: a whole page
        does not fit, and would be heard in every silence.
        """
        vocabulary = self._vocabulary
        if not vocabulary:
            return ""
        heard = [token.text for token in self.committed if token.end > self.buffer_time_offset]
        likely = vocabulary.index.likely(heard + [token.text for token in self.transcript_buffer.buffer])
        return ", ".join(likely[-self._MOST_REMINDED:]) + ". " if likely else ""

    def prompt(self) -> Tuple[str, str]:
        """
        Returns a tuple: (prompt, context), where:
          - prompt is a 200-character suffix of committed text that falls
            outside the current audio buffer.
          - context is the committed text within the current audio buffer.
        """
        k = len(self.committed)
        while k > 0 and self.committed[k - 1].end > self.buffer_time_offset:
            k -= 1

        prompt_tokens = self.committed[:k]
        prompt_words = [token.text for token in prompt_tokens]
        prompt_list = []
        length_count = 0
        # Use the last words until reaching 200 characters.
        while prompt_words and length_count < 200:
            word = prompt_words.pop(-1)
            length_count += len(word) + 1
            prompt_list.append(word)
        non_prompt_tokens = self.committed[k:]
        context_text = self.asr.sep.join(token.text for token in non_prompt_tokens)
        return self.asr.sep.join(prompt_list[::-1]), context_text

    def get_buffer(self):
        """
        Get the unvalidated buffer in string format.
        """
        return self.concatenate_tokens(self.transcript_buffer.buffer)


    def _transcribe_buffer(self, prompt_text: str):
        """Transcribe the audio buffer, or return the last result if it would repeat.

        A pause asks for a second pass to confirm the last words, usually right
        after a pass over the same audio. ``audio_buffer`` is replaced, never
        modified in place: the same object means the same audio.
        """
        audio = self.audio_buffer
        if self._last_decode is not None:
            last_audio, last_prompt, res = self._last_decode
            if audio is last_audio and prompt_text == last_prompt:
                return res
        logger.debug(
            f"Transcribing {len(audio)/self.SAMPLING_RATE:.2f} seconds from {self.buffer_time_offset:.2f}"
        )
        res = self.asr.transcribe(audio, init_prompt=prompt_text)
        is_repeatable = getattr(self.asr, "is_repeatable", None)
        if is_repeatable is not None and is_repeatable(res):
            self._last_decode = (audio, prompt_text, res)
        else:
            self._last_decode = None
        return res

    def process_iter(self) -> Tuple[List[ASRToken], float]:
        """
        Processes the current audio buffer.

        Returns a tuple: (list of committed ASRToken objects, float representing the audio processed up to time).
        """
        current_audio_processed_upto = self.get_audio_buffer_end_time()
        res = self._transcribe_buffer(self._reminder() + self.prompt()[0])
        tokens = self.asr.ts_words(res)
        heard_before = bool(self.transcript_buffer.buffer)
        self.transcript_buffer.insert(tokens, self.buffer_time_offset)
        committed_tokens = self.transcript_buffer.flush()
        self.committed.extend(committed_tokens)

        if committed_tokens:
            self.time_of_last_asr_output = self.committed[-1].end

        completed = self.concatenate_tokens(committed_tokens)
        logger.debug(f">>>> COMPLETE NOW: {completed.text}")
        incomp = self.concatenate_tokens(self.transcript_buffer.buffer)
        logger.debug(f"INCOMPLETE: {incomp.text}")

        # The faster-whisper VAD filter leaves gaps without words. Trim them as they
        # grow: the reset below would otherwise fire in the speech that follows.
        if getattr(self.asr, "transcribe_kargs", {}).get("vad_filter") and not self.transcript_buffer.buffer:
            buffer_end = self.get_audio_buffer_end_time()
            last_word_end = max(self.buffer_time_offset, self.time_of_last_asr_output)
            if buffer_end - last_word_end > 3.0:
                self.chunk_at(buffer_end - 1.0)
                self.time_of_last_asr_output = buffer_end

        if self.transcript_buffer.buffer and not committed_tokens and not heard_before:
            # Heard for the first time: the next pass confirms these words, and needs their
            # audio. A file, or a late machine, can bring more of it than the buffer keeps.
            return [], current_audio_processed_upto

        buffer_duration = len(self.audio_buffer) / self.SAMPLING_RATE
        if not committed_tokens and buffer_duration > self.buffer_trimming_sec:
            time_since_last_output = self.get_audio_buffer_end_time() - self.time_of_last_asr_output
            if time_since_last_output > self.buffer_trimming_sec:
                logger.warning(
                    f"No ASR output for {time_since_last_output:.2f}s. "
                    f"Resetting buffer to prevent freezing."
                )
                # Passes that never agree still heard something.
                waiting = self.transcript_buffer.buffer
                self.init(offset=self.get_audio_buffer_end_time())
                return waiting, current_audio_processed_upto

        if committed_tokens and self.buffer_trimming_way == "sentence":
            if len(self.audio_buffer) / self.SAMPLING_RATE > self.buffer_trimming_sec:
                self.chunk_completed_sentence()

        s = self.buffer_trimming_sec if self.buffer_trimming_way == "segment" else 30
        if len(self.audio_buffer) / self.SAMPLING_RATE > s:
            self.chunk_completed_segment(res)
            logger.debug("Chunking segment")
        logger.debug(
            f"Length of audio buffer now: {len(self.audio_buffer)/self.SAMPLING_RATE:.2f} seconds"
        )
        return committed_tokens, current_audio_processed_upto

    def chunk_completed_sentence(self):
        """
        If the committed tokens form at least two sentences, chunk the audio
        buffer at the end time of the penultimate sentence.
        Also ensures chunking happens if audio buffer exceeds a time limit.
        """
        buffer_duration = len(self.audio_buffer) / self.SAMPLING_RATE
        if not self.committed:
            if buffer_duration > self.buffer_trimming_sec:
                chunk_time = self.buffer_time_offset + (buffer_duration / 2)
                logger.debug(f"--- No speech detected, forced chunking at {chunk_time:.2f}")
                self.chunk_at(chunk_time)
            return

        logger.debug("COMPLETED SENTENCE: " + " ".join(token.text for token in self.committed))
        # A sentence that ended before the buffer cannot be trimmed, and splitting
        # the whole session on every pass gets slow.
        sentences = self.words_to_sentences(
            [token for token in self.committed if token.end > self.buffer_time_offset]
        )
        for sentence in sentences:
            logger.debug(f"\tSentence: {sentence.text}")

        chunk_done = False
        if len(sentences) >= 2:
            while len(sentences) > 2:
                sentences.pop(0)
            chunk_time = sentences[-2].end
            # The last complete sentence can already be out of the buffer.
            if chunk_time > self.buffer_time_offset:
                logger.debug(f"--- Sentence chunked at {chunk_time:.2f}")
                self.chunk_at(chunk_time)
                chunk_done = True

        if not chunk_done and buffer_duration > self.buffer_trimming_sec:
            last_committed_time = self.committed[-1].end
            logger.debug(f"--- Not enough sentences, chunking at last committed time {last_committed_time:.2f}")
            self.chunk_at(last_committed_time)

    def chunk_completed_segment(self, res):
        """
        Chunk the audio buffer based on segment-end timestamps reported by the ASR.
        Also ensures chunking happens if audio buffer exceeds a time limit.
        """
        buffer_duration = len(self.audio_buffer) / self.SAMPLING_RATE
        if not self.committed:
            if buffer_duration > self.buffer_trimming_sec:
                chunk_time = self.buffer_time_offset + (buffer_duration / 2)
                logger.debug(f"--- No speech detected, forced chunking at {chunk_time:.2f}")
                self.chunk_at(chunk_time)
            return

        logger.debug("Processing committed tokens for segmenting")
        ends = self.asr.segments_end_ts(res)
        last_committed_time = self.committed[-1].end
        chunk_done = False
        if len(ends) > 1:
            logger.debug("Multiple segments available for chunking")
            e = ends[-2] + self.buffer_time_offset
            while len(ends) > 2 and e > last_committed_time:
                ends.pop(-1)
                e = ends[-2] + self.buffer_time_offset
            if e <= last_committed_time:
                logger.debug(f"--- Segment chunked at {e:.2f}")
                self.chunk_at(e)
                chunk_done = True
            else:
                logger.debug("--- Last segment not within committed area")
        else:
            logger.debug("--- Not enough segments to chunk")

        if not chunk_done and buffer_duration > self.buffer_trimming_sec:
            logger.debug(f"--- Buffer too large, chunking at last committed time {last_committed_time:.2f}")
            self.chunk_at(last_committed_time)

        logger.debug("Segment chunking complete")

    def chunk_at(self, time: float):
        """
        Trim both the hypothesis and audio buffer at the given time.
        """
        if time <= self.buffer_time_offset:
            return  # a negative cut would keep only the newest audio and turn the clock back
        logger.debug(f"Chunking at {time:.2f}s")
        logger.debug(
            f"Audio buffer length before chunking: {len(self.audio_buffer)/self.SAMPLING_RATE:.2f}s"
        )
        self.transcript_buffer.pop_committed(time)
        cut_seconds = time - self.buffer_time_offset
        self.audio_buffer = self.audio_buffer[int(cut_seconds * self.SAMPLING_RATE):]
        self.buffer_time_offset = time
        logger.debug(
            f"Audio buffer length after chunking: {len(self.audio_buffer)/self.SAMPLING_RATE:.2f}s"
        )

    def words_to_sentences(self, tokens: List[ASRToken]) -> List[Sentence]:
        """
        Converts a list of tokens to a list of Sentence objects using the provided
        sentence tokenizer.
        """
        if not tokens:
            return []

        full_text = " ".join(token.text for token in tokens)

        if self.tokenize:
            try:
                sentence_texts = self.tokenize(full_text)
            except Exception:
                # Some tokenizers (e.g., MosesSentenceSplitter) expect a list input.
                try:
                    sentence_texts = self.tokenize([full_text])
                except Exception as e2:
                    raise ValueError("Tokenization failed") from e2
        else:
            sentence_texts = [full_text]

        sentences: List[Sentence] = []
        token_index = 0
        for sent_text in sentence_texts:
            sent_text = sent_text.strip()
            if not sent_text:
                continue
            sent_tokens = []
            # Accumulate tokens until matching the length of the sentence text. Spaces
            # don't count: tokens may carry their own, and tokenizers collapse them.
            sent_len = len("".join(sent_text.split()))
            accumulated = 0
            while token_index < len(tokens) and accumulated < sent_len:
                token = tokens[token_index]
                accumulated += len("".join(token.text.split()))
                sent_tokens.append(token)
                token_index += 1
            if sent_tokens:
                sentence = Sentence(
                    start=sent_tokens[0].start,
                    end=sent_tokens[-1].end,
                    text=" ".join(t.text for t in sent_tokens),
                )
                sentences.append(sentence)
        return sentences

    def finish(self) -> Tuple[List[ASRToken], float]:
        """
        Flush the remaining transcript when processing ends.
        Returns a tuple: (list of remaining ASRToken objects, float representing the final audio processed up to time).
        """
        remaining_tokens = self.transcript_buffer.buffer
        self.transcript_buffer.buffer = []
        logger.debug(f"Final non-committed tokens: {remaining_tokens}")
        final_processed_upto = self.buffer_time_offset + (len(self.audio_buffer) / self.SAMPLING_RATE)
        self.buffer_time_offset = final_processed_upto
        return remaining_tokens, final_processed_upto

    def flush_utterance(self) -> Tuple[List[ASRToken], float]:
        """Commit the unagreed hypothesis and start a new utterance.

        Unlike finish(), the processor stays usable: audio inserted afterwards
        is transcribed from the current audio position.
        """
        remaining_tokens = list(self.transcript_buffer.buffer)
        processed_upto = self.get_audio_buffer_end_time()
        self.init(offset=processed_upto)
        return remaining_tokens, processed_upto

    def concatenate_tokens(
        self,
        tokens: List[ASRToken],
        sep: Optional[str] = None,
        offset: float = 0
    ) -> Transcript:
        sep = sep if sep is not None else self.asr.sep
        text = sep.join(token.text for token in tokens)
        # probability = sum(token.probability for token in tokens if token.probability) / len(tokens) if tokens else None
        if tokens:
            start = offset + tokens[0].start
            end = offset + tokens[-1].end
        else:
            start = None
            end = None
        return Transcript(start, end, text)
