"""Local Cohere Transcribe 2 inference for LocalAgreement."""

import logging
import threading
import unicodedata
from pathlib import Path

import numpy as np

from whisperlivekit.config import COHERE_FILES, COHERE_MODELS
from whisperlivekit.timed_objects import ASRToken

logger = logging.getLogger(__name__)


def _window_prefix(text, language):
    """Keep words separated when LocalAgreement starts a fresh window."""
    if language in {"ja", "zh"}:
        return ""
    if language is None:
        letters = [char for char in text if char.isalpha()]
        cjk = sum(unicodedata.name(char, "").startswith(
            ("CJK", "HIRAGANA", "KATAKANA", "HALFWIDTH KATAKANA")
        ) for char in letters)
        if 2 * cjk > len(letters):
            return ""
    return " "


def _timed_tokens(alignment, duration, language):
    """Project aligned words onto the transcript to preserve punctuation and spacing."""
    text = alignment["text"]
    if not text.strip():
        return []

    tokens = []
    cursor = 0
    last_end = 0.0
    unaligned = {item["index"]: item["text"] for item in alignment.get("unaligned_words", [])}
    word_index = 0
    for chunk in alignment["chunks"]:
        word = chunk["text"].strip()
        if not word:
            continue
        # The same word may occur earlier, in a part that has no timestamps.
        search_from = cursor
        while word_index in unaligned:
            missing = unaligned[word_index].strip()
            match = text.find(missing, search_from)
            if match >= 0:
                search_from = match + len(missing)
            word_index += 1
        position = text.find(word, search_from)
        word_index += 1
        if position < 0:
            # Tokenizer normalization can change the spelling. Keep the whole text and the window span.
            tokens = [ASRToken(0.0, duration, text, detected_language=language)]
            cursor = len(text)
            break
        start, end = chunk["timestamp"]
        start = min(duration, max(last_end, start))
        end = min(duration, max(start, end))
        gap = text[cursor:position]
        if any(char.isalnum() for char in gap):
            # No CTC alignment: only the span of the whole phrase between the two words is known.
            tokens.append(ASRToken(last_end, start, gap.rstrip(), detected_language=language))
            gap = gap[len(gap.rstrip()):]
        elif tokens and gap.strip():
            tokens[-1].text += gap.rstrip()
            gap = gap[len(gap.rstrip()):]
        tokens.append(ASRToken(start, end, gap + word, detected_language=language))
        cursor = position + len(word)
        last_end = end

    tail = text[cursor:]
    if not tokens or any(char.isalnum() for char in tail):
        tokens.append(ASRToken(last_end, duration, tail, detected_language=language))
    else:
        tokens[-1].text += tail
    tokens[0].text = _window_prefix(text, language) + tokens[0].text
    return tokens


class CohereASR:
    """Transcribe 16 kHz mono windows using a shared Transformers model."""

    SAMPLING_RATE = 16000
    sep = ""

    def __init__(self, lan, model_name_or_path=COHERE_MODELS["base"], cache_dir=None):
        import torch
        from huggingface_hub import snapshot_download

        try:
            from transformers import CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor
        except ImportError as exc:
            raise ImportError(
                'Cohere Transcribe 2 requires its optional dependencies. '
                'Install with pip install -e ".[cohere]".'
            ) from exc

        self.original_language = None if lan == "auto" else lan
        self._session_lock = threading.RLock()
        device = "cpu"
        dtype = torch.float32
        if torch.cuda.is_available():
            device = "cuda"
            if torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
        elif torch.backends.mps.is_available():
            device = "mps"
        logger.info("Loading Cohere Transcribe 2 from %s on %s", model_name_or_path, device)
        # Loading by ID from the cache can silently replace the CTC tokenizer with the decoder tokenizer.
        if not Path(model_name_or_path).is_dir():
            model_name_or_path = snapshot_download(
                model_name_or_path, cache_dir=cache_dir, allow_patterns=COHERE_FILES,
            )
        self.processor = CohereAsrV2Processor.from_pretrained(model_name_or_path, cache_dir=cache_dir)
        self.model = CohereAsrV2ForConditionalGeneration.from_pretrained(
            model_name_or_path, cache_dir=cache_dir, dtype=dtype,
        ).to(device).eval()
        alignment_tokenizer = self.processor.alignment_tokenizer
        expected_blank = self.model.config.alignment_head_config.vocab_size - 1
        if alignment_tokenizer is None or (
            alignment_tokenizer.convert_tokens_to_ids(self.processor.word_start_token) != expected_blank
        ):
            raise ValueError("The Cohere checkpoint's alignment tokenizer does not match its word timestamp head.")

    def transcribe(self, audio, init_prompt=""):
        """Decode one growing window with the model's native alignment heads."""
        import torch

        audio = np.asarray(audio, dtype=np.float32)
        # Feature normalization needs at least two 10 ms frames to compute a variance.
        if audio.size < 320:
            return []
        with self._session_lock, torch.inference_mode():
            language = self.original_language
            inputs = self.processor.apply_transcription_request(audio, language=language)
            inputs = inputs.to(self.model.device, dtype=self.model.dtype)
            output = self.model.generate(**inputs, return_alignment_logits=True)
            transcripts = self.processor.decode(output.sequences, skip_special_tokens=True)
            [alignment] = self.processor.align_word_timestamps(
                transcripts, output.alignment_logits, inputs["attention_mask"],
                language=language, audio_chunk_index=inputs["audio_chunk_index"],
            )
        return _timed_tokens(alignment, audio.size / self.SAMPLING_RATE, language)

    @staticmethod
    def ts_words(result):
        return result

    @staticmethod
    def segments_end_ts(result):
        return [result[-1].end] if result else []
