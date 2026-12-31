import gc
import logging
import platform
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from whisperlivekit.backend_support import faster_backend_available, mlx_backend_available
from whisperlivekit.model_paths import detect_model_format, resolve_model_path
from whisperlivekit.simul_whisper.config import AlignAttConfig
from whisperlivekit.simul_whisper.simul_whisper import AlignAtt
from whisperlivekit.timed_objects import ASRToken, ChangeSpeaker, Transcript
from whisperlivekit.warmup import load_file
from whisperlivekit.whisper import load_model, tokenizer

logger = logging.getLogger(__name__)
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)


HAS_MLX_WHISPER = mlx_backend_available(warn_on_missing=True)
if HAS_MLX_WHISPER:
    from .mlx import MLXAlignAtt
    from .mlx_encoder import load_mlx_encoder, load_mlx_model, mlx_model_mapping
else:
    mlx_model_mapping = {}
    MLXAlignAtt = None
HAS_FASTER_WHISPER = faster_backend_available(warn_on_missing=not HAS_MLX_WHISPER)
if HAS_FASTER_WHISPER:
    from faster_whisper import WhisperModel
else:
    WhisperModel = None

MIN_DURATION_REAL_SILENCE = 5

class SimulStreamingOnlineProcessor:
    """Online processor for SimulStreaming ASR."""
    SAMPLING_RATE = 16000
    _COMMITTED_EPSILON = 0.05
    _MIN_WORD_SECONDS = 0.02
    _INTRA_BATCH_REWIND_SECONDS = 0.75
    _REWIND_RESET_SECONDS = 1.0
    _RECENT_WORD_HISTORY = 80
    _MIN_REPETITION_WORDS = 12
    # Silence appended when the audio stops without a pause. The decoder holds
    # back tokens that attend to the last frames of its buffer, so a word
    # spoken right at the cut would otherwise be lost.
    _CUT_PADDING_SECONDS = 0.3

    def __init__(self, asr, logfile=sys.stderr):
        self.asr = asr
        self.logfile = logfile
        self.end = 0.0
        self.buffer = []
        self.model = self._create_alignatt()
        self._last_committed_end = 0.0
        self._last_word_end = 0.0
        self._recent_words = []
        self._audio_since_boundary = False

        if asr.tokenizer:
            self.model.tokenizer = asr.tokenizer
            self.model.state.tokenizer = asr.tokenizer

    def _create_alignatt(self):
        """Create the AlignAtt decoder instance based on ASR mode."""
        if self.asr.use_full_mlx and HAS_MLX_WHISPER:
            return MLXAlignAtt(cfg=self.asr.cfg, mlx_model=self.asr.mlx_model)
        else:
            return AlignAtt(
                cfg=self.asr.cfg,
                loaded_model=self.asr.shared_model,
                mlx_encoder=self.asr.mlx_encoder,
                fw_encoder=self.asr.fw_encoder,
            )

    def start_silence(self):
        tokens, processed_upto = self.process_iter(is_last=True)
        self._audio_since_boundary = False
        return tokens, processed_upto

    def finish(self) -> Tuple[List[ASRToken], float]:
        """Final decode at the end of the stream."""
        return self._decode_at_cut()

    def flush_utterance(self) -> Tuple[List[ASRToken], float]:
        """Final decode on a client flush; the session continues afterwards."""
        return self._decode_at_cut()

    def _decode_at_cut(self) -> Tuple[List[ASRToken], float]:
        # A pause detected by the VAD already ends in silence and was decoded
        # by start_silence(); only audio received since then needs this.
        if not self._audio_since_boundary:
            return [], self.end
        padding_len = int(self.SAMPLING_RATE * self._CUT_PADDING_SECONDS)
        if self.asr.use_full_mlx:
            padding = np.zeros(padding_len, dtype=np.float32)
        else:
            padding = torch.zeros(padding_len)
        self.model.insert_audio(padding)
        tokens, processed_upto = self.process_iter(is_last=True)
        # The padding is not part of the stream: take it back out, so audio
        # that follows a flush continues the same segment. A word cut by the
        # flush is then heard whole, with its first half already committed.
        segments = self.model.state.segments
        if segments and segments[-1] is padding:
            segments.pop()
        for token in tokens:
            token.end = min(token.end, self.end)
            token.start = min(token.start, token.end)
        self._last_committed_end = min(self._last_committed_end, self.end)
        self._last_word_end = min(self._last_word_end, self.end)
        self._audio_since_boundary = False
        return tokens, processed_upto

    def end_silence(self, silence_duration, offset) -> List[ASRToken]:
        """Handle silence period.

        A long pause drops the audio before it. Words still waiting for
        language detection could then never be decoded again, so the language is
        detected on what there is, and the words are returned to be committed.
        """
        pending_words: List[ASRToken] = []
        self.end += silence_duration
        long_silence = silence_duration >= MIN_DURATION_REAL_SILENCE
        if not long_silence:
            gap_len = int(16000 * silence_duration)
            if gap_len > 0:
                if self.asr.use_full_mlx:
                    gap_silence = np.zeros(gap_len, dtype=np.float32)
                else:
                    gap_silence = torch.zeros(gap_len)
                self.model.insert_audio(gap_silence)
                # The pause was decoded when it started, but a token held back
                # then can be decoded now that silence follows it.
                self._audio_since_boundary = True
        if long_silence:
            if self.buffer:
                # These words were decoded without a language. Detect it on the
                # little speech there is and decode once more, without holding
                # the rest of the session to a guess made on so little audio.
                pending_words, _ = self.process_iter(is_last=True, force_language=True)
                self.buffer = []
                self.model.forget_language()
            self.model.refresh_segment(complete=True)
            self.model.global_time_offset = silence_duration + offset
            self._last_committed_end = max(self._last_committed_end, self.model.global_time_offset)
            self._recent_words = []
        return pending_words

    def insert_audio_chunk(self, audio: np.ndarray, audio_stream_end_time):
        """Append an audio chunk to be processed by SimulStreaming."""
        self.end = audio_stream_end_time
        self._audio_since_boundary = True
        if self.asr.use_full_mlx:
            self.model.insert_audio(audio)
        else:
            audio_tensor = torch.from_numpy(audio).float()
            self.model.insert_audio(audio_tensor)

    def new_speaker(
        self,
        change_speaker: ChangeSpeaker,
    ) -> Tuple[List[ASRToken], float]:
        """Flush and return the previous speaker's final tokens before reset."""
        tokens, processed_upto = self.process_iter(is_last=True)
        self.model.refresh_segment(complete=True)
        self.model.speaker = change_speaker.speaker
        self.model.global_time_offset = change_speaker.start
        self._last_committed_end = max(self._last_committed_end, change_speaker.start)
        self._recent_words = []
        return tokens or [], processed_upto

    def get_buffer(self):
        concat_buffer = Transcript.from_tokens(tokens= self.buffer, sep='')
        return concat_buffer

    @staticmethod
    def _words_from_tokens(tokens: List[ASRToken]) -> List[str]:
        words: List[str] = []
        for token in tokens:
            text = (token.text or "").casefold()
            words.extend(_WORD_RE.findall(text))
        return words

    @classmethod
    def _has_repetition_loop(cls, words: List[str]) -> bool:
        if len(words) < cls._MIN_REPETITION_WORDS:
            return False

        single_run = 1
        for previous, current in zip(words, words[1:]):
            if current == previous:
                single_run += 1
                if single_run >= 8:
                    return True
            else:
                single_run = 1

        max_ngram = min(8, len(words) // 2)
        for size in range(2, max_ngram + 1):
            repeat_count = 1
            cursor = len(words)
            while cursor - (2 * size) >= 0:
                tail = words[cursor - size:cursor]
                previous = words[cursor - (2 * size):cursor - size]
                if tail != previous:
                    break
                repeat_count += 1
                cursor -= size

            if repeat_count >= 3 and repeat_count * size >= cls._MIN_REPETITION_WORDS:
                return True

        for size in range(2, max_ngram + 1):
            counts = {}
            for index in range(0, len(words) - size + 1):
                ngram = tuple(words[index:index + size])
                counts[ngram] = counts.get(ngram, 0) + 1
            if not counts:
                continue
            most_common_count = max(counts.values())
            coverage = most_common_count * size / len(words)
            if (
                most_common_count >= 4
                and most_common_count * size >= cls._MIN_REPETITION_WORDS
                and coverage >= 0.55
            ):
                return True

        return False

    def _reset_after_unstable_output(self, reason: str) -> None:
        logger.warning("[SimulStreaming guard] %s; resetting current segment", reason)
        self.model.refresh_segment(complete=True)
        self.model.global_time_offset = max(self._last_committed_end, self.end)
        self.buffer = []
        self._recent_words = []

    def _filter_stable_words(self, tokens: List[ASRToken]) -> List[ASRToken]:
        stable: List[ASRToken] = []
        last_end = self._last_committed_end

        for token in tokens:
            token_start = float(token.start or 0.0)
            token_end = float(token.end or token_start)
            if token_end < token_start:
                logger.warning(
                    "[SimulStreaming guard] dropping invalid token span %.2f -> %.2f: %r",
                    token_start,
                    token_end,
                    token.text,
                )
                continue
            if token_end <= self._last_committed_end + self._COMMITTED_EPSILON:
                logger.debug(
                    "[SimulStreaming guard] dropping stale token ending at %.2f after %.2f: %r",
                    token_end,
                    self._last_committed_end,
                    token.text,
                )
                continue
            if stable and last_end - token_end > self._INTRA_BATCH_REWIND_SECONDS:
                logger.debug(
                    "[SimulStreaming guard] dropping rewound token ending at %.2f after %.2f: %r",
                    token_end,
                    last_end,
                    token.text,
                )
                continue
            stable.append(token)
            last_end = max(last_end, token_end)

        return stable

    def _set_spoken_times(self, tokens: List[ASRToken]) -> None:
        """Give the words the times they were spoken at, one after the other.

        Until here they carry the attended times: only those go back when the
        decoder repeats itself, which is what the checks above look for.
        """
        for token in tokens:
            start, end = token.spoken or (token.start, token.end)
            token.start = max(start, self._last_word_end)
            token.end = max(end, token.start + self._MIN_WORD_SECONDS)
            self._last_word_end = token.end

    def _remember_committed_words(self, tokens: List[ASRToken]) -> None:
        words = self._words_from_tokens(tokens)
        if not words:
            return
        self._recent_words.extend(words)
        if len(self._recent_words) > self._RECENT_WORD_HISTORY:
            self._recent_words = self._recent_words[-self._RECENT_WORD_HISTORY:]

    def process_iter(self, is_last=False, force_language=False) -> Tuple[List[ASRToken], float]:
        """
        Process accumulated audio chunks using SimulStreaming.

        Returns a tuple: (list of committed ASRToken objects, float representing the audio processed up to time).
        """
        try:
            timestamped_words = self.model.infer(is_last=is_last, force_language=force_language)

            if not timestamped_words:
                return [], self.end

            if self.model.cfg.language == "auto" and timestamped_words[0].detected_language is None:
                self.buffer.extend(timestamped_words)
                return [], self.end

            stable_words = self._filter_stable_words(timestamped_words)
            if not stable_words:
                max_end = max(float(token.end or 0.0) for token in timestamped_words)
                if self._last_committed_end - max_end > self._REWIND_RESET_SECONDS:
                    self._reset_after_unstable_output(
                        f"all emitted words rewound behind committed time "
                        f"{self._last_committed_end:.2f}s"
                    )
                self.buffer = []
                return [], self.end

            words_for_loop_check = self._recent_words + self._words_from_tokens(stable_words)
            if self._has_repetition_loop(words_for_loop_check):
                self._reset_after_unstable_output("repetition loop detected")
                return [], self.end

            self.buffer = []
            self._last_committed_end = max(
                self._last_committed_end,
                max(float(token.end or 0.0) for token in stable_words),
            )
            self._remember_committed_words(stable_words)
            self._set_spoken_times(stable_words)
            return stable_words, self.end
        except Exception as e:
            logger.exception(f"SimulStreaming processing error: {e}")
            return [], self.end

    def warmup(self, audio, init_prompt=""):
        """Warmup the SimulStreaming model."""
        try:
            if self.asr.use_full_mlx:
                # MLX mode: ensure numpy array
                if hasattr(audio, 'numpy'):
                    audio = audio.numpy()
            self.model.insert_audio(audio)
            self.model.infer(True)
            self.model.refresh_segment(complete=True)
            logger.info("SimulStreaming model warmed up successfully")
        except Exception as e:
            logger.exception(f"SimulStreaming warmup failed: {e}")

    def __del__(self):
        gc.collect()
        if not getattr(self.asr, 'use_full_mlx', True) and torch is not None:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


class SimulStreamingASR:
    """SimulStreaming backend with AlignAtt policy."""
    sep = ""

    def __init__(self, logfile=sys.stderr, **kwargs):
        self.logfile = logfile
        self.transcribe_kargs = {}

        for key, value in kwargs.items():
            setattr(self, key, value)

        if self.decoder_type is None:
            self.decoder_type = 'greedy' if self.beams == 1 else 'beam'
        if self.decoder_type not in ('greedy', 'beam'):
            raise ValueError("decoder_type must be 'greedy' or 'beam'")
        if self.decoder_type == 'greedy' and self.beams != 1:
            raise ValueError("The greedy decoder requires --beams 1")

        self.fast_encoder = False
        self._resolved_model_path = None
        self._resolved_decoder_model_path = None
        self._resolved_encoder_model_path = None
        self.encoder_backend = "whisper"
        self.use_full_mlx = getattr(self, "use_full_mlx", False)
        preferred_backend = getattr(self, "backend", "auto")
        compatible_whisper_mlx, compatible_faster_whisper = True, True

        decoder_path = self._decoder_path_from_config()
        decoder_model_info = None
        if decoder_path:
            resolved_decoder_path = resolve_model_path(decoder_path)
            self._resolved_decoder_model_path = resolved_decoder_path
            self._resolved_model_path = resolved_decoder_path
            self.decoder_model_path = str(resolved_decoder_path)
            if self.model_path:
                self.model_path = str(resolved_decoder_path)

            decoder_model_info = detect_model_format(resolved_decoder_path)
            if not self.use_full_mlx and not decoder_model_info.has_pytorch:
                raise FileNotFoundError(
                    self._decoder_path_error(resolved_decoder_path, decoder_model_info)
                )
            self.model_name = self._model_name_from_path(resolved_decoder_path)
        elif self.model_size is not None:
            self.model_name = self.model_size
        else:
            raise ValueError(
                "Either --model or --decoder-model-path must be specified for SimulStreaming. "
                "Use --encoder-model-path only for the fast encoder weights."
            )

        if self.encoder_model_path:
            resolved_encoder_path = resolve_model_path(self.encoder_model_path)
            self._resolved_encoder_model_path = resolved_encoder_path
            self.encoder_model_path = str(resolved_encoder_path)
            encoder_model_info = detect_model_format(resolved_encoder_path)
            compatible_whisper_mlx = encoder_model_info.compatible_whisper_mlx
            compatible_faster_whisper = encoder_model_info.compatible_faster_whisper
        elif decoder_model_info is not None:
            compatible_whisper_mlx = decoder_model_info.compatible_whisper_mlx
            compatible_faster_whisper = decoder_model_info.compatible_faster_whisper

        is_multilingual = not self.model_name.endswith(".en")

        self.encoder_backend = self._resolve_encoder_backend(
            preferred_backend,
            compatible_whisper_mlx,
            compatible_faster_whisper,
        )
        self.fast_encoder = self.encoder_backend in ("mlx-whisper", "faster-whisper")
        if self.encoder_backend == "whisper":
            self.disable_fast_encoder = True

        # MLX full decoder disabled by default — MLXAlignAtt has known issues
        # with token generation after punctuation. Users can opt-in with
        # --use-full-mlx if they want to test it.
        # if self.encoder_backend == "mlx-whisper" and platform.system() == "Darwin":
        #     if not hasattr(self, '_full_mlx_disabled'):
        #         self.use_full_mlx = True

        self.cfg = AlignAttConfig(
                tokenizer_is_multilingual= is_multilingual,
                segment_length=self.min_chunk_size,
                frame_threshold=self.frame_threshold,
                language=self.lan,
                audio_max_len=self.audio_max_len,
                audio_min_len=self.audio_min_len,
                cif_ckpt_path=self.cif_ckpt_path,
                decoder_type=self.decoder_type,
                beam_size=self.beams,
                task="translate" if self.direct_english_translation else "transcribe",
                never_fire=self.never_fire,
                init_prompt=self.init_prompt,
                max_context_tokens=self.max_context_tokens,
                static_init_prompt=self.static_init_prompt,
        )

        # Set up tokenizer for translation if needed
        if self.direct_english_translation:
            self.tokenizer = self.set_translate_task()
        else:
            self.tokenizer = None

        self.mlx_encoder, self.fw_encoder, self.mlx_model = None, None, None
        self.shared_model = None

        if self.use_full_mlx and HAS_MLX_WHISPER:
            logger.info('MLX Whisper backend used.')
            if self._resolved_encoder_model_path is not None:
                mlx_model_path = str(self._resolved_encoder_model_path)
            elif self._resolved_decoder_model_path is not None:
                mlx_model_path = str(self._resolved_decoder_model_path)
            else:
                mlx_model_path = mlx_model_mapping.get(self.model_name)
            if not mlx_model_path:
                raise FileNotFoundError(
                    f"MLX Whisper backend requested but no compatible weights found for model '{self.model_name}'."
                )
            self.mlx_model = load_mlx_model(path_or_hf_repo=mlx_model_path)
            self._warmup_mlx_model()
        elif self.encoder_backend == "mlx-whisper":
            # hybrid mode: mlx encoder + pytorch decoder
            logger.info('SimulStreaming will use MLX Whisper encoder with PyTorch decoder.')
            if self._resolved_encoder_model_path is not None:
                mlx_model_path = str(self._resolved_encoder_model_path)
            elif self._resolved_decoder_model_path is not None:
                mlx_model_path = str(self._resolved_decoder_model_path)
            else:
                mlx_model_path = mlx_model_mapping.get(self.model_name)
            if not mlx_model_path:
                raise FileNotFoundError(
                    f"MLX Whisper backend requested but no compatible weights found for model '{self.model_name}'."
                )
            self.mlx_encoder = load_mlx_encoder(path_or_hf_repo=mlx_model_path)
            self.shared_model = self.load_model()
        elif self.encoder_backend == "faster-whisper":
            logger.info('SimulStreaming will use Faster Whisper for the encoder.')
            if self._resolved_encoder_model_path is not None:
                fw_model = str(self._resolved_encoder_model_path)
            elif self._resolved_decoder_model_path is not None:
                fw_model = str(self._resolved_decoder_model_path)
            else:
                fw_model = self.model_name
            self.fw_encoder = WhisperModel(
                fw_model,
                device='auto',
                compute_type='auto',
            )
            self.shared_model = self.load_model()
        else:
            self.shared_model = self.load_model()

    def _decoder_path_from_config(self) -> Optional[str]:
        """Resolve the decoder path from explicit config and legacy aliases."""
        legacy_model_path = getattr(self, "model_path", None)
        decoder_model_path = getattr(self, "decoder_model_path", None)
        if legacy_model_path and decoder_model_path and legacy_model_path != decoder_model_path:
            raise ValueError(
                "--model-path is a legacy alias for --decoder-model-path; provide only one "
                "decoder path or make both values identical."
            )
        return decoder_model_path or legacy_model_path

    @staticmethod
    def _model_name_from_path(path: Path) -> str:
        return path.name if path.is_dir() else path.stem

    @staticmethod
    def _decoder_path_error(path: Path, model_info) -> str:
        ct2_markers = {"model.bin", "encoder.bin", "decoder.bin"}
        vocab_markers = {"vocabulary.json", "vocabulary.txt", "shared_vocabulary.json"}
        looks_like_ct2 = (
            path.is_dir()
            and any((path / marker).exists() for marker in ct2_markers)
            and any((path / marker).exists() for marker in vocab_markers)
        )
        if (model_info.compatible_faster_whisper or looks_like_ct2) and not model_info.has_pytorch:
            return (
                f"SimulStreaming --model-path/--decoder-model-path must point to "
                f"PyTorch Whisper decoder/alignment weights, but {path} looks like a "
                "Faster-Whisper/CTranslate2 encoder-only directory. Use "
                "--encoder-model-path <ct2_dir> together with --model <whisper-model>, "
                "or provide --decoder-model-path <pytorch_dir> for the decoder."
            )
        return f"No PyTorch checkpoint (.pt/.bin/.safetensors) found under {path}"

    def _warmup_mlx_model(self):
        """Warmup the full MLX model."""
        warmup_audio = load_file(self.warmup_file)
        if warmup_audio is not None:
            temp_model = MLXAlignAtt(
                cfg=self.cfg,
                mlx_model=self.mlx_model,
            )
            temp_model.warmup(warmup_audio)
            logger.info("Full MLX model warmed up successfully")


    def _resolve_encoder_backend(self, preferred_backend, compatible_whisper_mlx, compatible_faster_whisper):
        choice = preferred_backend or "auto"
        if self.disable_fast_encoder:
            return "whisper"
        if choice == "whisper":
            return "whisper"
        if choice == "mlx-whisper":
            if not self._can_use_mlx(compatible_whisper_mlx):
                raise RuntimeError("mlx-whisper backend requested but MLX Whisper is unavailable or incompatible with the provided model.")
            return "mlx-whisper"
        if choice == "faster-whisper":
            if not self._can_use_faster(compatible_faster_whisper):
                raise RuntimeError("faster-whisper backend requested but Faster-Whisper is unavailable or incompatible with the provided model.")
            return "faster-whisper"
        if choice == "openai-api":
            raise ValueError("openai-api backend is only supported with the LocalAgreement policy.")
        # auto mode
        if platform.system() == "Darwin" and self._can_use_mlx(compatible_whisper_mlx):
            return "mlx-whisper"
        if self._can_use_faster(compatible_faster_whisper):
            return "faster-whisper"
        return "whisper"

    def _has_custom_model_path(self):
        return (
            self._resolved_encoder_model_path is not None
            or self._resolved_decoder_model_path is not None
        )

    def _can_use_mlx(self, compatible_whisper_mlx):
        if not HAS_MLX_WHISPER:
            return False
        if self._has_custom_model_path():
            return compatible_whisper_mlx
        return self.model_name in mlx_model_mapping

    def _can_use_faster(self, compatible_faster_whisper):
        if not HAS_FASTER_WHISPER:
            return False
        if self._has_custom_model_path():
            return compatible_faster_whisper
        return True

    def load_model(self):
        model_ref = str(self._resolved_decoder_model_path) if self._resolved_decoder_model_path else self.model_name
        lora_path = getattr(self, 'lora_path', None)
        whisper_model = load_model(
            name=model_ref,
            download_root=getattr(self, 'model_cache_dir', None),
            decoder_only=self.fast_encoder,
            custom_alignment_heads=self.custom_alignment_heads,
            lora_path=lora_path,
        )
        warmup_audio = load_file(self.warmup_file)
        if warmup_audio is not None:
            warmup_audio = torch.from_numpy(warmup_audio).float()
            if self.fast_encoder:
                temp_model = AlignAtt(
                    cfg=self.cfg,
                    loaded_model=whisper_model,
                    mlx_encoder=self.mlx_encoder,
                    fw_encoder=self.fw_encoder,
                )
                temp_model.warmup(warmup_audio)
            else:
                whisper_model.transcribe(warmup_audio, language=self.lan if self.lan != 'auto' else None)
        return whisper_model

    def set_translate_task(self):
        """Set up translation task."""
        if self.cfg.language == 'auto':
            raise ValueError('Translation cannot be done with language = auto')
        return tokenizer.get_tokenizer(
            multilingual=True,
            language=self.cfg.language,
            num_languages=99,
            task="translate"
        )

    def transcribe(self, audio):
        """
        Warmup is done directly in load_model
        """
        pass
