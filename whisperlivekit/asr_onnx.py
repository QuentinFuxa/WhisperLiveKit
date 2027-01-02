"""Nemotron Unified on any CPU: no GPU, no PyTorch, no MLX.

ONNX Runtime, which WLK already installs, runs the encoder in 8 bits. The features and
the two small networks of the transducer run in NumPy (``transducer``). The session, the
pauses, the provisional text and the live vocabulary are those of the MLX backend.
"""
from __future__ import annotations

import json
import logging
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from whisperlivekit.asr_capabilities import declared_capabilities
from whisperlivekit.transducer import (
    BufferedEncoder,
    Transducer,
    bpe_encoder,
    checked_context,
    phrase_pieces,
    prompt_key,
)

logger = logging.getLogger(__name__)

# NVIDIA's weights, exported by the Roundhouse project and checked against NeMo there.
MODEL_REPO = "getroundhouse/nemotron-labs-unified-asr-0.6b"
MODEL_REVISION = "08660b0ffdabd11ab9a9042b8f307e36d79b5573"
MODEL_FILES = ("onnx/encoder-int8.onnx", "transducer.safetensors", "vocab.json")

# The language prompts of the checkpoint, for the languages the model was released for.
PROMPTS = {
    "en-US": 0, "en-GB": 1, "es-ES": 2, "fr-FR": 8, "de-DE": 9, "ru-RU": 11, "pt-BR": 12,
    "pt-PT": 13, "it-IT": 15, "nl-NL": 16, "pl-PL": 17, "uk-UA": 19, "ro-RO": 20,
    "el-GR": 21, "cs-CZ": 22, "hu-HU": 23, "sv-SE": 24, "da-DK": 25, "fi-FI": 26,
    "sk-SK": 28, "hr-HR": 29, "bg-BG": 30, "lt-LT": 31, "et-EE": 60, "lv-LV": 61,
    "sl-SI": 62, "fr-CA": 100, "mt-MT": 102,
}
_AUTO_PROMPT = 127
_BLANK = 4095

# ---------------------------------------------------------------------------
# Features: NeMo's log-mel, 10 ms apart
# ---------------------------------------------------------------------------

_FFT, _WINDOW, _HOP, _MELS = 512, 400, 160, 128
_FRAME = 8 * _HOP  # The encoder writes one frame for eight of these.


def _mel_filters():
    """Slaney's filters, triangles on a scale that is linear up to 1 kHz."""
    step = np.log(6.4) / 27
    top = 15 + np.log(8) / step
    points = np.linspace(0, top, _MELS + 2)
    edges = np.where(points < 15, points * 200 / 3, 1000 * np.exp(step * (points - 15)))
    slopes = edges[:, None] - np.linspace(0, 8000, _FFT // 2 + 1)
    widths = np.diff(edges)[:, None]
    triangles = np.maximum(0, np.minimum(-slopes[:-2] / widths[:-1], slopes[2:] / widths[1:]))
    return (triangles * 2 / (edges[2:] - edges[:-2])[:, None]).astype(np.float32)


_FILTERS = _mel_filters()
_TAPER = np.pad(np.hanning(_WINDOW), (_FFT - _WINDOW) // 2).astype(np.float32)


def features(audio):
    """``(mels, frames)``, each mel normalized over the window, and the frames with audio."""
    heard = len(audio) // _HOP
    audio = np.concatenate([audio[:1], audio[1:] - 0.97 * audio[:-1]]).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, _FFT // 2), _FFT)[::_HOP]
    power = np.abs(np.fft.rfft(frames * _TAPER)).astype(np.float32) ** 2
    mel = np.log(power @ _FILTERS.T + 2**-24).T
    valid = mel[:, :heard]
    mel = (mel - valid.mean(1, keepdims=True)) / (valid.std(1, ddof=1, keepdims=True) + 1e-5)
    mel[:, heard:] = 0
    return mel.astype(np.float32), heard


def attention_mask(frames, left, chunk, right):
    """What each frame may look at: its chunk, ``left`` frames before and ``right`` after."""
    start = np.arange(frames) // chunk * chunk
    seen = np.arange(frames)
    return ((seen >= (start - left)[:, None]) & (seen < (start + chunk + right)[:, None])).astype(np.int32)


# ---------------------------------------------------------------------------
# The shared model
# ---------------------------------------------------------------------------

def _read_safetensors(path):
    with open(path, "rb") as file:
        header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
        data = file.read()
    header.pop("__metadata__", None)
    dtypes = {"F16": np.float16, "F32": np.float32}
    return {name: np.frombuffer(data[slice(*entry["data_offsets"])], dtypes[entry["dtype"]])
            .reshape(entry["shape"]).astype(np.float32) for name, entry in header.items()}


def _transducer(weights, vocabulary):
    def layer(index):
        name = "decoder.prediction.dec_rnn.lstm.{}_{}_l" + str(index)
        return (np.concatenate([weights[name.format("weight", source)] for source in ("ih", "hh")], axis=1),
                weights[name.format("bias", "ih")] + weights[name.format("bias", "hh")])

    def dense(name):
        return weights[f"joint.{name}.weight"], weights[f"joint.{name}.bias"]

    return Transducer(vocabulary, embedding=weights["decoder.prediction.embed.weight"],
                      layers=[layer(0), layer(1)], encoder=dense("enc"), prediction=dense("pred"),
                      output=dense("joint_net.2"), blank_id=_BLANK)


class OnnxNemotronASR:
    """The model, loaded once. ``transducer.RnntOnlineProcessor`` holds a session."""

    sep = ""
    backend_choice = "nemotron-onnx"
    frame_samples = _FRAME
    capabilities = declared_capabilities("nemotron-onnx")

    def __init__(self, lan="auto", model_dir=None, att_context=None, threads=0, logfile=sys.stderr):
        import onnxruntime

        self.logfile = logfile
        self.original_language = self.language_prompt(lan)
        self.att_context = checked_context(att_context or (70, 7, 7), ("left", "chunk", "right"))
        encoder, weights, vocabulary = (Path(path) for path in self._files(model_dir))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._encoder = onnxruntime.InferenceSession(
            str(encoder), options, providers=["CPUExecutionProvider"])
        pieces = {int(token): piece for token, piece in json.loads(vocabulary.read_text("utf-8")).items()}
        self.transducer = _transducer(_read_safetensors(weights), [pieces[i] for i in range(len(pieces))])
        # One window at a time: each already uses every core.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wlk-nemotron")
        self._pieces = self._encode_text = None

    @staticmethod
    def _files(model_dir):
        if model_dir:
            files = [Path(model_dir).expanduser() / name for name in MODEL_FILES]
            missing = [name for name, file in zip(MODEL_FILES, files) if not file.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"nemotron-onnx takes a local folder as --asr-model, and {model_dir!r} has no "
                    f"{', '.join(missing)}. Without --asr-model it downloads {MODEL_REPO}.")
            return files
        from huggingface_hub import hf_hub_download

        return [hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION) for name in MODEL_FILES]

    def language_prompt(self, language):
        return prompt_key(language, PROMPTS)

    def open_encoder(self, language):
        prompt = np.array([PROMPTS.get(language, _AUTO_PROMPT)], dtype=np.int32)
        return BufferedEncoder(lambda windows: [self._encode(window, prompt) for window in windows],
                               self.att_context, _FRAME)

    def _encode(self, window, prompt):
        mel, heard = features(window)
        frames, count = self._encoder.run(["encoder", "encoder_length"], {
            "mel": mel[None], "mel_length": np.array([heard], dtype=np.int32), "prompt_id": prompt,
            "attention_mask": attention_mask(-(-mel.shape[1] // 8), *self.att_context)[None],
        })
        return frames[0].T[:int(count[0])]

    def pieces(self):
        if self._pieces is None:
            self._pieces = phrase_pieces(self.transducer)
        return self._pieces

    def encode_text(self, text):
        if self._encode_text is None:
            self._encode_text = bpe_encoder(self.transducer.vocabulary)
        return self._encode_text(text)
