# ASR backends

Choose a backend for the hardware and languages you need. Installation extras are declared in [pyproject.toml](../pyproject.toml).

## Without PyTorch

`pip install whisperlivekit` includes PyTorch, which Whisper needs for SimulStreaming, its default policy.
On Linux x86_64 PyTorch also brings the CUDA libraries, which are of no use without an NVIDIA GPU. uv can
leave it out (version 0.9.10 or later):

```bash
echo torch | uv tool install whisperlivekit --excludes -
wlk --backend nemotron-onnx --language fr    # 25 European languages, on any CPU
```

| Installed size, Python 3.12, January 2027 | With PyTorch | Without |
|---|---|---|
| Linux x86_64 | 5.9 GB | 0.4 GB |
| macOS, Apple Silicon | 0.8 GB | 0.2 GB |

Model weights come on top, at first use.

- [Nemotron Unified](#nemotron-unified) and [TinyASR](#tinyasr-experimental) never use PyTorch.
- Whisper runs on faster-whisper with LocalAgreement instead of SimulStreaming, and says so at startup. Words
  are committed when two successive passes agree on them.
- Translation then needs an explicit `--language`, as always with LocalAgreement.
- `--backend whisper`, `--encoder-model-path`, `--decoder-model-path`, `--lora-path`, NLLB translation, Cohere,
  Voxtral HF, Qwen3-ASR through Transformers or vLLM, FunASR, Canary, and diarization with NeMo or Diart need PyTorch.

Keep PyTorch on a machine with an NVIDIA GPU, where SimulStreaming decodes with it. To add it later, run
`uv tool install --reinstall whisperlivekit` without `--excludes`. pip has no option to leave a dependency out.

## Voxtral Backend

WhisperLiveKit supports [Voxtral Mini](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602),
a 4B-parameter streaming speech model from Mistral AI. Its model card lists 13 supported languages.

```bash
# Apple Silicon (native MLX, recommended)
pip install "whisperlivekit[voxtral-mlx]"
wlk --backend voxtral-mlx

# Linux/GPU (HuggingFace transformers)
pip install "whisperlivekit[voxtral-hf]"
wlk --backend voxtral
```

Voxtral uses its own streaming policy and does not use LocalAgreement or SimulStreaming.
See [the benchmark notes](../benchmarks/README.md) for evaluation guidance.

## Cohere Transcribe 2

The `cohere` backend runs the [2B model](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
or [450M Nano model](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) locally using
Transformers. LocalAgreement transcribes overlapping audio windows and commits words as successive
hypotheses agree. Both models support Polish and 13 other languages and provide word-level timestamps.

```bash
pip install -e ".[cohere]"
wlk run cohere --language pl --pcm-input
wlk run cohere:nano --language auto --pcm-input
wlk transcribe --backend cohere --model nano --language pl recording.wav
```

The first run downloads the selected weights (about 4.3 GB for the full model or 0.9 GB for Nano).
Use `wlk pull cohere` or `wlk pull cohere:nano` to download ahead of time. To use a local Transformers
snapshot, pass its directory to `--model`, for example `wlk --backend cohere --model /models/cohere-2 --language pl`.
Inference uses CUDA, Apple Silicon MPS or CPU according to availability. The browser sends raw PCM
with `--pcm-input`, so the local web interface also works on systems without FFmpeg.

## FunASR / SenseVoiceSmall

Install the optional backend and run
[SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) through
WLK's existing LocalAgreement and VAC/VAD pipeline:

```bash
pip install "whisperlivekit[funasr]"
wlk --backend funasr --language auto
```

Use a verified local model snapshot without executing remote model code:

```bash
wlk --backend funasr --model_dir /path/to/SenseVoiceSmall --language yue
```

A short partial such as “The.” can disappear during FunASR text cleanup.
In that case the backend emits no tokens for the partial and continues
listening. The next update can still contain the complete sentence.

The initial integration supports SenseVoiceSmall transcription in Mandarin
(`zh`), Cantonese (`yue`), English (`en`), Japanese (`ja`), Korean (`ko`), and
automatic detection. FunASR uses LocalAgreement only; selecting it with the
default policy switches that policy automatically. It does not support
`--direct-english-translation`, and WLK remains responsible for voice activity
control rather than enabling FunASR's internal VAD. This compatibility contract
does not cover arbitrary FunASR models. SenseVoiceSmall is distributed under
its [model license](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE).

## Nemotron Unified

[`nvidia/nemotron-labs-unified-asr-0.6b`](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b)
covers 25 European languages with one model. It has no Chinese, Japanese or Korean: use
Nemotron 3.5 or TinyASR for those.

```bash
# Any CPU: nothing to install besides whisperlivekit
wlk --backend nemotron-onnx --language fr

# Apple Silicon GPU
pip install 'whisperlivekit[nemotron-mlx-asr]'
wlk --backend mlx-audio-asr --asr-model mlx-community/nemotron-labs-unified-asr-0.6b-8bit --language fr
```

`nemotron-onnx` downloads 0.69 GB on first use: NVIDIA's weights in 8 bits, exported by the
[Roundhouse](https://huggingface.co/getroundhouse/nemotron-labs-unified-asr-0.6b) project, at a pinned
revision. The encoder runs in ONNX Runtime, the rest in NumPy. `--asr-model` takes a local copy of that
repository. Both engines share the session, the pauses and the [live vocabulary](API.md#live-vocabulary).

**Words are shown before they are final.** The model needs the audio that follows a word to be sure of
it, so a word is committed about 1.3 s after it was said. That audio is encoded in the same step, so
WhisperLiveKit reads it too and shows its words as `buffer_transcription`, at no cost.

Seconds after the end of each spoken word, median and 95th percentile, in real time on an M5 MacBook:

| Engine and speech | Shown for good | Committed | Rewritten words |
|---|---|---|---|
| MLX, read | 0.78 / 1.25 | 1.28 / 1.72 | 4% |
| MLX, debates and meetings | 0.74 / 1.22 | 1.24 / 1.75 | 6% |
| CPU, read | 0.85 / 1.33 | 1.38 / 1.83 | 5% |
| CPU, debates and meetings | 0.81 / 1.33 | 1.31 / 1.80 | 8% |

The MLX engine takes 0.1 s of computation per second of speech, the CPU one 0.23 s.

**Context.** `--nemotron-mlx-asr-att-context LEFT CHUNK RIGHT` counts 80 ms frames. Every step encodes
the 5.6 s before the chunk again:

| Context | Commit latency | Read speech, en / fr | Debates, en / fr | Meetings, close / table microphone |
|---|---|---|---|---|
| `70 2 5` | 0.56 s | 9.7% / 9.7% | 6.7% / 12.7% | 15.3% / 32.8% |
| `70 7 7` (default) | 1.12 s | 9.6% / 10.1% | 6.3% / 12.4% | 12.1% / 28.3% |
| `70 13 13` | 2.08 s | 7.7% / 9.5% | 7.0% / 12.0% | 11.8% / 26.6% |

Word error rates of the MLX model on 30 [FLEURS](../benchmarks/corpora/fleurs-90.json) clips per
language, 40 VoxPopuli clips per language and 50 AMI utterances, in direct streaming. The shortest
context costs accuracy on spontaneous speech. The longest one halves the computation of the commits.

**Weights.** On 340 clips in five languages, the CPU engine makes 0.4 more errors per 100 words than the
MLX one (95% interval 0.0 to 0.9), and the 8-bit MLX model makes as many errors as the original
(-0.1 point, 95% interval -0.3 to +0.1) in 0.74 GB instead of 1.25. The 4-bit one loses words in French
and German.

Pass `--language` when it is known. With `auto`, the model follows a speaker who changes language after
a pause of 0.8 s, but it does not report which language it heard, and it can miss words when the
language changes without a pause.

## TinyASR (experimental)

[TinyASR](https://github.com/dkaraush/tinyasr) is Telegram's int4 streaming recognizer: one pack of
30 to 40 MB per language group, on CPU. It has no Python package, so build its shared library first
(Rust, no dependencies). Its API changes often, so build this revision, which WhisperLiveKit supports:

```bash
git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr
cd tinyasr && git checkout 82df8aaa266baacd80f54f80459028dd24e55b31 -- Cargo.toml src include
cargo rustc --release --features c-api --crate-type cdylib
export WLK_TINYASR_LIB=$PWD/target/release/libtinyasr.dylib   # .so on Linux
wlk --backend tinyasr --language en
```

The pack for the language downloads on first use from a pinned revision. `--model` has
no effect.

With `--language auto`, TinyLID, a 4 MB model of the same library, listens to the start of each
utterance. A likely language is shown at once as provisional text, and its words are committed when
TinyLID is sure, after 1 to 5 s of speech. At a pause the best guess has to do: its words are committed,
and a language that turns out to be sure takes over after them. The language can also change after a pause
of 0.8 s, and each new one loads its pack. Pass `--language` when it is known: on 138 clips in six
languages, WER is 11.7% with the language given and 13.1% without, as three clips out of 138 come out in
another language.

TinyASR decodes the open sentence again every 0.32 s and freezes it only when it ends. WhisperLiveKit
commits earlier: a word becomes final once the audio extends 1.5 s past it, as AlignAtt does with
attention frames. `--tinyasr-commit-margin` sets that distance. Lower values commit sooner with more
errors, and a large value such as `1000` waits for the end of the sentence.

## Qwen3-ASR streaming (HF Transformers)

`qwen3-streaming` runs Qwen3-ASR through plain HF Transformers with a
bounded-recompute audio cache: the pretrained audio tower only re-encodes a
local window (default 12 s) per update, cached audio embeddings are
append-only, and text is committed with a stable-prefix rule. Works on CUDA,
Apple Silicon (MPS) and CPU, no vLLM required.

```bash
pip install "whisperlivekit[qwen3-streaming]"
wlk --backend qwen3-streaming --language en
```

Notes:
- On Apple Silicon, if `qwen3-asr-causal==0.1.0` repeats a single token,
  pass `--qwen3-streaming-dtype float32` to the server. The
  [decoder fix](https://github.com/QuentinFuxa/Qwen3-ASR-causal/pull/1)
  is included in the repository's pinned submodule.
- An explicit `--language` is required (automatic detection switches language
  mid-stream on accented audio).
- Word timestamps are interpolated estimates. `--backend qwen3-vllm`
  uses a ForcedAligner instead; validate timing on your audio when word boundaries matter.
- Decode pacing self-adjusts to the hardware; on GPUs slower than real time
  the update cadence grows instead of lagging. Plan one realtime session per
  GPU.
- Defaults encode the validated operating point (12 s left context, ~15 s
  segments); see `--help` for the `--qwen3-streaming-*` knobs.

**Causal mode (minimum compute per chunk).** The windowed default re-encodes
up to 12 s of audio on every update. The causal mode runs an append-only
causal-KV encoder instead: each ~2 s audio block is encoded exactly once,
memory is bounded (15 s window + sentence-boundary segment resets), and
per-chunk compute is constant in stream length:

```bash
wlk --backend qwen3-streaming --language en \
    --qwen3-streaming-audio-backend causal \
    --qwen3-streaming-tower-checkpoint qfuxa/qwen3-asr-0.6b-streaming
```

The fine-tuned tower ([qfuxa/qwen3-asr-0.6b-streaming](https://huggingface.co/qfuxa/qwen3-asr-0.6b-streaming))
downloads automatically. The Qwen runtime, tests, experiments, benchmarks and
figures now live in [Qwen3-ASR-causal](https://github.com/QuentinFuxa/Qwen3-ASR-causal),
which is consumed here through `third_party/qwen3-asr-causal`. WhisperLiveKit
keeps only the backend wiring and CLI flags.

The causal tower is English-only. Evaluate its quality and compute cost against
the windowed mode on your target audio. Detailed experiments are maintained in
the Qwen3-ASR-causal repository.

**Experimental vLLM Metal causal mode.** On Apple Silicon, `qwen3-vllm-metal`
can also load the same causal tower and keep a rolling MLX decoder KV over the
`[prompt + audio]` prefix. New audio blocks are encoded once, and the decoder
replays only the new audio embeddings, prompt tail, and previous-hypothesis
draft:

```bash
wlk --backend qwen3-vllm-metal --language en \
    --qwen3-vllm-metal-audio-backend causal \
    --qwen3-vllm-metal-tower-checkpoint qfuxa/qwen3-asr-0.6b-streaming
```

This path has passed local short-form smoke tests and is useful for comparing
the Metal decoder path against the HF/MPS causal backend. It is still
experimental; validate it on your target workload before deployment.

**Experimental vLLM CUDA causal mode.** On NVIDIA GPUs, `qwen3-vllm` can load
the same causal tower, use vLLM for the text decoder, and keep vLLM
ForcedAligner timestamps:

```bash
WLK_QWEN3_VLLM_LIVE_MULTIPROCESSING=1 \
wlk --backend qwen3-vllm --language en \
    --qwen3-vllm-audio-backend causal \
    --qwen3-vllm-causal-decoder-backend vllm-live \
    --qwen3-vllm-tower-checkpoint qfuxa/qwen3-asr-0.6b-streaming
```

The `vllm-text` backend is the conservative fallback when you do not want the
live request-local append path; it still uses vLLM prefix caching but starts one
text-decoder request per chunk. The `append-kv` and `rolling` names remain as
compatibility aliases for the HF decoder path. Treat the causal decoder routes as experimental; the standard route remains available
for comparison on the same audio.

## Canary Backend

WhisperLiveKit supports [NVIDIA Canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2)
via [NeMo](https://github.com/NVIDIA/NeMo), a 1B-parameter model covering 25 European
languages with native word-level timestamps. Automatic language detection uses NeMo's
AmberNet language-ID model when `--language auto` is set; the detected language is locked
in once enough audio has accumulated. Canary streams through the LocalAgreement policy.

```bash
pip install "whisperlivekit[canary]"
wlk --backend canary --language auto
```

Notes:
- Runs on CUDA and CPU. A GPU is strongly recommended: CPU works (see
  [`scripts/smoke_canary.py`](../scripts/smoke_canary.py)) but is slow for a 1B-parameter model. On Apple
  Silicon, NeMo's current restore path uses CPU; this backend does not enable
  MPS device placement. NeMo is a heavy dependency (torch, Lightning, and
  friends).
- Requires Python 3.12 or 3.13. The `canary` extra selects
  `nemo-toolkit[asr]>=3.1,<4`, and NeMo 3.1 does not support Python 3.11, where
  the extra installs no NeMo.
- Explicit `--language <code>` skips language detection entirely. Tune detection
  with `--canary-lid-min-sec` (minimum audio before detecting) and
  `--canary-lid-min-conf` (confidence threshold to lock in the detected language).
- Canary-1b-v2 is distributed under CC-BY-4.0. The separate
  [AmberNet language-ID model](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/langid_ambernet)
  is downloaded from NVIDIA NGC; review its model-card terms for your deployment.


## mlx-audio through MLX

On Apple Silicon, the existing `nemotron-mlx-asr` extra installs the shared
dependencies for both Nemotron and Cohere. Select the model at runtime.

```bash
pip install 'whisperlivekit[nemotron-mlx-asr]'
wlk --backend mlx-audio-asr --asr-model mlx-community/nemotron-3.5-asr-streaming-0.6b --language fr
```

One backend serves every speech model `mlx_audio.stt.load` can load: the model
repository selects a profile from the table in
[`whisperlivekit/asr_mlx_audio.py`](../whisperlivekit/asr_mlx_audio.py), which
carries the family's language prompt, its word-separator rule, where its token
timestamps come from, and whether it streams mid-symbol or window by window. The
profile also publishes the capabilities the pipeline reads instead of matching a
backend name ([`asr_capabilities.py`](../whisperlivekit/asr_capabilities.py)):
whether there is a provisional tail, whether token times are word-accurate, and
whether a commit is a symbol or a window. An unrecognised mlx-audio family gets
the windowed profile.

Parakeet TDT 0.6B v3 has a profile too: 25 European languages, which it tells apart by
itself. It is an offline model, so each step decodes the last seconds again and commits
what two steps agree on:

```bash
wlk --backend mlx-audio-asr --asr-model mlx-community/parakeet-tdt-0.6b-v3
```

`nemotron-mlx-asr` and `cohere-mlx` are kept as aliases: they select this
backend with their own model flag (`--nemotron-mlx-asr-model`,
`--cohere-mlx-model`), which still works.

The Nemotron profile requires `mlx-audio>=0.6.10` and an MLX conversion such as
[`mlx-community/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b).
The NVIDIA repository's Transformers checkpoint has a different configuration
and weight layout; passing that repository directly to the MLX loader fails.

WLK feeds mlx-audio's incremental mel frontend and cached Conformer encoder.
A small RNNT loop retains decoder state between pushes. The voice activity
controller drops the audio of a pause, so the model hears a fixed, short silence
instead: enough to commit the last words, without losing the sentence and its
language. Speaker changes and EOF close the state. Sessions have separate caches
and language prompts. Model loading and decoding stay on one dedicated thread
because cached MLX streams cannot migrate between caller threads. Session
terminology context is unsupported and rejected explicitly.

`--nemotron-mlx-asr-att-context 56 6` is the default left/right encoder context
of Nemotron 3.5, in 80 ms frames. Emitted token timestamps follow encoder frames
and are clipped to received audio bounds; they are not forced word alignments,
which is why the profile declares no word timestamps.

[Nemotron Unified](#nemotron-unified) runs through the same backend.

### Nemotron 3.5

The figures below predate the handling of pauses described above, which lowered
English WER from 18.9% to 15.9% and Chinese CER from 22.6% to 21.4%.

This is a low-latency option, not a general replacement for the other backends.
On the fixed [benchmark corpus](../benchmarks/README.md)
([review](../benchmarks/evaluations/m5-20261107/REVIEW.md)) pooled end-of-file
p95 is 0.12 s English, 0.11 s French and 0.05 s Chinese, 71% to 87% below
Whisper small and 74% to 94% below Qwen Metal. A ten-minute Chinese stream
completes with valid timestamps and a 0.03 s EOF delay and does not enter a
repetition loop, though its output carries one artifact: twenty Thai `า`
characters inside a sentence at character 1543.

Recognition quality is strongest in French, where 14.97% WER beats both
baselines (Whisper small 17.66%, Qwen Metal 24.68%). Chinese CER (22.62%) beats
Whisper small (25.77%) but trails Qwen Metal (11.85%). English is the weak pass:
19.27% WER beats Qwen Metal (21.36%) but is 7.6 points behind Whisper small
(11.66%), so prefer Whisper where English accuracy matters more than
end-of-utterance latency.

## Environment constraints

For uv source installs, initialize `third_party/qwen3-asr-causal` with
`git submodule update --init --recursive`. Published pip extras resolve the
Qwen package as a dependency instead of using that checkout.

Several extras require incompatible Torch, Transformers, or vLLM versions.
The full conflict list is in `[tool.uv].conflicts` in
[pyproject.toml](../pyproject.toml); do not install all extras into one environment.
Diart is deprecated and supports only Python 3.11–3.12; use Sortformer.
The vLLM Metal path additionally needs the vLLM Metal runtime; the source checkout
pins a Python 3.12 macOS ARM64 wheel in `[tool.uv.sources]`.

## Qwen3-ASR through native MLX (candidate)

The `mlx-qwen3-asr` extra pins the upstream incremental stream
(`mlx-qwen3-asr>=0.4.4,<0.5`):

```bash
pip install 'whisperlivekit[mlx-qwen3-asr]'
wlk --backend mlx-qwen3-asr --language fr
```

The adapter commits the model's stable prefix and drains `finish_streaming()`
on pauses, speaker changes and EOF. In 0.4.x that call re-decodes the bounded
window together with the pending tail and replaces the window text with the
result, so a segment's text is produced once: the adapter commits only the part
clients do not already hold. WLK owns voice activity detection. Model loading
and warmup run once at engine startup; sessions have separate decoder state and
share a serialized model. Session language (including `auto`) and terminology
context are passed to the native stream, which uses the session language for
every window decode.

`stable_text` stays empty for the first two chunks of a window, so a short
utterance would otherwise commit nothing before its pause. While the library
reports no stable prefix, the adapter commits the units two consecutive window
decodes agree on (LocalAgreement-1) and holds the last five units back; CJK
text is compared per character so the prefix can advance inside a Chinese
sentence. A reported prefix that is not a prefix of the current text, or that
rewrites text already committed (upstream issue #31), is appended instead of
aborting the session: committed text cannot be taken back, so the wording a
client already renders stays and only the candidate's units beyond the ones
clients hold are sent, with a separator when the held text does not end with
one. Aligning that append on units is what keeps a rewritten span from being
glued onto the held text — a character cutoff used to deliver `montagnesD'une`
for `Une des montagnes` followed by `D'une des montagnes`. A pause whose
leftover audio cannot be decoded — the log-mel frontend needs more than 200
samples — ends the segment without a final decode instead of raising.

`--mlx-qwen3-asr-finalization-mode accuracy|latency` is accepted for API
compatibility with earlier versions; 0.4.x decodes the pending tail in both
modes, so the flag no longer selects between two finalize paths. The chunk
default is two seconds.

`--model`/`model_size` selects the weights, like every other backend: a Hugging
Face repo id or a local path is loaded as given, and the short specs `0.6b`,
`1.7b`, `qwen3-0.6b`, `qwen3-1.7b`, `tiny`/`small` and `medium`/`large` map to
the two published checkpoints. `base` is the generic default and means "not
set", so `mlx_qwen3_asr_model` answers instead. An unrecognised spec raises
either way — a silent fallback would run the configured model under the
requested model's name.

Timestamps describe decode chunk bounds, not aligned words.

### Reproducing the fixed-corpus measurement

The comparison in the native-MLX review used the fixed manifest: 30 English, 30
French and 30 Mandarin clips at a pinned FLEURS revision, three paced passes per
backend. Metric definitions and the manifest's limits are in
[benchmarks/README.md](../benchmarks/README.md).

```bash
pip install 'whisperlivekit[test,mlx-qwen3-asr,mlx-whisper,qwen3-vllm-metal]'
python scripts/prepare_fleurs_benchmark.py

wlk bench --backend mlx-qwen3-asr --model Qwen/Qwen3-ASR-0.6B \
  --languages en,fr,zh --manifest benchmarks/corpora/fleurs-90.json \
  --warmup --repeats 3 --speed 1 --json native-mlx-qwen3.json

wlk bench --backend qwen3-vllm-metal --model Qwen/Qwen3-ASR-0.6B \
  --languages en,fr,zh --manifest benchmarks/corpora/fleurs-90.json \
  --warmup --repeats 3 --speed 1 --json qwen-metal.json

wlk bench --backend mlx-whisper --model small \
  --languages en,fr,zh --manifest benchmarks/corpora/fleurs-90.json \
  --warmup --repeats 3 --speed 1 --json mlx-whisper-small.json
```

`--speed 1` is the paced pass; `--repeats 3` keeps every repetition in the
report. Compare the two Qwen runs and the Whisper baseline on word error rate
for `en`/`fr`, character error rate for `zh`, and end-of-file p95, sample by
sample, after confirming the same 30 recording IDs are present in all three
reports. A pooled p95 alone does not establish the comparison; check each
repetition, and keep model downloads outside the measured runs.

