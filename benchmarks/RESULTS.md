# Results

Streaming backends on an Apple M5 MacBook (32 GB), 31 December 2026. Every figure
comes from the pipeline that serves real clients, never from a model alone on a whole
file. [What is measured, and how](README.md#what-is-measured).

## Are the words right?

Word error rate on 30 English and 30 French [FLEURS](corpora/fleurs-90.json)
recordings of read speech. The language is given. The last two columns leave out the
sentences with digits: a model that writes "eight hundred" for "800" is not wrong.

| Backend | English | French | English, no digits | French, no digits |
|---|---|---|---|---|
| Nemotron Unified, 1.12 s context | 10.0% | 10.5% | **5.9%** | 7.9% |
| Nemotron Unified, 0.56 s context | **9.6%** | **10.4%** | 6.3% | **7.7%** |
| Whisper small, LocalAgreement | 10.0% | 15.5% | 7.2% | 16.1% |
| Whisper small, SimulStreaming | 10.8% | 17.4% | 7.8% | 18.4% |
| TinyASR | 11.9% | 11.5% | 10.4% | 10.4% |
| Qwen3-ASR 0.6B (`mlx-qwen3-asr`) | 13.4% | 12.0% | 7.8% | 8.9% |
| Voxtral Mini 4B (`voxtral-mlx`) | 14.2% | 10.8% | 9.8% | 8.9% |
| Nemotron 3.5 | 15.9% | 13.3% | 10.0% | 9.1% |
| Whisper base, SimulStreaming | 16.4% | 32.7% | 13.7% | 34.0% |

## How soon does the user see them?

Twelve English and twelve French recordings of the same corpus, sent in real time,
one backend at a time. Seconds after the end of each spoken word, median and 95th
percentile.

| Backend | Shown for good | Committed | Rewritten words | ASR compute per second of audio |
|---|---|---|---|---|
| Whisper small, LocalAgreement | **0.53** / 1.55 | 1.14 / 1.97 | 39% | 0.51 |
| TinyASR | 0.58 / **1.27** | 1.87 / 2.34 | 34% | 0.22 |
| Whisper base, SimulStreaming | 0.83 / 2.38 | **0.83** / 2.38 | 0% | 0.21 |
| Nemotron 3.5 | 0.93 / 1.37 | 0.93 / 1.37 | 0% | 0.14 |
| Whisper small, SimulStreaming | 0.98 / 3.76 | 0.98 / 3.76 | 0% | 0.44 |
| Nemotron Unified, 0.56 s context | 0.99 / 1.29 | 0.99 / **1.29** | 0% | 0.15 |
| Voxtral Mini 4B | 1.27 / 1.65 | 1.55 / 2.02 | 0% | 0.32 |
| Nemotron Unified, 1.12 s context | 1.28 / 1.71 | 1.28 / 1.71 | 0% | **0.08** |
| Qwen3-ASR 0.6B | 1.40 / 2.45 | 2.27 / 4.03 | 3% | 0.09 |

## How to read them

- Differences of one or two points on 30 recordings are noise. `wlk bench --compare`
  gives the interval.
- FLEURS is read speech from one speaker, without noise. The
  [stress corpus](README.md#stress-corpus) covers pauses, noise and quiet voices.
- Nemotron Unified knows 25 European languages and no Asian one. TinyASR needs the
  language of the speaker, and its library compiled from source.
- Whisper large, CUDA backends, Linux and Windows were not measured here.

## Reproduce

```bash
python scripts/prepare_fleurs_benchmark.py
wlk bench --backend mlx-audio-asr --languages en,fr \
  --manifest benchmarks/corpora/fleurs-90.json --speed 0 --json accuracy.json
wlk bench --backend mlx-audio-asr --languages en,fr \
  --manifest benchmarks/corpora/fleurs-90.json --speed 1 --json live.json
```

`--config` takes the options of a backend, such as
`{"asr_model": "mlx-community/nemotron-labs-unified-asr-0.6b-bf16"}`. The twelve
sentences of the second table are the first ones without digits in either language.
