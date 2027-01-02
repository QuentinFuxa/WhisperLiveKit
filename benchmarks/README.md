# Benchmarks

Current figures: [RESULTS.md](RESULTS.md).

## What is measured

Every run sends audio files through the pipeline that serves real clients: voice
activity detection, the streaming backend, the commit rules. It is never the model
alone on a whole file. Two questions need two kinds of run:

| Question | Run | Reads |
|---|---|---|
| Are the words right? | `--speed 0`: audio sent as fast as it is consumed | WER, or CER for Chinese |
| How soon does the user see them? | `--speed 1`: audio sent in real time, one packet when its last sample would have been recorded | the delays below, and WER again |

For each word that is recognized, a real-time run measures the time from the end of
the spoken word to:

- **shown for good**: the moment it is on screen and no longer changes, provisional
  text included. This is what a reader feels.
- **committed**: the moment the backend declares it final. Translation, subtitles
  and commands start from there.

**Rewritten words** are those shown first and changed later, per word of the final
text. A backend can be fast by showing guesses; this says how often they were wrong.

The times of the spoken words come from a forced aligner
([script](../scripts/align_benchmark.py)), the same for all backends. Some backends
stamp words early or late, so their own timestamps would flatter them.

A real-time run needs a machine that does nothing else, and one backend at a time.

The README's older scatter plots remain as published. Their coordinates match the
archived JSON, but the retained data cannot establish a ranking of current backends.
New runs use the same report as `wlk bench` and write to a separate
`benchmarks/runs/` directory.

## Reproducible corpus

```bash
pip install 'whisperlivekit[test]'
python scripts/prepare_fleurs_benchmark.py
wlk bench --backend faster-whisper --model base --languages en \
  --manifest benchmarks/corpora/fleurs-90.json --warmup --repeats 3 \
  --speed 1 --json results.json
```

The [fixed manifest](corpora/fleurs-90.json) contains 30 English, 30 French and
30 Mandarin Chinese recordings from the FLEURS test split at a pinned Hub
revision. Seed 0 selects 30 shared sentence IDs; each language uses the first
recording by filename for that ID. The original and normalized references,
recording IDs, extraction boundaries and audio hashes are retained. Audio is
cached locally, not committed. The source license is
[CC BY 4.0](https://huggingface.co/datasets/google/fleurs).

FLEURS recordings use floating-point WAV. Preparation converts them to 16 kHz
mono PCM16 and records both original and converted hashes. The runner rejects
files that differ from the manifest. Re-running preparation uses the pinned
source files; it does not select new samples.

The manifest also describes a continuous ten-minute stream per language,
concatenated from its clips, with exact component boundaries. Use
`--continuous --repeats 1` for resource and boundary checks. The last component
may be truncated, so these streams have no aggregate quality score. Their
component references remain available for inspection.

## Spontaneous speech

FLEURS is read aloud by one person near a microphone, which flatters every backend.
[spontaneous-180.json](corpora/spontaneous-180.json) holds 22 minutes of people who
hesitate and have accents: 40 French and 40 English clips of the European Parliament
([VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli), CC0), and 50 utterances
of English meetings ([AMI](https://huggingface.co/datasets/edinburghcstr/ami), CC BY 4.0),
each heard by a close microphone and by one on the table.

```bash
python scripts/prepare_spontaneous_benchmark.py   # 2.4 GB, once
wlk bench --backend nemotron-onnx --languages en,fr \
  --manifest benchmarks/corpora/spontaneous-180.json --speed 0 --json spontaneous.json
```

Parliament transcripts are edited: they leave out some hesitations and correct some
sentences, so no backend can reach 0%. Compare backends, not absolute figures.

## Stress corpus

Clean clips hide what live audio does to a pipeline. The
[stress manifest](corpora/stress.json) composes 47 samples (16 minutes) from the
clips above, without another download:

```bash
python scripts/prepare_stress_benchmark.py
wlk bench --backend faster-whisper --model base --languages all \
  --manifest benchmarks/corpora/stress.json --auto-language --json stress.json
```

| Category | Audio | What it catches |
|---|---|---|
| `opening` | a phrase under 2 s, a 7 s pause, a sentence | words dropped or decoded without a language |
| `pause` | two sentences around a 10 s pause | speech lost by buffer resets |
| `noise` | two sentences around 6 s of noise | the same, when the gap is not digital silence |
| `quiet` | one sentence at -46 dBFS | speech removed by voice activity detection |
| `nonspeech` | 10 s of silence, noise or hum | invented words |

The summary reports substituted, added and lost words per language and category,
and the number of words invented on `nonspeech` samples, which have no WER.
Categories hold three or four samples per language: use them to find a defect,
not to rank backends.

`--auto-language` withholds each sample's language, as `--language auto` does on a
server. Without it every sample runs with its language known, and defects of
language detection stay invisible.

`--config options.json` supplies additional engine settings, including pinned
`model_path`/decoder/encoder paths. Unknown fields are rejected. Explicit local
model files are hashed after timing and snapshot revisions are recorded. An
alias such as `base` alone does not pin a model; resolve it to a snapshot before
publishing a comparison. Keep downloads outside measured runs.

For `--backend mlx-audio-asr`, the language check uses the selected model.
The default is Nemotron (`nemotron-mlx-asr`). Use `--backend cohere-mlx` or
set `asr_model` to a Cohere repository in `--config` to benchmark Cohere.

## Measurements

JSON schema 3.5 includes hypotheses, references, WER/CER edit counts, errors,
audio hashes, effective configuration, dependency versions, hardware, source
commit and dirty state. It adds the translation half of an
audio-to-translation run: `target_language`, `translation`,
`translation_reference`, `chrf`, `final_translation_time_s` and
`provisional_lead_s` per row, `corpus_chrf_by_pair` in the summary, and both
halves of the configuration — `config.asr` with the backend and model that
recognized the audio, `config.translation` with the source languages, target
language, backend and model that translated it. Analyzer scripts under
`benchmarks/evaluations/` remain pinned to the 3.1 reports they were written for.
Separate startup/warmup records do not contribute to measured quality or
latency. All measured repetitions retain their sample IDs.

Schema 3.5 adds the delay of each word at speed 1, `word_shown_delays_s` and
`word_commit_delays_s`, and `rewritten_words`. Schema 3.4 adds `invented_words` per row and in the summary, and
`summary.by_category`. Schema 3.3 replaces 3.2's single `summary.corpus_chrf` with
`summary.corpus_chrf_by_pair`, keyed `source->target` and carrying `corpus_chrf`,
`n_rows` and `n_unscored` for each pair; a 3.2 report's one figure is the score
of the one pair it ran, and a mixed-language run's must be recomputed. It also
changes three row-level meanings: a reference with an empty `translation` scores
`0` instead of `null`, `final_translation_time_s` follows a revised line to the
text the row reports, and `provisional_lead_s` is null unless a draft was
actually published. The terminal summary prints one corpus chrF line per pair.

Paced audio packets are sent when their final sample becomes available, using
absolute deadlines. Processing and scheduler delays do not accumulate into
every later deadline; backpressure can still delay delivery. EOF follows the
last write directly, including when the last packet is short. Older 3.0 reports
used relative waits after packets, which gave decoding an artificial interval
before EOF; do not compare their latency values with 3.1 runs.

- **ASR RTF:** successful inference-call time divided by audio duration.
- **Startup:** harness/model initialization. For a fresh process, the separate
  warmup record includes the initial load and model warmup; this is not a cold
  filesystem-cache measurement.
- **First visible text:** delay from feed start to the first provisional or
  committed ASR text. First committed text and first translation are separate.
  These fields are measured only at speed 1 and are not per-word latencies.
- **Finalization:** time between actual feeding completion and complete EOF
  drainage. **Source-end lag** instead uses nominal audio duration and includes
  delays from a slow producer or backpressure. Both are needed when feeding
  falls behind. No artificial sleep precedes EOF.
- **Process RSS:** largest sample taken every 50 ms, including startup. This is
  a sampled process peak, not a model-size estimate or an exact OS high-water
  mark. It includes other models retained in that process.
- **MLX memory:** allocator peak since the per-sample reset, plus active
  allocations at completion. It is separate from RSS; do not add them on unified
  memory. Missing memory support is represented by null fields.

Summary p95 values pool the retained per-excerpt measurements using linear
interpolation. ASR-call p95 remains a different measure: the last 4096 inference
calls per excerpt, never an average presented as a global percentile. English
and French use normalized word error rate; Chinese uses character error rate
with whitespace removed. It does not convert between Traditional and Simplified
characters: the FLEURS references are Simplified, so a model that answers in
Traditional scores worse than it reads. In WER, `I'm` and `I’m` count as the same single
word: a right single quotation mark between word characters is normalized
to a straight apostrophe. Outside words, straight and curly single quotes
are punctuation, so `'Bonjour' Paul` and `Bonjour Paul` score identically.
WER preserves combining marks attached to words after NFC normalization.
For example, the vowel signs in `दिन` and `दीन` distinguish the two words, so
substituting one for the other counts as one error. Text and emoji presentation
selectors and enclosing keycaps remain separators. Text normalization is recorded
in the report.

Failures and timeouts remain visible, keep their partial hypothesis, and have
null quality scores. Translation errors also invalidate a measured sample.
The CLI exits nonzero on failure. A successful `finish()` is distinct from the
intentionally partial `cut()` operation. Compare successful sample identities,
failures, timestamp validity and repeat-level results before comparing scores.

## Compare configurations

```bash
wlk bench --compare baseline.json candidate.json
```

compares each report with the first one on the samples both scored. The 95%
interval of the WER or CER difference comes from a paired bootstrap over samples.
When it contains zero, the runs do not show which one is better. Reports of
different corpora or feed speeds are refused.

```bash
python scripts/run_scatter_benchmark.py --aware --lang en \
  --manifest benchmarks/corpora/fleurs-90.json --repeats 3
python scripts/run_scatter_benchmark.py --plot-only benchmarks/runs/RUN/en_aware.json
```

The existing `--aware`, `--unaware`, `--output`, `--json-output` and `--plot-only`
commands remain available. Without `--manifest`, the script reads the previous
local `long_samples.json`. `--combos configurations.json` accepts an explicit
array of backend/model/policy/label/kwargs configurations. Each configuration
runs in a fresh subprocess; a worker crash remains an error record. Reports are
saved after each configuration. All new figures default to their run directory;
published root figures cannot be overwritten.

Immediate feeding (`--unaware`, speed 0) changes queue batching and scheduling.
Paced feeding (`--aware`, speed 1) uses backpressure rather than intentionally
losing audio. Neither mode's ASR RTF alone establishes user-visible latency.
Plots show fixed-size markers and complete/failing sample counts, without an
unmeasured “sweet spot” or a purported real-time throughput threshold.

For the first M5 backend selection, require a reproducible improvement of at
least 20% in finalization p95 or measured memory, at most one absolute percentage
point worse WER/CER, and no streaming defect. Inspect each of three warmed
passes, not only the pooled result. An ambiguous result leaves the candidate PR
open. A new backend must also justify its adapter and dependency cost.

## Published historical figures

The [July 2026 H100 archive](archive/h100_20260711/) retains the original figures,
aggregate JSON and plotting script. The root copies and README references were
restored and remain published. Their limitations are unchanged:

- Four recordings per language total 390 seconds, rounded to “6min” in the
  figures. References, audio hashes and extraction recipes were not retained.
- The sample-generation helper's LibriSpeech/MLS concatenations do not recreate
  the LibriVox/Gutenberg material named in those results.
- Only aggregate WER/RTF survive. Failed samples were dropped by the script;
  hypotheses, edit counts, completion states, revisions and effective settings
  cannot be recovered from those aggregates.
- RTF measures ASR calls. The “real-time limit” is not a pipeline latency bound;
  the shaded “sweet spot” changes with panel scaling. Marker-size labels do not
  accurately describe all plotted models, and some labels overlap.
- English SimulStreaming turbo WER of 18.1% versus 7.0% for small needs an actual
  rerun to explain; replotting cannot resolve it.

The [March H100/M5 archive](archive/README.md) uses chapter-grouped audio on H100
and per-utterance audio on M5. It does not show that a device changes recognition
quality. Replotting either archive cannot recover missing evidence.

For simultaneous translation, see the [MLX calibration notes](../docs/simul_mt_calibration.md),
[AlignAtt4LLM evaluation code](https://github.com/QuentinFuxa/Alignatt4LLM) and
[paper](https://arxiv.org/abs/2606.03967).

## Audio-to-translation runs

`--target-language` engages the translation half of the same pipeline and turns
a run into an audio-to-translation experiment. `--translation-backend` selects
the translator and `--mt-model` its model; both require `--target-language`, and
a flag wins over the same key in `--config`. For example, with
`{"target_language": "zh", "translation_backend": "mlx-llm-mt"}` in the JSON
file, `wlk bench --config engine.json --mt-model hy-mt2-1.8b-8bit` uses
the configured language and backend.

The translation backend flag's accepted set — and
`--config`'s, and a Python `WhisperLiveKitConfig`'s — is the four names the
engine routes, so `wlk bench --translation-backend nllw` used to run the NLLB
path and now exits 2, as `wlk serve` always did. The run records **both halves**:
each row keeps its `effective_config`, and `config.translation` states the
target language, the translation backend, the loaded model and whether the
backend drafted. Where the model runs somewhere the client cannot see — the
alignatt server, or the `nllw` default that resolves NLLB's checkpoint from its
size and backend — the record carries a `model_note` and the endpoint or
settings it called instead of claiming a model id.

```bash
wlk bench --backend nemotron-mlx-asr --languages en --target-language zh \
  --translation-backend mlx-llm-mt --mt-model hy-mt2-1.8b-8bit \
  --manifest benchmarks/corpora/fleurs-90.json --speed 1 --json results.json
```

FLEURS is parallel, so the manifest load joins rows on `sentence_id`: an English
recording's translation reference is the row of the same ID in the target
language. No second corpus and no download. A row whose ID has no
target-language sibling scores `null` instead of borrowing a reference, and so
does a row that already speaks the target language: the join offers every
Chinese row a Chinese reference under a Chinese target, and scoring a row
against its own text would report chrF 100 for a translation nobody ran. Those
rows stay in the report, counted as `n_unscored` in their pair.

- **Translation:** the translation text of each committed line, joined. When no
  committed line carries one, the row falls back to the in-flight buffer, and on
  a drafting backend that buffer holds a **provisional** translation rather than
  the settled one, so the scored text can be a draft. The run's
  `config.translation` says which translator ran, and a non-null
  `provisional_lead_s` says that run drafted; a fallback draft is scored as it
  stood at end of stream. The fallback is taken only for target-language text: a
  segment backend leaves the sentence it is still translating in the buffer, and
  untranslated source is not a translation, so such a row reports what its
  committed lines carry or nothing at all — never the source sentence in its own
  language. Only drafting backends qualify for the fallback. Their buffer counts as target text unless, once case, punctuation and
  whitespace are removed, it is contained in the recognized source or contains
  it. This heuristic can discard a valid draft containing a shared name such as OpenAI.
- **chrF:** sacrebleu's chrF, `CHRF(char_order=6, word_order=0, beta=2)`: the
  character n-gram F-beta of the translation against the same `sentence_id`'s
  reference in the target language, with whitespace removed and case and
  punctuation kept. It scores ASR and MT together, so ASR errors flow into it.
  The figure to quote is the summary's `corpus_chrf_by_pair`, one entry per
  source/target pair: sacrebleu's corpus score for that pair, from the n-gram
  counts summed over its scored rows. One row per pair is that row's score; a
  run that feeds several source languages into one target gets one score each,
  because a single figure over all of them is a score for none of them (an
  en->fr row at 100 beside a de->fr row at 0 is not 49.46). The summing and the
  per-pair keying are @Goldloli's method in #482 (`corpus_chrf_by_language`
  there), carried across with attribution. The per-row `chrf` and their
  unweighted mean `avg_chrf` stay for inspection; a mean of per-sentence scores
  is not a corpus score.
- **chrF null versus zero:** a row with a reference and an empty final output
  scores **0**: a dropped translation is a measurement, and it has to show up in
  its pair's corpus score. A row with no reference for the target language is
  `null` and unscored, which is a different statement from a score of zero.
- **First translation:** delay from feed start to the first provisional or
  committed translation. Source text in the buffer does not count: a backend
  that echoes the sentence it is still translating has published no translation
  at that moment, so the clock starts at the first committed line translation or
  the first target-language draft. Paced runs only, like first visible text.
- **Final translation:** when the row's last line took the translation text the
  row reports, also from feed start. A line whose translation is revised later
  moves it to when the final text appeared; text that keeps growing inside one
  snapshot does not move it again until the next change. A withdrawn translation
  no longer contributes a final time. If it reappears, its time starts again
  when it returns.
- **Provisional lead:** final translation time minus the first provisional
  translation the backend published, so how long drafting ran before the
  translation settled. It is null unless the **configured backend drafts** — the
  default `nllb`, the alignatt server, or MLX with `mlx_llm_mt_simultaneous` —
  which is the same convention as a null CER for English: a property of the run,
  not a missing measurement. A backend name is necessary but not sufficient: the
  draft also has to be target text, because a drafting backend can leave the
  source sentence in the buffer, and a lead timed from that reports a translation
  the reader never had. A row whose buffer only ever held its source therefore
  reports null, and so does a drafting backend that finishes a short sample
  without ever publishing a draft — there was no provisional translation for the
  lead to measure.

An audio-to-translation run measures the whole cascade on the emitted output; it
does not isolate the translation commit policy. The **realizable commit
fraction** is that other measurement's number: it comes from
`bench_commit_fraction.py`, the calibrated-attention coverage script owned by
the `km` simultaneous-frontier work. When that script is not on the base, the
run reports the row as `not run` rather than reimplementing a second capture
path.

A demonstration report from this machine is checked in at
[evaluations/translation-fleurs-en-zh](evaluations/translation-fleurs-en-zh/),
with its provenance and its limits in `NOTES.md`: three samples without drafting
and the same three with it. They exist to show the join, the score and the
latency fields on a real cascade run; three samples establish no quality figure
and are not a backend comparison.

