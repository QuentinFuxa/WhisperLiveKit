# Dependency audit

The lock contains several mutually exclusive backend environments. An advisory
against a version in that lock is not proof that every installation uses it.
It also must not be dismissed merely because the default installation is safe.
This review distinguishes installed code, reachable operations and blocked
upgrades. No NVIDIA inference validation was available on the M5 host.

## Late December 2026: Qwen without qwen-asr

`qwen3-asr-causal` 0.2 runs on the Qwen3-ASR implementation of Transformers 5
and no longer depends on `qwen-asr`, whose exact pins (Transformers 4.57.6,
Accelerate 1.12.0) blocked every newer vLLM. Compared alert by alert against
the new lock, 45 of the 55 advisories open on 21 December 2026 no longer match
any locked version:

| Package (alerts) | Before | After |
|---|---|---|
| vLLM (38) | 0.22.1 | 0.33.0. Every advisory is fixed in 0.32 or earlier. |
| Transformers (5) | 4.57.6, 5.27.1 | 5.20.2 with vLLM, 5.27.1 elsewhere |
| Accelerate (1) | 1.12.0, 1.16.0 | 1.16.0. The affected range stops at 1.14.0. |
| DiskCache (1) | 5.6.3 | Not in the lock. vLLM no longer requires it. |

Of the ten others, NeMo 3.1 (next section) closes Hydra (2), Lightning (1) and
fsspec (1). Six stay open, none of them caused by the Qwen model code:

| Package (alerts) | Affected locked version | Held by |
|---|---|---|
| Torch (4) | 2.8.0 (all four), 2.11.0 (`torch.jit.script`) | The Diart extra pins Torch below 2.9. 2.11.0 remains in the `cu129`, macOS and Windows graphs. |
| setuptools (2) | 80.10.2, 81.0.0, 84.0.0 | vLLM 0.33 to 0.35 still require setuptools below 81. The rest is unchanged from November. |

Two alerts opened on 22 December 2026 and also stay open:

- Transformers below 5.25.0 (GHSA-p9cj-vqc4-6qf6, high): `transformers serve`
  can be made to load arbitrary models. The `qwen3-vllm` graph on Linux locks
  5.20.2, because vLLM 0.33 requires Transformers below 5.21. WLK never starts
  that server. vLLM 0.35 accepts 5.25, but it removed the internal modules that
  the causal decoder modes patch, so moving to it needs a port first.
- Pillow up to 13.0.0 (GHSA-rr9w-vmjp-9cg9, medium): no fixed release yet.

One package gets worse. vLLM 0.33 and later require orjson, and its latest
release, 3.13.0, has four advisories without a fix (GHSA-8w9h-qcf8-jg86,
GHSA-gxwc-9pfr-x84p, GHSA-xx49-6mph-j9xm, GHSA-x24x-6cph-g679). Dependabot did
not list them when this was written. vLLM calls orjson in its HTTP server
helpers and in one KV-transfer metadata server, neither of which WLK runs.
vLLM 0.32 does not need orjson, but its CPU build fails on macOS in vLLM's own
kernels, so it could not be tested here.

Other effects of the change:

- `qwen3-vllm` is limited to vLLM 0.33 because the causal decoder modes patch
  vLLM internals.
- Every vLLM release from 0.32 requires FastAPI below 0.137, so the base
  requirement goes from `fastapi>=0.141.1` to `>=0.136`. Only the `qwen3-vllm`
  graph resolves to 0.136.3; the others keep 0.168.4. The Starlette floor is
  unchanged.
- vLLM pins Torch exactly, and uv shares that choice with the other Linux
  graphs: they move from Torch 2.11.0 to 2.14.0, as they followed vLLM 0.22
  before. Torchaudio stays at 2.11.0, which supports later Torch releases.
  `cu129`, macOS and Windows stay on Torch 2.11.0.
- `cu129` on Linux aarch64 resolves to 2.11.0+cu129 (a CUDA 12.9 build) again
  instead of the PyPI CUDA 13 build.
- Twelve extra conflicts that only existed because of the 4.57.6 pin are gone.
  `qwen3-streaming` can be installed with `cohere`, `voxtral-hf` and the MLX
  extras. This was checked by the resolver, not by running the combinations.
- `gradio` no longer needs to be excluded from the lock.

Validation on macOS arm64: streaming transcripts of `qwen3-streaming` are
identical before and after on the same audio (694 of 694 chunk events, causal
and windowed modes, MPS float16 and CPU float32). The four `qwen3-vllm` decoder
modes transcribe a short clip on the vLLM 0.33.0 CPU build.

**No NVIDIA validation was done.** CUDA graphs, bfloat16, the forked engine
process of `vllm-live`, concurrent sessions, memory use and speed on vLLM 0.33
are untested. Validate them before releasing the `qwen3-vllm` extra.

## NeMo 3.1 (December 2026)

The `canary` and `diarization-sortformer` extras move from NeMo 3.0.0 to 3.1.0,
which requires Hydra 1.3.8 or later and Lightning 2.6.6 or later. The lock no
longer contains Hydra 1.3.2, Lightning 2.4.0 or fsspec 2025.12.0, so four of
the 57 advisories open on 2026-12-22 no longer match it: Hydra (2), Lightning
(1) and fsspec (1).

- NeMo 3.1 requires Python 3.12. On Python 3.11 both extras now install no
  NeMo. Keeping NeMo 3.0.0 there would keep all four advisories open.
- NeMo 3.1.0 pins the pre-release `lhotse==2.0.0a6`. uv 0.9 and 0.10 reject it
  in `uv pip install` unless the extra names it, so both extras do.
- The mlx-audio extras now install with the NeMo extras. Their four conflicts
  came from Lightning 2.4.0's fsspec cap and are removed.
- Sortformer needed a code change: NeMo 3.1 reads a new `spkcache_compressed`
  field from the streaming state.
- Outside the NeMo extras, the only version change per extra and platform is
  pytorch-lightning 2.6.1 to 2.6.6 in the Diart graph on Python 3.12.

Validated on macOS arm64 CPU only. NeMo 3.0.0 and 3.1.0 give the same Sortformer
speaker decisions on 65 seconds of two-speaker audio (v2 and v2.1 checkpoints),
the same AmberNet language, and the same Canary text and word timestamps on two
short clips. Nothing was run on Linux or NVIDIA.

## Late November 2026 refresh

Dependabot listed 96 open advisories on `uv.lock`. A lock refresh that keeps
the upstream pins cannot close any of them: Dependabot keeps an advisory open
while any locked version is affected, and every affected package still has one
version that an upstream package requires.

| Package (alerts) | Affected locked version | Held by |
|---|---|---|
| Pillow (43) | 12.3.0 | Qwen HF streaming and Qwen vLLM graphs. `qwen-asr==0.0.6` pins Transformers 4.57.6, which requires huggingface-hub below 1.0. The last gradio release that accepts it, 6.17.3, requires Pillow below 13. No other package in those graphs caps Pillow. |
| vLLM (36) | 0.22.1 | Qwen vLLM graph. vLLM 0.24 and later require Transformers 5.5.3 or later, which conflicts with the `qwen-asr` pin. |
| Transformers (5) | 4.57.6 | `qwen-asr==0.0.6`. The other graphs use 5.15.0, outside every advisory range. |
| setuptools (2) | 80.10.2, 81.0.0, 84.0.0 | vLLM requires setuptools below 81 on Python 3.12 and later; Torch 2.11 requires below 82. The Diart graph's 84.0.0 is affected only by the low-severity advisory, and `-P setuptools` moves it to 81.0.0 rather than 84.2.1 (see below). |
| Accelerate (1) | 1.12.0 | `qwen-asr==0.0.6`. |
| DiskCache (1) | 5.6.3 | vLLM pins it. The advisory names no patched release. |
| Torch (4) | 2.8.0 (all four), 2.11.0 (`torch.jit.script`) | The Diart extra pins Torch below 2.9 in `pyproject.toml`. See below for 2.11. |
| Hydra (2), Lightning (1), fsspec (1) | 1.3.2, 2.4.0, 2025.12.0 | NeMo 3.0.0 pins Hydra 1.3.2 or earlier and Lightning 2.4.0 or earlier; Lightning 2.4.0 caps fsspec below 2026. |

The `qwen-asr` pins account for 88 of the 96 advisories, so the Qwen/vLLM
migration below is the change that would clear most of them.

Changes in this refresh, compared per extra and platform against the previous
lock (the default and `test` graphs are unchanged):

- Accelerate 1.13.0 to 1.16.0 in the Voxtral HF graph.
- `cpu` on macOS arm64: Torch 2.8.0 to 2.11.0, the version the other
  platforms already used (the old lock reused Diart's 2.8.0 there). setuptools
  follows Torch 2.11's cap, from 84.0.0 to 81.0.0.
- `cu129` on Linux aarch64 now follows the declared source marker (cu129 index
  on x86_64 only) and gets PyPI Torch 2.11.0, a CUDA 13 build, instead of
  2.11.0+cu129. On macOS and Windows, the old lock pointed `cu129` at +cu129
  wheels that do not exist for those platforms; it now uses PyPI 2.11.0.
- `qwen3-vllm` on macOS and Windows no longer lists vLLM-only packages
  (fastapi-cli, sentry-sdk and others); vLLM is Linux-only.
- The lock now covers only the platforms Torch publishes wheels for: Linux
  x86_64 and aarch64, macOS arm64 and Windows AMD64. The emscripten and s390x
  forks and the packages only they pulled (httpx2-jsfetch, win32-setctime) are
  gone. Intel macOS is not listed: the base install requires Torch 2.6 or
  later, and the last Torch release with a macOS x86_64 wheel is 2.2.2, so
  `uv sync` could not install there before this change either. Listing it
  brings the uv 0.13 failure back. The environments only govern `uv sync` and
  `uv run` from a source checkout; installs from PyPI are unaffected.

Torch and setuptools were tried and left unchanged. `uv lock -P torch` moves
the default graph to Torch 2.15.0 and cu129 to 2.13.0, but uv's cross-fork
version preference then gives the Windows `cpu` extra Diart's 2.8.0+cpu, which
all four Torch advisories affect. `-P setuptools` likewise moves the graphs on
84.0.0 back to 81.0.0. Neither closes an advisory while Diart and vLLM hold the
older versions.

Dependabot's uv updates failed on every run in November with
`dependency_file_not_resolvable`. Dependabot runs uv 0.13, which rejects a fork
that has no compatible Torch wheel; CI's uv 0.10 does not check this. httpx2's
emscripten markers and vLLM's xgrammar s390x marker created such forks. With
the restricted environments, uv 0.13.7 resolves Dependabot-style updates such
as `uv lock --upgrade-package fastapi==0.162.5`. Updates that the pins above
forbid still fail per package (Transformers, Torch 2.15 on the cu129 index).
A Pillow security update does resolve, but by downgrading gradio from 6.17.3
to 3.36.1 in the Qwen graphs; review that change before merging such a pull
request. The separate `setuptools` "No files have changed" error comes from
Dependabot proposing a bump that only the vLLM graph's pin blocks.

## November 2026 refresh

Advisories published in October were refreshed with a targeted
`uv lock --upgrade-package` for packages that have a patched release. Torch,
vLLM and Transformers were not upgraded; the September reasoning below still
applies to them.

| Scope | Upgraded |
|---|---|
| Default installation | certifi 2026.10.23, urllib3 2.8.0, filelock 4.2.9, fsspec 2026.6.0, msgpack 1.2.4 |
| Optional extras | Pillow 13.0.0, PyJWT 2.15.1, brotli 1.2.1, aiohttp 3.14.5, multidict 6.9.1, dnspython 2.9.2, GitPython 3.2.1, gradio 6.17.3, Mako 1.4.3, Werkzeug 3.1.9, mcp 2.3.0, OpenTelemetry 1.45.2 |
| Graphs not pinned by NeMo | Hydra 1.3.8, Lightning 2.6.6 |

filelock moves to a new major version because no 3.x release fixes its
advisories. multidict is held at 6.9.1, the first fixed release, instead of
the 7.x major that the resolver would otherwise pick.

Some graphs keep vulnerable versions because an upstream package pins them:

- Pillow stays at 12.3.0 in the Qwen HF streaming and Qwen CUDA/vLLM graphs
  (gradio, qwen-omni-utils and vLLM 0.22.1 exclude Pillow 13).
- NeMo 3.0.0 still pins Hydra 1.3.2, Lightning 2.4.0 and fsspec 2025.12.0 in
  the Canary and Sortformer graphs.
- vLLM now has advisories fixed up to 0.32. The upgrade remains blocked by the
  Transformers 5 migration described below.
- setuptools, Accelerate and DiskCache are unchanged: setuptools is held by
  the vLLM graph, and the Accelerate and DiskCache advisories name no patched
  release.

Dependabot could not open uv updates from September onwards: every run failed
with `private_source_authentication_failure` on the GitHub release URL of the
`vllm-metal==0.2.0` wheel, which the lock pinned through
`override-dependencies`. vllm-metal is only distributed through GitHub
releases, Homebrew and its own installer, and the `qwen3-vllm-metal` extra
already required that installer for the CPU vLLM runtime. The extra now installs
`qwen3-asr-causal` and MLX only, and the lock no longer contains a direct URL.
Install vllm-metal with its official installer, then install the extra into
that environment.

Validation: `uv lock --check` with the uv version used in CI. In an environment
synced from the lock (`--extra test`, Python 3.12, macOS arm64), the regression
suite passes (339 passed, 17 skipped) and the real-audio Whisper streaming test
passes. This does not validate the NeMo, Qwen, vLLM or NVIDIA runtimes.

## September 2026 review

### Changes verified locally

Whisper checkpoint, shard and LoRA `.bin` loading now explicitly requests
`weights_only=True`. The minimum supported PyTorch is 2.6, which fixes
[CVE-2025-32434](https://github.com/advisories/GHSA-53q9-r3pm-6pq6), a bypass of
that mode in earlier versions. Tensor state dictionaries remain supported;
checkpoints that require arbitrary pickle callables are rejected. Tests exercise
file, in-memory, shard and adapter paths with tensors and a rejected callable.
The existing locked Torch versions already exceed this minimum and were not
upgraded. This does not claim to fix the separate Torch tensor-operation
advisories below.

Package builds already require setuptools 83 or later, which fixes the
[Unicode manifest exclusion issue](https://github.com/advisories/GHSA-h35f-9h28-mq5c).
Keep build isolation enabled when producing distributions; a runtime environment
containing an older transitive setuptools is not the package build environment.
The runtime upgrade is blocked separately: the Qwen-compatible vLLM graph
requires setuptools below 81 on Python 3.12 and later. vLLM 0.24 removes that
graph constraint but requires Transformers 5, conflicting with Qwen ASR's
4.57.6 pin. Superseded in December 2026: the migration is done, but vLLM 0.32
and later require setuptools below 81 again.

### Backend-specific findings

| Environment | Finding | Disposition |
|---|---|---|
| Default Whisper and local MLX MT | Model paths are startup configuration; HTTP uploads are decoded as audio. The server does not load a checkpoint supplied by a session. | Explicit weights-only loading and minimum Torch above apply. Use trusted model artifacts. |
| Qwen HF streaming | Superseded in December 2026: the graph uses Transformers 5.27.1, without `qwen-asr`. | Outside every open Transformers advisory range. |
| Qwen CUDA/vLLM | Superseded in December 2026: vLLM 0.33.0 has the fixes for every open vLLM advisory. | WLK calls the in-process engine, not vLLM's HTTP endpoints. NVIDIA validation is still needed. |
| Qwen Metal | Superseded in November 2026: vllm-metal and its CPU vLLM package are now both outside the WLK lock. | Record both versions when validating an installation. |
| NeMo Canary/Sortformer | NeMo 3.0.0 pins `hydra-core>1.3,<=1.3.2` and Lightning `>2.2.1,<=2.4.0`. | Hydra's fix starts at 1.3.4. Updating it violates the upstream pin; forcing it requires a tested NeMo compatibility change. Superseded in December 2026 by NeMo 3.1.0; NVIDIA validation is still pending. |
| FunASR | Its Hydra requirement is `>=1.3.2`, but the shared locked graph can retain 1.3.2 alongside NeMo-compatible combinations. | A targeted lock refresh does not fix all those combinations. Superseded in December 2026: the lock only contains Hydra 1.3.8. Do not pass untrusted model metadata to Hydra. |
| Diart | Its supported graph requires Torch `<2.9` and older Pyannote dependencies. | That conflicts with the fixes for the `unpack_sequence` and `lstm_cell` advisories. Keep the affected graph explicit; changing this bound needs Diart runtime validation rather than a global Torch upgrade. |

Hydra's [advisory](https://github.com/advisories/GHSA-2cp2-2r3c-7p7r)
requires attacker-controlled config or model metadata reaching `instantiate()`.
Version 1.3.4 adds defense in depth; its blacklist is not a complete boundary for
untrusted configuration. WLK has no public Hydra configuration endpoint, but
operator-selected third-party model metadata remains relevant.

The [Lightning advisory](https://github.com/advisories/GHSA-qqmf-gpg7-g8gw)
describes releases through 2.6.5 and links a source fix, but its machine-readable
patched version is `2022.6.15`. That mismatch is not a usable upgrade instruction.
The current upstream release was still 2.6.5 when checked. Track the linked fix
and a corrected advisory/release; do not claim a hypothetical patched version.

The remaining Torch advisories concern specific tensor operations, including
`torch.jit.script` (fixed in 2.13). WLK does not expose those Python callables to
clients. Dynamic shapes and downstream model code still require validation on
the affected runtime before declaring an environment unaffected.

DiskCache's [pickle advisory](https://github.com/advisories/GHSA-w8v5-vhqr-4h9v)
has no patched version in the advisory. WLK does not directly use DiskCache;
transitive model/runtime caches must not be shared with untrusted writers. Do
not silently dismiss the alert or invent a version bump.

## Validation needed before closing the remaining alerts

Retain separate environments for Qwen HF, CUDA, Metal, MLX MT, NeMo and Diart.
Verify the selected dependency graph, imports and actual model startup, then
exercise a complete audio stream, pauses, speaker boundaries and EOF. Re-run
only the affected runtime matrix. CUDA image construction and import checks on
AMD64 emulation do not establish NVIDIA inference correctness.
