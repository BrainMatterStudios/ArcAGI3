# Patch-Closure Runtime Attestation Design

## Scope

C1 makes every patch-closure artifact prove the analyzer, solver, served model,
and scored source bundle that actually existed in the notebook process. The
proof is captured in the generated run cell, included in success and failure
artifacts, validated before infrastructure classification, and compared across
arms by stable normalized identity. This change does not add an earlier setup
status writer, execute Kaggle, or change benchmark behavior.

## Authoritative identity and provenance

The scored notebook and bundle establish two deliberately distinct token
limits: the analyzer module uses a `32768` context window while vLLM is launched
with `--max-model-len 65536`. The analyzer's effective module constants are
temperature `0.6`, top-p `0.95`, top-k `20`, seed `-1`, and context window
`32768`. Raw environment declarations are captured beside these effective
values so a declared-versus-actual mismatch cannot pass.

The scored solver is `HarnessSolver(model="local")`, concurrency `28`, with
`max_runtime_s_per_game=7920.0`; it does not expose `max_runtime_s`. The
benchmark uses 28 generated games, one repeat, and the same 7920-second
per-game budget. Runtime attributes are captured only after the generated cell
assigns every supported member of `("max_runtime_s_per_game", "max_runtime_s")`.

The model dataset is
`driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot`. Its checked `config.json` SHA-256
is `6122cae6a3eb778c512277fed9feba16fc81f00e8d1f1c599fe973a1b07674f7`, with
architectures `["Qwen3_5ForConditionalGeneration"]`, model type `qwen3_5`, and
quantization `{method: "compressed-tensors", format: "float-quantized"}`. This
was verified read-only by downloading that exact file from the current Kaggle
dataset. The served alias is `vrfai/Qwen3.6-27B-FP8`; resolution through the
loaded analyzer must yield provider `vllm`, base URL
`http://127.0.0.1:1234/v1`, and that alias. Runtime proof combines the persisted
dataset mapping, model path/realpath, config hash and selected identity,
`/kaggle/working/vllm-openai-server.pid`, a live process, `/proc/<pid>/cmdline`,
and a fresh `/v1/models` response. Exact hashing of 35.9 GB of weights is not a
required operation; process model-path linkage plus config and API identity is
the reviewed proof boundary.

The scored bundle is `ahmedmobasher86/taaf-src-hybrid`. Its marker SHA-256 is
`52f844965b2b80de6e6ef759dfc9ffa3258f42407e0ed1788ec28ff250a7a8cb`, with exact
content:

```json
{"schema_version":1,"created_at":"2026-06-12T09:57:04.082789","benchmark_label":"duck-harness-kaggle","notebook":"taaf_kaggle_run_share.ipynb"}
```

The checked `setup_commands.json` SHA-256 is
`650c2cfe94b972c38883861a2c648e4e32f35d7eefb6af43afaa5b844d0a6bf6`.
Current scored-bundle module hashes are:

- `inference/agent/tool_agent.py`: `535ee88b81b262fa5aedb785466ade9f3183a6417656fb6733427242baac7c9d`
- `inference/framework/solver.py`: `be99d87b20c325a0cfe9045ba616ceb2f12dd30ca22da5cb78fa5ede24cece0e`
- `taaf/benchmark.py`: `d273e8056f83a3d1557d31c50c9716ed205258c8b1ba31747367a743d51c9497`

These hashes come from the checked scored reference whose file sizes match the
current read-only Kaggle listing. The newer untracked `submission/_adopt` bytes
are not authoritative and are not frozen.

## Capture schema and phases

Every result carries `runtime_snapshot` with `schema_version: 1` and one phase:
`run_cell_started`, `identity_observed`, or `benchmark_configured`. The snapshot
has four evidence sections:

- `analyzer`: effective generation constants, raw declared environment, and
  resolved selector/provider/base URL/model ID;
- `benchmark`: solver class, concurrency, observed per-game runtime attributes,
  game count, repeat count, and per-game budget;
- `model`: dataset source, observed mount path and realpath, config identity and
  hash, live server process argv and normalized flags, and fresh models API;
- `bundle`: dataset source, path and realpath, marker hash/content, setup-command
  hash, and loaded module paths/realpaths/hashes.

`new_runtime_snapshot` creates a truthful `run_cell_started` artifact before
the existing run `try`. `capture_runtime_identity` mutates the passed snapshot
progressively with injected environment, filesystem, process-liveness, and API
dependencies; on full success it advances to `identity_observed`.
`capture_benchmark_runtime` runs only after solver runtime assignment and rig
construction, captures the effective benchmark, and advances to
`benchmark_configured`. The normal dump path always emits the current snapshot,
including partial evidence after an exception.

## Validation and cross-arm rules

Runtime validation follows immutable envelope validation and precedes
infrastructure classification. Every field that is present is validated even
in an early artifact: an observed mismatch is `INVALID`, never
`INFRA_FAILURE`. An authenticated failure may omit only evidence unavailable
after its recorded phase. A completed artifact must have the exact full
`benchmark_configured` snapshot.

The validator requires exact analyzer values and types, exact resolution,
solver class/concurrency/geometry, a nonempty exact supported runtime-attribute
mapping, authoritative hashes and config selection, a live server, required
launcher flags, model-path linkage, exact served alias, and bundle paths/hashes.
Absolute Kaggle mount paths, realpaths, PIDs, and timestamps are recorded as
local evidence but are not cross-arm invariants. Each arm validates those paths
relationally against its resolved dataset/model/bundle and process argv.
Cross-arm comparison uses a normalized identity that replaces absolute model
roots in argv/API records and compares stable aliases, flags, hashes, config,
analyzer values, solver geometry, and bundle identity. Comparable observed
sections must agree even when one failure is phase-partial.

## Test seam and release flow

The standalone runtime module exposes injected collectors and pure validation:
`capture_runtime_identity(...)`, `capture_benchmark_runtime(...)`,
`runtime_snapshot_invalid_reasons(...)`, and stable normalization. Tests use
literal expectations and temporary real files, a realistic solver, fake proc
cmdline/liveness, and a full fake models response. They cover declared/effective
drift, wrong served alias/path/config/process, missing or unsupported solver
attributes, phase-valid early infrastructure failures, incomplete completed
results, and cross-arm mismatches.

The generated-code regression builds an actual notebook, AST-extracts the
inlined runtime definitions and production capture statements, and executes
them against the injected environment; it asserts emitted behavior rather than
source text. Strict TDD uses a temporary implementation commit and ephemeral
pair to satisfy the immutable input gate during GREEN. After review, the
permanent implementation commit is followed by a separately committed fresh
canonical pair, combined tests, derived and pinned zero-drift verification, a
report commit, and a clean final rerun. No Kaggle or shared-state action occurs.
