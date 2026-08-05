# Capability model gate — Task 1 report

Implementation commit: `ed1cac0401d3d2c2a981bddc059a2403bd0c62b2`

## RED

- Initial schema test run: collection failed with
  `ModuleNotFoundError: No module named 'capability_config'`, because the new
  decision module did not exist.
- Defensive malformed-status test run: 2 failures proved that non-boolean
  `timed_out` row values and non-boolean serve `healthy` values were being
  accepted as `GO`.

## GREEN

- `.venv/bin/python -m pytest submission/_capability_gate/test_capability_config.py -q`
  → `34 passed`.
- `.venv/bin/python -m py_compile submission/_capability_gate/capability_config.py submission/_capability_gate/test_capability_config.py`
  → exit 0.
- `git diff --check` → exit 0 before the implementation commit.

## Fix round 5 — plural provenance cardinality

### RED

- Two isolated regressions reduced one otherwise fully pinned target/control
  `source_files` list to a single record. Both were incorrectly classified
  `GO`, proving that the round-4 validator enforced only non-emptiness.

### GREEN

- `source_files_ok` now requires at least two fully pinned source records for
  every target and control provenance record. A one-file target proof and a
  one-file control proof both classify `INVALID`.

### Verification

- `.venv/bin/python -m pytest submission/_capability_gate -q`
  → `110 passed`.
- `git diff --check` → exit 0 before the implementation commit.

## Frozen decision behavior

- `INVALID`: malformed or missing candidate identity/configuration, malformed
  values, or a missing/duplicate panel or baseline row.
- `INFRA_FAILURE`: CPU offload, server crash, or an unhealthy server.
- `NO_GO`: a well-formed run misses a behavioral/resource criterion.
- `GO`: at least 95% successful tool executions per assistant turn, at least
  two target first-level completions, combined control regression below two
  levels, and no serve/game budget breach.

Selection excludes non-GO runs and resolves ties by target unlocks, target-level
gains versus the baseline, protocol success, tokens per second, then candidate
key.

## Fix round 1 — authenticated envelope hardening

Reviewer fix commit: `e9733a76fc2dd0f6fd29b235caa35b26577691c1`.

### RED

- The new counterexample suite first failed at collection because the baseline
  contract did not yet exist.
- After the initial envelope implementation, the fully specified fixture
  exposed a real proof-validation defect: finite negative logprobs in the
  deterministic fingerprint were incorrectly rejected.
- A deliberately enormous protocol counter was accepted as `GO`; the final
  schema bounds counters at a physically non-actionable ceiling and classifies
  that malformed input as `INVALID` without raising.

### GREEN

- `.venv/bin/python -m pytest submission/_capability_gate/test_capability_config.py -q`
  → `65 passed`.
- The new coverage exercises candidate config/model hashes, served alias and
  vLLM flags, temperature-zero fingerprint, 400-token throughput probe,
  AgentWorld's dynamic-FP8 rule, strict terminal rows, authenticated partial
  infrastructure, protocol counter invariants, baseline provenance forgery,
  selection-state priority, duplicate/mismatched candidate bindings, and huge
  integer totality.

### Contract additions

- A `GO` result now requires full static and live Task 2 evidence.  An
  authenticated CPU-offload/crash/unhealthy result is classified before rows,
  so a partial infrastructure artifact remains diagnosable.
- Rows are exactly the frozen `PANEL` in order, with only `won`, `gave_up`,
  `cancelled`, or `crashed` and `timed_out: false`.
- `BASELINE_CONTRACT` defines the future dense-27B Task 5 envelope: exact
  model/config pins, target zeros, and source-attributed control samples whose
  hashes, counts, and medians must match the baseline rows.

## Fix round 2 — composable staged schema

- Replaced duplicate throughput fields with `serve_startup_elapsed_s` and one
  rate-checked `throughput_probe`; the probe allows a positive completion up to
  its requested 400-token cap and is the sole selection throughput metric.
- Added staged partial-result validation: stable observed `/models` and vLLM
  argv proofs are checked before infrastructure classification at
  `serve_observed`; completed results require the full fingerprint/probe.
- Static and baseline identity now retain raw config alongside selected actual
  fields, without fabricating `_name_or_path`; baseline provenance is unified
  with the future Task 5 plural-source `dense27b/v7` contract.

## Fix round 3

- Added non-downgradable `identity_observed`, `serve_failed`,
  `serve_observed`, and `complete` stages, with later evidence rejected at an
  earlier label and stable served-model/argv proof checked before infra state.
- Raw config remains SHA-anchored while candidate comparison selects only the
  model type, architecture, and named quantization keys; extra official raw
  quantization fields are permitted.
- Canonical throughput ranking is covered by internally valid requested/actual
  token, elapsed-time, and rate triples. Focused suite: `70 passed`.

## Fix round 4 — raw baseline identity and exact stage/provenance proofs

### RED

- The checked-in dense-model config regression failed because
  `BASELINE_CONTRACT` invented `_name_or_path` and
  `quantization_config.method`; the raw file has neither. Its actual selected
  quantization key is `quant_method: compressed-tensors`.
- Ten isolated stage counterexamples initially returned `INFRA_FAILURE` instead
  of `INVALID`: later proof on `serve_failed`, wrong failed-start argv/model,
  missing AgentWorld dynamic-FP8 flags at later stages, bad complete
  fingerprint/probe with CPU offload, and a failed/incomplete serve relabelled
  `complete`.
- The strict dense-v7 fixture initially exposed two contract gaps: the exact v7
  constants did not exist, and the validator accepted only a literal
  `dense27b/v7` label plus arbitrary hash-shaped values.

### GREEN

- The baseline model identity is now tied to the raw bytes of
  `submission/_sft_k3/tokenizer_bundle/config.json` at SHA-256
  `6122cae6a3eb778c512277fed9feba16fc81f00e8d1f1c599fe973a1b07674f7`.
  Selected fields contain only the actually present model type, architecture,
  `quant_method`, and quantization format; a baseline carrying the full local
  raw config passes.
- Stage validation is monotonic and precedes infrastructure classification:
  `identity_observed` allows an honest failure but no later proof;
  `serve_failed` allows only authenticated startup evidence;
  `serve_observed` authenticates `/models`, common argv, and candidate flags;
  `complete` authenticates all stable, fingerprint, throughput, and live serve
  evidence before an offload/crash/unhealthy verdict.
- The baseline contract pins the authoritative dense model and byte-reconstructed
  v7 patch/config/notebook hashes. Every target and control record has `n >= 2`,
  exactly `n` raw values, an exact median, and source records repeating all four
  pins. Target samples and medians must all be exactly zero.
- The Task 2 plan now makes `probe_server` return a `serve` object only and
  documents the exact top-level stage promotion/merge owned by the driver. The
  Task 5 plan now specifies the same exact reconstruction schema and pins.

### Verification

- `.venv/bin/python -m pytest submission/_capability_gate -q`
  → `108 passed`.
- `.venv/bin/python -m py_compile submission/_capability_gate/capability_config.py submission/_capability_gate/test_capability_config.py`
  → exit 0.
- `git diff --check` → exit 0 before the implementation commit.
