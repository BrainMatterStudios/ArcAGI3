# Capability Gate — Task 3 Report

## Outcome

Task 3 now runs exactly six real offline `GameAPI` instances in frozen `PANEL`
order, using the versioned environment IDs reported by `arc_agi.Arcade`. It
deep-copies the ordinary duck solver, changes only the requested run geometry
(concurrency six and every supported per-game runtime attribute to 283 seconds),
and records an explicit runtime attestation.

The top-level driver writes `capability_result.json` atomically after static
identity, after the authenticated serve probe, after every terminal game, and at
the final state. Post-serve setup or benchmark exceptions become an authenticated
`driver_failed` envelope with the explicit error, strict protocol counters, and
all terminal rows already observed; they are classified `INFRA_FAILURE` rather
than being relabelled as an earlier serve failure.

## RED evidence

- The initial focused driver test failed during collection with
  `ModuleNotFoundError: No module named 'capability_driver'`.
- The first real stub-brain integration run reported **1 failed / 125 passed**:
  every session raised `ValueError: LOCAL_ANALYZER_MODEL_ID must be set for local
  analyzer preset`. This demonstrated that the test was traversing the actual
  ordinary analyzer factory instead of a synthetic session summarizer.
- The request-timeout regression initially counted only six assistant turns
  instead of twelve, proving that failed analyzer requests were omitted.
- Post-serve setup failure initially escaped before an evidence envelope could be
  written; an injected benchmark-worker failure and a live-process/error-text
  counterexample separately exercised truthful `driver_failed` and crash evidence.
- Final strict-row counterexamples produced **3 failed / 10 passed** because a
  mismatched base ID, mismatched versioned ID, and boolean token count were still
  accepted by the Task 1 schema.

## Real orchestration coverage

The focused suite loads the real ordinary-duck `benchmark_initial.pkl`, constructs
the real six-game `Benchmark`/`HarnessSolver`/`GameAPI` graph, invokes the real
`ToolAgent.analyze` path, and executes the real subprocess sandbox. Stubbed model
responses cover:

- a valid reset action;
- malformed Python followed by recovery;
- a rejected ARC action followed by recovery;
- a real sandbox timeout followed by recovery;
- an analyzer request timeout followed by retry;
- partial benchmark failure after three real terminal games; and
- server/probe failure and liveness-derived server crash evidence.

Instrumentation wraps the analyzer dispatch and both sandbox call-site aliases,
then restores the exact original methods and analyzer environment even on
failure. Assertions reload every atomic snapshot and verify monotonic terminal
row counts, exact base/versioned IDs, integer levels and generated-token totals,
terminal states, wallclock bounds, `timed_out: false`, crash booleans, and protocol
counter invariants.

## GREEN verification

```text
.venv/bin/python -m pytest submission/_capability_gate/test_capability_driver.py -q
15 passed, 14 warnings in 4.34s

.venv/bin/python -m pytest submission/_capability_gate -q
170 passed, 14 warnings in 19.71s

.venv/bin/python -m py_compile <all six capability modules/tests>
exit 0

git diff --check
exit 0
```

## Review hardening — round 2

Round 1 still copied the three canonical v7 hashes from constants while hashing
only the benchmark and imported execution sources. The revised collector requires
actual patch, config, and notebook paths and hashes their bytes alongside the
benchmark, analyzer, solver, and sandbox bytes. Production paths are supplied by
`CAPABILITY_V7_PATCH_PATH`, `CAPABILITY_V7_CONFIG_PATH`, and
`CAPABILITY_V7_NOTEBOOK_PATH`, with explicit bundle-local fallbacks; absent bundle
artifacts therefore fail closed.

The new RED run reported **7 failed**: the collector lacked the real-artifact-path
interface, and each mutated or missing patch/config/notebook case could not yet be
enforced. All six path/byte counterexamples now stop at `identity_observed`, record
a bounded `harness_error`, make zero probe calls, and classify `INVALID`. A prompt
source mutation remains independently covered. No v7 hash is copied into observed
proof; every proof hash now comes from `read_bytes()` of the execution input.

Analyzer environment mutation also previously began outside the protected block.
An injected `os.environ.update` that changed one key and then raised escaped the
driver and leaked that partial mutation. Runtime setup is now one restoration-safe
context covering the first environment write, module import, every `getattr` and
`setattr`, preflight, and play. Safe partial dictionaries restore only state that
was actually captured, while nested cleanup ensures environment restoration even
if module cleanup itself fails.

```text
.venv/bin/python -m pytest submission/_capability_gate/test_capability_driver.py -q
30 passed, 14 warnings in 4.21s

.venv/bin/python -m pytest submission/_capability_gate -q
193 passed, 14 warnings in 20.06s

.venv/bin/python -m py_compile <all six capability modules/tests>
exit 0

git diff --check
exit 0
```

The warnings are upstream Matplotlib/PyParsing deprecations. No Kaggle execution,
notebook generation, or Task 4 work was performed.

## Review hardening — round 1

The active bundled analyzer was inspected before changing the driver. Its pass-0
diversity schedule produced temperature `0.3` and top-p `0.9`, while its import-time
context default was `32768`; the result envelope had claimed the frozen
`0.6`/`0.95`/`20`/`65536` settings. The real-request regression failed with those
exact observed values. The driver now sets both the analyzer environment and the
already-imported source globals before analyzer construction, disables pass
diversity, preflights a real analyzer before play, and restores both namespaces.
The test traverses the real request builder and captures six request payloads. An
adversarial sampling function now hard-fails as `driver_failed` before any game.

The Task 1 schema initially accepted all seven mutations of the new harness proof
plus an analyzer-runtime mutation (**8 failed**). It now requires the canonical v7
patch/config/notebook pins and exact runtime SHA-256 hashes for the ordinary
benchmark pickle, `tool_agent.py`, `solver.py`, and `python_tool_sandbox.py`.
`collect_harness_proof` hashes the actual loaded execution files; a byte-mutated
prompt source stops before the serve probe and cannot classify as a valid result.

Two oversized-error regressions initially persisted 6,027 and 6,028 characters,
so Task 1 classified both artifacts `INVALID`. Setup and mid-benchmark errors are
now deterministically truncated to at most 4,096 characters with a visible suffix;
the latter retains its three real terminal rows, and both classify
`INFRA_FAILURE`. `KeyboardInterrupt` and `SystemExit` were also shown to be
swallowed in two RED cases; the driver now catches ordinary `Exception` only and
restores state before re-raising process-control exceptions.

Focused verification after these changes:

```text
.venv/bin/python -m pytest submission/_capability_gate/test_capability_driver.py -q
23 passed, 14 warnings in 4.40s

.venv/bin/python -m pytest submission/_capability_gate/test_capability_config.py submission/_capability_gate/test_capability_driver.py -q
156 passed, 14 warnings in 4.08s

.venv/bin/python -m pytest submission/_capability_gate -q
186 passed, 14 warnings in 20.10s

.venv/bin/python -m py_compile <all six capability modules/tests>
exit 0

git diff --check
exit 0
```
