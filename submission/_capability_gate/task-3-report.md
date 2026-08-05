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

The warnings are upstream Matplotlib/PyParsing deprecations. No Kaggle execution,
notebook generation, or Task 4 work was performed.
