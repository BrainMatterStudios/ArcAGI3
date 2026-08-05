# Patch-Closure Early Status Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Persist an authenticated patch-closure result before every risky notebook phase and prove setup, serve, partial-run, and successful outcomes through emitted-code subprocess tests.

**Architecture:** A self-contained status module builds and atomically writes truthful incomplete envelopes. The notebook builder inlines it into an early bootstrap and emits stage guard cells; the run cell reuses it for precise transitions and idempotent partial-row finalization. Classifier, dry-run, verdict, and README changes remain bounded to consuming the new evidence.

**Tech Stack:** Python 3.12, generated Jupyter notebook JSON, AST/compiled emitted code, subprocess-isolated pytest, JSON artifacts, Git-bound canonical pairs.

## Global Constraints

- Preserve analyzer context `32768`, vLLM max model length `65536`, bundle `ahmedmobasher86/taaf-src-hybrid`, and model `driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot`.
- Preserve exact 28-clone geometry, source/version mapping, runtime attestation, and offline `stale_close_count=null`.
- Early artifacts omit unavailable `behavior` and `patch_diagnostics`; they never fabricate empty evidence.
- Partial row collection is idempotent and cannot duplicate clone IDs.
- Validate immutable and observed evidence before classifying authenticated incomplete artifacts as `INFRA_FAILURE`.
- Exercise actual emitted status/orchestration/run code and reload JSON from disk before classification.
- Commit implementation before preparing and separately committing a fresh canonical pair.
- Do not execute Kaggle, push, merge, deploy, mutate a production database, or perform another shared-state action.

---

### Task 1: Prove authenticated early status RED

**Files:**
- Create: `submission/_ab_patch_closure/test_patch_closure_status.py`
- Create: `submission/_ab_patch_closure/test_patch_closure_orchestration.py`
- Modify: `submission/_ab_patch_closure/test_patch_closure_runtime.py`
- Modify: `submission/_ab_patch_closure/test_patch_closure_config.py`
- Modify: `submission/_ab_patch_closure/test_build_patch_closure.py`

**Interfaces:**
- Consumes: current `build_arm`, `classify_result`, and runtime snapshot validation.
- Produces: expected interfaces `initial_status_artifact(contract, stage) -> dict`, `atomic_write_status(path, payload) -> None`, generated `_patch_closure_write_status(stage, **updates)`, and generated `_patch_closure_collect_rows() -> list[dict]`.

- [ ] **Step 1: Add literal status and classifier attacks**

Add tests whose hand-written expectations require the immutable contract, no
unavailable evidence, a truthful early runtime phase, and classifier ordering:

```python
def test_initial_status_is_authenticated_without_fabricated_evidence(contract):
    result = initial_status_artifact(contract, "install_arc_runtime")
    assert result["identity"] == contract["identity"]
    assert result["runtime_snapshot"] == {
        "schema_version": 1,
        "capture_phase": "notebook_started",
    }
    assert result["completed"] is False
    assert "behavior" not in result
    assert "patch_diagnostics" not in result


def test_authenticated_notebook_started_status_is_infrastructure(valid_pair, tmp_path):
    contract = notebook_contract(build_arm("candidate", output_root=tmp_path))
    failed = initial_status_artifact(
        contract,
        "prepare_bundle",
    )
    assert classify_result(valid_pair.base, failed)["state"] == "INFRA_FAILURE"
```

Also mutate pair ID, arm pins, runtime phase, and `completed` type and assert
`INVALID`, proving the new early path cannot bypass existing authentication.

- [ ] **Step 2: Add emitted cell placement attacks**

Build both arms and execute the emitted bootstrap/guard cells. Assert the
persisted stage sequence by loading the result path after each execution:

```python
assert stages == [
    "install_arc_runtime",
    "resolve_inputs",
    "prepare_bundle",
    "serve_model",
    "load_benchmark",
    "apply_hook",
    "run_kernel",
]
```

Assert every status write occurs before the corresponding risky cell and that
the emitted callback raises only after the JSON file exists.

- [ ] **Step 3: Add subprocess scenario attacks**

Create a child entry point in the orchestration test module. Each invocation
accepts notebook path, output directory, and one literal scenario. It compiles
the actual emitted bootstrap/guard/run statements, installs only precise fakes
for shell/GPU/framework boundaries, and exits after the scenario:

```python
SCENARIOS = (
    "zero_row_setup_failure",
    "serve_failure",
    "partial_benchmark_failure",
    "normal_completion",
)
```

Parent tests invoke `sys.executable` with `subprocess.run`, read the emitted
JSON bytes from disk, write/read the counterpart artifact separately, and call
`classify_result` only on reloaded dictionaries. Expected states are
`INFRA_FAILURE`, `INFRA_FAILURE`, `INFRA_FAILURE`, and `NO_GO` respectively.

- [ ] **Step 4: Add idempotent row attack**

Use a fake rig whose `game_runs` holds four distinct clone-shaped records.
Execute the emitted collector twice and assert exactly four rows in frozen
clone order with no duplicate IDs. Then make async `run()` raise and assert
the same four rows exist in the persisted failure JSON.

- [ ] **Step 5: Verify RED**

Run:

```bash
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_patch_closure_status.py \
  submission/_ab_patch_closure/test_patch_closure_orchestration.py \
  submission/_ab_patch_closure/test_patch_closure_runtime.py \
  submission/_ab_patch_closure/test_patch_closure_config.py \
  submission/_ab_patch_closure/test_build_patch_closure.py \
  -k 'status or orchestration or notebook_started or idempotent'
```

Expected: failures specifically report missing status module, absent generated
guards, rejected `notebook_started`, and duplicate/absent partial rows.

---

### Task 2: Implement status persistence and generated orchestration

**Files:**
- Create: `submission/_ab_patch_closure/patch_closure_status.py`
- Modify: `submission/_ab_patch_closure/build_patch_closure.py`
- Modify: `submission/_ab_patch_closure/patch_closure_runtime.py`
- Modify: `submission/_ab_patch_closure/patch_closure_identity.py`
- Modify: tests from Task 1.

**Interfaces:**
- Consumes: the contract emitted by `_contract`, existing runtime snapshot schema, source-cell anchors, and `TERMINAL_RUN_STATES` in the generated run cell.
- Produces: `STATUS_SCHEMA_VERSION`, `NOTEBOOK_STARTED_SNAPSHOT`, `initial_status_artifact`, `atomic_write_status`, bootstrap/guard builders, `_patch_closure_write_status`, and idempotent `_patch_closure_collect_rows`.

- [ ] **Step 1: Implement the standalone status module**

Implement the exact public boundary:

```python
STATUS_SCHEMA_VERSION = 1
NOTEBOOK_STARTED_SNAPSHOT = {
    "schema_version": 1,
    "capture_phase": "notebook_started",
}


def initial_status_artifact(contract: Mapping[str, Any], stage: str) -> dict[str, Any]:
    return {
        **copy.deepcopy(dict(contract)),
        "identity": copy.deepcopy(contract["identity"]),
        "artifact_kind": "status",
        "status_schema_version": STATUS_SCHEMA_VERSION,
        "source_game_versions": {},
        "runtime_snapshot": copy.deepcopy(NOTEBOOK_STARTED_SNAPSHOT),
        "rows": [],
        "stage": stage,
        "completed": False,
        "error": None,
    }


def atomic_write_status(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)
```

Do not add `behavior` or `patch_diagnostics` defaults.

- [ ] **Step 2: Accept the truthful pre-run runtime phase**

Add `notebook_started` to `RUNTIME_CAPTURE_PHASES`. Reject analyzer, bundle,
model, or benchmark sections at that phase. Keep `require_complete=True`
restricted to `benchmark_configured`.

- [ ] **Step 3: Emit bootstrap and guard cells**

Add `_status_bootstrap_cell(contract)` and `_status_guard_cell(stage)`. The
bootstrap inlines the status module, sets the normal result path, writes
`install_arc_runtime`, and defines a no-op post-write callback:

```python
def _patch_closure_after_status_write(stage):
    return None


def _patch_closure_write_status(stage, **updates):
    _patch_closure_status.update(updates)
    _patch_closure_status["stage"] = stage
    atomic_write_status(_patch_closure_result_path, _patch_closure_status)
    _patch_closure_after_status_write(stage)
```

The builder inserts the bootstrap after source code cell 2 and guards before
source indices 6, 8, 10 and generated indices 12, 14. Instrument the exact
cell-8 setup-loop anchor with `_patch_closure_write_status("serve_model")`.
Require each reviewed anchor exactly once and fail the build if it drifts.

- [ ] **Step 4: Reuse the writer inside the run cell**

Replace in-memory-only stage assignments with durable writes before every run
stage. Mark the running payload `artifact_kind="status"`; mark only the final
validated payload `artifact_kind="result"`, `stage="completed"`, and
`completed=true`.

Move the existing per-`game_run` row extraction into
`_patch_closure_row(game_run) -> dict` without changing its fields, then
implement idempotent collection by replacement:

```python
def _patch_closure_collect_rows():
    observed = {}
    for game_run in (_patch_closure_rig.game_runs or []):
        row = _patch_closure_row(game_run)
        clone_id = row.get("clone_id")
        if clone_id is not None:
            observed[str(clone_id)] = row
    _patch_closure_rows[:] = [
        observed[clone_id]
        for clone_id in sorted(observed)
    ]
    return _patch_closure_rows
```

Exception finalization calls this helper if the rig exists, persists the core
failure payload first, then attempts real behavior and diagnostics separately.
Collector failures leave those fields absent and cannot erase the core file.

- [ ] **Step 5: Track status code in pair identity and reach GREEN**

Add `STATUS` beside `RUNTIME` in `patch_closure_identity.py` and include it in
the executable identity map. Create a temporary implementation commit, prepare
a disposable pair, and rerun the Task 1 command. Expected: all selected tests
pass. If code changes after GREEN, amend/recommit and prepare another disposable
pair before generated-code retesting.

---

### Task 3: Correct dry-run, verdict, and transfer interpretation

**Files:**
- Modify: `submission/_ab_patch_closure/dry_run.py`
- Modify: `submission/_ab_patch_closure/classify.py`
- Modify: `submission/_ab_patch_closure/README.md`
- Modify: `submission/_ab_patch_closure/test_build_patch_closure.py`
- Modify: `submission/_ab_patch_closure/test_patch_closure_config.py`

**Interfaces:**
- Consumes: `ARM_ENV`, real `AnimationQueryObserver`, graph diagnostic field names from `graph_diagnostics`, and persisted result JSON.
- Produces: arm-truthful animation evidence and separate `metrics.graph.veto`, `metrics.graph.grinder`, and `criteria.grinder_age_trigger` verdict fields.

- [ ] **Step 1: Add dry-run RED assertions**

Run both dry-run arms, reload both JSON files, and assert literal asymmetric
evidence:

```python
assert base["patch_diagnostics"]["animation"] == {
    "captured_multi_frame_runs": 0,
    "queried_runs": 0,
}
assert candidate["patch_diagnostics"]["animation"] == {
    "captured_multi_frame_runs": 1,
    "queried_runs": 1,
}
```

Expected RED: base currently reports one capture and one query.

- [ ] **Step 2: Add verdict-field RED assertions**

Give candidate graph diagnostics distinct values for `vetoes_issued`,
`vetoes_capped`, `grinder_engagements`, `grinder_age_triggers`,
`grinder_actions`, `levels_unlocked_by_grinder`, and `narrations_injected`.
Assert the exact nested literal output and assert the criterion reads only the
age-trigger value.

- [ ] **Step 3: Implement arm-truthful dry-run evidence**

Change `_animation_evidence(enabled: bool)` so it always creates the real
observer but performs capture/query only when enabled. Call it with
`contract["arm_env"]["TAAF_ANIMATION"] == "1"`. Expand deterministic graph
diagnostics with real field names and zero base values.

- [ ] **Step 4: Implement separate verdict diagnostics**

Read every graph field independently and emit:

```python
"graph": {
    "veto": {"issued": vetoes_issued, "capped": vetoes_capped},
    "grinder": {
        "engagements": grinder_engagements,
        "age_triggers": grinder_age_triggers,
        "actions": grinder_actions,
        "levels_unlocked": grinder_unlocks,
        "narrations": narrations,
    },
}
```

Rename the criterion to `grinder_age_trigger`; keep the threshold and GO logic
based on `grinder_age_triggers >= 1`.

- [ ] **Step 5: Add the README boundary**

State plainly that offline GO does not observe the live gateway, leaves
`stale_close_count=null`, does not authorize transfer, and still requires an
attribution ablation plus a separately approved live transfer probe.

- [ ] **Step 6: Run focused GREEN**

Run:

```bash
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_build_patch_closure.py \
  submission/_ab_patch_closure/test_patch_closure_config.py \
  -k 'dry_run or graph_verdict or cli'
```

Expected: all selected tests pass using JSON reloaded from disk.

---

### Task 4: Commit, canonicalize, verify, and report

**Files:**
- Modify: `submission/_ab_patch_closure/pair-manifest.json`
- Modify: `submission/_ab_patch_closure/base/patch-closure-base.ipynb`
- Modify: `submission/_ab_patch_closure/candidate/patch-closure-candidate.ipynb`
- Modify: `.superpowers/sdd/2026-08-04-patch-closure-gate/integration-fix-1-report.md`

**Interfaces:**
- Consumes: completed implementation and all tests from Tasks 1-3.
- Produces: permanent implementation commit, distinct canonical artifact commit, report commit, and zero-drift verifier evidence.

- [ ] **Step 1: Review and commit implementation**

Run syntax compilation, `git diff --check`, the exact C2 slices, and the full
patch-closure package. Review mutations for missing guard, non-atomic write,
fabricated early diagnostics, duplicate partial rows, in-memory-only
classification, and swapped graph fields. Commit production and tests with a
conventional commit and Codex co-author footer.

- [ ] **Step 2: Prepare a fresh canonical pair**

Run `prepare_pair.py` only after the permanent implementation commit. Record
the random pair ID/order, rebuild both arms from the persisted manifest, and
compare SHA-256 before/after. Commit only the manifest and two notebooks as a
separate canonical artifact commit.

- [ ] **Step 3: Run final local verification**

Run:

```bash
.venv/bin/python -m pytest -q submission/_ab_patch_closure
.venv/bin/python -m pytest -q submission/_ab_patch_closure submission/_duck_patched
.venv/bin/python submission/_ab_patch_closure/verify_pair.py
patch_closure_artifact_commit=$(git rev-parse HEAD)
.venv/bin/python submission/_ab_patch_closure/verify_pair.py \
  --artifact-commit "$patch_closure_artifact_commit"
git status --short
git diff --check
```

Expected: focused and combined suites pass; derived and pinned verifiers print
the same pair ID/order and `tracked_drift=0`; only preserved untracked paths
remain.

- [ ] **Step 4: Update and commit the integration report**

Record the approved architecture, strict RED/GREEN evidence, implementation
and canonical commits, pair ID/order, byte hashes, test totals, verifier output,
truthful unavailable fields, dry-run correction, verdict schema, README live
boundary, and absence of Kaggle/shared actions. Commit the report, then rerun
only the final verifier/status/diff checks unless implementation bytes changed.
