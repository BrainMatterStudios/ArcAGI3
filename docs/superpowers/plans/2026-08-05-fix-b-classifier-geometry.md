# Fix B Classifier Envelope and Geometry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Classify authenticated incomplete runs as infrastructure failures while requiring exact official clone/source and strict level evidence for completed runs.

**Architecture:** Split classification into authenticated envelope, infrastructure outcome, and completed-evidence phases. Centralize the 25 official IDs and deterministic 28-clone source mapping in the frozen config, then consume that contract in completed-result validation and the local dry run.

**Tech Stack:** Python 3.12, pytest, JSON, Git provenance verification.

## Global Constraints

- Preserve pair identity/order and `stale_close_count=null`.
- Do not implement setup status writing, runtime snapshots, or emitted-run-cell harness validation.
- Use strict TDD and commit implementation before preparing and committing a new canonical pair.
- Run only locally; do not execute Kaggle or other shared-state actions.

---

### Task 1: Authenticate before infrastructure classification

**Files:**
- Modify: `submission/_ab_patch_closure/test_patch_closure_config.py`
- Modify: `submission/_ab_patch_closure/classify.py`

**Interfaces:**
- Consumes: `classify_result(base, candidate, pair_manifest=None) -> dict`
- Produces: ordered envelope, infrastructure, and completed-evidence validation phases.

- [ ] **Step 1: Write realistic failing infrastructure tests**

Add tests that retain real pair identity/config but represent zero-row setup,
partial-row serve, and incomplete-scorecard benchmark failures:

```python
failed["stage"] = "failed"
failed["completed"] = False
failed["error"] = "RuntimeError: setup failed"
failed["rows"] = []
assert classify_result(base, failed)["state"] == "INFRA_FAILURE"
```

Also prove that an identity mutation on the same failed envelope remains
`INVALID`, and that a completed marker such as `0`, `"false"`, or `None` is
not accepted as a boolean.

- [ ] **Step 2: Run the focused tests and capture RED**

Run:

```bash
.venv/bin/python -m pytest -q submission/_ab_patch_closure/test_patch_closure_config.py -k 'infra or completed_marker'
```

Expected: incomplete failed envelopes are incorrectly `INVALID` because row
and scorecard checks run before infrastructure classification.

- [ ] **Step 3: Implement phased validation**

Refactor `classify.py` so envelope authentication contains immutable identity,
arm configuration, geometry, and exact boolean completion validation. Run
infrastructure detection next, including top-level error, failed stage,
`completed is False`, and an explicit benchmark exception. Apply full rows and
scorecard validation only after both arms are authenticated and non-infra.

- [ ] **Step 4: Run the focused tests and capture GREEN**

Run the command from Step 2 and the complete classifier test module.

### Task 2: Freeze exact source geometry and strict levels

**Files:**
- Modify: `submission/_ab_patch_closure/patch_closure_config.py`
- Modify: `submission/_ab_patch_closure/classify.py`
- Modify: `submission/_ab_patch_closure/dry_run.py`
- Modify: `submission/_ab_patch_closure/test_patch_closure_config.py`

**Interfaces:**
- Produces: `OFFICIAL_SOURCE_IDS`, `EXPECTED_CLONE_IDS`, and
  `EXPECTED_CLONE_SOURCE_MAP` frozen config constants.
- Consumes: row objects with exact `clone_id`, `source_game`,
  `levels_completed`, and `levels_total` values.

- [ ] **Step 1: Write failing geometry and level tests**

Use a hand-written sorted 25-source fixture and its 28-source sequence. Add
regressions for the prior repeated-12-source GO attack; reordered, duplicate,
missing, extra, wrong-source, and cross-arm mappings; and these literal level
mutations:

```python
[("levels_completed", True), ("levels_completed", "1"),
 ("levels_completed", None), ("levels_completed", 1.0),
 ("levels_completed", -1), ("levels_total", False),
 ("levels_total", "1"), ("levels_total", None),
 ("levels_total", 1.0), ("levels_total", -1)]
```

Add a separate case where `levels_completed > levels_total`.

- [ ] **Step 2: Run the new tests and capture RED**

Run:

```bash
.venv/bin/python -m pytest -q submission/_ab_patch_closure/test_patch_closure_config.py -k 'source or clone or levels'
```

Expected: the repeated-12-source attack and coercible/malformed level values
are accepted by the old set-based and `int()`-coercing implementation.

- [ ] **Step 3: Implement the frozen completed-result contract**

Add the exact sorted official tuple and deterministic clone mapping to config.
For completed results, compare row clone IDs in exact order, compare every
source to the frozen map, require cross-arm mapping equality, and validate
levels with `type(value) is int`, nonnegative bounds, and completed not greater
than total. Make aggregation use only validated integer values. Update the dry
run to emit the same exact mapping and both level fields.

- [ ] **Step 4: Run focused tests and capture GREEN**

Run the new subset, the complete classifier module, and
`submission/_ab_patch_closure`.

### Task 3: Freeze and verify the reviewed pair

**Files:**
- Modify: `.superpowers/sdd/2026-08-04-patch-closure-gate/integration-fix-1-report.md`
- Regenerate: `submission/_ab_patch_closure/pair-manifest.json`
- Regenerate: `submission/_ab_patch_closure/base/patch-closure-base.ipynb`
- Regenerate: `submission/_ab_patch_closure/candidate/patch-closure-candidate.ipynb`

**Interfaces:**
- Consumes: permanent implementation commit containing all hashed inputs.
- Produces: separate canonical artifact commit and clean derived/pinned verifier results.

- [ ] **Step 1: Verify and commit implementation**

Run focused tests and `git diff --check`, then conventionally commit config,
classifier, dry-run, and tests with the Codex co-author footer.

- [ ] **Step 2: Prepare and commit a fresh canonical pair**

Run `prepare_pair.py` only after the implementation commit. Verify reload
regeneration is byte-stable, then commit the manifest and two notebooks in a
separate artifact commit.

- [ ] **Step 3: Run combined verification**

Run:

```bash
.venv/bin/python -m pytest -q submission/_ab_patch_closure submission/_duck_patched
.venv/bin/python submission/_ab_patch_closure/verify_pair.py
artifact_commit=$(git log -1 --format=%H -- submission/_ab_patch_closure/pair-manifest.json)
.venv/bin/python submission/_ab_patch_closure/verify_pair.py --artifact-commit "$artifact_commit"
git diff --check
```

- [ ] **Step 4: Record evidence and commit the report**

Record RED/GREEN counts, final pair/order, authoritative implementation and
artifact commits, deterministic hashes, verifier output, and the absence of
Kaggle actions. Commit the report, rerun both verifiers on the clean final
HEAD, and confirm zero tracked drift.
