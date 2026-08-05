# Source-Tag Normalization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Normalize production versioned source tags to the exact frozen base mapping while preserving and validating full dataset identity.

**Architecture:** Frozen config owns exact base/version identities and shared normalization helpers. Generated notebook code embeds and calls those helpers; completed-result classification validates both normalized rows and preserved version provenance.

**Tech Stack:** Python 3.12, pytest, AST execution of generated notebook code, JSON, Git provenance verification.

## Global Constraints

- Accept only exact reviewed `<four-lowercase-alphanumeric>-<eight-lowercase-hex>` dataset IDs.
- Keep `source_game` as the four-character classifier ID and preserve full IDs in `source_game_versioned` and `source_game_versions`.
- Complete provenance is required only for completed results; preserve Fix B infrastructure ordering and `stale_close_count=null`.
- Commit implementation before preparing and separately committing the canonical pair.
- Do not execute Kaggle, push, merge, or other shared-state actions.

---

### Task 1: Prove the production emitter boundary

**Files:**
- Modify: `submission/_ab_patch_closure/test_build_patch_closure.py`
- Modify: `submission/_ab_patch_closure/test_patch_closure_config.py`

**Interfaces:**
- Expects: `normalize_versioned_source_game_id(value: object) -> str`
- Expects: `normalized_clone_source_maps(environments: object) -> tuple[dict[str, str], dict[str, str]]`
- Exercises: generated run-cell assignment to `_patch_closure_sources` and `_patch_closure_source_versions`.

- [ ] **Step 1: Add failing emitter and classifier provenance tests**

Build 28 fake clone environments from these literal production IDs:

```python
(
    "ar25-0c556536",
    "bp35-0a0ad940",
    "cd82-fb555c5d",
    "cn04-2fe56bfb",
    "dc22-fdcac232",
    "ft09-0d8bbf25",
    "g50t-5849a774",
    "ka59-38d34dbb",
    "lf52-271a04aa",
    "lp85-305b61c3",
    "ls20-9607627b",
    "m0r0-492f87ba",
    "r11l-495a7899",
    "re86-8af5384d",
    "s5i5-18d95033",
    "sb26-7fbdac44",
    "sc25-635fd71a",
    "sk48-d8078629",
    "sp80-589a99af",
    "su15-1944f8ab",
    "tn36-ef4dde99",
    "tr87-cd924810",
    "tu93-0768757b",
    "vc33-5430563c",
    "wa30-ee6fef47",
)
```

Execute generated helper definitions and the actual source-map assignment,
then assert exact normalized and preserved maps. Add literal rejection cases
for malformed shape, uppercase hex, unknown base, wrong reviewed version,
missing tag, and duplicate tag. Add completed-result tests that reject missing
or mismatched `source_game_versioned` and `source_game_versions`.

- [ ] **Step 2: Capture RED**

Run:

```bash
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_build_patch_closure.py \
  submission/_ab_patch_closure/test_patch_closure_config.py \
  -k 'source_tag or versioned_source or source_game_versions'
```

Expected: current generated mapping preserves versioned IDs in `source_game`,
has no shared strict normalizer, and completed results accept missing decorative
provenance.

### Task 2: Implement shared normalization and provenance validation

**Files:**
- Modify: `submission/_ab_patch_closure/patch_closure_config.py`
- Modify: `submission/_ab_patch_closure/build_patch_closure.py`
- Modify: `submission/_ab_patch_closure/classify.py`
- Modify: `submission/_ab_patch_closure/dry_run.py`
- Modify: tests from Task 1.

**Interfaces:**
- Produces the two helper signatures from Task 1 and exact frozen version maps.
- Emits row fields `source_game`, `source_game_versioned`, and envelope field `source_game_versions`.

- [ ] **Step 1: Implement the minimal shared boundary**

Use `re.fullmatch(r"([a-z0-9]{4})-([0-9a-f]{8})", value)`, exact official
membership, and exact base-to-version equality. Require one source tag per
clone and equality to both frozen 28-clone maps. Embed helper sources and
constants in the generated run cell and call the map helper once.

- [ ] **Step 2: Validate completed provenance**

Require the top-level version map and ordered row versions to match the frozen
map, normalize every row version back to its `source_game`, and compare both
arms. Update the local dry run to emit the same evidence.

- [ ] **Step 3: Capture GREEN**

Run the Task 1 subset, complete builder/classifier modules, and the full
`submission/_ab_patch_closure` package.

### Task 3: Commit, canonicalize, and report

**Files:**
- Regenerate: `submission/_ab_patch_closure/pair-manifest.json`
- Regenerate: base and candidate notebooks.
- Modify: `.superpowers/sdd/2026-08-04-patch-closure-gate/integration-fix-1-report.md`

**Interfaces:**
- Produces a permanent implementation commit, separate canonical artifact commit, and final report commit.

- [ ] **Step 1: Commit verified implementation**

Run focused tests and `git diff --check`, then commit production and tests with
a conventional message and Codex co-author footer.

- [ ] **Step 2: Prepare and freeze a fresh pair**

Run `prepare_pair.py` against the permanent implementation commit, rebuild from
the persisted manifest to prove byte stability, and commit only the manifest
and two notebooks as the canonical artifact commit.

- [ ] **Step 3: Verify and report**

Run the focused package, combined patch-closure/duck suite, derived verifier,
pinned verifier using the latest manifest commit, and `git diff --check`.
Record RED/GREEN, hashes, pair identity/order, and no shared actions in the
integration report; commit it and rerun verifiers on the clean final HEAD.
