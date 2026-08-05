# Patch-Closure Runtime Attestation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Require every patch-closure result to attest the effective analyzer, solver, served model, and scored bundle before it can classify as infrastructure failure or completed evidence.

**Architecture:** A self-contained runtime module owns authoritative pins, injected collectors, phase-aware validation, and stable cross-arm normalization. The builder inlines and calls it; the classifier validates snapshots before infrastructure ordering; the dry run emits the same complete schema.

**Tech Stack:** Python, pytest, AST execution of generated notebook code, JSON, `/proc` process evidence, Git-bound notebook artifacts.

## Global Constraints

- Preserve analyzer context `32768` independently from vLLM max model length `65536`.
- Record absolute paths but validate them relationally and exclude unstable mount roots, PIDs, and timestamps from cross-arm identity.
- Freeze only the authoritative artifact hashes and provenance in the approved design.
- Any observed mismatch is invalid before infrastructure classification; authenticated early failures may be phase-partial; completed results require `benchmark_configured`.
- Exercise generated production statements, not source-text change detectors.
- Commit implementation before separately preparing the canonical pair.
- Do not execute Kaggle, push, merge, deploy, or mutate shared state.

---

### Task 1: Prove the runtime contract RED

**Files:**
- Add: `submission/_ab_patch_closure/test_patch_closure_runtime.py`
- Modify: `submission/_ab_patch_closure/test_build_patch_closure.py`
- Modify: `submission/_ab_patch_closure/test_patch_closure_config.py`

- [ ] Add literal collector tests using real temporary bundle/model files and injected process/API boundaries.
- [ ] Add validator attacks for effective/declaration drift, config/hash/alias/path/process drift, solver attributes, partial phases, incomplete completion, and stable cross-arm mismatch.
- [ ] Build an actual notebook, AST-extract the runtime definitions and capture statements, execute them with realistic fakes, and assert the emitted snapshot.
- [ ] Run the focused selection and record its pre-implementation failure.

### Task 2: Implement and reach GREEN behind an ephemeral pair

**Files:**
- Add: `submission/_ab_patch_closure/patch_closure_runtime.py`
- Modify: `submission/_ab_patch_closure/build_patch_closure.py`
- Modify: `submission/_ab_patch_closure/classify.py`
- Modify: `submission/_ab_patch_closure/dry_run.py`
- Modify: `submission/_ab_patch_closure/patch_closure_identity.py`
- Modify: tests from Task 1.

- [ ] Implement frozen constants, progressive injected identity collection, benchmark collection, phase-aware validation, and stable normalization.
- [ ] Inline the module into the generated run cell; create the snapshot before its run `try`, capture identity before the benchmark, capture benchmark after effective solver assignments, and include the snapshot in every dump.
- [ ] Validate each arm's snapshot after immutable envelope validation and before infrastructure classification; compare comparable normalized evidence across arms; require full evidence for completion.
- [ ] Emit a full deterministic production-shaped snapshot in the dry run.
- [ ] Add the runtime module to tracked pair identity and its executable manifest.
- [ ] Create a temporary implementation commit, prepare an ephemeral compatible pair, and run focused tests GREEN without retaining the ephemeral artifact changes.

### Task 3: Review and commit the permanent implementation

- [ ] Review the diff against the approved design, perform mutation checks, and run focused builder/classifier/runtime tests plus `git diff --check`.
- [ ] Commit production and tests with a conventional commit and Codex co-author footer.
- [ ] Prepare a fresh pair from that implementation commit, rebuild from the persisted manifest to prove byte stability, and commit only the manifest and two notebooks.

### Task 4: Verify and report

**Files:**
- Modify: `.superpowers/sdd/2026-08-04-patch-closure-gate/integration-fix-1-report.md`

- [ ] Run the patch-closure package and combined patch-closure/duck suite.
- [ ] Run the derived verifier, then pin its latest manifest commit and prove `tracked_drift=0`.
- [ ] Record RED/GREEN evidence, authoritative provenance, implementation/pair IDs, test counts, verifier results, and the absence of shared actions; commit the report.
- [ ] Rerun focused/combined verification and both verifier modes from clean final HEAD.
