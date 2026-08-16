# Qwen3.8 Stage 0 Evaluation Fidelity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make future Qwen3.8 experiments fail closed on stale, malformed, cross-arm, statistically invalid, or Kaggle-infeasible evidence before spending a competition slot.

**Architecture:** Prewrite an immutable block manifest and incomplete state; bind every runtime artifact to unique block/run IDs and externally recomputed hashes; validate arms and cross-arm isolation with no optional production contract; attest effective serving/request/runtime identity; blind one-use evaluation panels and preregister exact-score statistics; test hard deadline and gateway-cleanup parity; model Kaggle-scale scheduling; and cryptographically bind finalist simulator replays to exact histories and fresh scorecards.

**Tech Stack:** Python 3.12, pytest, existing off-Kaggle Qwen3.8 runner, existing ARC competition simulator and artifacts.

**Spec:** `docs/superpowers/specs/2026-08-16-qwen38-epistemic-agent-program-design.md`

## Global Constraints

- Work only in the existing `codex/qwen38-promotion` worktree.
- Preserve and exclude from commits the pre-existing dirty paths
  `docs/submission-ledger.json`, `offkaggle/results/`, and
  `taaf_harness_artifacts/`.
- Use strict TDD: add one failing behavioral test, observe the expected failure,
  implement the minimum behavior, and rerun green.
- No GPU call, Modal mutation, Kaggle submission, upload, kernel publication,
  Git push, merge, deployment, or protected-panel opening is authorized.
- Do not change scoring mathematics. Independent rescoring and simulator replay
  already validated it.
- A structurally valid development result is not `promotion_ready` until the
  statistical, runtime, and finalist-replay gates also pass.
- Legacy Qwen screen artifacts lack the new provenance fields and therefore
  remain diagnostic only; there is no compatibility exemption.

---

### Task 1: Immutable Run Provenance, Atomic State, and Fail-Closed Contract

**Files:**
- Create: `offkaggle/qwen38_result_contract.py`
- Create: `offkaggle/test_qwen38_result_contract.py`
- Modify: `offkaggle/qwen38_screen.py`
- Modify: `offkaggle/test_qwen38_screen.py`

**Interfaces:**
- `ArmExpectation` contains experimental arm, runner arm, block/run IDs,
  ordered full source IDs, exact clone map, geometry, model/config, mandatory
  hashes, expected roots, and non-overlap/endpoint policy.
- `BlockExpectation` contains block ID, purpose (`quality` or `queue_stress`),
  creation time, block/arm roots, and all arm expectations.
- `canonical_contract_sha256(expectation) -> str` hashes canonical JSON supplied
  by the external manifest.
- `validate_arm_result(...) -> list[str]` and
  `validate_block_results(...) -> list[str]` return all violations.
- Production `summarize_block` requires a `BlockExpectation` and explicit
  result paths. A private metric helper may summarize synthetic rows but cannot
  emit `valid` or `promotion_ready`.

- [x] **Step 1: Write RED tests for immutable IDs and missing/non-finite scores**

  Require copied stale results, missing/changed block or run ID, result time
  before manifest creation, missing/`None`/`NaN`/infinite/out-of-range scores,
  wrong schema/stage, and non-null errors to fail.

- [x] **Step 2: Run the new module and verify RED**

  ```bash
  /Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib offkaggle/test_qwen38_result_contract.py
  ```

- [x] **Step 3: Implement manifest dataclasses, canonical hashing, and base validation**

  Booleans never count as integers. Require `0 <= score <= 100`, nonnegative
  finite wall time, `levels_completed <= levels_total`, literal
  `apl_sum_matches_history is True`, nonnegative APL, exact APL length, and
  exact action accounting. Reject crashed/cancelled rows unless the manifest
  explicitly allows deadline cancellation for a non-promotion stress block.

- [x] **Step 4: Verify GREEN, then add RED tests for clone/source reconciliation**

  Require exact full source IDs and clone map, unique clone IDs, expected source
  multiplicities, and `rows_by_source` independently derived from rows.

- [x] **Step 5: Implement reconciliation and verify GREEN**

- [x] **Step 6: Add RED tests for block-level isolation and quarantine**

  Reject shared resolved roots, symlink/samefile/inode aliases, overlapping
  quality-arm intervals, wrong purpose/endpoint policy, and `INVALID.md` in the
  result directory, arm ancestry through arm root, or block root—never above
  block root.

- [x] **Step 7: Implement block validation and verify GREEN**

- [x] **Step 8: Add RED tests for atomic lifecycle**

  A newly created block must expose only matching-ID `running/incomplete` state.
  Interruption must never leave consumable stale success. Final summary writes
  by temporary-file replacement and is consumable only as
  `status=complete_valid` with the same block ID.

- [x] **Step 9: Implement lifecycle and integrate mandatory validation**

  Remove the optional-spec production path. Real CLI summarization loads the
  immutable manifest and result paths; invalid metrics are not calculated.

- [x] **Step 10: Reproduce historical defect classes**

  Synthetic copies of a valid fixture with missing score, duplicate row, wrong
  model, wrong upscale, or copied run IDs must all fail. A temporary r3-shaped
  block-root `INVALID.md` must quarantine the block without reading large raw
  results.

- [x] **Step 11: Run Task 1 tests and commit only Task 1 files**

  ```bash
  /Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib \
    offkaggle/test_qwen38_result_contract.py offkaggle/test_qwen38_screen.py
  ```

### Task 2: Effective Serving, Request, Environment, and Artifact Identity

**Files:**
- Modify: `submission/_ab_patch_closure/pc_driver.py`
- Modify: `offkaggle/run_wave.py`
- Modify: `offkaggle/qwen38_screen.py`
- Extend: `offkaggle/test_qwen38_result_contract.py`
- Extend: `offkaggle/test_qwen38_screen.py`

**Interfaces:**
- Results echo block/run/experimental-arm IDs, contract hash, monotonic and UTC
  start/end times.
- `identity.config`, `identity.serving`, `identity.request_sample`,
  `identity.runtime`, `identity.code`, and `identity.environment` contain the
  fields mandated by the spec.
- `environment_manifest_sha256(root) -> str` canonically hashes full game IDs,
  relevant environment/metadata/baseline files, and toolkit revision.
- Each effective session artifact directory contains and re-reads a unique run
  nonce.

- [x] **Step 1: Write RED tests for missing effective identity**

  Assert literal effective module constants, actual request seed/payload,
  encoded image dimensions/token accounting, serving/runtime flags, code and
  environment digests, scorecard-cleanup mode, and post-construction paths.

- [x] **Step 2: Implement the smallest live-called identity helpers and verify GREEN**

  Values come from effective module/runtime objects and one sanitized request
  sample, not merely `os.environ` or intended CLI arguments. Never serialize
  bearer tokens or endpoint secrets.

- [x] **Step 3: Write RED tests for the exact r3 path-replacement failure**

  Simulate an outer solver with the intended path and an inner wave/played
  solver with `None`, outside, symlinked, or shared paths. Require failure.

- [x] **Step 4: Record post-construction/post-run roots, session paths, and nonce; verify GREEN**

- [x] **Step 5: Write RED tests for manifest/result identity drift**

  Mutate effective sampling, parser/template, environment bytes, toolkit
  revision, model/quantization, timeout/retry, context/output settings, or code
  digest after command construction; validation must fail.

- [x] **Step 6: Wire immutable manifest expectations to results and verify GREEN**

- [x] **Step 7: Run focused tests and commit Task 2**

  ```bash
  /Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib \
    offkaggle/test_qwen38_result_contract.py offkaggle/test_qwen38_screen.py \
    submission/_ab_patch_closure/test_true_score.py
  ```

### Task 3: Blinded Panels and Exact-Score Decision Rule

**Files:**
- Create: `offkaggle/evaluation_panels.py`
- Create: `offkaggle/test_evaluation_panels.py`
- Create: `offkaggle/paired_decision.py`
- Create: `offkaggle/test_paired_decision.py`
- Create: `docs/evaluation/qwen38-panel-exposure-ledger.json`

**Interfaces:**
- An immutable split manifest groups ARC-Interactive environments by family,
  pins content hashes, separates development and one-use final folds, and pins
  the protected 18-game official validation without exposing final identities
  to ordinary development output.
- The access ledger records aggregate access and permanently retires a fold
  when per-game results are opened.
- `evaluate_blocked_delta(...)` uses game as the inference unit and reports
  exact prescribed-score delta, blocked seed deltas, bootstrap/permutation
  interval, tie tolerance, minimum useful effect, leave-one-game-out stability,
  maximum single-game share, breadth/depth, and normalized reliability rates.

- [x] **Step 1: Audit current panel files and write RED split/blinding tests**

  Require no family in both ARC-Interactive folds, stable hashes, one-use final
  access, aggregate-only intermediate output, and retirement after unblinding.

- [x] **Step 2: Implement immutable split/access behavior and verify GREEN**

  If 13 games are too few for useful family-separated development and final
  folds, report `insufficient_panel` and keep the final fold unopened; do not
  weaken grouping.

- [x] **Step 3: Write RED statistical tests with hand-derived paired fixtures**

  Cover exact-score wins/losses/ties, candidate effect floor, interval sign,
  one-game concentration, leave-one-out reversal, reliability rates per 100
  opportunities, and ARC-Interactive noninferiority rather than positive veto.

- [x] **Step 4: Implement deterministic resampling with explicit seed and verify GREEN**

- [x] **Step 5: Encode blocked-replication semantics**

  Per-request deterministic seeds may be called paired. Otherwise require fresh
  server restarts and randomized/ABBA order and label inference blocked, not
  paired.

- [x] **Step 6: Add a leaderboard-transfer report interface**

  Consume historical submitted variants, control/candidate metrics, 110-game
  coverage, and current leader score. Emit calibrated uplift uncertainty and
  leader-plus-margin probability; never fabricate calibration when history is
  insufficient.

- [x] **Step 7: Run focused tests and commit Task 3**

### Task 4: Monotonic Deadline Policy and Gateway Cleanup Parity

**Files:**
- Create: `offkaggle/deadline_policy.py`
- Create: `offkaggle/test_deadline_policy.py`
- Create: `offkaggle/test_scorecard_cleanup_parity.py`
- Modify only the local runner seam in: `offkaggle/run_wave.py`

**Interfaces:**
- `DeadlineBudget` uses monotonic time, setup/finalization reserve, request/tool
  reserve, and cancellation grace.
- It computes remaining time, refuses new cycles without reserve, caps request
  timeout, records cancellation, and reports 110-game launch/completion/starved
  coverage.
- The local parity test starts the real cleanup loop or invokes its real cleanup
  primitive against a backdated scorecard.

- [x] **Step 1: Write RED fake-clock tests for cycle admission and timeout capping**

- [x] **Step 2: Implement the pure deadline budget and verify GREEN**

- [x] **Step 3: Write RED tests for 110-game fair initial launch and starvation accounting**

- [x] **Step 4: Add local-runner instrumentation without changing the Kaggle notebook; verify GREEN**

  This stage measures candidate policy. It does not silently promote a deadline
  behavior change into the scored notebook.

- [x] **Step 5: Write and run the real scorecard cleanup parity test**

  Backdate activity, invoke the toolkit cleanup path, and prove stale closure is
  observable locally. Record toolkit version/hash.

- [x] **Step 6: Run focused tests and commit Task 4**

### Task 5: Deterministic Runtime Geometry and Telemetry Contract

**Files:**
- Create: `offkaggle/runtime_geometry.py`
- Create: `offkaggle/test_runtime_geometry.py`

**Interfaces:**
- `JobDuration(name, seconds, arm=None)` and
  `schedule_fifo(jobs, concurrency, deadline_s, reserve_s=0)` report harness-slot
  launch/completion, wave, makespan, and deadline risk.
- Request telemetry distinguishes queue latency, model service/generation time,
  and end-to-end game duration when timestamped traces exist; missing components
  are reported as unknown, never inferred.

- [x] **Step 1: Write RED literal tests for one-wave seven and four-wave 110 geometry**

  Seven equal 3,600-second jobs at concurrency seven finish at 3,600. One
  hundred ten equal 7,920-second jobs at concurrency 28 form four waves; the
  final 26 finish at 31,680 before reserve.

- [x] **Step 2: Implement heterogeneous FIFO scheduling and verify GREEN**

- [x] **Step 3: Add RED tests for deadline/reserve sensitivity and unknown telemetry**

  Reserve is an explicit labeled scenario. Slot delay is not called endpoint
  wait. P90/P95 scenarios and slowdown margins use supplied observations.

- [x] **Step 4: Implement sensitivity and telemetry reports; verify GREEN**

- [x] **Step 5: Run a read-only historical report**

  Use available b1/b2 arm durations separately; do not mislabel the two-arm b2
  root as a four-arm stress block. The output remains untracked.

- [x] **Step 6: Run focused tests and commit Task 5**

### Task 6: Cryptographically Bound Finalist Replay Attestation

**Files:**
- Create: `offkaggle/replay_attestation.py`
- Create: `offkaggle/test_replay_attestation.py`
- Modify: `offkaggle/qwen38_screen.py`

**Interfaces:**
- `ReplayFacts` binds block/run/experimental-arm IDs, exact result and benchmark
  hashes, canonical action-history hash, clone/full-source identity, environment
  digest, toolkit and replay-code revisions, levels/APL/action count, fresh
  scorecard score/provenance, and replay timestamp.
- `compare_replay` and `validate_replay_set` report all mismatches.
- Promotion mode requires complete attestation; development mode reports
  `replay_status=not_run` and can never say promotion-ready.

- [x] **Step 1: Write RED unit tests for identity, hash, score, depth, APL, count, duplicate, and completeness failures**

- [x] **Step 2: Implement pure comparison and replay-set validation; verify GREEN**

- [x] **Step 3: Write a RED non-circularity test**

  Monkeypatch the driver score helper to a wrong value and prove replay output
  is unchanged. The adapter may not import the driver scorer.

- [x] **Step 4: Implement the read-only fresh-simulator adapter**

  Resolve exact environment bytes, replay the canonical ordered action history,
  close a new `CompetitionArcadeServer` scorecard, and retain compact scorecard
  provenance. Missing/undecodable histories produce incomplete attestation.

- [x] **Step 5: Verify three previously audited r4 histories**

  Reproduce the attested `ar25`, `vc33`, and `ft09` levels/APL and scores, while
  clearly labeling these historical runs diagnostic because they lack new run
  provenance.

- [x] **Step 6: Integrate replay status and verify GREEN**

- [x] **Step 7: Run focused tests and commit Task 6**

### Task 7: Independent Audit and Stage 1 Entry Handoff

**Files:**
- Create: `docs/test-artifacts-2026-08-16/STAGE0-EVALUATION-FIDELITY.md`
- Update: plan checkboxes and the SDD ledger only after evidence exists.

- [ ] **Step 1: Run all focused tests and compile checks in clean subprocesses**

- [ ] **Step 2: Run defect fixtures, atomic interruption, block-isolation, blinded-panel, deadline, geometry, and replay demonstrations**

- [ ] **Step 3: Dispatch an independent artifact/provenance adversary**

  Search for copied, stale, symlinked, shared-root, wrong-model, wrong-request,
  unquarantined, and stale-summary paths to `complete_valid`.

- [ ] **Step 4: Dispatch an independent methodology/runtime adversary**

  Audit one-use blinding, exact-score inference, concentration, calibration
  honesty, deadline enforcement, telemetry labels, gateway parity, and replay
  non-circularity.

- [ ] **Step 5: Fix accepted findings with fresh RED/GREEN cycles**

- [ ] **Step 6: Write the evidence handoff**

  Include commands, counts, defect outcomes, known limits, unavailable measured
  saturation evidence, broad-suite baseline failures, and the exact Stage 1
  entry gate. Do not claim Kaggle readiness without GPU saturation telemetry and
  a one-use finalist evaluation.

- [ ] **Step 7: Run final verification and commit the audit**
