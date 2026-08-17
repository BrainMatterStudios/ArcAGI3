# Qwen3.8 Stage 1 Typed State and Indexed Evidence Plan

> **Execution:** implement task-by-task with test-driven development and an
> independent review after each harness boundary. Stage 0 remains the authority
> for artifact validity. No protected panel, Kaggle submission, or GPU run is
> authorized before the corresponding gate below passes.

**Goal:** Give Qwen3.8 a bounded, grounded working memory and efficient access
to older game evidence, while proving that the memory changes later executed
decisions rather than merely producing well-formed ritual output.

**Base:** `dfd4cb9` on `codex/qwen38-promotion`.

**Approved design:**
`docs/superpowers/specs/2026-08-16-qwen38-epistemic-agent-program-design.md`.

## Frozen architecture

Stage 1 is an opt-in patch over the scored reference harness. The unchanged
Qwen3.8 control never imports the patch. The candidate adds three isolated
components:

1. a pure typed-state contract and revisioned delta ledger;
2. a host-owned evidence store with stable frame/transition indices and bounded
   sandbox queries; and
3. a harness adapter that exposes optional `state_update`, retains exactly one
   active grid image, records raw reliability counters, and binds the changed
   schema/code/artifacts into Stage 0 provenance.

The model submits a delta, not a repeated full snapshot:

```text
state_update:
  schema_version: 1
  base_revision: integer
  observed_through_transition: integer
  operations: [add | amend | retract]
  used_item_ids: [prior item IDs]
  planned_action_prefix: [normalized actions]
  predicted_effect: bounded string
```

Each add/amend operation has an exact bounded shape with `item_id`,
`item_kind`, `scope`, `statement`, `evidence_indices`, and optional controlled
fact fields (`subject_role`, `relation`, `condition`). `item_kind` is one of:
`confirmed_rule`, `hypothesis`, `goal`, `subgoal`, `recent_effect`,
`contradiction`, `failed_plan`, or `level_geometry`. The ledger enforces at
most three active hypotheses, one goal, one subgoal, bounded per-kind counts,
no unknown keys, exact built-in JSON scalar types, finite values, revision
matching, local evidence ownership, and no forward evidence.

Confirmed-rule evidence counts are derived from unique settled transition
indices; the model never supplies counts. Level-local items are removed after
a level transition or reset. Reusable game rules remain unless explicitly
contradicted or retracted. New sessions begin empty.

## Frozen usefulness metric

An `eligible_decision_turn` is a nonterminal analyzer invocation in which at
least one real action executes. The last valid update accepted before that
turn's first action is its submitted update.

A turn receives usefulness credit only when:

- it validly reuses an active item created in an earlier turn through the
  indexed-state API, and its declared action prefix matches the executed
  prefix; or
- it creates, amends, or retracts a grounded item that receives the first form
  of credit in a later turn. This second credit is assigned retrospectively.

Copies, reordered copies, re-ID'd duplicates, empty deltas, same-turn
self-citation, stale revisions, future/cross-session evidence, use after
retraction, irrelevant citations, action mismatches, contradictions without
explicit supersession, and never-reused facts receive no credit.

Local mechanism gate:

- useful adoption at least 80% overall;
- at least 70% in each game with ten or more eligible turns;
- no game has zero useful turns after its first three eligible turns;
- zero candidate malformed calls when control has zero;
- the one-sided 95% Newcombe upper bound for candidate-minus-control raw
  missing-call rate is at most `+0.01`; report the zero-margin estimate and
  interval as a stricter diagnostic, and report an actual
  `+ceil(candidate_requests / 100)` candidate-missing perturbation separately
  as a stress result rather than substituting it for the pass gate; and
- actionless turns, invalid Python, unknown tools, markup recovery, schema
  rejection, request errors, and context retries reported separately.

## Task 1: Pure typed-state contract and ledger

**Files:**

- Create `submission/_qwen38_stage1/typed_state.py`
- Create `submission/_qwen38_stage1/test_typed_state.py`

- [x] Write RED tests for exact schema bounds, bool-as-int, NaN/infinity,
  unknown keys, excessive strings/items/depth, a fourth hypothesis, and
  non-object arguments.
- [x] Write RED tests for add/amend/retract, canonical duplicate detection,
  stale revisions, foreign/future evidence, supersession, and atomic rollback.
- [x] Write RED tests for session isolation and level-local clearing while
  reusable rules survive.
- [x] Implement immutable records, total validation, canonicalization, and the
  revisioned ledger.
- [x] Run the focused tests and an adversarial recursive mutation pass.
- [x] Commit only Task 1 files.

## Task 2: Usefulness and reliability evaluator

**Files:**

- Create `offkaggle/stage1_adoption.py`
- Create `offkaggle/test_stage1_adoption.py`

- [x] Write RED event-ledger tests for eligible turns, raw response counts,
  missing/retried calls, invalid Python, unknown tools, and schema rejection.
- [x] Write RED anti-gaming tests for copies, reorderings, re-ID, same-turn use,
  never-reused facts, action mismatch, use-after-retract, and irrelevant reuse.
- [x] Implement retrospective usefulness projection and per-game gates.
- [x] Add deterministic one-sided reliability intervals and the +1/100
  sensitivity report.
- [x] Property-test event ordering and malformed event trees; commit Task 2.

## Task 3: Durable indexed evidence store

**Files:**

- Create `submission/_qwen38_stage1/evidence_store.py`
- Create `submission/_qwen38_stage1/test_evidence_store.py`

- [x] Write RED tests for frame 0, monotonic per-action transitions, RESET,
  batches, exact frame deduplication, atomic revisions, and durable reopening.
- [x] Implement content-addressed exact grids using dimension-bound packed
  bytes and compressed frame blobs plus append-only transition metadata.
- [x] Persist authoritative per-action data captured at
  `_HarnessGameSession._execute_action`: action/data, frame indices and hashes,
  levels, score, reward, board change, valid actions, terminal flags, and batch
  position.
- [x] Implement bounded queries for exact repeated states, prior actions,
  score/level change, ineffective loops, contradictions, and raw frames.
  Avatar/inventory/same-role queries must return `unavailable` or `ambiguous`
  until a typed role binding exists; heuristics may never become facts.
- [x] Prove malformed/out-of-range/oversized queries fail closed and a 10,000-
  transition synthetic run keeps resident metadata and initial payload bounded.
- [x] Commit Task 3.

## Task 4: Optional `state_update` harness adapter

**Files:**

- Create `submission/_qwen38_stage1/stage1_patch.py`
- Create `submission/_qwen38_stage1/test_stage1_patch.py`

- [x] Write RED tests showing the disabled patch delegates byte-equivalently.
- [x] Add optional `state_update` beside required `code` using a shallow exact
  JSON Schema; host validation remains authoritative.
- [x] Reject malformed/duplicate update-bearing calls without executing code or
  mutating state. Valid state is provisionally applied after code compilation,
  rolled back on a pre-action tool failure, and retained on an action-bearing
  call; level-transition cleanup runs after the action result.
- [x] Replace the prose world-model requirement with the compact derived typed
  state; expose it read-only as `agent_state` in Python.
- [x] Record append-only state/adoption events beside the session artifacts.
- [x] Prove native Qwen tool calls and markup-recovered calls behave identically,
  and that patch-order composition preserves existing tool features.
- [x] Commit Task 4.

## Task 5: Exactly one active image

**Files:**

- Update `submission/_qwen38_stage1/stage1_patch.py`
- Update `submission/_qwen38_stage1/test_stage1_patch.py`

- [x] Write RED two-turn and same-turn retry tests that currently retain old
  images.
- [x] Strip image parts from historical user messages before persistence and
  again immediately before HTTP dispatch, preserving their text and all
  assistant/tool-call pairings.
- [x] Require exactly one image in every image-enabled request and zero in
  image-disabled mode.
- [x] Pass the canonical Stage 0 message validator and context-overflow tests;
  commit Task 5.

## Task 6: Bounded sandbox evidence-query protocol

**Files:**

- Update `submission/_qwen38_stage1/stage1_patch.py`
- Update `submission/_qwen38_stage1/evidence_store.py`
- Update their focused tests

- [ ] Write RED end-to-end tests for `evidence.frame`, `transition`,
  `repeated_states`, `prior_actions`, `changes`, `ineffective_loops`, and
  `contradictions` through the isolated subprocess protocol.
- [ ] Add a child-to-host `evidence_query` message beside `action`, with exact
  request/response schemas, snapshot revisions, hard result limits, and a 256
  KiB response ceiling.
- [ ] Make legacy `history`/`transitions` bounded recent compatibility views;
  never serialize the full historical grid list into a new sandbox call.
- [ ] Keep the initial sandbox payload below 64 KiB independent of run length.
- [ ] Test races, digest collisions with byte comparison, malformed queries,
  and child/host failures; commit Task 6.

## Task 7: Stage 0 provenance and result integration

**Files:**

- Update `offkaggle/run_wave.py`
- Update `submission/_ab_patch_closure/pc_driver.py`
- Update `offkaggle/qwen38_result_contract.py`
- Update focused Stage 0 tests

- [ ] Add an explicit `stage1` runner arm and source digest; never load the
  Stage 1 patch in the control process.
- [ ] Register candidate-specific tool/system prompt hashes and validate the
  effective schema before every request. Remove all hard-coded code-only schema
  assumptions.
- [ ] Bind typed-state/evidence event artifacts, exact image count, adoption
  counters, and query counters into the immutable result and consumer graph.
- [ ] Reject missing, shared, mutable, copied, inconsistent, or post-hoc
  adoption/evidence artifacts.
- [ ] Re-run the complete Stage 0 gate and commit Task 7.

## Task 8: Zero-GPU full-path mechanism gate

**Files:**

- Create `submission/_qwen38_stage1/replay_mock.py`
- Create `submission/_qwen38_stage1/test_replay_mock.py`
- Create `docs/test-artifacts-2026-08-17/STAGE1-ZERO-GPU.md`

- [ ] Run 24 preregistered synthetic four-turn episodes (96 decision
  opportunities) through response parsing, validation, sandbox queries, action
  execution, persistence, next-turn requests, and usefulness projection.
- [ ] Include valid causal reuse, corruption, ritual-copy, contradiction,
  retry, malformed, RESET, level-transition, long-history, and interruption
  episodes.
- [ ] Require the local mechanism/reliability gates and exact artifact
  consumption before any GPU request.
- [ ] Dispatch independent artifact and methodology adversaries; fix accepted
  findings with fresh RED/GREEN cycles.
- [ ] Commit the audit and freeze the GPU experiment manifest.

## Task 9: Efficient GPU G1 mechanism experiment

This task begins only after Task 8 passes and available GPU quota is confirmed.
Use Qwen3.8 only.

- [ ] Run the frozen 24 synthetic episodes against the real Qwen3.8 endpoint.
- [ ] Stop immediately on malformed-call, missing-call, identity, artifact, or
  useful-adoption failure.
- [ ] Do not inspect protected official/final-fold evidence.
- [ ] Run a preregistered 10% contradiction shadow audit. A high nominal useful
  rate without decision sensitivity fails as ritual use.
- [ ] Promote to the gameplay pilot only if every mechanism/reliability gate
  passes.

## Task 10: Development-game A/B and Stage 2 decision

- [ ] Pilot the unchanged Qwen3.8 control versus Stage 1 on the seven development
  games, one preregistered seed, sequential randomized order, and independent
  endpoint restarts.
- [ ] If the pilot passes, confirm with a second seed and reversed ABBA order
  over 14 paired game-seed units.
- [ ] Require mechanism/reliability gates, exact-score noninferiority, breadth,
  and no single-game concentration. Report action efficiency only as a
  diagnostic; unlocking levels is the objective.
- [ ] Independently review the result. Enter Stage 2 only if Stage 1 passes;
  otherwise diagnose and revise on development evidence under a new candidate
  identity.

## Non-negotiable boundaries

- Historical r4 artifacts are diagnostic only and cannot qualify a Stage 1
  candidate.
- No protected official validation or blinded final-fold access occurs during
  Stage 1 development.
- No model swap: Qwen3.8 is fixed.
- No quality comparison uses concurrent arms on one endpoint.
- No GPU saturation, Kaggle readiness, score-uplift, or leaderboard claim is
  made from CPU fixtures or deterministic runtime geometry.
- Kaggle submission, dataset upload, kernel publication, Git push, merge, and
  deployment remain separate user-approved shared-state actions.
