# Qwen3.8 Epistemic Agent Program Design

**Date:** 2026-08-16
**Status:** Approved in chat for staged implementation
**Owner:** Ahmed Mobasher
**Competition:** ARC Prize 2026 — ARC-AGI-3

## Objective

Raise the team's best public score from 1.30 past the current 2.70 leader by
improving the agent's ability to discover, retain, test, and safely exploit game
mechanics. The first deliverable is a trustworthy experiment instrument; the
agent improvements follow only after that instrument rejects malformed or
non-comparable evidence.

This is not a model-swap campaign. The Qwen3.8 submission scored 1.29, while the
team's Qwen3.6 best remains 1.30. Qwen3.8 is therefore the fixed foundation for
the next experiments, not evidence of a live improvement by itself.

## Verified Diagnosis

The local score formula is not the principal defect. An independent rescore
matched 224 of 224 stored rows, and fresh competition-simulator replays of
`ar25`, `vc33`, and `ft09` reproduced the stored levels, actions per level, and
scores exactly.

The experiment instrument does have material external-validity and validation
defects:

- the seven development games are not representative of 110 hidden Kaggle
  games;
- four seven-game arms shared one H100, whereas Kaggle runs one candidate with
  concurrency 28 on a different GPU class;
- all valid local games overran the nominal 3,600-second box because stop checks
  occur between model cycles;
- the existing summary accepts missing scores, duplicate rows, wrong model and
  vision settings, and even a result beside `INVALID.md`;
- the seven-game screen cannot expose four-wave deadline starvation;
- the local server omits the scorecard cleanup loop used by the gateway;
- recent prompts retain five to seven images, consuming materially more context
  than the harness estimator assumes.

The current policy also wastes actions without discovering enough mechanics.
Across the full Qwen3.8 run, 20.49% of actions were masked no-ops, 59.5% of
those were reissued against the prior valid-action set, and 41.58% were
immediate repeats. Removing all such waste cannot by itself reach the leader:
the same completed levels have an estimated ceiling near 3.42 locally. The
program must unlock more levels, not merely polish action efficiency.

## Program Architecture

The work proceeds through four gated stages. Each stage produces one isolated
candidate arm and must beat the unchanged Qwen3.8 control on disjoint evidence.

### Stage 0: Epistemic Test Instrument

Create a fail-closed result contract used by every Qwen3.8 screen. A block is
invalid if any arm has an adjacent `INVALID.md`, failed stage, non-null error,
wrong schema, model, source hash, patch identity, seed, sampling settings,
upscale, geometry, row count, source set, clone identity, non-finite or missing
score, inconsistent actions/APL, or a shared artifact root.

Before launch, write an immutable block manifest with a random block ID,
distinct per-arm run IDs, experimental-arm names, ordered full environment IDs,
exact clone maps, creation time, non-overlapping quality-run policy, and a
canonical hash of each arm contract. Every result and replay attestation must
echo those IDs. The validator recomputes hashes from the external manifest and
requires timestamps to belong to the declared run. A copied old artifact under
a new path is invalid even when its settings are identical.

Validation has no production shortcut. Block summaries require the manifest,
explicit result/arm/block roots, and every arm artifact. Per-arm validation
checks row and identity invariants; block validation checks cross-arm roots,
inodes, timestamps, endpoint policy, and run IDs. Shared endpoints and
overlapping intervals are permitted only for an explicit queue-stress block,
never a model-quality comparison. A new block atomically prewrites
`running/incomplete`; only atomic replacement with the same block ID and
`complete_valid` status can be consumed by promotion automation.

The instrument records realized identity, not just intended command-line
values. At minimum this includes model and served IDs; quantization/dtype;
tokenizer, processor, chat-template and tool-parser hashes; vLLM/runtime
versions and material launch flags; reasoning/thinking mode; temperature,
top-p, top-k and actual request seeds; context/output limits and stop tokens;
retry, cancellation and timeout policy; multimodal upscale, encoded image
dimensions and input/visual token counts; source, evaluator, driver, notebook,
bundle, harness-pickle and replay-code hashes; toolkit revision; canonical
environment manifest hash; effective post-construction and post-run artifact
paths; scorecard cleanup mode; concurrency, per-game budget, and total runtime
envelope. Paths alone never substitute for content digests.

The artifact-root proof is post-construction, not an intended setting. It
records the wave benchmark root, played solver root, and every session's
runtime-state, transcript, viewer, and request-log paths. Each session writes a
unique run nonce. All resolved paths and inodes must remain beneath the arm root
and distinct across arms.

Add deterministic, zero-GPU runtime geometry analysis for:

1. one isolated seven-game arm at concurrency seven;
2. four concurrent seven-game arms sharing an endpoint;
3. 110 games at concurrency 28 under the 32,400-second global envelope.

The analysis must identify number of waves, harness-slot launch and completion
times, deadline overshoot, and games that cannot receive their full nominal
budget. It must not claim to model GPU throughput or endpoint queue time;
observed request durations are inputs and request queue/service time require
separate timestamp telemetry. Reserve values are sensitivity inputs with
documented provenance, not asserted facts.

Stage 0 also adds a monotonic global-deadline policy and a gateway-parity test.
The policy propagates remaining time into request and tool cycles, refuses to
start work without a conservative reserve, cancels timed-out requests, and
reports launch/completion/starvation coverage over 110 jobs. The local test
starts and exercises the scorecard cleanup path. Deterministic scheduling is a
necessary zero-GPU gate; promotion still requires measured concurrency-28
telemetry with P90/P95 latency scenarios and a slowdown margin.

Add a replay attestation interface that compares stored rows with facts
recomputed from fresh simulator histories. Each attestation binds block/run/arm
IDs, result and benchmark hashes, canonical ordered action-history hash, full
source ID, environment digest, toolkit revision, replay code hash, timestamp,
and fresh scorecard provenance. Score must come from a newly closed
`CompetitionArcadeServer` scorecard; importing or calling the driver's score
helper is prohibited. Replay attests local engine parity, not the unobservable
Kaggle gateway version or hidden baselines. Replay evidence is required for a
finalist promotion report, but the pure comparison logic remains unit-testable
without GPU or network access.

### Stage 1: Bounded Typed State and Indexed Evidence

Extend the existing `python` tool schema with an optional `state_update`
object. Do not require the model to emit a separate prose summary. The object is
bounded and typed:

- confirmed rules with evidence counts;
- at most three active hypotheses;
- current goal and subgoal;
- recent action/effect signatures;
- contradictions and failed plans;
- reusable game rules separated from level-local geometry.

Only the newest grid image remains in active conversation history. Older grids
and all raw transitions stay queryable through Python by stable indices. Add
queries for repeated states, prior actions against the same object role,
score/level/inventory/avatar changes, ineffective loops, and contradictions.

The mechanism gate is at least 80% useful `state_update` adoption with no
increase in malformed or missing tool calls. Ritual updates that are empty,
copied, contradictory, or never reused do not count as adoption.

### Stage 2: Decision Controllers, Tested Separately

Build two compact arms on top of the winning Stage 1 arm:

- Policy Superposition keeps no more than three plausible strategies and
  favors safe actions whose outcomes distinguish them.
- Dynamic Value scores candidate actions by information gain, irreversible
  risk, recoverability, goal progress, and horizon.

Do not combine the controllers initially. Each must expose its selections and
predictions so the evaluator can distinguish mechanism adoption from random
score variation.

### Stage 3: Guarded Skill Compiler and Stall Fallback

Before an action, record the predicted observable state signature. After the
action, compare prediction with reality and store mismatches as counterexamples.
Compile a multi-action skill only after at least two exact confirmations.
Execute it only while its preconditions and every intermediate prediction hold;
abort on mismatch, terminal transition, or changed action availability.

When the policy stops producing novel transitions, invoke a bounded
state/action-graph explorer. It searches only untried, recoverable frontiers and
returns control immediately after novelty or progress. Efficiency is secondary
to discovery at this fallback boundary, but repeated states and known no-ops
remain forbidden.

## Evaluation Panels and Blinding

The seven repeatedly used official games are development-only:

`ar25, cd82, sc25, vc33, ft09, dc22, tr87`

The remaining 18 public official games are **protected official validation**,
not a genuine unseen holdout. Stage 0 records an exposure audit because these
games may already have been inspected or represented in model training. They
are used once, after an integrated finalist is frozen; opening per-game results
retires the panel.

The pinned ARC-Interactive environments under
`scratchpad/holdout_arcint/environment_files` are grouped by source/game family
before splitting, preventing near-duplicate families across folds. A
preregistered development fold supports Stages 1–3; a blinded final fold is
one-use distribution-shift evidence. If 13 environments cannot support both
roles with useful power, expand the pinned set before behavioral selection
rather than repeatedly querying the final fold. Intermediate final-fold
evaluations reveal aggregates only; opening per-game results retires that fold.
ARC-Interactive results are relative A/B evidence only and never an absolute
ARC-AGI-3 score.

An immutable split manifest stores environment hashes and an append-only access
ledger. Development agents do not receive final-fold game identities or
per-game traces. The same protected panel is never reused adaptively across
stages.

Every candidate and control run separately against the same serving contract,
with independent server restarts and randomized or ABBA-balanced arm order.
Where per-request deterministic seeding is supported, record it; otherwise the
experiment is blocked replication, not falsely labeled paired sampling.
Shared-GPU concurrent arms are useful only for queue-stress tests, never model
quality comparisons. Development screening uses preregistered seeds; finalists
use new seeds and fresh endpoints.

The primary official-panel metric is paired per-game/per-seed delta in the
exact prescribed score. Game is the inference unit. Before results are opened,
the evaluation freezes a tie tolerance, minimum useful effect, candidate
budget/alpha spending, hierarchical bootstrap or paired-permutation interval,
and noninferiority margins. It reports leave-one-game-out stability, maximum
single-game share, cross-panel sign consistency, newly progressed games and
depth gains. Completed levels, games with progress, human action efficiency,
tokens per action, wall time, repeats/no-ops, malformed tool calls, stalls, and
mechanism adoption are robustness diagnostics.

Reliability comparisons use rates per 100 opportunities with confidence
intervals and preregistered noninferiority margins; exact zero-regression rules
are not used. ARC-Interactive is a robustness/noninferiority panel, not an equal
positive-effect veto against a relevant official improvement.

## Promotion Rule

A behavioral arm is eligible for a Kaggle slot only if all of the following
hold:

- Stage 0 declares every artifact valid and simulator replay attests its scored
  histories;
- the frozen finalist exceeds the preregistered exact-score effect floor on the
  one-use protected official validation, with a positive paired interval and
  leave-one-game-out stability;
- ARC-Interactive satisfies its preregistered robustness/noninferiority margin;
- the result survives blocked seed replication, fresh endpoints, and balanced
  arm order;
- normalized malformed-tool, no-op, repeat and stall rates satisfy their
  noninferiority margins;
- runtime geometry fits the Kaggle global envelope in deterministic sensitivity
  analysis and measured concurrency-28 saturation telemetry;
- exact model, notebook, bundle, environment, and realized configuration hashes
  are pinned.

Every finalist receives a leaderboard-transfer report: local control delta and
ratio, breadth and depth gains, maximum single-game share, cross-panel signs,
110-game completion coverage, historical local-to-live calibration over every
submitted variant, and a predicted live-uplift distribution. A Kaggle slot
requires either meaningful probability of exceeding the contemporaneous leader
plus a safety margin, or unusually high preregistered information value. A tiny
positive local effect is not enough merely because it is statistically clean.

The next Kaggle submission remains an explicit user-approved action. Local
implementation, tests, and experiment preparation do not authorize submission,
dataset upload, kernel publication, Git push, merge, or deployment.

## Killed or Deferred Ideas

- Temperature 1.0 is killed for promotion: it was neutral in one valid block
  and regressed score and depth in the replication.
- Vision upscale 8 is killed: it was consistently harmful and consumes more
  visual context.
- The prior plan queue emitted no plans and compaction succeeded on none of 303
  eligible turns; neither is a foundation for the new agent.
- A full engineered-agent replacement and the EWM 27B gate are killed by their
  local results.
- Fine-tuning, PS+DVM combination, and unguarded long macros are deferred until
  the smaller mechanisms demonstrate adoption and holdout transfer.

## Stop Conditions

Stop a stage and diagnose rather than weakening its gate when evidence is
invalid, an arm cannot be reproduced, a holdout is accidentally exposed during
development, realized identity drifts, runtime cannot fit the Kaggle envelope,
or an apparent gain is concentrated in one game without replicated depth.
