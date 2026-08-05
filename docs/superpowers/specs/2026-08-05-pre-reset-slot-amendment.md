# Pre-reset frozen-kernel slot amendment

**Approved:** 2026-08-05 by Ahmed

## Decision

Until the personal Kaggle GPU quota resets on Saturday 2026-08-08, use each
otherwise-idle daily competition submission on an already-published, COMPLETE GPU
kernel version. Do not push a new kernel merely to support this programme: a push
would require GPU batch execution and is currently blocked by the weekly quota.

This is a temporary amendment to the submission-slot doctrine in
`2026-08-04-dual-track-capability-campaign-design.md`. It does not promote public
leaderboard scores into the primary selection instrument. A single public score is
only a catastrophe or large-effect screen against the historical identical-byte base
band of 0.69--1.27.

## Frozen arms

| Arm | Remote identity | Local code-cell SHA-256 | Purpose |
|---|---|---|---|
| retune | `arc-agi-3-duck-retune` v1 | `86f56b37d4978a5e42bb220c525b912c6340be2c1658114a855018f7fc0e3096` | Test KV reservation 65536->40960 plus adaptive raise-only runtime without model-facing patches |
| variance | `arc-agi-3-duck-variance` v1 | `71c25dc27bd9d619d6ec7a765402a4c5b77d64eff69ea6a0d121440b20510c1b` | Screen a sampling-only 0.9/50/0.98 arm for a large effect or rank upside |

Both hashes were computed from freshly pulled current Kaggle notebooks and match the
tracked local notebooks exactly. Both remote kernels reported `COMPLETE`, private,
GPU-enabled, and `NvidiaRtxPro6000`. The sanctioned submission path passed dry-run for
both arms on 2026-08-05.

## Slot policy

1. Thursday 2026-08-06: submit frozen retune v1.
2. Interpret the completed score without moving thresholds:
   - `< 0.69` or `> 1.27`: individually actionable large effect; repeat retune Friday.
   - `0.69 <= score <= 1.27`: inconclusive; submit frozen variance v1 Friday.
   - `ERROR`, `<=3500` bytes, or implausibly fast completion: infrastructure failure;
     investigate and do not interpret as a model/configuration result.
3. Saturday 2026-08-08: the GPU reset ends this amendment. Resume the private
   candidate->base patch-pair gate before selecting another live transfer probe.

The effect-memory v2 kernel remains frozen and unsubmitted, but is not allocated a
slot: retrospective trace work found the prompt already exposes much of the relevant
transition information and `board_changed` has no control-flow consumers, making it a
lower-value one-number experiment than retune or variance.

## Safety

- No kernel push is part of the Thursday or Friday flow.
- Use `scripts/submit_gated.py`; never invoke the raw competition submit command.
- Re-check current version, status and pulled-byte identity immediately before each
  submission.
- Record submission ref, bound `scriptVersionId`, bytes, status and score in both
  submission ledgers after completion.

