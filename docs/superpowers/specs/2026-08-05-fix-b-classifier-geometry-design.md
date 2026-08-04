# Fix B Classifier Envelope and Geometry Design

## Scope

Fix B changes only the patch-closure classifier, its frozen source geometry,
the local dry-run fixture, and their tests. It does not add a setup-status
writer, runtime snapshot validation, or an emitted-run-cell harness. It does
not change `stale_close_count=null` or authorize Kaggle actions.

## Classification phases

The classifier applies three ordered gates to both results:

1. Authenticate the result envelope against the reviewed pair: JSON shape,
   schema, arm, arm environment, geometry, immutable identity, pair/order, and
   a real boolean `completed` marker. Any contamination is `INVALID`, even if
   the same result reports an infrastructure failure.
2. For authenticated envelopes, treat a recorded error, non-success stage,
   `completed=false`, or explicit benchmark exception as `INFRA_FAILURE`.
   Rows and scorecard evidence may be zero, partial, missing, or incomplete.
3. Only when both results have `completed=true`, require complete terminal row
   geometry and scorecard evidence before calculating `GO` or `NO_GO`.

## Frozen geometry and levels

`patch_closure_config.py` owns the sorted tuple of all 25 official source IDs
found in the checked `environment_files`. The exact 28-clone mapping assigns
those IDs modulo the official tuple to ordered clone IDs `k000` through
`k027`; therefore `ar25`, `bp35`, and `cd82` repeat at the final three clones.

Each completed arm must contain exactly 28 rows in clone order, with every
clone mapped to its frozen source. Duplicate, missing, extra, reordered, or
wrong-source rows are invalid, and the two arms' clone/source sequences must
match. `levels_completed` and `levels_total` must each have exact Python/JSON
integer type (excluding booleans), be nonnegative, and satisfy
`levels_completed <= levels_total`.

## Verification

Strict TDD regressions cover realistic zero-row setup, partial-row serve, and
incomplete-scorecard benchmark failures; identity contamination; the prior
12-source attack; clone/source mutations; and malformed, negative, and
overflow level counts. After focused and combined suites pass, the hashed
implementation is committed, a new pair is prepared and committed separately,
and both derived and pinned clean-tree verification are run.
