# SAGE reassessment - 2026-06-16

## Why this exists

The earlier review treated SAGE as lower expected value because recent project history showed
graph-only changes plateauing or regressing. That was a judgment, not a measurement. This note
records a direct observe-only test of SAGE's core proposed mechanism.

## External evidence checked

- The graph-exploration paper supports the current `SalienceExplorer` family: connected-component
  segmentation, status/HUD masking, salience-tiered click targets, state hashing, and shortest-path
  frontier exploration.
- ARC Prize's preview recap reports the winning StochasticGoose agent used a CNN action-learning
  model to predict frame-changing actions; it outscored pure graph/rules agents in the preview.
- StochasticGoose's public repo describes the same core recipe: 16-channel one-hot frame input,
  action and coordinate heads, hash-deduped experience buffer, and per-level reset.
- Recent executable-world-model papers report stronger public-set results than pure graph
  exploration, but those approaches rely on coding-agent/world-model loops that may not be
  directly Kaggle-eligible without careful offline packaging.

## SAGE hypothesis tested

SAGE's narrow core claim is:

> After a bounce-to-root reset, if the graph already contains a path from the root to a
> reward-bearing edge, replaying that path could regain progress instead of re-exploring.

I added default-off telemetry to `SalienceExplorer`:

- `ARCAGI3_SAGE=observe` enables counting only.
- The policy does not change actions.
- A `sage_opp` increments only when the agent has just reset to root and a bounded BFS can find
  an observed path to a reward-bearing edge.
- `scripts/ab_salience.py` now prints `sage_opp`.

## Measurement

Command:

```bash
ARCAGI3_SAGE=observe BORDER=2 PYTHONPATH=src uv run python scripts/ab_salience.py salience 30000 tr87 ar25 wa30 sb26
```

Results:

| game | levels | states | sage_opp |
|---|---:|---:|---:|
| wa30-ee6fef47 | 0/9 | 14239 | 0 |
| sb26-7fbdac44 | 0/8 | 14789 | 0 |
| ar25-0c556536 | 2/8 | 16969 | 0 |
| tr87-cd924810 | 1/6 | 19540 | 0 |

Local behavior-preservation checks:

```bash
PYTHONPATH=src uv run pytest tests/test_perception.py tests/test_submission.py -q
ARCAGI3_SAGE=observe PYTHONPATH=src uv run python -m arcagi3.runner --agent salience --budget 16000 --games-dir src/arcagi3/games --quiet
```

Results:

- `11 passed`
- local salience still `27/27`, `8/8`, identical action totals to v6 local gate

## Conclusion

This does not disprove every possible SAGE-like graph improvement. It does falsify the specific
post-reset reward-replay trigger on the named target set in this run: the mechanism had zero
activation opportunities at 30k actions.

Therefore SAGE should not be activated yet. If kept, the next SAGE work should be diagnostic, not
behavioral: broaden telemetry to distinguish no-reward-memory, no-reset, unreachable-reward-edge,
and stale-level reward-edge cases. The main winning track should prioritize learned exploration /
world-modeling while preserving the banked v6 floor.

## Immediate follow-up

- Keep `ARCAGI3_SAGE=observe` for future full 25-game sweeps.
- Use `border_mask=2` as the default A/B baseline; `scripts/ab_salience.py` now does this.
- Next algorithmic experiment should be Phase A' / model-as-primary action-effect learning, gated
  against v6 with strict no-regression rules.
