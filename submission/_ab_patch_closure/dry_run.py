#!/usr/bin/env python3
"""GPU-free, production-shaped patch-closure result dry run.

This creates the same result envelope written by the generated commit kernels,
but drives deterministic local fake sessions.  It is deliberately neutral:
both arms complete the same levels, so the frozen classifier must return a
valid ``NO_GO`` rather than a fabricated positive result.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from build_patch_closure import build_arm, notebook_contract
from classify import classify_result
from patch_closure_config import (
    EXPECTED_CLONE_SOURCE_MAP,
    EXPECTED_CLONE_VERSIONED_SOURCE_MAP,
)
from patch_closure_diagnostics import (
    AnimationQueryObserver,
    ScorecardCloseObserver,
    build_scorecard_safety_evidence,
    install_scorecard_close_observer,
)
from patch_closure_runtime import synthetic_runtime_snapshot


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _canonical_contract(arm: str) -> dict[str, Any]:
    """Read the result contract from the same generated notebook as a commit."""
    with tempfile.TemporaryDirectory(prefix="patch-closure-dry-contract-") as output_root:
        return notebook_contract(build_arm(arm, output_root=Path(output_root)))


def _rows(clones: int) -> list[dict[str, Any]]:
    """Return the full clone geometry with every classifier source represented."""
    if clones != len(EXPECTED_CLONE_SOURCE_MAP):
        raise ValueError(f"dry run requires exactly {len(EXPECTED_CLONE_SOURCE_MAP)} clones")
    return [
        {
            "clone_id": clone_id,
            "source_game": source,
            "source_game_versioned": EXPECTED_CLONE_VERSIONED_SOURCE_MAP[clone_id],
            "levels_completed": 1,
            "levels_total": 1,
            "actions_per_level": [2],
            "actions_total": 2,
            "state": "gave_up",
            "wallclock_s": 1.0,
            "gen_tokens": 30,
            "tool_calls": 1,
        }
        for clone_id, source in EXPECTED_CLONE_SOURCE_MAP.items()
    ]


def _behavior(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the real ``behav_probe.report`` shape with deterministic counters."""
    per_game: dict[str, dict[str, Any]] = {}
    for row in rows:
        source = str(row["source_game"])
        game = per_game.setdefault(
            source,
            {
                "actions": 0,
                "noop_raw": 0.0,
                "noop_masked": 0.0,
                "dead_reissue_of_actions": 0.0,
                "dead_reissue_of_opportunities": 0.0,
                "immediate_repeat": 0.0,
                "distinct_states_per_action": 1.0,
            },
        )
        game["actions"] += int(row["actions_total"])

    actions = sum(int(row["actions_total"]) for row in rows)
    turns = len(rows)
    return {
        "unresolved_games": 0,
        "n_games": len(per_game),
        "corpus": {
            "actions": actions,
            "turns": turns,
            "actions_per_turn": round(actions / max(turns, 1), 4),
            "noop_raw": 0.0,
            "noop_masked": 0.0,
            "dead_reissue_of_actions": 0.0,
            "dead_reissue_of_opportunities": 0.0,
            "immediate_repeat": 0.0,
            "key_repeat": 0.0,
            "click_repeat": 0.0,
            "distinct_states_per_action": 1.0,
            "distinct_states_per_turn": round(actions / max(turns, 1), 4),
            "productive_actions_per_turn": round(actions / max(turns, 1), 4),
        },
        "per_game": per_game,
    }


def _scorecard_evidence(rows: list[dict[str, Any]], stall_seconds: int) -> dict[str, Any]:
    """Exercise the local terminal/heartbeat/close evidence collector for one run."""
    observer = ScorecardCloseObserver()

    class FakeScorecard:
        def __init__(self) -> None:
            self.active_runs = len(rows)
            self.closed = False

        def finish_run(self) -> None:
            self.active_runs -= 1
            if self.active_runs == 0:
                self.closed = True

    install_scorecard_close_observer(FakeScorecard, observer)
    scorecard = FakeScorecard()
    for _ in rows:
        scorecard.finish_run()

    watchdog_states = {
        row["clone_id"]: {
            "progress": (2, 0),
            "resets_done": 0,
            "killed": None,
        }
        for row in rows
    }
    return build_scorecard_safety_evidence(
        rows,
        watchdog_states,
        observer,
        benchmark_exception=None,
        benchmark_completed=True,
        configured_stall_seconds=stall_seconds,
    )


def _animation_evidence(enabled: bool) -> dict[str, int]:
    """Exercise animation capture only for an arm whose treatment enables it."""
    observer = AnimationQueryObserver()
    if enabled:
        frames = [{"grid": [[0]]}, {"grid": [[1]]}]
        observer.record_capture("k000", frames)
        observer.observe_sandbox(
            "k000",
            "result = len(last_animation)",
            {"last_animation": frames},
            frames,
            frames,
        )
    return observer.snapshot()


def dry_run_arm(arm: str, output_dir: Path) -> dict[str, Any]:
    """Write and return one deterministic result with the GPU result schema."""
    contract = _canonical_contract(arm)
    rows = _rows(int(contract["geometry"]["clones"]))
    result = {
        **contract,
        "artifact_kind": "result",
        "status_schema_version": 1,
        "identity": dict(contract["identity"]),
        "source_game_versions": dict(EXPECTED_CLONE_VERSIONED_SOURCE_MAP),
        "runtime_snapshot": synthetic_runtime_snapshot(arm),
        "rows": rows,
        "behavior": _behavior(rows),
        "patch_diagnostics": {
            "animation": _animation_evidence(
                contract["arm_env"]["TAAF_ANIMATION"] == "1"
            ),
            "graph": {
                "vetoes_issued": 0,
                "vetoes_capped": 0,
                "grinder_engagements": int(arm == "candidate"),
                "grinder_age_triggers": int(arm == "candidate"),
                "grinder_actions": 0,
                "levels_unlocked_by_grinder": 0,
                "narrations_injected": 0,
            },
            "scorecard": _scorecard_evidence(
                rows, int(contract["arm_env"]["TAAF_WATCHDOG_STALL_S"])
            ),
            "compact": {},
            "antifreeze": {},
            "apply_results": ["dry-run deterministic fake sessions"],
        },
        "stage": "completed",
        "completed": True,
        "error": None,
        "elapsed_s": 28.0,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / contract["result_path"]).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


def main() -> int:
    output_root = Path(
        os.environ.get(
            "PATCH_CLOSURE_DRY_RUN_DIR",
            str(REPO / "scratchpad/patch_closure_dry_run"),
        )
    )
    base = dry_run_arm("base", output_root / "base")
    candidate = dry_run_arm("candidate", output_root / "candidate")
    decision = classify_result(base, candidate)
    print(f"wrote {output_root / 'base' / base['result_path']}")
    print(f"wrote {output_root / 'candidate' / candidate['result_path']}")
    print(f"state={decision['state']}")
    return 0 if decision["state"] == "NO_GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
