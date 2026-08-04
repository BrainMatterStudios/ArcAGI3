#!/usr/bin/env python3
"""GPU-free, production-shaped patch-closure result dry run.

This creates the same result envelope written by the generated commit kernels,
but drives deterministic local fake sessions.  It is deliberately neutral:
both arms complete the same levels, so the frozen classifier must return a
valid ``NO_GO`` rather than a fabricated positive result.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from classify import THRESHOLDS, classify_result
from patch_closure_config import ARM_ENV
from patch_closure_diagnostics import (
    AnimationQueryObserver,
    ScorecardCloseObserver,
    build_scorecard_safety_evidence,
    install_scorecard_close_observer,
)


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE_BASE = REPO / "submission/_rig/base/rig-base.ipynb"
PATCHES = REPO / "submission/_duck_patched/duck_patches.py"
RESULT_NAME = "patch_closure_result.json"
GEOMETRY = {"clones": 28, "per_game_s": 7920, "concurrency": 28}
HYPOTHESIS = "patch-closure-2026-08-04"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows() -> list[dict[str, Any]]:
    """Return the full clone geometry with every classifier source represented."""
    sources = (
        *THRESHOLDS.target_games,
        *THRESHOLDS.protected_games,
        THRESHOLDS.excluded_level_game,
    )
    return [
        {
            "clone_id": f"k{index:03d}",
            "source_game": sources[index % len(sources)],
            "levels_completed": 1,
            "levels_total": 1,
            "actions_per_level": [2],
            "actions_total": 2,
            "state": "gave_up",
            "wallclock_s": 1.0,
            "gen_tokens": 30,
            "tool_calls": 1,
        }
        for index in range(GEOMETRY["clones"])
    ]


def _scorecard_evidence(rows: list[dict[str, Any]], stall_seconds: int) -> dict[str, Any]:
    """Exercise the local terminal/heartbeat/close evidence collector for one run."""
    observer = ScorecardCloseObserver()

    class FakeScorecard:
        def __init__(self) -> None:
            self.active_runs = GEOMETRY["clones"]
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


def _animation_evidence() -> dict[str, int]:
    """Capture and query one multi-frame animation through the real observer."""
    observer = AnimationQueryObserver()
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
    if arm not in ARM_ENV:
        raise ValueError(f"unknown patch-closure arm: {arm!r}")

    source_hash = _sha256(SOURCE_BASE)
    patch_hash = _sha256(PATCHES)
    rows = _rows()
    result = {
        "schema_version": 1,
        "hypothesis": HYPOTHESIS,
        "arm": arm,
        "arm_env": dict(ARM_ENV[arm]),
        "source_base_sha256": source_hash,
        "patch_sha256": patch_hash,
        "geometry": dict(GEOMETRY),
        "identity": {
            "source_base_sha256": source_hash,
            "patch_sha256": patch_hash,
        },
        "result_path": RESULT_NAME,
        "rows": rows,
        "behavior": {
            "tool_counters": {"python": len(rows), "action": len(rows)},
            "token_counters": {
                "prompt_tokens": 1200 * len(rows),
                "completion_tokens": 30 * len(rows),
                "generated_tokens": 30 * len(rows),
            },
        },
        "patch_diagnostics": {
            "animation": _animation_evidence(),
            "graph": {"grinder_age_triggers": int(arm == "candidate")},
            "scorecard": _scorecard_evidence(
                rows, int(ARM_ENV[arm]["TAAF_WATCHDOG_STALL_S"])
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
    (output_dir / RESULT_NAME).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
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
    print(f"wrote {output_root / 'base' / RESULT_NAME}")
    print(f"wrote {output_root / 'candidate' / RESULT_NAME}")
    print(f"state={decision['state']}")
    return 0 if decision["state"] == "NO_GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
