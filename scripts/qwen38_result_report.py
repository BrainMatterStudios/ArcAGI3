"""Build an objective-aligned comparison for the Qwen3.8 screen."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from submission._ab_patch_closure.true_score import per_game_true_score


def row_mean(result: dict[str, Any]) -> float:
    scores = [float(row["score"]) for row in result.get("rows", []) if row.get("score") is not None]
    if not scores:
        raise ValueError("result carries no scored rows")
    return sum(scores) / len(scores)


def stale_preregistration_warning(result: dict[str, Any]) -> str | None:
    model = str(result.get("identity", {}).get("config", {}).get("model", ""))
    prereg = json.dumps(result.get("pre_registered_reading", {}), sort_keys=True).lower()
    if "qwen3.8" in model.lower() and "qwen3.8" not in prereg and "shipped arm" in prereg:
        return (
            "Artifact inherited pre_registered_reading from a different experiment: "
            "it discusses the shipped arm versus patched/base configuration, not "
            "Qwen3.8 versus Qwen3.6."
        )
    return None


def paired_outcomes(candidate: dict[str, Any], control: dict[str, Any]) -> dict[str, int]:
    candidate_best = per_game_true_score(candidate)
    control_best = per_game_true_score(control)
    if set(candidate_best) != set(control_best):
        missing_candidate = sorted(set(control_best) - set(candidate_best))
        missing_control = sorted(set(candidate_best) - set(control_best))
        raise ValueError(
            "source-game sets differ: "
            f"missing candidate={missing_candidate}, missing control={missing_control}"
        )
    outcomes = {"wins": 0, "ties": 0, "losses": 0}
    for game in sorted(candidate_best):
        delta = candidate_best[game] - control_best[game]
        if delta > 1e-12:
            outcomes["wins"] += 1
        elif delta < -1e-12:
            outcomes["losses"] += 1
        else:
            outcomes["ties"] += 1
    return outcomes


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    rows = result.get("rows") or []
    best = per_game_true_score(result)
    if not best:
        raise ValueError("result carries no per-game scores")
    return {
        "model": result.get("identity", {}).get("config", {}).get("model"),
        "row_count": len(rows),
        "source_game_count": len(best),
        "row_mean_28": round(row_mean(result), 4),
        "per_game_max_mean_25": round(sum(best.values()) / len(best), 4),
        "levels_completed": sum(int(row.get("levels_completed") or 0) for row in rows),
        "actions_total": sum(int(row.get("actions_total") or 0) for row in rows),
        "generated_tokens": sum(int(row.get("gen_tokens") or 0) for row in rows),
        "preregistration_warning": stale_preregistration_warning(result),
        "per_game_max": {game: round(best[game], 4) for game in sorted(best)},
    }


def build_comparison(candidate_path: Path, control_path: Path) -> dict[str, Any]:
    candidate = json.loads(candidate_path.read_text())
    control = json.loads(control_path.read_text())
    q38 = summarize(candidate)
    q36 = summarize(control)
    return {
        "q38": q38,
        "q36": q36,
        "leaderboard_aligned_delta": round(
            q38["per_game_max_mean_25"] - q36["per_game_max_mean_25"], 4
        ),
        "row_mean_delta": round(q38["row_mean_28"] - q36["row_mean_28"], 4),
        "paired_outcomes": paired_outcomes(candidate, control),
        "decision_statistic": "per source game MAX over clones, then MEAN over games",
        "evidence_class": "directional off-Kaggle screen; not a certified live mean",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build_comparison(args.candidate, args.control), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
