"""Classify the pre-registered patch-closure A/B result."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from patch_closure_config import ARM_ENV


@dataclass(frozen=True)
class GateThresholds:
    target_games: tuple[str, ...] = (
        "cn04", "dc22", "g50t", "lf52", "ls20", "m0r0", "sk48", "tr87", "wa30",
    )
    excluded_level_game: str = "ft09"
    protected_games: tuple[str, ...] = ("su15", "tu93")
    first_unlocks_required: int = 2
    levels_required: int = 6
    maximum_protected_regression: int = 2
    animation_query_rate_required: float = 0.20
    grinder_age_engagements_required: int = 1
    stale_closes_allowed: int = 0


THRESHOLDS = GateThresholds()
EXPECTED_GEOMETRY = {"clones": 28, "per_game_s": 7920, "concurrency": 28}
REQUIRED_SOURCES = frozenset(
    (*THRESHOLDS.target_games, *THRESHOLDS.protected_games, THRESHOLDS.excluded_level_game)
)


def _number(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _rows_by_source(result: Mapping[str, Any]) -> dict[str, int]:
    direct = result.get("rows_by_source")
    if isinstance(direct, Mapping):
        return {
            str(source): _number(row.get("levels") if isinstance(row, Mapping) else row)
            for source, row in direct.items()
        }

    totals: dict[str, int] = {}
    rows = result.get("rows")
    if not isinstance(rows, list):
        return totals
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        source = row.get("source_game")
        if source is None:
            continue
        totals[str(source)] = totals.get(str(source), 0) + _number(row.get("levels_completed"))
    return totals


def _diagnostic(result: Mapping[str, Any], section: str, field: str) -> int:
    diagnostics = result.get("patch_diagnostics")
    if isinstance(diagnostics, Mapping):
        part = diagnostics.get(section)
        if isinstance(part, Mapping) and field in part:
            return _number(part[field])
        if field in diagnostics:
            return _number(diagnostics[field])
    return 0


def _invalid_reasons(result: Any, expected_arm: str) -> list[str]:
    if not isinstance(result, Mapping):
        return ["result is not a JSON object"]

    reasons = []
    if result.get("schema_version") != 1:
        reasons.append("schema_version must be 1")
    if result.get("arm") != expected_arm:
        reasons.append(f"result must identify the {expected_arm!r} arm")
    if result.get("arm_env") != ARM_ENV[expected_arm]:
        reasons.append(f"result arm_env does not match the frozen {expected_arm!r} contract")
    if result.get("geometry") != EXPECTED_GEOMETRY:
        reasons.append("geometry must be exactly 28 clones, 7920 seconds, concurrency 28")
    if "completed" not in result:
        reasons.append("completion evidence is required")

    source_hash = result.get("source_base_sha256")
    patch_hash = result.get("patch_sha256")
    if not isinstance(source_hash, str) or not source_hash:
        reasons.append("source_base_sha256 is required")
    if not isinstance(patch_hash, str) or not patch_hash:
        reasons.append("patch_sha256 is required")
    identity = result.get("identity")
    if (
        not isinstance(identity, Mapping)
        or identity.get("source_base_sha256") != source_hash
        or identity.get("patch_sha256") != patch_hash
    ):
        reasons.append("complete identity proof is required")

    rows = result.get("rows")
    if not isinstance(rows, list) or len(rows) != EXPECTED_GEOMETRY["clones"]:
        reasons.append("exactly 28 clone rows are required")
        return reasons
    expected_clones = {f"k{index:03d}" for index in range(EXPECTED_GEOMETRY["clones"])}
    clone_ids = {row.get("clone_id") for row in rows if isinstance(row, Mapping)}
    if clone_ids != expected_clones:
        reasons.append("rows must cover clone ids k000 through k027 exactly")
    sources = {
        str(row.get("source_game"))
        for row in rows
        if isinstance(row, Mapping) and isinstance(row.get("source_game"), str)
    }
    missing_sources = sorted(REQUIRED_SOURCES - sources)
    if missing_sources:
        reasons.append(f"rows lack decision-source coverage: {', '.join(missing_sources)}")
    if any(not isinstance(row, Mapping) or "levels_completed" not in row for row in rows):
        reasons.append("every clone row requires levels_completed")
    return reasons


def _infra_reasons(result: Mapping[str, Any]) -> list[str]:
    reasons = []
    if result.get("error"):
        reasons.append("run recorded an error")
    stage = result.get("stage")
    if stage is not None and stage not in {"done", "complete", "completed"}:
        reasons.append(f"run did not finish (stage={stage!r})")
    if result.get("completed") is False:
        reasons.append("run did not complete")
    return reasons


def classify_result(base: dict, candidate: dict) -> dict:
    """Return the frozen decision and its measured inputs for one arm pair."""
    invalid = _invalid_reasons(base, "base") + _invalid_reasons(candidate, "candidate")
    if invalid:
        return {"state": "INVALID", "reasons": invalid}

    assert isinstance(base, Mapping) and isinstance(candidate, Mapping)
    infra = _infra_reasons(base) + _infra_reasons(candidate)
    if infra:
        return {"state": "INFRA_FAILURE", "reasons": infra}

    base_levels = _rows_by_source(base)
    candidate_levels = _rows_by_source(candidate)
    all_sources = base_levels.keys() | candidate_levels.keys()
    levels_delta = sum(
        candidate_levels.get(source, 0) - base_levels.get(source, 0)
        for source in all_sources
        if source != THRESHOLDS.excluded_level_game
    )
    first_unlocks = sorted(
        source for source in THRESHOLDS.target_games
        if base_levels.get(source, 0) == 0 and candidate_levels.get(source, 0) > 0
    )
    protected_regressions = {
        source: candidate_levels.get(source, 0) - base_levels.get(source, 0)
        for source in THRESHOLDS.protected_games
    }

    captured = _diagnostic(candidate, "animation", "captured_multi_frame_runs")
    queried = _diagnostic(candidate, "animation", "queried_runs")
    animation_query_rate = queried / captured if captured else 0.0
    grinder_age_engagements = _diagnostic(candidate, "graph", "grinder_age_triggers")
    stale_close_count = _diagnostic(candidate, "scorecard", "stale_close_count")

    first_unlock_pass = len(first_unlocks) >= THRESHOLDS.first_unlocks_required
    levels_pass = levels_delta >= THRESHOLDS.levels_required
    protected_pass = all(
        regression > -THRESHOLDS.maximum_protected_regression
        for regression in protected_regressions.values()
    )
    animation_pass = captured > 0 and animation_query_rate >= THRESHOLDS.animation_query_rate_required
    grinder_pass = grinder_age_engagements >= THRESHOLDS.grinder_age_engagements_required
    stale_close_pass = stale_close_count <= THRESHOLDS.stale_closes_allowed
    performance_pass = first_unlock_pass or levels_pass
    state = "GO" if (
        performance_pass
        and protected_pass
        and grinder_pass
        and stale_close_pass
        and (animation_pass or levels_pass)
    ) else "NO_GO"

    criteria = {
        "first_unlocks": first_unlock_pass,
        "levels": levels_pass,
        "protected_regressions": protected_pass,
        "animation": animation_pass or levels_pass,
        "grinder_age_engagement": grinder_pass,
        "stale_close": stale_close_pass,
    }
    reasons = [name for name, passed in criteria.items() if not passed]
    return {
        "state": state,
        "thresholds": asdict(THRESHOLDS),
        "metrics": {
            "levels_excluding_ft09_delta": levels_delta,
            "candidate_only_first_unlocks": first_unlocks,
            "protected_regressions": protected_regressions,
            "animation": {
                "captured_multi_frame_runs": captured,
                "queried_runs": queried,
                "query_rate": animation_query_rate,
            },
            "grinder_age_engagements": grinder_age_engagements,
            "stale_close_count": stale_close_count,
        },
        "criteria": criteria,
        "reasons": reasons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    result = classify_result(
        json.loads(args.base.read_text()),
        json.loads(args.candidate.read_text()),
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["state"] in {"GO", "NO_GO"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
