"""Classify the pre-registered patch-closure A/B result."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from patch_closure_config import (
    ARM_ENV,
    ARM_HYPOTHESIS,
    EXPECTED_CLONE_IDS,
    EXPECTED_CLONE_SOURCE_MAP,
    EXPECTED_CLONE_VERSIONED_SOURCE_MAP,
    HYPOTHESIS,
    normalize_versioned_source_game_id,
)
from patch_closure_identity import DEFAULT_PAIR_MANIFEST, load_pair_manifest, validate_pair_manifest
from patch_closure_runtime import (
    cross_arm_runtime_invalid_reasons,
    runtime_snapshot_invalid_reasons,
)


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


THRESHOLDS = GateThresholds()
EXPECTED_GEOMETRY = {"clones": 28, "per_game_s": 7920, "concurrency": 28}
EXPECTED_CLONE_ID_SET = frozenset(EXPECTED_CLONE_IDS)
SCORECARD_OBSERVATION_MODE = "local-competition-terminal-heartbeat-v1"
TERMINAL_RUN_STATES = frozenset({"won", "gave_up", "cancelled", "crashed"})


def _number(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _rows_by_source(result: Mapping[str, Any]) -> dict[str, int]:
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
        totals[str(source)] = totals.get(str(source), 0) + row["levels_completed"]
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


def _exact_clone_set(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == len(EXPECTED_CLONE_ID_SET)
        and {str(clone_id) for clone_id in value} == EXPECTED_CLONE_ID_SET
    )


def _complete_watchdog_runs(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and {str(clone_id) for clone_id in value} == EXPECTED_CLONE_ID_SET
        and all(
            isinstance(run, Mapping)
            and run.get("progress") is not None
            and isinstance(run.get("resets_done"), int)
            and run["resets_done"] >= 0
            and "killed" in run
            for run in value.values()
        )
    )


def _scorecard_safety_reasons(result: Mapping[str, Any], expected_arm: str) -> list[str]:
    """Reject a result unless its local close observation is complete and safe."""
    diagnostics = result.get("patch_diagnostics")
    scorecard = diagnostics.get("scorecard") if isinstance(diagnostics, Mapping) else None
    if not isinstance(scorecard, Mapping):
        return ["observable scorecard safety evidence is required"]

    reasons = []
    if scorecard.get("observation_mode") != SCORECARD_OBSERVATION_MODE:
        reasons.append("scorecard safety evidence uses an unsupported observation mode")

    terminal_rows = scorecard.get("terminal_rows")
    if not isinstance(terminal_rows, Mapping) or not (
        _number(terminal_rows.get("expected")) == len(EXPECTED_CLONE_ID_SET)
        and _number(terminal_rows.get("observed")) == len(EXPECTED_CLONE_ID_SET)
        and terminal_rows.get("all_terminal") is True
        and _exact_clone_set(terminal_rows.get("terminal_clone_ids"))
    ):
        reasons.append("scorecard safety evidence requires 28 terminal clone rows")

    watchdog = scorecard.get("watchdog")
    if not isinstance(watchdog, Mapping) or not (
        watchdog.get("configured_stall_seconds") == int(
            ARM_ENV[expected_arm]["TAAF_WATCHDOG_STALL_S"]
        )
        and _exact_clone_set(watchdog.get("observed_clone_ids"))
        and _exact_clone_set(watchdog.get("heartbeat_clone_ids"))
        and _number(watchdog.get("heartbeat_sessions")) == len(EXPECTED_CLONE_ID_SET)
        and isinstance(watchdog.get("resets_done"), int)
        and watchdog["resets_done"] >= 0
        and isinstance(watchdog.get("killed_clone_ids"), list)
        and _complete_watchdog_runs(watchdog.get("runs"))
    ):
        reasons.append(
            "scorecard safety evidence requires complete watchdog heartbeat/reset diagnostics "
            "and the frozen heartbeat configuration"
        )

    close = scorecard.get("close")
    if not isinstance(close, Mapping) or not (
        close.get("observer_installed") is True
        and _number(close.get("closed_scorecards")) == 1
        and isinstance(close.get("exceptions"), list)
        and not close["exceptions"]
    ):
        reasons.append("scorecard safety evidence requires an exception-free close observation")
    if scorecard.get("stale_close_count") is not None:
        reasons.append(
            "offline scorecard safety evidence must set stale_close_count to null "
            "because the live gateway close is unobservable"
        )
    if scorecard.get("benchmark_exception") is not None:
        reasons.append("scorecard safety evidence records a benchmark close exception")
    if scorecard.get("benchmark_completed") is not True:
        reasons.append("scorecard safety evidence requires benchmark completion")
    if scorecard.get("safe") is not True:
        reasons.append("scorecard safety evidence is not marked safe")
    return reasons


def _expected_identity(expected_arm: str, pair: Mapping[str, Any]) -> dict[str, Any]:
    shared = pair["shared_identity"]
    return {
        "pair_id": pair["pair_id"],
        "execution_order": pair["execution_order"],
        "arm_position": pair["positions"][expected_arm],
        "hypothesis": HYPOTHESIS,
        "arm": expected_arm,
        "arm_hypothesis": ARM_HYPOTHESIS[expected_arm],
        "expected_arm_env": ARM_ENV[expected_arm],
        "shared": shared,
        "source_base_sha256": shared["source_base"]["sha256"],
        "patch_sha256": shared["executables"]["patch"]["sha256"],
    }


def _immutable_identity_reasons(
    result: Mapping[str, Any], expected_arm: str, pair: Mapping[str, Any]
) -> list[str]:
    reasons = []
    expected = _expected_identity(expected_arm, pair)
    header_fields = {
        "pair_id": expected["pair_id"],
        "execution_order": expected["execution_order"],
        "arm_position": expected["arm_position"],
        "hypothesis": expected["hypothesis"],
        "arm_hypothesis": expected["arm_hypothesis"],
        "source_base_sha256": expected["source_base_sha256"],
        "patch_sha256": expected["patch_sha256"],
    }
    if any(result.get(field) != value for field, value in header_fields.items()):
        reasons.append(
            f"{expected_arm} result header does not match the prepared local immutable identity"
        )
    if result.get("identity") != expected:
        reasons.append(
            f"{expected_arm} complete identity does not match the prepared local immutable identity"
        )
    return reasons


def _envelope_invalid_reasons(
    result: Any, expected_arm: str, pair: Mapping[str, Any]
) -> list[str]:
    if not isinstance(result, Mapping):
        return ["result is not a JSON object"]

    reasons = []
    if result.get("schema_version") != 1:
        reasons.append("schema_version must be 1")
    if result.get("arm") != expected_arm:
        reasons.append(f"result must identify the {expected_arm!r} arm")
    if result.get("arm_env") != ARM_ENV[expected_arm]:
        reasons.append(f"result arm_env does not match the frozen {expected_arm!r} contract")
    reasons.extend(_immutable_identity_reasons(result, expected_arm, pair))
    if result.get("geometry") != EXPECTED_GEOMETRY:
        reasons.append("geometry must be exactly 28 clones, 7920 seconds, concurrency 28")
    if type(result.get("completed")) is not bool:
        reasons.append("completed must be a boolean")
    artifact_kind = result.get("artifact_kind")
    if artifact_kind not in {"status", "result"}:
        reasons.append("artifact_kind must be 'status' or 'result'")
    elif result.get("completed") is True and artifact_kind != "result":
        reasons.append("completed artifacts must use artifact_kind='result'")
    elif result.get("completed") is False and artifact_kind != "status":
        reasons.append("incomplete artifacts must use artifact_kind='status'")
    if result.get("status_schema_version") != 1:
        reasons.append("status_schema_version must be 1")

    source_hash = result.get("source_base_sha256")
    patch_hash = result.get("patch_sha256")
    if not isinstance(source_hash, str) or not source_hash:
        reasons.append("source_base_sha256 is required")
    if not isinstance(patch_hash, str) or not patch_hash:
        reasons.append("patch_sha256 is required")
    identity = result.get("identity")
    if not isinstance(identity, Mapping):
        reasons.append("complete identity proof is required")

    return reasons


def _completed_evidence_invalid_reasons(
    result: Mapping[str, Any], expected_arm: str
) -> list[str]:
    reasons = []
    rows = result.get("rows")
    if not isinstance(rows, list) or len(rows) != EXPECTED_GEOMETRY["clones"]:
        reasons.append("exactly 28 clone rows are required")
        return reasons
    if any(not isinstance(row, Mapping) for row in rows):
        reasons.append("every clone row must be a JSON object")
        reasons.extend(_scorecard_safety_reasons(result, expected_arm))
        return reasons
    clone_ids = tuple(row.get("clone_id") for row in rows)
    if clone_ids != EXPECTED_CLONE_IDS:
        reasons.append("rows must use clone order k000 through k027 exactly")
    clone_source_mapping = tuple(
        (row.get("clone_id"), row.get("source_game")) for row in rows
    )
    if clone_source_mapping != tuple(EXPECTED_CLONE_SOURCE_MAP.items()):
        reasons.append("clone/source mapping must match the frozen 28-clone source map")
    source_game_versions = result.get("source_game_versions")
    if source_game_versions != EXPECTED_CLONE_VERSIONED_SOURCE_MAP:
        reasons.append("versioned source map must match the frozen 28-clone source map")
    clone_versioned_source_mapping = tuple(
        (row.get("clone_id"), row.get("source_game_versioned")) for row in rows
    )
    if clone_versioned_source_mapping != tuple(
        EXPECTED_CLONE_VERSIONED_SOURCE_MAP.items()
    ):
        reasons.append(
            "row versioned source mapping must match the frozen 28-clone source map"
        )
    for row in rows:
        try:
            normalized_source = normalize_versioned_source_game_id(
                row.get("source_game_versioned")
            )
        except ValueError:
            reasons.append(
                f"clone {row.get('clone_id')!r} has invalid versioned source provenance"
            )
            continue
        if normalized_source != row.get("source_game"):
            reasons.append(
                f"clone {row.get('clone_id')!r} versioned source does not normalize "
                "to source_game"
            )
    if any(str(row.get("state")) not in TERMINAL_RUN_STATES for row in rows):
        reasons.append("every clone row requires a terminal state")
    for field in ("levels_completed", "levels_total"):
        if any(type(row.get(field)) is not int or row[field] < 0 for row in rows):
            reasons.append(f"every clone row requires nonnegative JSON integer {field}")
    if all(
        type(row.get("levels_completed")) is int
        and row["levels_completed"] >= 0
        and type(row.get("levels_total")) is int
        and row["levels_total"] >= 0
        for row in rows
    ) and any(row["levels_completed"] > row["levels_total"] for row in rows):
        reasons.append("levels_completed cannot exceed levels_total")
    reasons.extend(_scorecard_safety_reasons(result, expected_arm))
    return reasons


def _cross_arm_completed_evidence_reasons(
    base: Mapping[str, Any], candidate: Mapping[str, Any]
) -> list[str]:
    mappings = []
    versioned_provenance = []
    for result in (base, candidate):
        rows = result.get("rows")
        if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
            return []
        mappings.append(tuple((row.get("clone_id"), row.get("source_game")) for row in rows))
        versioned_provenance.append(
            (
                result.get("source_game_versions"),
                tuple(
                    (row.get("clone_id"), row.get("source_game_versioned"))
                    for row in rows
                ),
            )
        )
    reasons = []
    if mappings[0] != mappings[1]:
        reasons.append("base and candidate clone/source mappings differ")
    if versioned_provenance[0] != versioned_provenance[1]:
        reasons.append("base and candidate versioned source provenance differs")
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
    diagnostics = result.get("patch_diagnostics")
    scorecard = diagnostics.get("scorecard") if isinstance(diagnostics, Mapping) else None
    if (
        isinstance(scorecard, Mapping)
        and scorecard.get("benchmark_exception") is not None
    ):
        reasons.append("run recorded a benchmark exception")
    return reasons


def _cross_arm_identity_reasons(base: Any, candidate: Any) -> list[str]:
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        return []
    reasons = []
    base_identity = base.get("identity")
    candidate_identity = candidate.get("identity")
    if isinstance(base_identity, Mapping) and isinstance(candidate_identity, Mapping):
        if base_identity.get("shared") != candidate_identity.get("shared"):
            reasons.append("base and candidate shared immutable identities differ")
    for field in ("pair_id", "execution_order"):
        if base.get(field) != candidate.get(field):
            reasons.append(f"base and candidate {field} values differ")
    order = base.get("execution_order")
    if not (
        isinstance(order, list)
        and sorted(order) == ["base", "candidate"]
        and len(order) == 2
        and {base.get("arm_position"), candidate.get("arm_position")} == {1, 2}
        and base.get("arm_position") == order.index("base") + 1
        and candidate.get("arm_position") == order.index("candidate") + 1
    ):
        reasons.append("base and candidate arm positions are not complementary to their order")
    return reasons


def _runtime_reasons(
    result: Mapping[str, Any], arm: str, *, require_complete: bool
) -> list[str]:
    return [
        f"{arm} {reason}"
        for reason in runtime_snapshot_invalid_reasons(
            result.get("runtime_snapshot"),
            require_complete=require_complete,
        )
    ]


def classify_result(
    base: dict,
    candidate: dict,
    *,
    pair_manifest: Mapping[str, Any] | None = None,
) -> dict:
    """Return the frozen decision and its measured inputs for one arm pair."""
    try:
        pair = load_pair_manifest() if pair_manifest is None else validate_pair_manifest(pair_manifest)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return {"state": "INVALID", "reasons": [f"local pair manifest is invalid: {error}"]}
    invalid = (
        _envelope_invalid_reasons(base, "base", pair)
        + _envelope_invalid_reasons(candidate, "candidate", pair)
        + _cross_arm_identity_reasons(base, candidate)
    )
    if invalid:
        return {"state": "INVALID", "reasons": invalid}

    assert isinstance(base, Mapping) and isinstance(candidate, Mapping)
    invalid = (
        _runtime_reasons(base, "base", require_complete=False)
        + _runtime_reasons(candidate, "candidate", require_complete=False)
        + cross_arm_runtime_invalid_reasons(
            base.get("runtime_snapshot"), candidate.get("runtime_snapshot")
        )
    )
    if invalid:
        return {"state": "INVALID", "reasons": invalid}

    infra = _infra_reasons(base) + _infra_reasons(candidate)
    if infra:
        return {"state": "INFRA_FAILURE", "reasons": infra}

    invalid = (
        _runtime_reasons(base, "base", require_complete=True)
        + _runtime_reasons(candidate, "candidate", require_complete=True)
        + _completed_evidence_invalid_reasons(base, "base")
        + _completed_evidence_invalid_reasons(candidate, "candidate")
        + _cross_arm_completed_evidence_reasons(base, candidate)
    )
    if invalid:
        return {"state": "INVALID", "reasons": invalid}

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
    vetoes_issued = _diagnostic(candidate, "graph", "vetoes_issued")
    vetoes_capped = _diagnostic(candidate, "graph", "vetoes_capped")
    grinder_engagements = _diagnostic(candidate, "graph", "grinder_engagements")
    grinder_age_triggers = _diagnostic(candidate, "graph", "grinder_age_triggers")
    grinder_actions = _diagnostic(candidate, "graph", "grinder_actions")
    grinder_unlocks = _diagnostic(candidate, "graph", "levels_unlocked_by_grinder")
    grinder_narrations = _diagnostic(candidate, "graph", "narrations_injected")
    scorecard_safety = candidate["patch_diagnostics"]["scorecard"]

    first_unlock_pass = len(first_unlocks) >= THRESHOLDS.first_unlocks_required
    levels_pass = levels_delta >= THRESHOLDS.levels_required
    protected_pass = all(
        regression > -THRESHOLDS.maximum_protected_regression
        for regression in protected_regressions.values()
    )
    animation_pass = captured > 0 and animation_query_rate >= THRESHOLDS.animation_query_rate_required
    grinder_pass = grinder_age_triggers >= THRESHOLDS.grinder_age_engagements_required
    scorecard_safety_pass = scorecard_safety["safe"] is True
    performance_pass = first_unlock_pass or levels_pass
    state = "GO" if (
        performance_pass
        and protected_pass
        and grinder_pass
        and scorecard_safety_pass
        and (animation_pass or levels_pass)
    ) else "NO_GO"

    criteria = {
        "first_unlocks": first_unlock_pass,
        "levels": levels_pass,
        "protected_regressions": protected_pass,
        "animation": animation_pass or levels_pass,
        "grinder_age_trigger": grinder_pass,
        "scorecard_safety": scorecard_safety_pass,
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
            "graph": {
                "veto": {
                    "issued": vetoes_issued,
                    "capped": vetoes_capped,
                },
                "grinder": {
                    "engagements": grinder_engagements,
                    "age_triggers": grinder_age_triggers,
                    "actions": grinder_actions,
                    "levels_unlocked": grinder_unlocks,
                    "narrations": grinder_narrations,
                },
            },
            "scorecard_safety": scorecard_safety,
        },
        "criteria": criteria,
        "reasons": reasons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-manifest", type=Path, default=DEFAULT_PAIR_MANIFEST)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    result = classify_result(
        json.loads(args.base.read_text()),
        json.loads(args.candidate.read_text()),
        pair_manifest=json.loads(args.pair_manifest.read_text()),
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["state"] in {"GO", "NO_GO"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
