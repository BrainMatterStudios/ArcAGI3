"""Fail-closed, content-free analysis of a complete signed Qwen3.8 R1 trace."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
from typing import Callable, Sequence

if __package__:
    from .qwen38_replay_trace import (
        ReplayContractError,
        load_replay_manifest,
        validate_complete_trace,
    )
else:
    from qwen38_replay_trace import (
        ReplayContractError,
        load_replay_manifest,
        validate_complete_trace,
    )


ANALYSIS_SCHEMA_VERSION = 2
ANALYSIS_PROTOCOL = "qwen38_r1_preregistered_signed_diagnostics_v3"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 38_120_260_817
CONFIDENCE = 0.95
ARMS = ("A", "B", "C", "D")
CONTROL_ARM = "A"
R1_KILL_CRITERIA = (
    "http_parse_empty_regression",
    "native_python_tool_call_regression",
    "truncation",
)
R1_EFFICIENCY_CRITERIA = (
    "median_completion_tokens_or_latency_improvement",
    "p95_latency_noninferiority",
)
R1_EXCLUDED_DIAGNOSTICS = ("phase_appropriate_action_regression",)
STATIC_ACTION_DIAGNOSTIC_METADATA = {
    "basis": "static_python_ast_syntax",
    "evidence_role": "heuristic_diagnostic",
    "behavioral_ground_truth": False,
}


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values or not 0.0 <= probability <= 1.0:
        raise ReplayContractError("replay analysis is invalid")
    ordered = sorted(float(value) for value in values)
    if any(not math.isfinite(value) for value in ordered):
        raise ReplayContractError("replay analysis is invalid")
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ReplayContractError("replay analysis is invalid")
    return {
        "median": float(statistics.median(values)),
        "p95": _quantile(values, 0.95),
    }


def _rate(values: Sequence[bool]) -> dict[str, object]:
    count = sum(values)
    return {"available": True, "count": count, "rate": count / len(values)}


def _unavailable(reason: str) -> dict[str, object]:
    return {"available": False, "reason": reason}


def _static_action_diagnostic_rate(
    values: Sequence[bool],
) -> dict[str, object]:
    return {**_rate(values), **STATIC_ACTION_DIAGNOSTIC_METADATA}


def _paired_bootstrap(
    pairs: Sequence[tuple[float, float]],
    statistic: Callable[[Sequence[tuple[float, float]]], float],
    *, unit: str = "proportion",
) -> dict[str, object]:
    if not pairs:
        raise ReplayContractError("replay analysis is invalid")
    exact_pairs = tuple((float(control), float(candidate))
                        for control, candidate in pairs)
    estimate = float(statistic(exact_pairs))
    if not math.isfinite(estimate):
        raise ReplayContractError("replay analysis is invalid")
    generator = random.Random(BOOTSTRAP_SEED)
    size = len(exact_pairs)
    samples: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        resample = tuple(exact_pairs[generator.randrange(size)] for _ in range(size))
        value = float(statistic(resample))
        if not math.isfinite(value):
            raise ReplayContractError("replay analysis is invalid")
        samples.append(value)
    alpha = (1.0 - CONFIDENCE) / 2.0
    return {
        "estimate": estimate,
        "ci95": {
            "lower": _quantile(samples, alpha),
            "upper": _quantile(samples, 1.0 - alpha),
        },
        "bootstrap": {
            "method": "paired_percentile",
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "confidence": CONFIDENCE,
        },
        "unit": unit,
    }


def _mean_candidate_minus_control(
    pairs: Sequence[tuple[float, float]],
) -> float:
    return statistics.fmean(candidate - control for control, candidate in pairs)


def _mean_control_minus_candidate(
    pairs: Sequence[tuple[float, float]],
) -> float:
    return statistics.fmean(control - candidate for control, candidate in pairs)


def _relative_improvement(control: float, candidate: float) -> float | None:
    if control <= 0.0:
        return None
    return (control - candidate) / control


def _relative_change(control: float, candidate: float) -> float | None:
    if control <= 0.0:
        return None
    return (candidate - control) / control


def _paired_summary_change_bootstrap(
    pairs: Sequence[tuple[float, float]], *, probability: float,
    improvement: bool,
) -> dict[str, object]:
    control_values = [control for control, _ in pairs]
    control_summary = _quantile(control_values, probability)
    if control_summary <= 0.0:
        return _unavailable("control summary is zero; relative change is undefined")

    def statistic(sample: Sequence[tuple[float, float]]) -> float:
        control = _quantile([item[0] for item in sample], probability)
        candidate = _quantile([item[1] for item in sample], probability)
        if control <= 0.0:
            raise ReplayContractError("replay analysis is invalid")
        return ((control - candidate) / control if improvement
                else (candidate - control) / control)

    return {
        "available": True,
        **_paired_bootstrap(pairs, statistic, unit="relative_change"),
    }


def _native_python_tool_call(diagnostics: dict[str, object]) -> bool:
    return (
        int(diagnostics["native_python_call_count"]) > 0
        and diagnostics["native_python_ast_valid"] is True
    )


def _phase_appropriate_action(
    phase: str, diagnostics: dict[str, object],
) -> bool:
    if not _native_python_tool_call(diagnostics):
        return False
    direct_action = diagnostics["direct_action_syntax_present"] is True
    if phase == "act":
        return direct_action
    if phase == "inspect":
        return not direct_action
    raise ReplayContractError("replay analysis is invalid")


def _row_projection(
    record: dict[str, object], *, phase: str,
) -> dict[str, object]:
    outcome = record["outcome_class"]
    diagnostics = record["response_diagnostics_v1"]
    return {
        "bad_response": outcome in {"parse_error", "empty_response"},
        "parse_error": outcome == "parse_error",
        "empty_response": outcome == "empty_response",
        "envelope_success_tool_call": outcome == "success_tool_call",
        "native_python_tool_call": _native_python_tool_call(diagnostics),
        "native_python_call_count": int(
            diagnostics["native_python_call_count"]),
        "native_python_ast_valid": diagnostics[
            "native_python_ast_valid"] is True,
        "direct_action_syntax_present": diagnostics[
            "direct_action_syntax_present"] is True,
        "phase_appropriate_action": _phase_appropriate_action(
            phase, diagnostics),
        "text_fields_valid": diagnostics["text_fields_valid"] is True,
        "reasoning_characters": int(diagnostics["reasoning_characters"]),
        "content_characters": int(diagnostics["content_characters"]),
        "truncated": record["finish_reason"] == "length",
        "completion_tokens": int(record["usage"]["completion_tokens"]),
        "latency_seconds": float(record["latency_monotonic_seconds"]),
    }


def _signed_character_summary(
    rows: Sequence[dict[str, object]], key: str,
) -> dict[str, object]:
    invalid = sum(not bool(row["text_fields_valid"]) for row in rows)
    if invalid:
        return {
            "available": False,
            "reason": "one or more signed response text shapes are invalid",
            "invalid_text_shape_count": invalid,
            "basis": "signed_response_diagnostics_v1",
        }
    values = [float(row[key]) for row in rows]
    return {
        "available": True,
        "total": int(sum(values)),
        **_summary(values),
        "basis": "signed_response_diagnostics_v1",
    }


def _arm_summary(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    return {
        "response_count": len(rows),
        "http_error": {
            "available": True,
            "count": 0,
            "rate": 0.0,
            "basis": "signed_final_attempt_summary_v2",
        },
        "parse_error": _rate([bool(row["parse_error"]) for row in rows]),
        "empty_response": _rate([bool(row["empty_response"]) for row in rows]),
        "http_parse_empty": _rate([
            bool(row["bad_response"]) for row in rows
        ]),
        "envelope_success_tool_call": _rate([
            bool(row["envelope_success_tool_call"]) for row in rows
        ]),
        "native_python_tool_call": _rate([
            bool(row["native_python_tool_call"]) for row in rows
        ]),
        "native_python_call_count": {
            "available": True,
            "total": sum(int(row["native_python_call_count"]) for row in rows),
            **_summary([
                float(row["native_python_call_count"]) for row in rows
            ]),
            "basis": "signed_response_diagnostics_v1",
        },
        "native_python_ast_valid": _rate([
            bool(row["native_python_ast_valid"]) for row in rows
        ]),
        "direct_action_syntax_present": _static_action_diagnostic_rate([
            bool(row["direct_action_syntax_present"]) for row in rows
        ]),
        "phase_appropriate_action": _static_action_diagnostic_rate([
            bool(row["phase_appropriate_action"]) for row in rows
        ]),
        "text_fields_valid": _rate([
            bool(row["text_fields_valid"]) for row in rows
        ]),
        "markup_recovery": _unavailable(
            "signed trace contains no markup-recovery outcome class"
        ),
        "truncation": _rate([bool(row["truncated"]) for row in rows]),
        "completion_tokens": {
            "available": True,
            **_summary([float(row["completion_tokens"]) for row in rows]),
        },
        "latency_seconds": {
            "available": True,
            **_summary([float(row["latency_seconds"]) for row in rows]),
        },
        "reasoning_characters": _signed_character_summary(
            rows, "reasoning_characters"),
        "content_characters": _signed_character_summary(
            rows, "content_characters"),
    }


def _stratification_counts(
    manifest: dict[str, object],
    pair_keys: Sequence[tuple[str, int]],
) -> dict[str, object]:
    strata_by_prompt = {
        str(prompt["prompt_id"]): prompt["strata"]
        for prompt in manifest["corpus"]["ordered_prompts"]
    }
    dimensions = ("game", "turn", "prompt_length_quartile", "phase")
    counts: dict[str, dict[str, int]] = {dimension: {} for dimension in dimensions}
    for prompt_id, _seed in pair_keys:
        strata = strata_by_prompt.get(prompt_id)
        if type(strata) is not dict:
            raise ReplayContractError("replay analysis is invalid")
        for dimension in dimensions:
            value = str(strata[dimension])
            counts[dimension][value] = counts[dimension].get(value, 0) + 1
    return {
        "unit": "prompt_seed_pair",
        "pair_counts": {
            dimension: dict(sorted(values.items()))
            for dimension, values in counts.items()
        },
    }


def _non_dominated_survivors(
    comparisons: dict[str, dict[str, object]],
    summaries: dict[str, dict[str, object]],
) -> list[str]:
    eligible = [
        arm for arm in ARMS if arm != CONTROL_ARM
        and comparisons[f"{arm}_vs_A"]["decision"] == "eligible_for_r2"
    ]
    survivors: list[str] = []
    for arm in eligible:
        tokens = float(summaries[arm]["completion_tokens"]["median"])
        latency = float(summaries[arm]["latency_seconds"]["median"])
        dominated = False
        for other in eligible:
            if other == arm:
                continue
            other_tokens = float(
                summaries[other]["completion_tokens"]["median"])
            other_latency = float(summaries[other]["latency_seconds"]["median"])
            if (other_tokens <= tokens and other_latency <= latency
                    and (other_tokens < tokens or other_latency < latency)):
                dominated = True
                break
        if not dominated:
            survivors.append(arm)
    return survivors


def _criterion_from_ucb(
    result: dict[str, object], *, threshold: float,
) -> dict[str, object]:
    upper = float(result["ci95"]["upper"])
    return {
        "status": "kill" if upper > threshold else "pass",
        "threshold": threshold,
        "comparison": "paired_95_percent_upper_bound",
        "observed_upper_bound": upper,
    }


def _diagnostic_only_criterion_from_ucb(
    result: dict[str, object], *, threshold: float,
) -> dict[str, object]:
    return {
        "status": "diagnostic_only",
        "threshold": threshold,
        "comparison": "paired_95_percent_upper_bound",
        "observed_upper_bound": float(result["ci95"]["upper"]),
        **STATIC_ACTION_DIAGNOSTIC_METADATA,
        "decision_role": "excluded_from_r1_survival_and_promotion",
    }


def _compare_arm(
    arm: str,
    paired: dict[tuple[str, int], dict[str, dict[str, object]]],
    summaries: dict[str, dict[str, object]],
) -> dict[str, object]:
    ordered = [paired[key] for key in sorted(paired)]
    bad = _paired_bootstrap([
        (float(row[CONTROL_ARM]["bad_response"]), float(row[arm]["bad_response"]))
        for row in ordered
    ], _mean_candidate_minus_control)
    native = _paired_bootstrap([
        (
            float(row[CONTROL_ARM]["native_python_tool_call"]),
            float(row[arm]["native_python_tool_call"]),
        )
        for row in ordered
    ], _mean_control_minus_candidate)
    phase_action = _paired_bootstrap([
        (
            float(row[CONTROL_ARM]["phase_appropriate_action"]),
            float(row[arm]["phase_appropriate_action"]),
        )
        for row in ordered
    ], _mean_control_minus_candidate)

    control_summary = summaries[CONTROL_ARM]
    arm_summary = summaries[arm]
    token_improvement = _relative_improvement(
        float(control_summary["completion_tokens"]["median"]),
        float(arm_summary["completion_tokens"]["median"]),
    )
    latency_improvement = _relative_improvement(
        float(control_summary["latency_seconds"]["median"]),
        float(arm_summary["latency_seconds"]["median"]),
    )
    p95_latency_change = _relative_change(
        float(control_summary["latency_seconds"]["p95"]),
        float(arm_summary["latency_seconds"]["p95"]),
    )
    completion_pairs = [
        (
            float(row[CONTROL_ARM]["completion_tokens"]),
            float(row[arm]["completion_tokens"]),
        )
        for row in ordered
    ]
    latency_pairs = [
        (
            float(row[CONTROL_ARM]["latency_seconds"]),
            float(row[arm]["latency_seconds"]),
        )
        for row in ordered
    ]
    completion_improvement_ci = _paired_summary_change_bootstrap(
        completion_pairs, probability=0.5, improvement=True,
    )
    latency_improvement_ci = _paired_summary_change_bootstrap(
        latency_pairs, probability=0.5, improvement=True,
    )
    p95_latency_change_ci = _paired_summary_change_bootstrap(
        latency_pairs, probability=0.95, improvement=False,
    )

    criteria: dict[str, dict[str, object]] = {
        "http_parse_empty_regression": _criterion_from_ucb(
            bad, threshold=0.02),
        "native_python_tool_call_regression": _criterion_from_ucb(
            native, threshold=0.03
        ),
        "phase_appropriate_action_regression": _diagnostic_only_criterion_from_ucb(
            phase_action, threshold=0.05),
        "truncation": {
            "status": (
                "kill" if float(arm_summary["truncation"]["rate"]) > 0.02
                else "pass"
            ),
            "threshold": 0.02,
            "comparison": "candidate_absolute_rate",
            "observed_rate": float(arm_summary["truncation"]["rate"]),
        },
        "median_completion_tokens_or_latency_improvement": {
            "status": (
                "pass"
                if ((token_improvement is not None and token_improvement >= 0.20)
                    or (latency_improvement is not None
                        and latency_improvement >= 0.20))
                else "fail"
            ),
            "threshold": 0.20,
        },
        "p95_latency_noninferiority": {
            "status": (
                "unavailable" if p95_latency_change is None
                else "pass" if p95_latency_change <= 0.05
                else "fail"
            ),
            "threshold": 0.05,
            "observed_relative_change": p95_latency_change,
        },
    }
    unavailable: list[str] = []
    kill = any(
        criteria[name]["status"] == "kill" for name in R1_KILL_CRITERIA
    )
    efficiency_failed = any(
        criteria[name]["status"] != "pass"
        for name in R1_EFFICIENCY_CRITERIA
    )
    if kill:
        decision = "kill"
    elif efficiency_failed:
        decision = "does_not_survive_efficiency_bar"
    else:
        decision = "eligible_for_r2"

    return {
        "candidate_arm": arm,
        "control_arm": CONTROL_ARM,
        "paired_units": len(ordered),
        "parse_or_empty_regression_pp": bad,
        "native_python_tool_call_regression_pp": native,
        "phase_appropriate_action_regression_pp": {
            **phase_action,
            **STATIC_ACTION_DIAGNOSTIC_METADATA,
            "decision_role": "excluded_from_r1_survival_and_promotion",
        },
        "completion_token_median_improvement": token_improvement,
        "completion_token_median_improvement_ci95": completion_improvement_ci,
        "latency_median_improvement": latency_improvement,
        "latency_median_improvement_ci95": latency_improvement_ci,
        "p95_latency_relative_change": p95_latency_change,
        "p95_latency_relative_change_ci95": p95_latency_change_ci,
        "criteria": criteria,
        "unavailable_required_metrics": unavailable,
        "decision": decision,
    }


def analyze_complete_trace(
    *, manifest_path: Path | str, trace_dir: Path | str,
    expected_final_commitment_sha256: object,
) -> dict[str, object]:
    """Validate all signatures/commitments before computing safe aggregates."""
    manifest = load_replay_manifest(manifest_path)
    envelopes = validate_complete_trace(
        trace_dir,
        manifest,
        expected_final_commitment_sha256=expected_final_commitment_sha256,
    )
    if len(envelopes) != 120:
        raise ReplayContractError("replay analysis is invalid")

    paired: dict[tuple[str, int], dict[str, dict[str, object]]] = {}
    rows_by_arm: dict[str, list[dict[str, object]]] = {arm: [] for arm in ARMS}
    for sequence, (order, envelope) in enumerate(
        zip(manifest["request_order"], envelopes, strict=True)
    ):
        if envelope["sequence"] != sequence:
            raise ReplayContractError("replay analysis is invalid")
        arm = order["arm_id"]
        if arm not in ARMS:
            raise ReplayContractError("replay analysis is invalid")
        key = (str(order["prompt_id"]), int(order["seed"]))
        prompt = next(
            item for item in manifest["corpus"]["ordered_prompts"]
            if item["prompt_id"] == order["prompt_id"]
        )
        projection = _row_projection(
            envelope["record"], phase=str(prompt["strata"]["phase"]),
        )
        block = paired.setdefault(key, {})
        if arm in block:
            raise ReplayContractError("replay analysis is invalid")
        block[arm] = projection
        rows_by_arm[arm].append(projection)
    if (len(paired) != 30
            or any(tuple(sorted(block)) != ARMS for block in paired.values())
            or any(len(rows_by_arm[arm]) != 30 for arm in ARMS)):
        raise ReplayContractError("replay analysis is invalid")

    summaries = {arm: _arm_summary(rows_by_arm[arm]) for arm in ARMS}
    comparisons = {
        f"{arm}_vs_A": _compare_arm(arm, paired, summaries)
        for arm in ARMS if arm != CONTROL_ARM
    }
    survivors = _non_dominated_survivors(comparisons, summaries)
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis_protocol": ANALYSIS_PROTOCOL,
        "validation": {
            "status": "complete_signed_trace_valid",
            "record_count": len(envelopes),
            "pair_count": len(paired),
            "arms": list(ARMS),
        },
        "provenance": {
            "manifest_sha256": manifest["manifest_sha256"],
            "final_commitment_sha256": expected_final_commitment_sha256,
            "model_id": manifest["model_identity"]["model_id"],
        },
        "stratification": _stratification_counts(manifest, tuple(paired)),
        "http_attempt_summary": {
            "available": True,
            "attempts": 120,
            "successes": 120,
            "errors": 0,
            "next_sequence": 120,
            "policy": "exactly_one_no_retry_abort_on_non_2xx",
            "basis": "validated_signed_final_attempt_summary_v2",
        },
        "arms": summaries,
        "comparisons": comparisons,
        "r1_survivors_requiring_r2": survivors,
        "r1_decision_policy": {
            "kill_criteria": list(R1_KILL_CRITERIA),
            "efficiency_criteria": list(R1_EFFICIENCY_CRITERIA),
            "excluded_diagnostics": list(R1_EXCLUDED_DIAGNOSTICS),
        },
        "behavioral_promotion_gate": {
            "status": "requires_r2_executed_evidence",
            "required_stage": "R2",
            "required_evidence": [
                "executed_game_or_behavioral_replay_outcomes",
                "attested_executed_action_trace",
            ],
            "static_ast_can_satisfy_gate": False,
            "eligible_arms": survivors,
        },
        "diagnostic_limitations": {
            "markup_recovery": _unavailable(
                "signed diagnostics v1 intentionally omit markup recovery; "
                "it is diagnostic and not a preregistered kill threshold"
            ),
            "static_phase_action": {
                "available": True,
                **STATIC_ACTION_DIAGNOSTIC_METADATA,
                "decision_role": "excluded_from_r1_survival_and_promotion",
                "limitation": (
                    "static AST syntax does not prove that an action executed "
                    "or was behaviorally appropriate"
                ),
            },
        },
        "interpretation_limit": (
            "R1 signed diagnostics may eliminate structurally broken arms but "
            "cannot promote or select a behavioral winner; promotion requires "
            "R2 executed-game or behavioral-replay evidence"
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze a complete signed Qwen3.8 R1 replay trace"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--expected-final-commitment-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        report = analyze_complete_trace(
            manifest_path=args.manifest,
            trace_dir=args.trace_dir,
            expected_final_commitment_sha256=(
                args.expected_final_commitment_sha256
            ),
        )
    except ReplayContractError:
        parser.error("complete signed replay trace is invalid")
    print(json.dumps(
        report, sort_keys=True, separators=(",", ":"), allow_nan=False
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["analyze_complete_trace", "main"]
