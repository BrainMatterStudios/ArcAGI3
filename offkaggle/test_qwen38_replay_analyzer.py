from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from offkaggle import qwen38_replay_analyzer as analyzer
from offkaggle import qwen38_replay_trace as replay
from offkaggle import test_qwen38_replay_trace as trace_fixtures


REPO = Path(__file__).resolve().parents[1]


def _base_request(prompt_index: int) -> dict[str, object]:
    request = trace_fixtures._base_request(prompt_index)
    request["tools"] = [trace_fixtures._scored_tool()]
    request["tool_choice"] = "auto"
    return request


def _corpus() -> dict[str, object]:
    return {
        "schema_version": 1,
        "corpus_role": "protected",
        "prompts": [
            {
                "prompt_id": f"p-{index:02d}",
                "request_sha256": replay.canonical_json_sha256(
                    _base_request(index)
                ),
                "strata": {
                    "game": f"g{index % 5}",
                    "turn": "first" if index % 2 == 0 else "continuation",
                    "prompt_length_quartile": (index % 4) + 1,
                    "phase": "inspect" if index % 2 == 0 else "act",
                },
            }
            for index in range(10)
        ],
    }


def _request(manifest: dict[str, object], order_index: int) -> dict[str, object]:
    order = manifest["request_order"][order_index]
    prompt_index = int(str(order["prompt_id"]).split("-")[-1])
    request = trace_fixtures._request(
        str(order["arm_id"]), prompt_index=prompt_index, seed=int(order["seed"])
    )
    request["tools"] = [trace_fixtures._scored_tool()]
    request["tool_choice"] = "auto"
    return request


def _response(
    *, sequence: int, completion_tokens: int, outcome: str, phase: str,
    reasoning_characters: int,
) -> dict[str, object]:
    response = trace_fixtures._response()
    response["id"] = f"chatcmpl-{sequence:016x}"
    choice = response["choices"][0]
    choice["token_ids"] = list(range(1000, 1000 + completion_tokens))
    response["usage"] = {
        "prompt_tokens": 3,
        "completion_tokens": completion_tokens,
        "total_tokens": completion_tokens + 3,
    }
    if outcome == "tool":
        tool_call = trace_fixtures._response_tool_call()
        tool_call["function"]["arguments"] = json.dumps(
            {"code": "action([])" if phase == "act" else "print(1)"},
            sort_keys=True,
            separators=(",", ":"),
        )
        choice["message"] = {
            "role": "assistant",
            "reasoning": "r" * reasoning_characters,
            "content": None,
            "tool_calls": [tool_call],
        }
        choice["finish_reason"] = "tool_calls"
    elif outcome == "parse":
        choice["message"] = {
            "role": "assistant",
            "reasoning": "r" * reasoning_characters,
            "content": None,
            "tool_calls": [{
                "id": "call_00001",
                "type": "function",
                "function": {"name": "python", "arguments": "{"},
            }],
        }
        choice["finish_reason"] = "tool_calls"
    else:  # pragma: no cover - test fixture misuse
        raise AssertionError(outcome)
    return response


@pytest.fixture(scope="module")
def completed_trace(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("qwen38-r1-analysis")
    manifest = trace_fixtures._manifest_for_corpus(_corpus())
    manifest_path = root / "manifest.json"
    replay.create_replay_manifest(manifest_path, manifest)
    trace_dir = root / "trace"
    log = replay.AtomicTraceLog(trace_dir, manifest["manifest_sha256"])
    pair_numbers: dict[tuple[str, int], int] = {}
    for order_index, order in enumerate(manifest["request_order"]):
        pair_key = (str(order["prompt_id"]), int(order["seed"]))
        pair_number = pair_numbers.setdefault(pair_key, len(pair_numbers))
        arm = str(order["arm_id"])
        completion_tokens = {"A": 100, "B": 100, "C": 70, "D": 100}[arm]
        latency = {"A": 10.0, "B": 10.0, "C": 10.0, "D": 7.0}[arm]
        prompt = next(
            item for item in manifest["corpus"]["ordered_prompts"]
            if item["prompt_id"] == order["prompt_id"]
        )
        phase = str(prompt["strata"]["phase"])
        outcome = "parse" if arm == "B" and pair_number < 2 else "tool"
        trace_fixtures._append_direct(
            log=log,
            manifest=manifest,
            order_index=order_index,
            request=_request(manifest, order_index),
            response=_response(
                sequence=order_index,
                completion_tokens=completion_tokens,
                outcome=outcome,
                phase=phase,
                reasoning_characters={"A": 11, "B": 9, "C": 7, "D": 5}[arm],
            ),
            latency_monotonic_seconds=latency,
        )
    final = log.finalize(
        manifest=manifest,
        final_attempt_summary_v2=trace_fixtures._final_summary(manifest),
    )
    return manifest_path, trace_dir, final["final_commitment_sha256"]


def test_analyzer_validates_and_aggregates_exact_paired_safe_fields(
    completed_trace,
) -> None:
    manifest_path, trace_dir, final_sha256 = completed_trace

    report = analyzer.analyze_complete_trace(
        manifest_path=manifest_path,
        trace_dir=trace_dir,
        expected_final_commitment_sha256=final_sha256,
    )

    assert report["schema_version"] == 2
    assert report["analysis_protocol"] == (
        "qwen38_r1_preregistered_signed_diagnostics_v3"
    )
    assert report["validation"] == {
        "status": "complete_signed_trace_valid",
        "record_count": 120,
        "pair_count": 30,
        "arms": ["A", "B", "C", "D"],
    }
    assert report["stratification"]["pair_counts"] == {
        "game": {"g0": 6, "g1": 6, "g2": 6, "g3": 6, "g4": 6},
        "turn": {"continuation": 15, "first": 15},
        "prompt_length_quartile": {"1": 9, "2": 9, "3": 6, "4": 6},
        "phase": {"act": 15, "inspect": 15},
    }
    assert report["arms"]["A"]["native_python_tool_call"] == {
        "available": True,
        "count": 30,
        "rate": 1.0,
    }
    assert report["arms"]["A"]["envelope_success_tool_call"]["count"] == 30
    assert report["arms"]["B"]["native_python_tool_call"]["count"] == 28
    assert report["arms"]["B"]["parse_error"]["count"] == 2
    assert report["arms"]["B"]["http_error"] == {
        "available": True,
        "count": 0,
        "rate": 0.0,
        "basis": "signed_final_attempt_summary_v2",
    }
    assert report["http_attempt_summary"] == {
        "available": True,
        "attempts": 120,
        "successes": 120,
        "errors": 0,
        "next_sequence": 120,
        "policy": "exactly_one_no_retry_abort_on_non_2xx",
        "basis": "validated_signed_final_attempt_summary_v2",
    }
    assert report["arms"]["B"]["http_parse_empty"]["count"] == 2
    assert report["arms"]["C"]["completion_tokens"]["median"] == 70.0
    assert report["arms"]["D"]["latency_seconds"]["p95"] == 7.0
    assert report["arms"]["A"]["phase_appropriate_action"] == {
        "available": True,
        "count": 30,
        "rate": 1.0,
        "basis": "static_python_ast_syntax",
        "evidence_role": "heuristic_diagnostic",
        "behavioral_ground_truth": False,
    }
    assert report["arms"]["B"]["phase_appropriate_action"]["count"] == 28
    assert report["arms"]["A"]["direct_action_syntax_present"] == {
        "available": True,
        "count": 15,
        "rate": 0.5,
        "basis": "static_python_ast_syntax",
        "evidence_role": "heuristic_diagnostic",
        "behavioral_ground_truth": False,
    }
    assert report["arms"]["A"]["reasoning_characters"] == {
        "available": True,
        "total": 330,
        "median": 11.0,
        "p95": 11.0,
        "basis": "signed_response_diagnostics_v1",
    }
    assert report["arms"]["A"]["content_characters"]["total"] == 0
    assert report["arms"]["A"]["markup_recovery"]["available"] is False

    encoded = json.dumps(report, sort_keys=True)
    for forbidden in (
        "raw_prompt_token_ids",
        "raw_generated_token_ids",
        "messages",
        "synthetic-0",
        "print(1)",
        "action([])",
        "rrrrrrrrrrr",
        "response_id",
    ):
        assert forbidden not in encoded


def test_bootstrap_is_deterministic_paired_and_decisions_fail_closed(
    completed_trace,
) -> None:
    manifest_path, trace_dir, final_sha256 = completed_trace
    kwargs = {
        "manifest_path": manifest_path,
        "trace_dir": trace_dir,
        "expected_final_commitment_sha256": final_sha256,
    }

    first = analyzer.analyze_complete_trace(**kwargs)
    second = analyzer.analyze_complete_trace(**kwargs)

    assert first == second
    b = first["comparisons"]["B_vs_A"]
    assert b["parse_or_empty_regression_pp"]["estimate"] == pytest.approx(2 / 30)
    assert b["parse_or_empty_regression_pp"]["bootstrap"] == {
        "method": "paired_percentile",
        "resamples": 10_000,
        "seed": 38120260817,
        "confidence": 0.95,
    }
    assert b["criteria"]["http_parse_empty_regression"]["status"] == "kill"
    assert b["criteria"]["native_python_tool_call_regression"]["status"] == "kill"
    assert b["phase_appropriate_action_regression_pp"]["estimate"] == pytest.approx(
        2 / 30
    )
    assert b["phase_appropriate_action_regression_pp"]["evidence_role"] == (
        "heuristic_diagnostic"
    )
    assert b["phase_appropriate_action_regression_pp"][
        "behavioral_ground_truth"
    ] is False
    assert b["criteria"]["phase_appropriate_action_regression"] == {
        "status": "diagnostic_only",
        "threshold": 0.05,
        "comparison": "paired_95_percent_upper_bound",
        "observed_upper_bound": pytest.approx(
            b["phase_appropriate_action_regression_pp"]["ci95"]["upper"]
        ),
        "basis": "static_python_ast_syntax",
        "evidence_role": "heuristic_diagnostic",
        "decision_role": "excluded_from_r1_survival_and_promotion",
        "behavioral_ground_truth": False,
    }
    assert b["decision"] == "kill"

    c = first["comparisons"]["C_vs_A"]
    assert c["completion_token_median_improvement"] == pytest.approx(0.30)
    assert c["completion_token_median_improvement_ci95"] == {
        "available": True,
        "estimate": pytest.approx(0.30),
        "ci95": {"lower": pytest.approx(0.30), "upper": pytest.approx(0.30)},
        "bootstrap": {
            "method": "paired_percentile",
            "resamples": 10_000,
            "seed": 38120260817,
            "confidence": 0.95,
        },
        "unit": "relative_change",
    }
    assert c["phase_appropriate_action_regression_pp"]["estimate"] == 0.0
    assert c["decision"] == "eligible_for_r2"
    assert c["unavailable_required_metrics"] == []

    d = first["comparisons"]["D_vs_A"]
    assert d["latency_median_improvement"] == pytest.approx(0.30)
    assert d["latency_median_improvement_ci95"]["ci95"] == {
        "lower": pytest.approx(0.30),
        "upper": pytest.approx(0.30),
    }
    assert d["p95_latency_relative_change_ci95"]["ci95"] == {
        "lower": pytest.approx(-0.30),
        "upper": pytest.approx(-0.30),
    }
    assert d["decision"] == "eligible_for_r2"
    assert first["r1_survivors_requiring_r2"] == ["C", "D"]
    assert "r2_survivors" not in first
    assert first["r1_decision_policy"] == {
        "kill_criteria": [
            "http_parse_empty_regression",
            "native_python_tool_call_regression",
            "truncation",
        ],
        "efficiency_criteria": [
            "median_completion_tokens_or_latency_improvement",
            "p95_latency_noninferiority",
        ],
        "excluded_diagnostics": ["phase_appropriate_action_regression"],
    }
    assert first["behavioral_promotion_gate"] == {
        "status": "requires_r2_executed_evidence",
        "required_stage": "R2",
        "required_evidence": [
            "executed_game_or_behavioral_replay_outcomes",
            "attested_executed_action_trace",
        ],
        "static_ast_can_satisfy_gate": False,
        "eligible_arms": ["C", "D"],
    }
    assert first["diagnostic_limitations"]["markup_recovery"]["available"] is False


def test_static_phase_action_regression_cannot_change_r1_survival() -> None:
    def row(*, phase_action: bool, completion_tokens: int) -> dict[str, object]:
        return {
            "bad_response": False,
            "parse_error": False,
            "empty_response": False,
            "envelope_success_tool_call": True,
            "native_python_tool_call": True,
            "native_python_call_count": 1,
            "native_python_ast_valid": True,
            "direct_action_syntax_present": phase_action,
            "phase_appropriate_action": phase_action,
            "text_fields_valid": True,
            "reasoning_characters": 1,
            "content_characters": 0,
            "truncated": False,
            "completion_tokens": completion_tokens,
            "latency_seconds": 10.0,
        }

    paired = {
        (f"p-{index:02d}", index): {
            "A": row(phase_action=True, completion_tokens=100),
            "C": row(phase_action=False, completion_tokens=70),
        }
        for index in range(30)
    }
    summaries = {
        arm: analyzer._arm_summary([block[arm] for block in paired.values()])
        for arm in ("A", "C")
    }

    comparison = analyzer._compare_arm("C", paired, summaries)

    assert comparison["phase_appropriate_action_regression_pp"]["estimate"] == 1.0
    assert comparison["criteria"]["phase_appropriate_action_regression"][
        "status"
    ] == "diagnostic_only"
    assert comparison["decision"] == "eligible_for_r2"


@pytest.mark.parametrize(
    ("phase", "call_count", "ast_valid", "direct_action", "expected"),
    [
        ("act", 1, True, True, True),
        ("act", 1, True, False, False),
        ("inspect", 1, True, False, True),
        ("inspect", 1, True, True, False),
        ("act", 1, False, False, False),
        ("inspect", 1, False, False, False),
        ("act", 0, False, False, False),
    ],
)
def test_signed_phase_action_truth_table_and_native_ast_requirement(
    phase: str, call_count: int, ast_valid: bool, direct_action: bool,
    expected: bool,
) -> None:
    diagnostics = {
        "native_python_call_count": call_count,
        "native_python_ast_valid": ast_valid,
        "direct_action_syntax_present": direct_action,
    }

    assert analyzer._phase_appropriate_action(phase, diagnostics) is expected
    assert analyzer._native_python_tool_call(diagnostics) is (
        call_count > 0 and ast_valid
    )


def test_analyzer_rejects_an_unanchored_or_wrong_final_commitment(
    completed_trace,
) -> None:
    manifest_path, trace_dir, _ = completed_trace

    with pytest.raises(replay.ReplayContractError):
        analyzer.analyze_complete_trace(
            manifest_path=manifest_path,
            trace_dir=trace_dir,
            expected_final_commitment_sha256="f" * 64,
        )


@pytest.mark.parametrize("attack", ["diagnostics", "attempt_summary"])
def test_analyzer_rejects_tampered_diagnostics_and_attempt_summary(
    completed_trace, tmp_path: Path, attack: str,
) -> None:
    manifest_path, trace_dir, final_sha256 = completed_trace
    copied = tmp_path / "trace"
    shutil.copytree(trace_dir, copied)
    expected = final_sha256
    if attack == "diagnostics":
        path = copied / "000000000000.json"
        envelope = json.loads(path.read_text(encoding="utf-8"))
        diagnostics = envelope["record"]["response_diagnostics_v1"]
        diagnostics["direct_action_syntax_present"] = not diagnostics[
            "direct_action_syntax_present"
        ]
        path.write_text(json.dumps(envelope), encoding="utf-8")
    else:
        path = copied / "trace-final.json"
        final = json.loads(path.read_text(encoding="utf-8"))
        final["final_attempt_summary_v2"]["payload"]["errors"] = 1
        final["final_attempt_summary_sha256"] = replay.canonical_json_sha256(
            final["final_attempt_summary_v2"]
        )
        unsigned = {
            key: value for key, value in final.items()
            if key != "final_commitment_sha256"
        }
        expected = replay.canonical_json_sha256(unsigned)
        final["final_commitment_sha256"] = expected
        path.write_text(json.dumps(final), encoding="utf-8")

    with pytest.raises(replay.ReplayContractError):
        analyzer.analyze_complete_trace(
            manifest_path=manifest_path,
            trace_dir=copied,
            expected_final_commitment_sha256=expected,
        )


def test_cli_emits_only_the_safe_aggregate_report(completed_trace) -> None:
    manifest_path, trace_dir, final_sha256 = completed_trace

    completed = subprocess.run(
        [
            sys.executable,
            str(REPO / "offkaggle/qwen38_replay_analyzer.py"),
            "--manifest",
            str(manifest_path),
            "--trace-dir",
            str(trace_dir),
            "--expected-final-commitment-sha256",
            str(final_sha256),
        ],
        cwd=REPO,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["validation"]["record_count"] == 120
    assert "raw_generated_token_ids" not in completed.stdout
    assert "synthetic-0" not in completed.stdout
