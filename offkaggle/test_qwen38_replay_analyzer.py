from __future__ import annotations

import json
from pathlib import Path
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
    *, sequence: int, completion_tokens: int, outcome: str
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
        choice["message"] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [trace_fixtures._response_tool_call()],
        }
        choice["finish_reason"] = "tool_calls"
    elif outcome == "parse":
        choice["message"] = {
            "role": "assistant",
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
    assert report["arms"]["B"]["parse_error"]["count"] == 2
    assert report["arms"]["B"]["http_error"] == {
        "available": False,
        "reason": "signed trace does not retain HTTP attempts or status codes",
    }
    assert report["arms"]["B"]["http_parse_empty"]["available"] is False
    assert report["arms"]["C"]["completion_tokens"]["median"] == 70.0
    assert report["arms"]["D"]["latency_seconds"]["p95"] == 7.0
    assert report["arms"]["A"]["phase_appropriate_action"]["available"] is False
    assert report["arms"]["A"]["markup_recovery"]["available"] is False

    encoded = json.dumps(report, sort_keys=True)
    for forbidden in (
        "raw_prompt_token_ids",
        "raw_generated_token_ids",
        "messages",
        "synthetic-0",
        "print(1)",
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
    assert b["criteria"]["http_parse_empty_regression"]["status"] == "unavailable"
    assert b["criteria"]["native_python_tool_call_regression"]["status"] == "kill"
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
    assert c["decision"] == "inconclusive_schema_gap"
    assert c["unavailable_required_metrics"] == [
        "http_error",
        "phase_appropriate_action",
    ]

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
    assert d["decision"] == "inconclusive_schema_gap"
    assert first["r2_survivors"] == []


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
