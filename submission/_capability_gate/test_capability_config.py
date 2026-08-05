from __future__ import annotations

from copy import deepcopy

import pytest

from capability_config import (
    BASELINE_CONTRACT,
    CANDIDATES,
    PANEL,
    classify_candidate,
    select_candidate,
)


def _rows(levels: dict[str, int], *, wallclock_s: float = 283.0) -> list[dict]:
    return [
        {
            "source_game": game,
            "levels_completed": levels[game],
            "wallclock_s": wallclock_s,
            "state": "gave_up",
            "timed_out": False,
        }
        for game in PANEL
    ]


def _as_agentworld(result: dict) -> None:
    spec = CANDIDATES["agentworld"]
    result["candidate"] = spec.key
    result["identity"].update(
        candidate_key=spec.key,
        source=spec.source,
        path_token=spec.path_token,
        served_name=spec.served_name,
        realpath="/kaggle/input/qwen-agentworld/1",
    )
    result["identity"]["config"] = {
        "_name_or_path": spec.model_name,
        "model_type": spec.model_type,
        "architectures": list(spec.architectures),
        "quantization_config": None,
    }
    result["identity"]["raw_config"] = {
        "model_type": spec.model_type,
        "architectures": list(spec.architectures),
        "quantization_config": None,
    }
    result["serve"]["models_response"] = {"data": [{"id": spec.served_name}]}
    result["serve"]["temperature_zero_fingerprint"]["model"] = spec.served_name
    result["serve"]["server_cmdline"][4] = result["identity"]["realpath"]
    result["serve"]["server_cmdline"][6] = spec.served_name
    result["serve"]["server_cmdline"].extend(["--quantization", "fp8", "--language-model-only"])


@pytest.fixture
def baseline() -> dict:
    return {
        "stage": "complete",
        "schema_version": BASELINE_CONTRACT["schema_version"],
        "identity": {
            **BASELINE_CONTRACT["identity"],
            "config": dict(BASELINE_CONTRACT["identity"]["config"]),
        },
        "panel": list(PANEL),
        "rows": _rows(
            {
                "dc22": 0,
                "m0r0": 0,
                "sk48": 0,
                "tr87": 0,
                "ft09": 3,
                "su15": 2,
            }
        ),
        "provenance": {
            "controls": {
                "ft09": {
                    "source_files": [{"path": "dense27b/ft09-traces.jsonl", "sha256": "b" * 64, "identity": "dense27b/v7"}],
                    "raw_values": [2, 3, 3, 4],
                    "n": 4,
                    "median": 3,
                },
                "su15": {
                    "source_files": [{"path": "dense27b/su15-traces.jsonl", "sha256": "c" * 64, "identity": "dense27b/v7"}],
                    "raw_values": [1, 2, 2, 3],
                    "n": 4,
                    "median": 2,
                },
            }
            ,"targets": {game: {"source_files": [{"path": f"dense27b/{game}-traces.jsonl", "sha256": "f" * 64, "identity": "dense27b/v7"}]} for game in ("dc22", "m0r0", "sk48", "tr87")}
        },
    }


@pytest.fixture
def valid_result() -> dict:
    spec = CANDIDATES["qwen36"]
    return {
        "stage": "complete",
        "candidate": spec.key,
        "identity": {
            "candidate_key": spec.key,
            "source": spec.source,
            "path_token": spec.path_token,
            "served_name": spec.served_name,
            "realpath": "/kaggle/input/qwen36-35b-a3b-fp8",
            "weight_index_sha256": "a" * 64,
            "config_sha256": "d" * 64,
            "config": {
                "_name_or_path": spec.model_name,
                "model_type": spec.model_type,
                "architectures": list(spec.architectures),
                "quantization_config": dict(spec.config_quantization) if spec.config_quantization else None,
            },
            "raw_config": {
                "model_type": spec.model_type,
                "architectures": list(spec.architectures),
                "quantization_config": dict(spec.config_quantization) if spec.config_quantization else None,
            },
        },
        "config": {
            "panel": list(PANEL),
            "game_budget_s": 283,
            "serve_timeout_s": 3600,
            "context_window": 65536,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
        },
        "serve": {
            "healthy": True,
            "serve_startup_elapsed_s": 3599.9,
            "cpu_offload": False,
            "server_crashed": False,
            "tokens_per_second": 12.5,
            "models_response": {"data": [{"id": spec.served_name}]},
            "server_cmdline": [
                "python",
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                "/kaggle/input/qwen36-35b-a3b-fp8",
                "--served-model-name",
                spec.served_name,
                "--host=127.0.0.1",
                "--port",
                "1234",
                "--max-model-len",
                "65536",
                "--tensor-parallel-size=1",
            ],
            "temperature_zero_fingerprint": {
                "model": spec.served_name,
            "temperature": 0.0,
            "prompt_sha256": "e" * 64,
                "tokens": ["ok", "<|im_end|>"],
                "logprobs": [-0.1, -0.2],
            },
            "throughput_probe": {
                "requested_max_tokens": 400,
                "completion_tokens": 400,
                "elapsed_s": 32.0,
                "tokens_per_second": 12.5,
            },
        },
        "protocol": {
            "assistant_turns": 20,
            "parseable_tool_attempts": 20,
            "successful_tool_executions": 19,
            "rejected_actions": 1,
            "timeouts": 0,
        },
        "rows": _rows(
            {
                "dc22": 1,
                "m0r0": 1,
                "sk48": 0,
                "tr87": 0,
                "ft09": 3,
                "su15": 2,
            }
        ),
    }


def test_canonical_panel_classifies_a_boundary_go(valid_result, baseline):
    classified = classify_candidate(valid_result, baseline)

    assert tuple(row["source_game"] for row in valid_result["rows"]) == PANEL
    assert classified["state"] == "GO"
    assert classified["target_unlocks"] == 2
    assert classified["protocol_success_rate"] == pytest.approx(0.95)


def test_exact_budget_and_protocol_boundaries_pass(valid_result, baseline):
    valid_result["serve"]["serve_startup_elapsed_s"] = 3600
    for row in valid_result["rows"]:
        row["wallclock_s"] = 283

    assert classify_candidate(valid_result, baseline)["state"] == "GO"


@pytest.mark.parametrize(
    ("mutate", "expected_reason"),
    [
        (lambda result: result["protocol"].update(successful_tool_executions=18), "protocol_success"),
        (lambda result: result["rows"][0].update(levels_completed=0), "target_unlocks"),
        (lambda result: result["rows"][0].update(wallclock_s=283.0001), "game_budget"),
        (lambda result: result["serve"].update(serve_startup_elapsed_s=3600.0001), "serve_timeout"),
    ],
)
def test_valid_threshold_misses_are_no_go(valid_result, baseline, mutate, expected_reason):
    mutate(valid_result)

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "NO_GO"
    assert expected_reason in classified["reasons"]


def test_zero_assistant_turns_are_a_valid_no_go_not_a_division_error(valid_result, baseline):
    valid_result["protocol"] = {
        "assistant_turns": 0,
        "parseable_tool_attempts": 0,
        "successful_tool_executions": 0,
        "rejected_actions": 0,
        "timeouts": 0,
    }

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "NO_GO"
    assert classified["protocol_success_rate"] == 0.0
    assert "protocol_success" in classified["reasons"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda result: result.pop("identity"),
        lambda result: result["identity"].pop("weight_index_sha256"),
        lambda result: result["identity"].update(candidate_key="agentworld"),
        lambda result: result.pop("config"),
        lambda result: result["config"].update(context_window=32768),
        lambda result: result.update(candidate="unknown"),
    ],
)
def test_missing_or_mismatched_identity_and_config_are_invalid(valid_result, baseline, mutate):
    mutate(valid_result)

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda result: result["serve"].update(cpu_offload=True),
        lambda result: result["serve"].update(server_crashed=True),
        lambda result: result.update(server_crashed=True),
        lambda result: result["rows"][0].update(server_crashed=True),
    ],
)
def test_offload_or_server_crash_is_infrastructure_failure(valid_result, baseline, mutate):
    mutate(valid_result)

    assert classify_candidate(valid_result, baseline)["state"] == "INFRA_FAILURE"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda result: result.update(rows=[]),
        lambda result: result["rows"].append(deepcopy(result["rows"][0])),
        lambda result: result["rows"].pop(),
        lambda result: result["rows"][0].update(source_game="not-a-panel-game"),
        lambda result: result["rows"][0].update(levels_completed="one"),
        lambda result: result["rows"][0].update(wallclock_s=float("nan")),
        lambda result: result["rows"][0].update(timed_out="no"),
        lambda result: result["protocol"].update(assistant_turns="twenty"),
        lambda result: result["serve"].update(healthy="yes"),
        lambda result: result["serve"]["throughput_probe"].update(tokens_per_second=0),
    ],
)
def test_malformed_values_or_incomplete_panel_rows_are_invalid(valid_result, baseline, mutate):
    mutate(valid_result)

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_control_regression_uses_the_combined_frozen_control_baseline(valid_result, baseline):
    for row in valid_result["rows"]:
        if row["source_game"] == "ft09":
            row["levels_completed"] = 2
        if row["source_game"] == "su15":
            row["levels_completed"] = 1

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "NO_GO"
    assert classified["control_level_regression"] == 2
    assert "control_regression" in classified["reasons"]


def test_one_combined_control_level_regression_is_allowed(valid_result, baseline):
    for row in valid_result["rows"]:
        if row["source_game"] == "ft09":
            row["levels_completed"] = 2

    assert classify_candidate(valid_result, baseline)["state"] == "GO"


def test_malformed_or_incomplete_baseline_is_invalid(valid_result, baseline):
    baseline["rows"] = baseline["rows"][:-1]

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_selection_considers_only_go_and_prefers_target_level_gains(valid_result, baseline):
    agentworld = deepcopy(valid_result)
    _as_agentworld(agentworld)
    agentworld["rows"][0]["levels_completed"] = 2
    agentworld["serve"]["tokens_per_second"] = 1.0

    selected = select_candidate([valid_result, agentworld], baseline)

    assert selected["selected"] == "agentworld"
    assert selected["state"] == "GO"


def test_selection_uses_protocol_then_tokens_per_second_tie_breakers(valid_result, baseline):
    agentworld = deepcopy(valid_result)
    _as_agentworld(agentworld)
    agentworld["protocol"]["successful_tool_executions"] = 20
    agentworld["protocol"]["rejected_actions"] = 0
    agentworld["serve"]["tokens_per_second"] = 1.0

    assert select_candidate([valid_result, agentworld], baseline)["selected"] == "agentworld"

    agentworld["protocol"]["successful_tool_executions"] = 19
    agentworld["serve"]["tokens_per_second"] = 13.0
    assert select_candidate([valid_result, agentworld], baseline)["selected"] == "agentworld"


def test_selection_reports_no_candidate_when_every_result_is_not_go(valid_result, baseline):
    valid_result["protocol"]["successful_tool_executions"] = 0

    selected = select_candidate({"qwen36": valid_result}, baseline)

    assert selected["state"] == "NO_GO"
    assert selected["selected"] is None


def test_selection_breaks_identical_go_ties_by_candidate_key(valid_result, baseline):
    agentworld = deepcopy(valid_result)
    _as_agentworld(agentworld)

    assert select_candidate([valid_result, agentworld], baseline)["selected"] == "agentworld"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda result: result["identity"].pop("config"),
        lambda result: result["identity"]["config"].update(model_type="other"),
        lambda result: result["identity"]["config"].update(architectures=["other"]),
        lambda result: result["identity"]["config"].update(quantization_config={}),
        lambda result: result["identity"].update(realpath="relative/model"),
        lambda result: result["identity"].update(config_sha256="not-a-hash"),
        lambda result: result["serve"].pop("models_response"),
        lambda result: result["serve"]["models_response"].update(data=[{"id": "wrong"}]),
        lambda result: result["serve"].update(server_cmdline=[]),
        lambda result: result["serve"].pop("temperature_zero_fingerprint"),
        lambda result: result["serve"]["temperature_zero_fingerprint"].update(temperature=0.6),
        lambda result: result["serve"]["throughput_probe"].update(completion_tokens=399),
    ],
)
def test_go_requires_complete_task2_identity_and_serve_proofs(valid_result, baseline, mutate):
    mutate(valid_result)

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_agentworld_requires_static_unquantized_config_and_dynamic_fp8_serve_proof(valid_result, baseline):
    _as_agentworld(valid_result)

    assert classify_candidate(valid_result, baseline)["state"] == "GO"

    valid_result["serve"]["server_cmdline"] = valid_result["serve"]["server_cmdline"][:-3]
    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda result: result["rows"][0].pop("state"),
        lambda result: result["rows"][0].update(state="GAVE_UP"),
        lambda result: result["rows"][0].update(state="timeout"),
        lambda result: result["rows"][0].update(timed_out=True),
        lambda result: result["rows"].reverse(),
        lambda result: result["rows"][0].update(source_game="dc22-opaque-suffix"),
    ],
)
def test_rows_require_exact_panel_order_and_terminal_state(valid_result, baseline, mutate):
    mutate(valid_result)

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda result: result["serve"].update(cpu_offload=True), "cpu_offload"),
        (lambda result: result["serve"].update(server_crashed=True), "server_crash"),
        (lambda result: result["serve"].update(healthy=False), "unhealthy_server"),
    ],
)
def test_authenticated_partial_infrastructure_failure_precedes_missing_rows(valid_result, baseline, mutate, reason):
    mutate(valid_result)
    valid_result.pop("rows")

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "INFRA_FAILURE"
    assert classified["reasons"] == [reason]


def test_protocol_counters_must_be_internally_consistent(valid_result, baseline):
    valid_result["protocol"].update(parseable_tool_attempts=18)

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"

    valid_result["protocol"].update(parseable_tool_attempts=20, rejected_actions=2)
    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda base: base["rows"][0].update(levels_completed=1),
        lambda base: base["rows"].reverse(),
        lambda base: base["provenance"]["controls"]["ft09"].update(median=99),
        lambda base: base["provenance"]["controls"]["su15"]["source_files"][0].update(sha256="bad"),
        lambda base: base["provenance"]["controls"]["ft09"].update(n=3),
        lambda base: base["identity"]["config"].update(model_type="other"),
    ],
)
def test_forged_dense27b_baseline_is_invalid(valid_result, baseline, mutate):
    mutate(baseline)

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_select_candidate_preserves_no_go_state_priority_and_candidate_binding(valid_result, baseline):
    invalid = deepcopy(valid_result)
    invalid["identity"].pop("config_sha256")
    infra = deepcopy(valid_result)
    _as_agentworld(infra)
    infra["serve"]["cpu_offload"] = True
    no_go = deepcopy(valid_result)
    no_go["protocol"]["successful_tool_executions"] = 0

    selected = select_candidate([no_go, infra, invalid], baseline)
    assert selected["state"] == "INVALID"
    assert selected["selected"] is None
    assert len(selected["classifications"]) == 3

    selected = select_candidate([no_go, infra], baseline)
    assert selected["state"] == "INFRA_FAILURE"

    selected = select_candidate({"agentworld": valid_result}, baseline)
    assert selected["state"] == "INVALID"
    assert selected["classifications"]["agentworld"]["reasons"] == ["mapping_key"]


def test_select_candidate_rejects_duplicate_embedded_candidates_and_never_raises_on_malformed_input(valid_result, baseline):
    duplicate = deepcopy(valid_result)

    selected = select_candidate([valid_result, duplicate], baseline)
    assert selected["state"] == "INVALID"
    assert all(item["state"] == "INVALID" for item in selected["classifications"].values())

    huge = 10**100_000
    malformed = deepcopy(valid_result)
    malformed["protocol"]["assistant_turns"] = huge
    malformed["protocol"]["parseable_tool_attempts"] = huge
    malformed["protocol"]["successful_tool_executions"] = huge
    malformed["protocol"]["rejected_actions"] = 0

    assert classify_candidate(malformed, baseline)["state"] == "INVALID"
    assert select_candidate({"qwen36": malformed}, baseline)["state"] == "INVALID"


def test_canonical_throughput_probe_allows_short_positive_completion_and_drives_ranking(valid_result, baseline):
    valid_result["serve"].pop("tokens_per_second")
    valid_result["serve"]["throughput_probe"].update(completion_tokens=397, elapsed_s=31.76, tokens_per_second=12.5)

    assert classify_candidate(valid_result, baseline)["state"] == "GO"


def test_stage_validates_stable_observed_proofs_before_infrastructure(valid_result, baseline):
    valid_result["stage"] = "serve_observed"
    valid_result["serve"]["cpu_offload"] = True
    valid_result["serve"]["models_response"] = {"data": [{"id": "wrong"}]}

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_row_crash_flag_must_be_boolean_when_present(valid_result, baseline):
    valid_result["rows"][0]["server_crashed"] = "yes"

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_stage_cannot_downgrade_complete_evidence_or_hide_bad_agentworld_flags(valid_result, baseline):
    valid_result["stage"] = "identity_observed"
    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"

    _as_agentworld(valid_result)
    valid_result["serve"]["cpu_offload"] = True
    valid_result["serve"]["server_cmdline"] = valid_result["serve"]["server_cmdline"][:-1]
    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_throughput_tie_break_uses_valid_probe_rate_triples(valid_result, baseline):
    agentworld = deepcopy(valid_result)
    _as_agentworld(agentworld)
    agentworld["serve"]["throughput_probe"].update(completion_tokens=300, elapsed_s=20.0, tokens_per_second=15.0)
    valid_result["serve"]["throughput_probe"].update(completion_tokens=400, elapsed_s=40.0, tokens_per_second=10.0)

    assert select_candidate([valid_result, agentworld], baseline)["selected"] == "agentworld"
