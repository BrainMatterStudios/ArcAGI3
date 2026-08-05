from __future__ import annotations

from copy import deepcopy

import pytest

from capability_config import (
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
        }
        for game in PANEL
    ]


@pytest.fixture
def baseline() -> dict:
    return {
        "rows": _rows(
            {
                "dc22": 0,
                "m0r0": 0,
                "sk48": 0,
                "tr87": 0,
                "ft09": 3,
                "su15": 2,
            }
        )
    }


@pytest.fixture
def valid_result() -> dict:
    spec = CANDIDATES["qwen36"]
    return {
        "candidate": spec.key,
        "identity": {
            "candidate_key": spec.key,
            "source": spec.source,
            "path_token": spec.path_token,
            "served_name": spec.served_name,
            "realpath": "/kaggle/input/qwen36-35b-a3b-fp8",
            "weight_index_sha256": "a" * 64,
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
            "elapsed_s": 3599.9,
            "cpu_offload": False,
            "server_crashed": False,
            "tokens_per_second": 12.5,
        },
        "protocol": {
            "assistant_turns": 20,
            "parseable_tool_attempts": 20,
            "successful_tool_executions": 19,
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
    valid_result["serve"]["elapsed_s"] = 3600
    for row in valid_result["rows"]:
        row["wallclock_s"] = 283

    assert classify_candidate(valid_result, baseline)["state"] == "GO"


@pytest.mark.parametrize(
    ("mutate", "expected_reason"),
    [
        (lambda result: result["protocol"].update(successful_tool_executions=18), "protocol_success"),
        (lambda result: result["rows"][0].update(levels_completed=0), "target_unlocks"),
        (lambda result: result["rows"][0].update(wallclock_s=283.0001), "game_budget"),
        (lambda result: result["serve"].update(elapsed_s=3600.0001), "serve_timeout"),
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
        lambda result: result["serve"].update(tokens_per_second=0),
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
    spec = CANDIDATES["agentworld"]
    agentworld["candidate"] = spec.key
    agentworld["identity"].update(
        candidate_key=spec.key,
        source=spec.source,
        path_token=spec.path_token,
        served_name=spec.served_name,
    )
    agentworld["rows"][0]["levels_completed"] = 2
    agentworld["serve"]["tokens_per_second"] = 1.0

    selected = select_candidate([valid_result, agentworld], baseline)

    assert selected["selected"] == "agentworld"
    assert selected["state"] == "GO"


def test_selection_uses_protocol_then_tokens_per_second_tie_breakers(valid_result, baseline):
    agentworld = deepcopy(valid_result)
    spec = CANDIDATES["agentworld"]
    agentworld["candidate"] = spec.key
    agentworld["identity"].update(
        candidate_key=spec.key,
        source=spec.source,
        path_token=spec.path_token,
        served_name=spec.served_name,
    )
    agentworld["protocol"]["successful_tool_executions"] = 20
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
    spec = CANDIDATES["agentworld"]
    agentworld["candidate"] = spec.key
    agentworld["identity"].update(
        candidate_key=spec.key,
        source=spec.source,
        path_token=spec.path_token,
        served_name=spec.served_name,
    )

    assert select_candidate([valid_result, agentworld], baseline)["selected"] == "agentworld"
