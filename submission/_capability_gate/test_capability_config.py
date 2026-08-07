from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

import capability_config
from capability_config import (
    BASELINE_CONTRACT,
    CANDIDATES,
    PANEL,
    classify_candidate,
    select_candidate,
)


_DENSE27B_V7_PROOF = {
    "model_config_sha256": "6122cae6a3eb778c512277fed9feba16fc81f00e8d1f1c599fe973a1b07674f7",
    "v7_patch_sha256": "12ece97985714a3956010122f81e4faf013723d72e2eab6a5f22fc0aa5b27711",
    "v7_config_sha256": "8657ef9b7584427d5071341c2c950db963fbb5bbf3d233f9629b4c83817b71ac",
    "v7_notebook_sha256": "1fc7503b310eab8dcdd79c803552e6b428b7d98cacce67c098059ed59030d3c2",
}
_CAPABILITY_HARNESS_PROOF = {
    "v7_patch_sha256": _DENSE27B_V7_PROOF["v7_patch_sha256"],
    "v7_config_sha256": _DENSE27B_V7_PROOF["v7_config_sha256"],
    "v7_notebook_sha256": _DENSE27B_V7_PROOF["v7_notebook_sha256"],
    "benchmark_sha256": "7f619ac0831bfc4d138365681fc46de2f7107b54e2d62bbb3194b65d9aec1d67",
    "tool_agent_sha256": "d4ba3190a2375ebb4ec7626dfe865ac4bc4ee78aaef7526c6203f687c6f4f990",
    "solver_sha256": "1895656f72c4382c59a342177d533290f5f081a21b21e2964ec616cd2f7e20b2",
    "sandbox_sha256": "4d5a5555c2667d38fa357715ce041af2c606987925347bf297e18d872be5e660",
}


def _dense27b_source_files(game: str, hash_char: str) -> list[dict]:
    return [
        {
            "path": f"dense27b/{game}-traces-{index}.jsonl",
            "sha256": hash_char * 64,
            **_DENSE27B_V7_PROOF,
        }
        for index in (1, 2)
    ]


def _rows(levels: dict[str, int], *, wallclock_s: float = 283.0) -> list[dict]:
    return [
        {
            "source_game": game,
            "game_id": game,
            "environment_id": f"{game}-test-version",
            "levels_completed": levels[game],
            "generated_tokens": 0,
            "wallclock_s": wallclock_s,
            "state": "gave_up",
            "timed_out": False,
            "server_crashed": False,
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
        "v7": dict(BASELINE_CONTRACT["v7"]),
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
                    "source_files": _dense27b_source_files("ft09", "b"),
                    "raw_values": [2, 3, 3, 4],
                    "n": 4,
                    "median": 3,
                },
                "su15": {
                    "source_files": _dense27b_source_files("su15", "c"),
                    "raw_values": [1, 2, 2, 3],
                    "n": 4,
                    "median": 2,
                },
            },
            "targets": {
                game: {
                    "source_files": _dense27b_source_files(game, "f"),
                    "raw_values": [0, 0],
                    "n": 2,
                    "median": 0,
                }
                for game in ("dc22", "m0r0", "sk48", "tr87")
            },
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
            "realpath": f"/kaggle/input/{spec.path_token}",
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
            "analyzer_runtime": {
                "context_window": 65536,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "pass_diversity": False,
            },
            "harness_proof": dict(_CAPABILITY_HARNESS_PROOF),
        },
        "serve": {
            "healthy": True,
            "serve_startup_elapsed_s": 3599.9,
            "cpu_offload": False,
            "server_crashed": False,
            "models_response": {"data": [{"id": spec.served_name}]},
            "server_cmdline": [
                "python",
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                f"/kaggle/input/{spec.path_token}",
                "--served-model-name",
                spec.served_name,
                "--host=127.0.0.1",
                "--port",
                "1234",
                "--max-model-len",
                "65536",
                "--tensor-parallel-size=1",
                "--max-num-seqs",
                "512",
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


def test_baseline_contract_matches_the_checked_in_dense_model_config(valid_result, baseline):
    config_path = Path(__file__).parents[1] / "_sft_k3" / "tokenizer_bundle" / "config.json"
    raw_bytes = config_path.read_bytes()
    raw_config = json.loads(raw_bytes)

    assert hashlib.sha256(raw_bytes).hexdigest() == "6122cae6a3eb778c512277fed9feba16fc81f00e8d1f1c599fe973a1b07674f7"
    assert "_name_or_path" not in raw_config
    assert raw_config["quantization_config"]["quant_method"] == "compressed-tensors"
    assert "method" not in raw_config["quantization_config"]

    selected = BASELINE_CONTRACT["identity"]["config"]
    assert "_name_or_path" not in selected
    assert selected == {
        "model_type": "qwen3_5",
        "architectures": ("Qwen3_5ForConditionalGeneration",),
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
        },
    }

    baseline["identity"]["raw_config"] = raw_config
    assert classify_candidate(valid_result, baseline)["state"] == "GO"


def test_dense_v7_hash_constants_match_authoritative_checked_in_artifacts():
    repo_root = Path(__file__).parents[2]
    manifest = json.loads(
        (repo_root / "submission" / "_ab_patch_closure" / "pair-manifest.json").read_text()
    )
    shared = manifest["shared_identity"]

    assert capability_config.DENSE27B_MODEL_CONFIG_SHA256 == _DENSE27B_V7_PROOF["model_config_sha256"]
    assert capability_config.DENSE27B_V7_PATCH_SHA256 == shared["executables"]["patch"]["sha256"]
    assert capability_config.DENSE27B_V7_CONFIG_SHA256 == shared["executables"]["config"]["sha256"]
    assert capability_config.DENSE27B_V7_NOTEBOOK_SHA256 == shared["notebook"]["source"]["sha256"]
    assert BASELINE_CONTRACT["v7"] == {
        "patch_sha256": _DENSE27B_V7_PROOF["v7_patch_sha256"],
        "config_sha256": _DENSE27B_V7_PROOF["v7_config_sha256"],
        "notebook_sha256": _DENSE27B_V7_PROOF["v7_notebook_sha256"],
    }


def test_baseline_accepts_exact_dense_v7_proof_for_every_target_and_control(valid_result, baseline):
    assert classify_candidate(valid_result, baseline)["state"] == "GO"

    for group in ("targets", "controls"):
        for proof in baseline["provenance"][group].values():
            assert proof["n"] == len(proof["raw_values"])
            assert proof["n"] >= 2
            assert len(proof["source_files"]) >= 2
            assert all(_DENSE27B_V7_PROOF.items() <= source.items() for source in proof["source_files"])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda base: base["provenance"]["targets"]["dc22"].update(raw_values=[0, 1]),
        lambda base: base["provenance"]["targets"]["m0r0"].update(n=1),
        lambda base: base["provenance"]["targets"]["sk48"].update(median=1),
        lambda base: base["provenance"]["controls"]["ft09"].update(raw_values=[3]),
        lambda base: base["provenance"]["controls"]["su15"].update(median=3),
    ],
)
def test_every_dense_v7_provenance_record_authenticates_its_samples(valid_result, baseline, mutate):
    mutate(baseline)

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


@pytest.mark.parametrize("proof_field", tuple(_DENSE27B_V7_PROOF))
def test_baseline_rejects_arbitrary_dense_v7_proof_hashes(valid_result, baseline, proof_field):
    source = baseline["provenance"]["controls"]["ft09"]["source_files"][0]
    source[proof_field] = "0" * 64
    source["identity"] = "dense27b/v7"

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_target_proof_requires_at_least_two_fully_pinned_source_files(valid_result, baseline):
    proof = baseline["provenance"]["targets"]["dc22"]
    proof["source_files"] = proof["source_files"][:1]

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_control_proof_requires_at_least_two_fully_pinned_source_files(valid_result, baseline):
    proof = baseline["provenance"]["controls"]["ft09"]
    proof["source_files"] = proof["source_files"][:1]

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_exact_budget_and_protocol_boundaries_pass(valid_result, baseline):
    valid_result["serve"]["serve_startup_elapsed_s"] = 3600
    for row in valid_result["rows"]:
        row["wallclock_s"] = 343

    assert classify_candidate(valid_result, baseline)["state"] == "GO"


@pytest.mark.parametrize(
    ("mutate", "expected_reason"),
    [
        (lambda result: result["protocol"].update(successful_tool_executions=18), "protocol_success"),
        (lambda result: result["rows"][0].update(levels_completed=0), "target_unlocks"),
        (lambda result: result["rows"][0].update(wallclock_s=343.0001), "game_budget"),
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


@pytest.mark.parametrize("field", tuple(_CAPABILITY_HARNESS_PROOF))
def test_candidate_rejects_any_mutated_v7_harness_proof(
    valid_result, baseline, field
):
    valid_result["config"]["harness_proof"][field] = "0" * 64

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_candidate_rejects_effective_analyzer_runtime_drift(valid_result, baseline):
    valid_result["config"]["analyzer_runtime"]["temperature"] = 0.3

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
        lambda result: result["rows"][0].update(game_id="not-the-source-game"),
        lambda result: result["rows"][0].update(environment_id="wrong-version"),
        lambda result: result["rows"][0].update(levels_completed="one"),
        lambda result: result["rows"][0].update(generated_tokens=True),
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

    selected = select_candidate([valid_result, agentworld], baseline)

    assert selected["selected"] == "agentworld"
    assert selected["state"] == "GO"


def test_selection_uses_protocol_then_tokens_per_second_tie_breakers(valid_result, baseline):
    agentworld = deepcopy(valid_result)
    _as_agentworld(agentworld)
    agentworld["protocol"]["successful_tool_executions"] = 20
    agentworld["protocol"]["rejected_actions"] = 0

    assert select_candidate([valid_result, agentworld], baseline)["selected"] == "agentworld"

    agentworld["protocol"]["successful_tool_executions"] = 19
    agentworld["serve"]["throughput_probe"].update(
        completion_tokens=390,
        elapsed_s=30.0,
        tokens_per_second=13.0,
    )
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
    assert "tokens_per_second" not in valid_result["serve"]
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


def test_driver_failed_preserves_full_serve_proof_and_partial_driver_evidence(valid_result, baseline):
    valid_result["stage"] = "driver_failed"
    valid_result["driver_error"] = "RuntimeError: benchmark worker failed"
    valid_result["rows"] = valid_result["rows"][:3]

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "INFRA_FAILURE"
    assert classified["reasons"] == ["driver_failure"]


def test_serve_verified_authenticates_full_probe_without_driver_evidence(valid_result, baseline):
    valid_result["stage"] = "serve_verified"
    valid_result.pop("rows")
    valid_result.pop("protocol")

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "INVALID"
    assert classified["reasons"] == ["incomplete_result"]


@pytest.mark.parametrize("later_field", ["rows", "protocol", "driver_error"])
def test_serve_verified_rejects_driver_evidence(valid_result, baseline, later_field):
    valid_result["stage"] = "serve_verified"
    saved = deepcopy(valid_result.get(later_field, "premature"))
    valid_result.pop("rows")
    valid_result.pop("protocol")
    valid_result[later_field] = saved

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_driver_running_authenticates_partial_rows_without_claiming_completion(valid_result, baseline):
    valid_result["stage"] = "driver_running"
    valid_result["rows"] = valid_result["rows"][:2]

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "INVALID"
    assert classified["reasons"] == ["incomplete_result"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda result: result.pop("driver_error"),
        lambda result: result.update(driver_error=""),
        lambda result: result["serve"].pop("throughput_probe"),
        lambda result: result["rows"].reverse(),
        lambda result: result["rows"][0].update(state="playing"),
        lambda result: result["protocol"].update(successful_tool_executions=21),
    ],
)
def test_driver_failed_rejects_unauthenticated_or_invalid_partial_evidence(
    valid_result, baseline, mutation
):
    valid_result["stage"] = "driver_failed"
    valid_result["driver_error"] = "RuntimeError: benchmark worker failed"
    valid_result["rows"] = valid_result["rows"][:3]
    mutation(valid_result)

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"

def test_throughput_tie_break_uses_valid_probe_rate_triples(valid_result, baseline):
    agentworld = deepcopy(valid_result)
    _as_agentworld(agentworld)
    agentworld["serve"]["throughput_probe"].update(completion_tokens=300, elapsed_s=20.0, tokens_per_second=15.0)
    valid_result["serve"]["throughput_probe"].update(completion_tokens=400, elapsed_s=40.0, tokens_per_second=10.0)

    assert select_candidate([valid_result, agentworld], baseline)["selected"] == "agentworld"


def _as_identity_observed_failure(result: dict) -> None:
    result["stage"] = "identity_observed"
    result.pop("rows")
    result.pop("protocol")
    result["serve"] = {
        "healthy": False,
        "cpu_offload": False,
        "server_crashed": False,
    }


def _as_serve_failed(result: dict) -> None:
    result["stage"] = "serve_failed"
    result.pop("rows")
    result.pop("protocol")
    for field in ("models_response", "temperature_zero_fingerprint", "throughput_probe"):
        result["serve"].pop(field)
    result["serve"]["healthy"] = False


def _as_serve_observed_failure(result: dict) -> None:
    result["stage"] = "serve_observed"
    result.pop("rows")
    result.pop("protocol")
    result["serve"].pop("temperature_zero_fingerprint")
    result["serve"].pop("throughput_probe")
    result["serve"]["cpu_offload"] = True


def test_identity_observed_permits_honest_failure_without_later_proofs(valid_result, baseline):
    _as_identity_observed_failure(valid_result)

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "INFRA_FAILURE"
    assert classified["reasons"] == ["unhealthy_server"]


@pytest.mark.parametrize(
    "later_field",
    [
        "models_response",
        "server_cmdline",
        "temperature_zero_fingerprint",
        "throughput_probe",
        "serve_startup_elapsed_s",
        "rows",
        "protocol",
    ],
)
def test_identity_observed_rejects_each_later_proof(valid_result, baseline, later_field):
    later_value = deepcopy(
        valid_result[later_field]
        if later_field in valid_result
        else valid_result["serve"][later_field]
    )
    _as_identity_observed_failure(valid_result)
    if later_field in {"rows", "protocol"}:
        valid_result[later_field] = later_value
    else:
        valid_result["serve"][later_field] = later_value

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


@pytest.mark.parametrize(
    "later_field",
    ["models_response", "temperature_zero_fingerprint", "throughput_probe"],
)
def test_serve_failed_rejects_every_later_serve_proof(valid_result, baseline, later_field):
    later_value = deepcopy(valid_result["serve"][later_field])
    _as_serve_failed(valid_result)
    valid_result["serve"][later_field] = later_value

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


@pytest.mark.parametrize("later_field", ["rows", "protocol"])
def test_serve_failed_rejects_later_driver_proof(valid_result, baseline, later_field):
    later_value = deepcopy(valid_result[later_field])
    _as_serve_failed(valid_result)
    valid_result[later_field] = later_value

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_serve_failed_authenticates_model_argv_before_infrastructure(valid_result, baseline):
    _as_serve_failed(valid_result)
    valid_result["serve"]["server_cmdline"][4] = "/kaggle/input/wrong-model"
    valid_result["serve"]["cpu_offload"] = True

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_serve_failed_authenticates_served_name_before_infrastructure(valid_result, baseline):
    _as_serve_failed(valid_result)
    valid_result["serve"]["server_cmdline"][6] = "wrong-served-name"
    valid_result["serve"]["cpu_offload"] = True

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_serve_failed_accepts_only_observable_authenticated_failure(valid_result, baseline):
    _as_serve_failed(valid_result)

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "INFRA_FAILURE"
    assert classified["reasons"] == ["unhealthy_server"]


@pytest.mark.parametrize("stage", ["serve_failed", "serve_observed", "complete"])
@pytest.mark.parametrize("missing_flag", ["--quantization", "--language-model-only"])
def test_agentworld_stage_authenticates_dynamic_fp8_flags_before_infrastructure(
    valid_result, baseline, stage, missing_flag
):
    _as_agentworld(valid_result)
    if stage == "serve_failed":
        _as_serve_failed(valid_result)
        valid_result["serve"]["cpu_offload"] = True
    elif stage == "serve_observed":
        _as_serve_observed_failure(valid_result)
    else:
        valid_result["serve"]["cpu_offload"] = True
    argv = valid_result["serve"]["server_cmdline"]
    flag_index = argv.index(missing_flag)
    del argv[flag_index : flag_index + (2 if missing_flag == "--quantization" else 1)]

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_serve_observed_authenticates_full_agentworld_stable_proof(valid_result, baseline):
    _as_agentworld(valid_result)
    _as_serve_observed_failure(valid_result)

    assert classify_candidate(valid_result, baseline)["state"] == "INFRA_FAILURE"


def test_complete_authenticates_bad_fingerprint_before_offload(valid_result, baseline):
    valid_result["serve"]["temperature_zero_fingerprint"]["prompt_sha256"] = "bad"
    valid_result["serve"]["cpu_offload"] = True

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_complete_authenticates_bad_probe_before_offload(valid_result, baseline):
    valid_result["serve"]["throughput_probe"]["tokens_per_second"] = 99.0
    valid_result["serve"]["cpu_offload"] = True

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_complete_cannot_relabel_a_serve_failure(valid_result, baseline):
    valid_result["serve"].pop("temperature_zero_fingerprint")
    valid_result["serve"].pop("throughput_probe")
    valid_result.pop("rows")
    valid_result.pop("protocol")
    valid_result["serve"]["cpu_offload"] = True

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


@pytest.mark.parametrize("mutation", ["missing", "vllm_default_1024"])
def test_serve_contract_requires_max_num_seqs_512(valid_result, baseline, mutation):
    argv = valid_result["serve"]["server_cmdline"]
    index = argv.index("--max-num-seqs")
    if mutation == "missing":
        del argv[index : index + 2]
    else:
        argv[index + 1] = "1024"

    assert classify_candidate(valid_result, baseline)["state"] == "INVALID"


def test_serve_verified_stage_forbids_per_game_protocol_evidence(valid_result, baseline):
    for field in ("rows", "protocol"):
        valid_result.pop(field)
    valid_result["stage"] = "serve_verified"
    valid_result["protocol_per_game"] = {}

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "INVALID"
    assert classified["reasons"] == ["stage_downgrade"]


@pytest.mark.parametrize("stage", ["identity_observed", "serve_failed", "serve_observed"])
def test_early_stages_forbid_per_game_protocol_evidence(valid_result, baseline, stage):
    if stage == "identity_observed":
        for field in ("rows", "protocol"):
            valid_result.pop(field)
        valid_result["serve"] = {"healthy": False, "server_crashed": False, "cpu_offload": False}
    elif stage == "serve_failed":
        _as_serve_failed(valid_result)
    else:
        _as_serve_observed_failure(valid_result)
    valid_result["stage"] = stage
    valid_result["protocol_per_game"] = {}

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "INVALID"
    assert classified["reasons"] == ["stage_downgrade"]


def test_qwen36_candidate_binds_the_live_35b_deployment():
    spec = CANDIDATES["qwen36"]
    assert spec.source == "cmechevalier/face-of-agi-qwen36-35b-fp8-weights"
    assert spec.path_token == "face-of-agi-qwen36-35b-fp8-weights"
    assert spec.served_name == "cmechevalier/Qwen3.6-35B-A3B-FP8"
    assert spec.dynamic_fp8 is False


def test_budget_exhausted_gave_up_rows_within_slack_still_classify_go(valid_result, baseline):
    # Real harness semantics: the cap is checked between turns and wallclock is
    # stamped at finish_game, so full-budget games record a bounded overshoot.
    for row in valid_result["rows"]:
        row["wallclock_s"] = 313.7
        if row["levels_completed"] == 0:
            row["state"] = "gave_up"

    classified = classify_candidate(valid_result, baseline)

    assert classified["state"] == "GO"
    assert classified["reasons"] == []


def test_partial_rows_within_budget_slack_keep_driver_failed_infrastructure(valid_result, baseline):
    valid_result["stage"] = "driver_failed"
    valid_result["driver_error"] = "RuntimeError: benchmark worker failed"
    valid_result["rows"] = valid_result["rows"][:3]
    for row in valid_result["rows"]:
        row["wallclock_s"] = 340.0

    assert classify_candidate(valid_result, baseline)["state"] == "INFRA_FAILURE"

    valid_result["rows"][0]["wallclock_s"] = 343.0001
    classified = classify_candidate(valid_result, baseline)
    assert classified["state"] == "INVALID"
    assert classified["reasons"] == ["panel_rows"]
