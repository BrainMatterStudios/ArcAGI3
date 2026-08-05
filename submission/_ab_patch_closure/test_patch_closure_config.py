import copy
import json
from types import SimpleNamespace

import pytest

from classify import classify_result, main
from patch_closure_config import ARM_ENV, ARM_HYPOTHESIS, HYPOTHESIS
from patch_closure_identity import load_pair_manifest


OFFICIAL_SOURCES = (
    "ar25", "bp35", "cd82", "cn04", "dc22", "ft09", "g50t", "ka59", "lf52",
    "lp85", "ls20", "m0r0", "r11l", "re86", "s5i5", "sb26", "sc25", "sk48",
    "sp80", "su15", "tn36", "tr87", "tu93", "vc33", "wa30",
)
OFFICIAL_VERSIONED_SOURCES = (
    "ar25-0c556536", "bp35-0a0ad940", "cd82-fb555c5d", "cn04-2fe56bfb",
    "dc22-fdcac232", "ft09-0d8bbf25", "g50t-5849a774", "ka59-38d34dbb",
    "lf52-271a04aa", "lp85-305b61c3", "ls20-9607627b", "m0r0-492f87ba",
    "r11l-495a7899", "re86-8af5384d", "s5i5-18d95033", "sb26-7fbdac44",
    "sc25-635fd71a", "sk48-d8078629", "sp80-589a99af", "su15-1944f8ab",
    "tn36-ef4dde99", "tr87-cd924810", "tu93-0768757b", "vc33-5430563c",
    "wa30-ee6fef47",
)
CLONE_IDS = [f"k{index:03d}" for index in range(28)]
EXPECTED_SOURCES = OFFICIAL_SOURCES + OFFICIAL_SOURCES[:3]
EXPECTED_VERSIONED_SOURCES = OFFICIAL_VERSIONED_SOURCES + OFFICIAL_VERSIONED_SOURCES[:3]
EXPECTED_VERSIONED_SOURCE_MAP = dict(zip(CLONE_IDS, EXPECTED_VERSIONED_SOURCES, strict=True))


def _runtime_snapshot(path_token):
    model_root = f"/kaggle/input/{path_token}-model"
    bundle_root = f"/kaggle/input/{path_token}-bundle"
    return {
        "schema_version": 1,
        "capture_phase": "benchmark_configured",
        "analyzer": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "seed": -1,
            "context_window": 32768,
            "declared_environment": {
                "LOCAL_ANALYZER_BASE_URL": "http://127.0.0.1:1234/v1",
                "OPENAI_BASE_URL": "http://127.0.0.1:1234/v1",
                "LOCAL_ANALYZER_PROVIDER": "vllm",
                "OPENAI_PROVIDER": "vllm",
                "LOCAL_ANALYZER_MODEL_ID": "vrfai/Qwen3.6-27B-FP8",
                "INFERENCE_ANALYZER_MODEL": "vrfai/Qwen3.6-27B-FP8",
                "LOCAL_ANALYZER_CONTEXT_WINDOW": "32768",
                "LOCAL_ANALYZER_TEMPERATURE": "0.6",
                "LOCAL_ANALYZER_TOP_P": "0.95",
                "LOCAL_ANALYZER_TOP_K": "20",
                "LOCAL_ANALYZER_SEED": None,
            },
            "resolved": {
                "selector": "local",
                "provider": "vllm",
                "base_url": "http://127.0.0.1:1234/v1",
                "model_id": "vrfai/Qwen3.6-27B-FP8",
            },
        },
        "benchmark": {
            "solver_class": "HarnessSolver",
            "concurrency": 28,
            "per_game_runtime_attributes": {"max_runtime_s_per_game": 7920.0},
            "n_games": 28,
            "n_repeats": 1,
            "per_game_budget_s": 7920.0,
        },
        "model": {
            "dataset_source": "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot",
            "mount_path": model_root,
            "real_path": model_root,
            "config_path": f"{model_root}/config.json",
            "config_sha256": "6122cae6a3eb778c512277fed9feba16fc81f00e8d1f1c599fe973a1b07674f7",
            "config_identity": {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "quantization": {
                    "method": "compressed-tensors",
                    "format": "float-quantized",
                },
            },
            "server_process": {
                "pid_file": "/kaggle/working/vllm-openai-server.pid",
                "alive": True,
                "argv": [
                    "/usr/bin/python3",
                    "-m",
                    "vllm.entrypoints.openai.api_server",
                    "--model",
                    model_root,
                    "--served-model-name",
                    "vrfai/Qwen3.6-27B-FP8",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "1234",
                    "--tensor-parallel-size",
                    "1",
                    "--enable-auto-tool-choice",
                    "--tool-call-parser",
                    "qwen3_coder",
                    "--generation-config",
                    "vllm",
                    "--enable-prefix-caching",
                    "--default-chat-template-kwargs",
                    '{"preserve_thinking": true}',
                    "--reasoning-parser",
                    "qwen3",
                    "--max-model-len",
                    "65536",
                ],
                "parsed_flags": {
                    "--model": model_root,
                    "--served-model-name": "vrfai/Qwen3.6-27B-FP8",
                    "--host": "127.0.0.1",
                    "--port": "1234",
                    "--tensor-parallel-size": "1",
                    "--enable-auto-tool-choice": True,
                    "--tool-call-parser": "qwen3_coder",
                    "--generation-config": "vllm",
                    "--enable-prefix-caching": True,
                    "--default-chat-template-kwargs": '{"preserve_thinking": true}',
                    "--reasoning-parser": "qwen3",
                    "--max-model-len": "65536",
                },
            },
            "models_api": {
                "object": "list",
                "cards": [
                    {
                        "id": "vrfai/Qwen3.6-27B-FP8",
                        "object": "model",
                        "owned_by": "vllm",
                        "root": model_root,
                        "parent": None,
                        "max_model_len": 65536,
                    }
                ],
            },
        },
        "bundle": {
            "dataset_source": "ahmedmobasher86/taaf-src-hybrid",
            "dataset_mount_path": bundle_root,
            "dataset_mount_real_path": bundle_root,
            "path": bundle_root,
            "real_path": bundle_root,
            "marker_path": f"{bundle_root}/taaf-kaggle-bundle.json",
            "marker_sha256": "52f844965b2b80de6e6ef759dfc9ffa3258f42407e0ed1788ec28ff250a7a8cb",
            "marker": {
                "schema_version": 1,
                "created_at": "2026-06-12T09:57:04.082789",
                "benchmark_label": "duck-harness-kaggle",
                "notebook": "taaf_kaggle_run_share.ipynb",
            },
            "setup_commands_path": f"{bundle_root}/setup_commands.json",
            "setup_commands_sha256": "650c2cfe94b972c38883861a2c648e4e32f35d7eefb6af43afaa5b844d0a6bf6",
            "loaded_modules": {
                "inference.agent.tool_agent": {
                    "path": f"{bundle_root}/src/ARC3-Inference/inference/agent/tool_agent.py",
                    "real_path": f"{bundle_root}/src/ARC3-Inference/inference/agent/tool_agent.py",
                    "sha256": "535ee88b81b262fa5aedb785466ade9f3183a6417656fb6733427242baac7c9d",
                },
                "inference.framework.solver": {
                    "path": f"{bundle_root}/src/ARC3-Inference/inference/framework/solver.py",
                    "real_path": f"{bundle_root}/src/ARC3-Inference/inference/framework/solver.py",
                    "sha256": "be99d87b20c325a0cfe9045ba616ceb2f12dd30ca22da5cb78fa5ede24cece0e",
                },
                "taaf.benchmark": {
                    "path": f"{bundle_root}/src/tufa-arc-agi-framework/src/taaf/benchmark.py",
                    "real_path": f"{bundle_root}/src/tufa-arc-agi-framework/src/taaf/benchmark.py",
                    "sha256": "d273e8056f83a3d1557d31c50c9716ed205258c8b1ba31747367a743d51c9497",
                },
            },
        },
    }


def _scorecard_safety(arm):
    return {
        "observation_mode": "local-competition-terminal-heartbeat-v1",
        "terminal_rows": {
            "expected": 28,
            "observed": 28,
            "terminal_clone_ids": list(CLONE_IDS),
            "all_terminal": True,
        },
        "watchdog": {
            "configured_stall_seconds": 600 if arm == "candidate" else 900,
            "observed_clone_ids": list(CLONE_IDS),
            "heartbeat_clone_ids": list(CLONE_IDS),
            "heartbeat_sessions": 28,
            "resets_done": 0,
            "killed_clone_ids": [],
            "runs": {
                clone_id: {"progress": [index + 1, 0], "resets_done": 0, "killed": None}
                for index, clone_id in enumerate(CLONE_IDS)
            },
        },
        "close": {
            "observer_installed": True,
            "finish_run_calls": 28,
            "closed_scorecards": 1,
            "exceptions": [],
        },
        "stale_close_count": None,
        "benchmark_exception": None,
        "benchmark_completed": True,
        "safe": True,
    }


def _set_levels(result, source, levels):
    matching = [row for row in result["rows"] if row["source_game"] == source]
    for row in matching:
        row["levels_completed"] = 0
    matching[0]["levels_completed"] = levels


def _result(arm):
    sources = EXPECTED_SOURCES
    pair = load_pair_manifest()
    order = pair["execution_order"]
    pair_id = pair["pair_id"]
    shared = copy.deepcopy(pair["shared_identity"])
    source_hash = shared["source_base"]["sha256"]
    patch_hash = shared["executables"]["patch"]["sha256"]
    return {
        "schema_version": 1,
        "hypothesis": HYPOTHESIS,
        "arm": arm,
        "arm_hypothesis": ARM_HYPOTHESIS[arm],
        "pair_id": pair_id,
        "execution_order": order,
        "arm_position": pair["positions"][arm],
        "arm_env": copy.deepcopy(ARM_ENV[arm]),
        "source_base_sha256": source_hash,
        "patch_sha256": patch_hash,
        "geometry": {"clones": 28, "per_game_s": 7920, "concurrency": 28},
        "artifact_kind": "result",
        "status_schema_version": 1,
        "runtime_snapshot": _runtime_snapshot(arm),
        "identity": {
            "pair_id": pair_id,
            "execution_order": order,
            "arm_position": pair["positions"][arm],
            "hypothesis": HYPOTHESIS,
            "arm": arm,
            "arm_hypothesis": ARM_HYPOTHESIS[arm],
            "expected_arm_env": copy.deepcopy(ARM_ENV[arm]),
            "shared": shared,
            "source_base_sha256": source_hash,
            "patch_sha256": patch_hash,
        },
        "stage": "done",
        "completed": True,
        "error": None,
        "source_game_versions": copy.deepcopy(EXPECTED_VERSIONED_SOURCE_MAP),
        "rows": [
            {
                "clone_id": f"k{index:03d}",
                "source_game": source,
                "source_game_versioned": EXPECTED_VERSIONED_SOURCES[index],
                "levels_completed": 0,
                "levels_total": 10,
                "state": "gave_up",
            }
            for index, source in enumerate(sources)
        ],
        "patch_diagnostics": {
            "animation": {"captured_multi_frame_runs": 5, "queried_runs": 1},
            "graph": {"grinder_age_triggers": 1},
            "scorecard": _scorecard_safety(arm),
        },
    }


@pytest.fixture
def valid_pair():
    base = _result("base")
    candidate = _result("candidate")
    _set_levels(base, "su15", 1)
    _set_levels(candidate, "su15", 1)
    _set_levels(base, "tu93", 1)
    _set_levels(candidate, "tu93", 1)
    _set_levels(base, "ft09", 3)
    _set_levels(candidate, "ft09", 3)
    return SimpleNamespace(base=base, candidate=candidate)


def test_go_on_two_new_target_unlocks_from_complete_clone_evidence(valid_pair):
    _set_levels(valid_pair.candidate, "dc22", 1)
    _set_levels(valid_pair.candidate, "m0r0", 1)

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "GO"


def test_verdict_separates_veto_and_grinder_diagnostics(valid_pair):
    valid_pair.candidate["patch_diagnostics"]["graph"] = {
        "vetoes_issued": 2,
        "vetoes_capped": 3,
        "grinder_engagements": 5,
        "grinder_age_triggers": 7,
        "grinder_actions": 11,
        "levels_unlocked_by_grinder": 13,
        "narrations_injected": 17,
    }

    verdict = classify_result(valid_pair.base, valid_pair.candidate)

    assert verdict["metrics"]["graph"] == {
        "veto": {"issued": 2, "capped": 3},
        "grinder": {
            "engagements": 5,
            "age_triggers": 7,
            "actions": 11,
            "levels_unlocked": 13,
            "narrations": 17,
        },
    }
    assert verdict["criteria"]["grinder_age_trigger"] is True
    assert "grinder_age_engagement" not in verdict["criteria"]
    assert "grinder_age_engagements" not in verdict["metrics"]


def test_contradictory_aggregate_cannot_override_complete_raw_rows(valid_pair):
    valid_pair.candidate["rows_by_source"] = {
        "dc22": {"levels": 1},
        "m0r0": {"levels": 1},
    }

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "NO_GO"


def test_shared_hud_pin_mutation_invalidates_an_otherwise_passing_pair(valid_pair):
    _set_levels(valid_pair.candidate, "dc22", 1)
    _set_levels(valid_pair.candidate, "m0r0", 1)
    valid_pair.base["arm_env"]["TAAF_HUD_MASK"] = "0"
    valid_pair.candidate["arm_env"]["TAAF_HUD_MASK"] = "0"

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_shared_grinder_pin_mutation_invalidates_an_otherwise_passing_pair(valid_pair):
    _set_levels(valid_pair.candidate, "dc22", 1)
    _set_levels(valid_pair.candidate, "m0r0", 1)
    valid_pair.base["arm_env"]["TAAF_GRAPH_GRIND_AGE_ACTIONS"] = "100"
    valid_pair.candidate["arm_env"]["TAAF_GRAPH_GRIND_AGE_ACTIONS"] = "100"

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_partial_rows_cannot_turn_two_target_unlocks_into_a_go(valid_pair):
    _set_levels(valid_pair.candidate, "dc22", 1)
    _set_levels(valid_pair.candidate, "m0r0", 1)
    valid_pair.candidate["rows"] = valid_pair.candidate["rows"][:2]

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_prior_twelve_source_go_attack_is_invalid(valid_pair):
    attack_sources = (
        "cn04", "dc22", "g50t", "lf52", "ls20", "m0r0", "sk48", "tr87", "wa30",
        "su15", "tu93", "ft09",
    )
    for result in (valid_pair.base, valid_pair.candidate):
        for index, row in enumerate(result["rows"]):
            row["source_game"] = attack_sources[index % len(attack_sources)]
            row["levels_completed"] = 0
        _set_levels(result, "su15", 1)
        _set_levels(result, "tu93", 1)
        _set_levels(result, "ft09", 3)
    _set_levels(valid_pair.candidate, "dc22", 1)
    _set_levels(valid_pair.candidate, "m0r0", 1)

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_reordered_clone_rows_are_invalid(valid_pair):
    rows = valid_pair.candidate["rows"]
    rows[0], rows[1] = rows[1], rows[0]

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("clone order" in reason for reason in result["reasons"])


def test_wrong_source_mapping_and_cross_arm_difference_are_invalid(valid_pair):
    rows = valid_pair.candidate["rows"]
    rows[0]["source_game"], rows[1]["source_game"] = (
        rows[1]["source_game"],
        rows[0]["source_game"],
    )

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("clone/source mapping" in reason for reason in result["reasons"])
    assert any(
        "base and candidate clone/source mappings differ" in reason
        for reason in result["reasons"]
    )


@pytest.mark.parametrize(
    "mutation",
    ("row_missing", "row_mismatch", "map_missing", "map_mismatch"),
)
def test_completed_results_require_exact_versioned_source_provenance(valid_pair, mutation):
    candidate = valid_pair.candidate
    if mutation == "row_missing":
        candidate["rows"][0].pop("source_game_versioned")
    elif mutation == "row_mismatch":
        candidate["rows"][0]["source_game_versioned"] = "bp35-0a0ad940"
    elif mutation == "map_missing":
        candidate.pop("source_game_versions")
    else:
        candidate["source_game_versions"]["k000"] = "bp35-0a0ad940"

    result = classify_result(valid_pair.base, candidate)

    assert result["state"] == "INVALID"
    assert any("versioned source" in reason for reason in result["reasons"])


def test_cross_arm_versioned_source_provenance_must_match(valid_pair):
    candidate = valid_pair.candidate
    candidate["rows"][0]["source_game_versioned"] = "bp35-0a0ad940"
    candidate["source_game_versions"]["k000"] = "bp35-0a0ad940"

    result = classify_result(valid_pair.base, candidate)

    assert result["state"] == "INVALID"
    assert any(
        "base and candidate versioned source provenance differs" in reason
        for reason in result["reasons"]
    )


@pytest.mark.parametrize("mutation", ("duplicate", "missing", "extra"))
def test_duplicate_missing_or_extra_clone_rows_are_invalid(valid_pair, mutation):
    rows = valid_pair.candidate["rows"]
    if mutation == "duplicate":
        rows[1] = copy.deepcopy(rows[0])
    elif mutation == "missing":
        rows.pop()
    else:
        rows.append(
            {
                "clone_id": "k028",
                "source_game": "ar25",
                "levels_completed": 0,
                "levels_total": 10,
                "state": "gave_up",
            }
        )

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("levels_completed", True),
        ("levels_completed", "1"),
        ("levels_completed", None),
        ("levels_completed", 1.0),
        ("levels_completed", -1),
        ("levels_total", False),
        ("levels_total", "1"),
        ("levels_total", None),
        ("levels_total", 1.0),
        ("levels_total", -1),
    ),
)
def test_completed_rows_require_nonnegative_json_integer_levels(valid_pair, field, value):
    valid_pair.candidate["rows"][0][field] = value

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any(field in reason for reason in result["reasons"])


def test_completed_rows_require_levels_total(valid_pair):
    del valid_pair.candidate["rows"][0]["levels_total"]

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("levels_total" in reason for reason in result["reasons"])


def test_completed_levels_cannot_exceed_total_levels(valid_pair):
    valid_pair.candidate["rows"][0]["levels_completed"] = 2
    valid_pair.candidate["rows"][0]["levels_total"] = 1

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("cannot exceed" in reason for reason in result["reasons"])


def test_wrong_eval_geometry_invalidates_an_otherwise_passing_pair(valid_pair):
    _set_levels(valid_pair.candidate, "dc22", 1)
    _set_levels(valid_pair.candidate, "m0r0", 1)
    valid_pair.candidate["geometry"]["concurrency"] = 14

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_go_on_six_non_ft09_levels_without_animation_queries(valid_pair):
    _set_levels(valid_pair.base, "dc22", 1)
    _set_levels(valid_pair.candidate, "dc22", 7)
    valid_pair.candidate["patch_diagnostics"]["animation"]["queried_runs"] = 0

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "GO"


def test_ft09_gain_does_not_satisfy_the_six_level_criterion(valid_pair):
    _set_levels(valid_pair.candidate, "ft09", 9)

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "NO_GO"


def test_no_go_when_su15_regresses_two_levels_despite_target_unlocks(valid_pair):
    _set_levels(valid_pair.candidate, "dc22", 1)
    _set_levels(valid_pair.candidate, "m0r0", 1)
    _set_levels(valid_pair.base, "su15", 3)

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "NO_GO"


def test_invalid_when_identity_proof_is_missing(valid_pair):
    del valid_pair.candidate["identity"]

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_invalid_when_self_consistent_source_and_patch_hashes_are_not_local(valid_pair):
    for key in ("source_base_sha256", "patch_sha256"):
        valid_pair.candidate[key] = f"wrong-{key}"
        valid_pair.candidate["identity"][key] = f"wrong-{key}"

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("local immutable identity" in reason for reason in result["reasons"])


def test_invalid_when_hypothesis_is_wrong_but_self_consistent(valid_pair):
    valid_pair.candidate["hypothesis"] = "post-result-exploratory-hypothesis"
    valid_pair.candidate["identity"]["hypothesis"] = "post-result-exploratory-hypothesis"

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_invalid_when_pair_ids_do_not_match(valid_pair):
    valid_pair.candidate["pair_id"] = "patch-closure-unpaired-candidate"
    valid_pair.candidate["identity"]["pair_id"] = "patch-closure-unpaired-candidate"

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_invalid_when_arm_positions_are_not_complementary(valid_pair):
    duplicate_position = valid_pair.base["arm_position"]
    valid_pair.candidate["arm_position"] = duplicate_position
    valid_pair.candidate["identity"]["arm_position"] = duplicate_position

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_invalid_when_execution_order_is_reordered_between_arms(valid_pair):
    reordered = list(reversed(valid_pair.candidate["execution_order"]))
    valid_pair.candidate["execution_order"] = reordered
    valid_pair.candidate["identity"]["execution_order"] = reordered

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


@pytest.mark.parametrize("field", ["implementation_commit", "probe", "diagnostics"])
def test_invalid_when_shared_executable_identity_differs_between_arms(valid_pair, field):
    shared = valid_pair.candidate["identity"]["shared"]
    if field == "implementation_commit":
        shared[field] = "0" * 40
    else:
        shared["executables"][field]["sha256"] = "0" * 64

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("local immutable identity" in reason for reason in result["reasons"])


def test_invalid_when_arm_hypothesis_is_wrong(valid_pair):
    valid_pair.candidate["arm_hypothesis"] = "base-control"
    valid_pair.candidate["identity"]["arm_hypothesis"] = "base-control"

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_invalid_when_scorecard_safety_is_an_unobservable_default(valid_pair):
    valid_pair.candidate["patch_diagnostics"]["scorecard"] = {"stale_close_count": 0}

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("scorecard safety evidence" in reason for reason in result["reasons"])


def test_invalid_when_offline_scorecard_evidence_fabricates_numeric_stale_close_count(valid_pair):
    valid_pair.candidate["patch_diagnostics"]["scorecard"]["stale_close_count"] = 0

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("stale_close_count" in reason for reason in result["reasons"])


def test_invalid_when_offline_heartbeat_config_does_not_match_the_frozen_arm(valid_pair):
    valid_pair.candidate["patch_diagnostics"]["scorecard"]["watchdog"]["configured_stall_seconds"] = 900

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("heartbeat configuration" in reason for reason in result["reasons"])


def test_invalid_when_offline_scorecard_evidence_did_not_complete_the_benchmark(valid_pair):
    valid_pair.candidate["patch_diagnostics"]["scorecard"]["benchmark_completed"] = False

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("benchmark completion" in reason for reason in result["reasons"])


def test_invalid_when_raw_clone_rows_are_not_terminal(valid_pair):
    valid_pair.candidate["rows"][7]["state"] = "playing"

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("terminal state" in reason for reason in result["reasons"])


def test_infra_failure_when_a_run_does_not_finish(valid_pair):
    valid_pair.candidate["stage"] = "failed"
    valid_pair.candidate["completed"] = False

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INFRA_FAILURE"


def test_completed_result_requires_full_runtime_snapshot(valid_pair):
    valid_pair.candidate["runtime_snapshot"]["capture_phase"] = "identity_observed"
    valid_pair.candidate["runtime_snapshot"].pop("benchmark")

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("runtime snapshot" in reason for reason in result["reasons"])


def test_observed_runtime_mismatch_precedes_infrastructure_classification(valid_pair):
    failed = valid_pair.candidate
    failed["stage"] = "failed"
    failed["completed"] = False
    failed["error"] = "RuntimeError: benchmark setup failed"
    failed["rows"] = []
    failed.pop("patch_diagnostics")
    failed["runtime_snapshot"]["analyzer"]["context_window"] = 65536

    result = classify_result(valid_pair.base, failed)

    assert result["state"] == "INVALID"
    assert any("context_window" in reason for reason in result["reasons"])


@pytest.mark.parametrize(
    ("path", "value", "reason_fragment"),
    (
        (("analyzer", "declared_environment", "LOCAL_ANALYZER_TEMPERATURE"), "0.7", "declared_environment"),
        (("benchmark", "per_game_runtime_attributes"), {"max_runtime_s": 7920.0}, "per_game_runtime_attributes"),
        (("model", "config_sha256"), "0" * 64, "config_sha256"),
        (("model", "server_process", "alive"), False, "server process"),
        (("model", "server_process", "parsed_flags", "--model"), "/wrong/model", "--model"),
        (("bundle", "setup_commands_sha256"), "0" * 64, "setup_commands_sha256"),
        (("bundle", "dataset_mount_path"), "/kaggle/input/unrelated-bundle", "dataset_mount_path"),
    ),
)
def test_runtime_contamination_is_invalid(valid_pair, path, value, reason_fragment):
    target = valid_pair.candidate["runtime_snapshot"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any(reason_fragment in reason for reason in result["reasons"])


def test_authenticated_early_runtime_snapshot_can_classify_as_infrastructure(valid_pair):
    failed = valid_pair.candidate
    failed["stage"] = "failed"
    failed["completed"] = False
    failed["error"] = "RuntimeError: preamble failed"
    failed["rows"] = []
    failed.pop("patch_diagnostics")
    failed["runtime_snapshot"] = {
        "schema_version": 1,
        "capture_phase": "run_cell_started",
    }

    assert classify_result(valid_pair.base, failed)["state"] == "INFRA_FAILURE"


def test_authenticated_notebook_status_classifies_without_fabricated_evidence(valid_pair):
    from patch_closure_status import initial_status_artifact

    contract_fields = (
        "schema_version",
        "hypothesis",
        "arm",
        "arm_hypothesis",
        "pair_id",
        "execution_order",
        "arm_position",
        "arm_env",
        "source_base_sha256",
        "patch_sha256",
        "geometry",
        "identity",
    )
    contract = {
        field: copy.deepcopy(valid_pair.candidate[field]) for field in contract_fields
    }
    contract["result_path"] = "patch_closure_result.json"
    failed = initial_status_artifact(contract, "prepare_bundle")

    assert "behavior" not in failed
    assert "patch_diagnostics" not in failed
    assert classify_result(valid_pair.base, failed)["state"] == "INFRA_FAILURE"


def test_completed_status_envelope_is_invalid(valid_pair):
    """Only a result envelope may carry completed benchmark evidence."""
    valid_pair.candidate["artifact_kind"] = "status"

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("artifact_kind" in reason for reason in result["reasons"])


@pytest.mark.parametrize("artifact_kind", ("status", "result"))
def test_authenticated_incomplete_envelope_is_infrastructure_failure(
    valid_pair, artifact_kind
):
    """A durable early status and a partial result both remain non-verdicts."""
    failed = valid_pair.candidate
    failed["artifact_kind"] = artifact_kind
    failed["stage"] = "run_benchmark"
    failed["completed"] = False
    failed["error"] = "RuntimeError: benchmark worker stopped"
    failed["rows"] = []
    failed.pop("patch_diagnostics")

    assert classify_result(valid_pair.base, failed)["state"] == "INFRA_FAILURE"


def test_missing_artifact_kind_is_invalid(valid_pair):
    valid_pair.candidate.pop("artifact_kind")

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("artifact_kind" in reason for reason in result["reasons"])


def test_cross_arm_runtime_identity_ignores_mount_roots_but_not_stable_drift(valid_pair):
    assert valid_pair.base["runtime_snapshot"] != valid_pair.candidate["runtime_snapshot"]
    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "NO_GO"

    valid_pair.candidate["runtime_snapshot"]["model"]["models_api"]["cards"][0][
        "id"
    ] = "wrong/served-alias"
    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("runtime" in reason for reason in result["reasons"])


def test_zero_row_setup_error_is_infra_failure_after_envelope_authentication(valid_pair):
    failed = valid_pair.candidate
    failed["stage"] = "failed"
    failed["completed"] = False
    failed["error"] = "Traceback: RuntimeError: official environment setup failed"
    failed["rows"] = []
    failed.pop("patch_diagnostics")

    assert classify_result(valid_pair.base, failed)["state"] == "INFRA_FAILURE"


def test_partial_row_serve_error_is_infra_failure_after_envelope_authentication(valid_pair):
    failed = valid_pair.candidate
    failed["stage"] = "failed"
    failed["completed"] = False
    failed["error"] = "Traceback: RuntimeError: arcade server stopped"
    failed["rows"] = failed["rows"][:4]
    failed["patch_diagnostics"] = {"animation": {}, "graph": {}}

    assert classify_result(valid_pair.base, failed)["state"] == "INFRA_FAILURE"


@pytest.mark.parametrize("signal", ("error", "stage", "completed"))
def test_each_authenticated_infra_signal_precedes_partial_evidence(valid_pair, signal):
    failed = valid_pair.candidate
    failed["rows"] = failed["rows"][:4]
    failed["patch_diagnostics"] = {"animation": {}, "graph": {}}
    if signal == "error":
        failed["error"] = "RuntimeError: arcade server stopped"
    elif signal == "stage":
        failed["stage"] = "failed"
    else:
        failed["completed"] = False

    assert classify_result(valid_pair.base, failed)["state"] == "INFRA_FAILURE"


def test_incomplete_scorecard_benchmark_error_is_infra_failure(valid_pair):
    failed = valid_pair.candidate
    failed["stage"] = "failed"
    failed["completed"] = False
    failed["error"] = "Traceback: RuntimeError: benchmark worker crashed"
    failed["patch_diagnostics"]["scorecard"] = {
        "benchmark_exception": "RuntimeError: benchmark worker crashed",
        "benchmark_completed": False,
        "stale_close_count": None,
    }

    assert classify_result(valid_pair.base, failed)["state"] == "INFRA_FAILURE"


def test_explicit_benchmark_exception_is_infra_failure(valid_pair):
    scorecard = valid_pair.candidate["patch_diagnostics"]["scorecard"]
    scorecard["benchmark_exception"] = "RuntimeError: benchmark worker crashed"
    scorecard["benchmark_completed"] = False
    scorecard["safe"] = False

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INFRA_FAILURE"


@pytest.mark.parametrize("contamination", ("identity", "config"))
def test_infra_marker_cannot_hide_identity_or_config_contamination(valid_pair, contamination):
    failed = valid_pair.candidate
    failed["stage"] = "failed"
    failed["completed"] = False
    failed["error"] = "RuntimeError: setup failed"
    failed["rows"] = []
    failed.pop("patch_diagnostics")
    if contamination == "identity":
        failed["pair_id"] = "patch-closure-contaminated"
        failed["identity"]["pair_id"] = "patch-closure-contaminated"
    else:
        failed["arm_env"]["TAAF_HUD_MASK"] = "0"

    assert classify_result(valid_pair.base, failed)["state"] == "INVALID"


@pytest.mark.parametrize("completed", (None, 0, 1, 0.0, "false"))
def test_non_boolean_completed_marker_is_invalid(valid_pair, completed):
    valid_pair.candidate["completed"] = completed

    result = classify_result(valid_pair.base, valid_pair.candidate)

    assert result["state"] == "INVALID"
    assert any("completed must be a boolean" in reason for reason in result["reasons"])


def test_cli_prints_machine_readable_no_go_verdict(valid_pair, tmp_path, capsys):
    base_path = tmp_path / "base.json"
    candidate_path = tmp_path / "candidate.json"
    base_path.write_text(json.dumps(valid_pair.base))
    candidate_path.write_text(json.dumps(valid_pair.candidate))

    assert main([str(base_path), str(candidate_path)]) == 0

    assert json.loads(capsys.readouterr().out)["state"] == "NO_GO"


def test_cli_classifies_an_archived_pair_with_explicit_manifest(valid_pair, tmp_path, capsys):
    from patch_closure_identity import DEFAULT_PAIR_MANIFEST

    base_path = tmp_path / "base.json"
    candidate_path = tmp_path / "candidate.json"
    manifest_path = tmp_path / "archived-pair.json"
    base_path.write_text(json.dumps(valid_pair.base))
    candidate_path.write_text(json.dumps(valid_pair.candidate))
    manifest_path.write_bytes(DEFAULT_PAIR_MANIFEST.read_bytes())

    assert main(
        [
            "--pair-manifest",
            str(manifest_path),
            str(base_path),
            str(candidate_path),
        ]
    ) == 0

    assert json.loads(capsys.readouterr().out)["state"] == "NO_GO"
