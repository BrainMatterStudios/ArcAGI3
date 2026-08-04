import copy
import json
from types import SimpleNamespace

import pytest

from classify import classify_result, main
from patch_closure_config import ARM_ENV, ARM_HYPOTHESIS, HYPOTHESIS
from patch_closure_identity import load_pair_manifest


OFFICIAL_SOURCES = (
    "ls20", "su15", "m0r0", "sk48", "wa30", "re86", "tn36", "tr87", "vc33",
    "cd82", "sc25", "lp85", "lf52", "tu93", "ar25", "sp80", "bp35", "cn04",
    "dc22", "ft09", "g50t", "ka59", "r11l", "s5i5", "sb26",
)
CLONE_IDS = [f"k{index:03d}" for index in range(28)]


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
    sources = OFFICIAL_SOURCES + OFFICIAL_SOURCES[:3]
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
        "rows": [
            {
                "clone_id": f"k{index:03d}",
                "source_game": source,
                "levels_completed": 0,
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
