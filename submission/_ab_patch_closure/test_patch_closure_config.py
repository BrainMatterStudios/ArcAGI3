import copy
import json
from types import SimpleNamespace

import pytest

from classify import classify_result, main
from patch_closure_config import ARM_ENV


def test_generated_arm_delta_enables_only_the_approved_runtime_mechanisms():
    base = ARM_ENV["base"]
    candidate = ARM_ENV["candidate"]

    delta = {
        key: (base.get(key), candidate.get(key))
        for key in base | candidate
        if base.get(key) != candidate.get(key)
    }

    assert delta == {
        "TAAF_WATCHDOG_STALL_S": ("900", "600"),
        "TAAF_ANIMATION": ("0", "1"),
        "TAAF_GRAPH": ("0", "1"),
    }


@pytest.fixture
def valid_pair():
    sources = ("cn04", "dc22", "g50t", "lf52", "ls20", "m0r0", "sk48", "tr87", "wa30",
               "su15", "tu93", "ft09")
    rows_by_source = {source: {"levels": 0} for source in sources}
    rows_by_source.update({
        "su15": {"levels": 1},
        "tu93": {"levels": 1},
        "ft09": {"levels": 3},
    })
    result = {
        "schema_version": 1,
        "stage": "done",
        "identity": {"source_base_sha256": "base", "patch_sha256": "patch"},
        "rows_by_source": rows_by_source,
        "patch_diagnostics": {
            "animation": {"captured_multi_frame_runs": 5, "queried_runs": 1},
            "graph": {"grinder_age_triggers": 1},
            "scorecard": {"stale_close_count": 0},
        },
    }
    return SimpleNamespace(base=result, candidate=copy.deepcopy(result))


def test_go_on_two_new_target_unlocks(valid_pair):
    valid_pair.candidate["rows_by_source"]["dc22"]["levels"] = 1
    valid_pair.candidate["rows_by_source"]["m0r0"]["levels"] = 1

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "GO"


def test_go_on_six_non_ft09_levels_without_animation_queries(valid_pair):
    valid_pair.base["rows_by_source"]["dc22"]["levels"] = 1
    valid_pair.candidate["rows_by_source"]["dc22"]["levels"] = 7
    valid_pair.candidate["patch_diagnostics"]["animation"]["queried_runs"] = 0

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "GO"


def test_ft09_gain_does_not_satisfy_the_six_level_criterion(valid_pair):
    valid_pair.candidate["rows_by_source"]["ft09"]["levels"] = 9

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "NO_GO"


def test_no_go_when_su15_regresses_two_levels_despite_target_unlocks(valid_pair):
    valid_pair.candidate["rows_by_source"]["dc22"]["levels"] = 1
    valid_pair.candidate["rows_by_source"]["m0r0"]["levels"] = 1
    valid_pair.base["rows_by_source"]["su15"]["levels"] = 3

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "NO_GO"


def test_invalid_when_identity_proof_is_missing(valid_pair):
    del valid_pair.candidate["identity"]

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INVALID"


def test_infra_failure_when_a_run_does_not_finish(valid_pair):
    valid_pair.candidate["stage"] = "failed"

    assert classify_result(valid_pair.base, valid_pair.candidate)["state"] == "INFRA_FAILURE"


def test_cli_prints_machine_readable_no_go_verdict(valid_pair, tmp_path, capsys):
    base_path = tmp_path / "base.json"
    candidate_path = tmp_path / "candidate.json"
    base_path.write_text(json.dumps(valid_pair.base))
    candidate_path.write_text(json.dumps(valid_pair.candidate))

    assert main([str(base_path), str(candidate_path)]) == 0

    assert json.loads(capsys.readouterr().out)["state"] == "NO_GO"
