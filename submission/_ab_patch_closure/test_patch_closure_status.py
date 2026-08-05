import json
from pathlib import Path

import pytest

from build_patch_closure import build_arm, notebook_contract


def _contract(tmp_path, arm="candidate"):
    notebook = build_arm(arm, output_root=tmp_path / "notebook")
    return notebook_contract(notebook)


def test_initial_status_authenticates_without_fabricating_unavailable_evidence(tmp_path):
    from patch_closure_status import initial_status_artifact

    contract = _contract(tmp_path)

    artifact = initial_status_artifact(contract, "install_arc_runtime")

    assert {key: artifact[key] for key in contract} == contract
    assert artifact["identity"] == contract["identity"]
    assert artifact["artifact_kind"] == "status"
    assert artifact["status_schema_version"] == 1
    assert artifact["runtime_snapshot"] == {
        "schema_version": 1,
        "capture_phase": "notebook_started",
    }
    assert artifact["source_game_versions"] == {}
    assert artifact["rows"] == []
    assert artifact["stage"] == "install_arc_runtime"
    assert artifact["completed"] is False
    assert artifact["error"] is None
    assert "behavior" not in artifact
    assert "patch_diagnostics" not in artifact


def test_atomic_status_write_replaces_the_complete_json_artifact(tmp_path):
    from patch_closure_status import atomic_write_status, initial_status_artifact

    result_path = tmp_path / "patch_closure_result.json"
    result_path.write_text('{"stale": true}\n')
    artifact = initial_status_artifact(_contract(tmp_path), "prepare_bundle")

    atomic_write_status(result_path, artifact)

    assert json.loads(result_path.read_text()) == artifact
    assert not (tmp_path / ".patch_closure_result.json.tmp").exists()


def test_atomic_status_write_preserves_previous_artifact_when_replace_fails(
    tmp_path, monkeypatch
):
    import patch_closure_status

    result_path = tmp_path / "patch_closure_result.json"
    previous = {"stage": "resolve_inputs", "completed": False}
    result_path.write_text(json.dumps(previous) + "\n")
    artifact = initial = patch_closure_status.initial_status_artifact(
        _contract(tmp_path), "prepare_bundle"
    )

    def fail_replace(source, target):
        raise OSError("injected replace failure")

    monkeypatch.setattr(patch_closure_status.os, "replace", fail_replace)

    with pytest.raises(OSError, match="injected replace failure"):
        patch_closure_status.atomic_write_status(result_path, artifact)

    assert json.loads(result_path.read_text()) == previous
    assert initial["stage"] == "prepare_bundle"
