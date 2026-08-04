import json
from pathlib import Path

from build_patch_closure import build_arm, notebook_contract
from patch_closure_config import BASE_ENV, CANDIDATE_ENV


def test_built_notebooks_share_base_hash_and_differ_only_in_arm_env(tmp_path):
    base = build_arm("base", output_root=tmp_path)
    candidate = build_arm("candidate", output_root=tmp_path)

    base_contract = notebook_contract(base)
    candidate_contract = notebook_contract(candidate)

    assert base_contract["source_base_sha256"] == candidate_contract["source_base_sha256"]
    assert base_contract["arm_env"] == BASE_ENV
    assert candidate_contract["arm_env"] == CANDIDATE_ENV


def test_built_notebook_result_contract_freezes_geometry_identity_and_evidence(tmp_path):
    notebook = build_arm("candidate", output_root=tmp_path)
    contract = notebook_contract(notebook)

    assert contract["result_path"] == "patch_closure_result.json"
    assert contract["schema_version"] == 1
    assert contract["hypothesis"] == "patch-closure-2026-08-04"
    assert contract["arm"] == "candidate"
    assert contract["geometry"] == {"clones": 28, "per_game_s": 7920, "concurrency": 28}
    assert contract["identity"] == {
        "source_base_sha256": contract["source_base_sha256"],
        "patch_sha256": contract["patch_sha256"],
    }
    assert contract["evidence"] == {
        "patches_applied": True,
        "behavior_probe": True,
        "completed": True,
        "patch_diagnostics": True,
    }


def test_metadata_is_private_commit_kernel():
    for arm in ("base", "candidate"):
        meta = json.loads(
            Path(f"submission/_ab_patch_closure/{arm}/kernel-metadata.json").read_text()
        )
        assert meta["is_private"] is True
        assert meta["enable_internet"] is False
        assert meta["machine_shape"] == "NvidiaRtxPro6000"
