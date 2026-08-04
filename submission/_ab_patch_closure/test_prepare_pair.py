import json
import random


def test_preparer_preregisters_and_binds_one_randomized_pair(tmp_path):
    from build_patch_closure import notebook_contract
    from prepare_pair import prepare_pair

    manifest_path = tmp_path / "pair-manifest.json"
    prepared = prepare_pair(
        output_root=tmp_path / "kernels",
        manifest_path=manifest_path,
        rng=random.Random(0),
        pair_id_factory=lambda: "0123456789abcdef0123456789abcdef",
    )

    persisted = json.loads(manifest_path.read_text())
    assert persisted == prepared["manifest"]
    assert persisted["pair_id"] == "patch-closure-0123456789abcdef0123456789abcdef"
    assert persisted["execution_order"] == ["base", "candidate"]
    assert persisted["positions"] == {"base": 1, "candidate": 2}

    contracts = {
        arm: notebook_contract(prepared["artifacts"][arm])
        for arm in ("base", "candidate")
    }
    for arm, contract in contracts.items():
        assert contract["pair_id"] == persisted["pair_id"]
        assert contract["execution_order"] == persisted["execution_order"]
        assert contract["arm_position"] == persisted["positions"][arm]
        assert contract["identity"]["shared"] == persisted["shared_identity"]
        assert contract["identity"]["expected_arm_env"] == contract["arm_env"]
    assert {contracts["base"]["arm_position"], contracts["candidate"]["arm_position"]} == {1, 2}


def test_preparer_default_pair_id_has_cryptographic_entropy_shape(tmp_path):
    from prepare_pair import prepare_pair

    prepared = prepare_pair(
        output_root=tmp_path / "kernels",
        manifest_path=tmp_path / "pair-manifest.json",
    )

    pair_id = prepared["manifest"]["pair_id"]
    assert pair_id.startswith("patch-closure-")
    assert len(pair_id.removeprefix("patch-closure-")) == 32
    int(pair_id.removeprefix("patch-closure-"), 16)
