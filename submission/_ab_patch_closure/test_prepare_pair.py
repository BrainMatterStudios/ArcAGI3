import json
import random
import subprocess

import pytest


def _git(repo, *args):
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _committed_fixture(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Patch Gate Test")
    _git(repo, "config", "user.email", "patch-gate@example.invalid")
    tracked = repo / "tracked.txt"
    tracked.write_text("committed bytes\n")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "test fixture")
    return repo, tracked, _git(repo, "rev-parse", "HEAD")


def test_committed_identity_rejects_a_fake_commit(tmp_path):
    from patch_closure_identity import committed_file_identities

    repo, _, _ = _committed_fixture(tmp_path)

    with pytest.raises(ValueError, match="real Git commit"):
        committed_file_identities("0" * 40, {"fixture": "tracked.txt"}, repo=repo)


def test_committed_identity_hashes_commit_bytes_and_rejects_dirty_attribution(tmp_path):
    from patch_closure_identity import (
        assert_tracked_inputs_match_commit,
        committed_file_identities,
    )

    repo, tracked, commit = _committed_fixture(tmp_path)
    identity = committed_file_identities(commit, {"fixture": "tracked.txt"}, repo=repo)
    tracked.write_text("dirty working bytes\n")

    assert identity["fixture"]["sha256"] == (
        "e0dbdcfb8ed936862b774e13edce43c63160eb7bb852832e300544fbc9695d74"
    )
    with pytest.raises(ValueError, match="dirty tracked input.*tracked.txt"):
        assert_tracked_inputs_match_commit(commit, {"fixture": "tracked.txt"}, repo=repo)


def test_preparer_preregisters_and_binds_one_randomized_pair(tmp_path):
    from build_patch_closure import notebook_contract
    from patch_closure_identity import DEFAULT_PAIR_MANIFEST
    from prepare_pair import prepare_pair

    manifest_path = tmp_path / "pair-manifest.json"
    implementation_commit = json.loads(DEFAULT_PAIR_MANIFEST.read_text())["shared_identity"][
        "implementation_commit"
    ]
    prepared = prepare_pair(
        output_root=tmp_path / "kernels",
        manifest_path=manifest_path,
        rng=random.Random(0),
        pair_id_factory=lambda: "0123456789abcdef0123456789abcdef",
        _implementation_commit=implementation_commit,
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
    from patch_closure_identity import DEFAULT_PAIR_MANIFEST
    from prepare_pair import prepare_pair

    implementation_commit = json.loads(DEFAULT_PAIR_MANIFEST.read_text())["shared_identity"][
        "implementation_commit"
    ]
    prepared = prepare_pair(
        output_root=tmp_path / "kernels",
        manifest_path=tmp_path / "pair-manifest.json",
        _implementation_commit=implementation_commit,
    )

    pair_id = prepared["manifest"]["pair_id"]
    assert pair_id.startswith("patch-closure-")
    assert len(pair_id.removeprefix("patch-closure-")) == 32
    int(pair_id.removeprefix("patch-closure-"), 16)


def test_prepared_notebooks_byte_match_a_reload_regeneration(tmp_path):
    from build_patch_closure import build_arm
    from patch_closure_identity import DEFAULT_PAIR_MANIFEST, load_pair_manifest
    from prepare_pair import prepare_pair

    implementation_commit = json.loads(DEFAULT_PAIR_MANIFEST.read_text())["shared_identity"][
        "implementation_commit"
    ]
    output_root = tmp_path / "kernels"
    manifest_path = tmp_path / "pair-manifest.json"
    prepared = prepare_pair(
        output_root=output_root,
        manifest_path=manifest_path,
        rng=random.Random(0),
        pair_id_factory=lambda: "0123456789abcdef0123456789abcdef",
        _implementation_commit=implementation_commit,
    )
    before = {arm: prepared["artifacts"][arm].read_bytes() for arm in ("base", "candidate")}

    reloaded = load_pair_manifest(manifest_path)
    for arm in ("base", "candidate"):
        build_arm(arm, output_root=output_root, pair_manifest=reloaded)

    assert {
        arm: prepared["artifacts"][arm].read_bytes() for arm in ("base", "candidate")
    } == before
