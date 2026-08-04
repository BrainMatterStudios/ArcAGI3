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


def _canonical_fixture(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Patch Gate Test")
    _git(repo, "config", "user.email", "patch-gate@example.invalid")
    paths = {
        "manifest": "pair-manifest.json",
        "base_notebook": "base.ipynb",
        "candidate_notebook": "candidate.ipynb",
    }
    for name, path in paths.items():
        (repo / path).write_text(f"{name}\n")
    _git(repo, "add", *paths.values())
    _git(repo, "commit", "-q", "-m", "canonical pair")
    return repo, paths, _git(repo, "rev-parse", "HEAD")


def _canonical_push_payload_fixture(tmp_path):
    repo = tmp_path / "payload-repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Patch Gate Test")
    _git(repo, "config", "user.email", "patch-gate@example.invalid")
    paths = (
        "submission/_ab_patch_closure/pair-manifest.json",
        "submission/_ab_patch_closure/base/kernel-metadata.json",
        "submission/_ab_patch_closure/base/patch-closure-base.ipynb",
        "submission/_ab_patch_closure/candidate/kernel-metadata.json",
        "submission/_ab_patch_closure/candidate/patch-closure-candidate.ipynb",
    )
    for path in paths:
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"canonical {path}\n")
    _git(repo, "add", *paths)
    _git(repo, "commit", "-q", "-m", "canonical push payload")
    return repo, paths, _git(repo, "rev-parse", "HEAD")


def test_canonical_artifact_verifier_rejects_worktree_drift(tmp_path):
    from verify_pair import verify_artifact_bytes

    repo, paths, commit = _canonical_fixture(tmp_path)
    verify_artifact_bytes(commit, paths.values(), repo=repo)
    (repo / paths["candidate_notebook"]).write_text("unreviewed candidate\n")

    with pytest.raises(ValueError, match="candidate.ipynb.*canonical artifact commit"):
        verify_artifact_bytes(commit, paths.values(), repo=repo)


def test_canonical_artifact_verifier_requires_zero_tracked_drift(tmp_path):
    from verify_pair import assert_clean_tracked_worktree

    repo, _, _ = _canonical_fixture(tmp_path)
    (repo / "unrelated.txt").write_text("tracked later\n")
    _git(repo, "add", "unrelated.txt")

    with pytest.raises(ValueError, match="tracked worktree drift"):
        assert_clean_tracked_worktree(repo=repo)


@pytest.mark.parametrize("arm", ("base", "candidate"))
def test_pinned_verifier_rejects_clean_postcanonical_metadata_change(tmp_path, arm):
    from verify_pair import CANONICAL_ARTIFACT_PATHS, verify_artifact_bytes

    repo, _, canonical_commit = _canonical_push_payload_fixture(tmp_path)
    metadata_path = f"submission/_ab_patch_closure/{arm}/kernel-metadata.json"
    (repo / metadata_path).write_text('{"code_file": "unreviewed.ipynb"}\n')
    _git(repo, "add", metadata_path)
    _git(repo, "commit", "-q", "-m", "unreviewed metadata change")
    assert _git(repo, "status", "--porcelain=v1", "--untracked-files=no") == ""

    with pytest.raises(
        ValueError,
        match=rf"{arm}/kernel-metadata.json.*canonical artifact commit",
    ):
        verify_artifact_bytes(canonical_commit, CANONICAL_ARTIFACT_PATHS, repo=repo)


def test_push_payload_verifier_rejects_clean_added_tracked_file(tmp_path):
    from verify_pair import assert_complete_push_payload

    repo, _, canonical_commit = _canonical_push_payload_fixture(tmp_path)
    added_path = "submission/_ab_patch_closure/candidate/unreviewed.txt"
    (repo / added_path).write_text("unreviewed payload\n")
    _git(repo, "add", added_path)
    _git(repo, "commit", "-q", "-m", "add unreviewed payload")
    assert _git(repo, "status", "--porcelain=v1", "--untracked-files=no") == ""

    with pytest.raises(ValueError, match="unexpected tracked push payload.*unreviewed.txt"):
        assert_complete_push_payload(canonical_commit, repo=repo)
