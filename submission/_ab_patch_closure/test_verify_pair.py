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
