#!/usr/bin/env python3
"""Verify the reviewed canonical pair without regenerating or mutating it."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

from build_patch_closure import notebook_contract
from patch_closure_identity import DEFAULT_PAIR_MANIFEST, REPO, load_pair_manifest, resolve_commit


PUSH_DIRECTORY_PATHS = (
    "submission/_ab_patch_closure/base",
    "submission/_ab_patch_closure/candidate",
)
EXPECTED_PUSH_PAYLOAD_PATHS = (
    "submission/_ab_patch_closure/base/kernel-metadata.json",
    "submission/_ab_patch_closure/base/patch-closure-base.ipynb",
    "submission/_ab_patch_closure/candidate/kernel-metadata.json",
    "submission/_ab_patch_closure/candidate/patch-closure-candidate.ipynb",
)
CANONICAL_ARTIFACT_PATHS = (
    "submission/_ab_patch_closure/pair-manifest.json",
    *EXPECTED_PUSH_PAYLOAD_PATHS,
)


def _git_bytes(repo: Path, *args: str) -> bytes:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
        ).stdout
    except subprocess.CalledProcessError as error:
        raise ValueError(f"git {' '.join(args)} failed") from error


def verify_artifact_bytes(
    artifact_commit: str,
    paths: Iterable[str],
    *,
    repo: Path = REPO,
) -> str:
    """Require current canonical artifacts to equal their reviewed commit bytes."""
    resolved = resolve_commit(artifact_commit, repo=repo)
    for path in paths:
        committed = _git_bytes(repo, "show", f"{resolved}:{path}")
        current_path = repo / path
        current = current_path.read_bytes() if current_path.is_file() else None
        if current != committed:
            raise ValueError(
                f"{path} does not byte-match canonical artifact commit {resolved}"
            )
    return resolved


def assert_complete_push_payload(
    artifact_commit: str,
    *,
    repo: Path = REPO,
) -> None:
    """Require both reviewed and current tracked push payloads to be complete."""
    resolved = resolve_commit(artifact_commit, repo=repo)
    expected = set(EXPECTED_PUSH_PAYLOAD_PATHS)
    tracked_sets = {
        "canonical commit": set(
            _git_bytes(
                repo,
                "ls-tree",
                "-r",
                "--name-only",
                resolved,
                "--",
                *PUSH_DIRECTORY_PATHS,
            )
            .decode()
            .splitlines()
        ),
        "current checkout": set(
            _git_bytes(repo, "ls-files", "--", *PUSH_DIRECTORY_PATHS)
            .decode()
            .splitlines()
        ),
    }
    for location, tracked in tracked_sets.items():
        unexpected = sorted(tracked - expected)
        missing = sorted(expected - tracked)
        if unexpected or missing:
            details = []
            if unexpected:
                details.append("unexpected tracked push payload: " + ", ".join(unexpected))
            if missing:
                details.append("missing tracked push payload: " + ", ".join(missing))
            raise ValueError(f"{location} push payload is not canonical; " + "; ".join(details))


def assert_clean_tracked_worktree(*, repo: Path = REPO) -> None:
    """Reject any staged or unstaged tracked drift; untracked files are ignored."""
    status = _git_bytes(repo, "status", "--porcelain=v1", "--untracked-files=no")
    if status.strip():
        raise ValueError(
            "tracked worktree drift must be zero before using the canonical pair:\n"
            + status.decode("utf-8", errors="replace")
        )


def derive_canonical_artifact_commit(
    manifest_path: Path = DEFAULT_PAIR_MANIFEST,
    *,
    repo: Path = REPO,
) -> str:
    relative = str(Path(manifest_path).resolve().relative_to(repo.resolve()))
    commit = _git_bytes(repo, "log", "-1", "--format=%H", "--", relative).decode().strip()
    if not commit:
        raise ValueError(f"no canonical artifact commit contains {relative}")
    return resolve_commit(commit, repo=repo)


def verify_canonical_pair(artifact_commit: str | None = None) -> dict:
    """Verify canonical bytes, clean tracked state, manifest and notebook bindings."""
    resolved = verify_artifact_bytes(
        artifact_commit or derive_canonical_artifact_commit(),
        CANONICAL_ARTIFACT_PATHS,
    )
    assert_complete_push_payload(resolved)
    assert_clean_tracked_worktree()
    pair = load_pair_manifest()
    contracts = {
        arm: notebook_contract(
            REPO / f"submission/_ab_patch_closure/{arm}/patch-closure-{arm}.ipynb"
        )
        for arm in ("base", "candidate")
    }
    for arm, contract in contracts.items():
        if not (
            contract["pair_id"] == pair["pair_id"]
            and contract["execution_order"] == pair["execution_order"]
            and contract["arm_position"] == pair["positions"][arm]
            and contract["identity"]["shared"] == pair["shared_identity"]
        ):
            raise ValueError(f"{arm} notebook is not bound to the canonical pair manifest")
    return {"artifact_commit": resolved, "pair": pair}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-commit")
    args = parser.parse_args(argv)
    verified = verify_canonical_pair(args.artifact_commit)
    pair = verified["pair"]
    print(f"canonical_artifact_commit={verified['artifact_commit']}")
    print(f"pair_id={pair['pair_id']}")
    print("execution_order=" + ",".join(pair["execution_order"]))
    print("tracked_drift=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
