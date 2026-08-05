"""Immutable local provenance for one prepared patch-closure pair."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

from patch_closure_config import ARM_ENV, ARM_HYPOTHESIS, HYPOTHESIS


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_PAIR_MANIFEST = HERE / "pair-manifest.json"
SOURCE_BASE = REPO / "submission/_rig/base/rig-base.ipynb"
PATCHES = REPO / "submission/_duck_patched/duck_patches.py"
PROBE = REPO / "submission/_rig/behav_probe.py"
DIAGNOSTICS = HERE / "patch_closure_diagnostics.py"
RUNTIME = HERE / "patch_closure_runtime.py"
STATUS = HERE / "patch_closure_status.py"
BUILDER = HERE / "build_patch_closure.py"
CONFIG = HERE / "patch_closure_config.py"
IDENTITY = HERE / "patch_closure_identity.py"
CLASSIFIER = HERE / "classify.py"
PREPARER = HERE / "prepare_pair.py"
VERIFIER = HERE / "verify_pair.py"

TRACKED_INPUT_PATHS: dict[str, str] = {
    "source_base": str(SOURCE_BASE.relative_to(REPO)),
    "builder": str(BUILDER.relative_to(REPO)),
    "patch": str(PATCHES.relative_to(REPO)),
    "probe": str(PROBE.relative_to(REPO)),
    "diagnostics": str(DIAGNOSTICS.relative_to(REPO)),
    "runtime": str(RUNTIME.relative_to(REPO)),
    "status": str(STATUS.relative_to(REPO)),
    "config": str(CONFIG.relative_to(REPO)),
    "identity": str(IDENTITY.relative_to(REPO)),
    "classifier": str(CLASSIFIER.relative_to(REPO)),
    "preparer": str(PREPARER.relative_to(REPO)),
    "verifier": str(VERIFIER.relative_to(REPO)),
}

MODEL_IDENTITY = {
    "dataset_source": "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot",
    "served_model_name": "vrfai/Qwen3.6-27B-FP8",
    "max_model_len": 65536,
}
BUNDLE_IDENTITY = {
    "dataset_source": "ahmedmobasher86/taaf-src-hybrid",
    "marker": "taaf-kaggle-bundle.json",
}
NOTEBOOK_CONTRACT_VERSION = 4


def resolve_commit(commit: str, *, repo: Path = REPO) -> str:
    """Resolve ``commit`` to one real Git commit object."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except subprocess.CalledProcessError as error:
        raise ValueError(f"implementation_commit is not a real Git commit: {commit!r}") from error


def _committed_bytes(commit: str, path: str, *, repo: Path) -> bytes:
    try:
        return subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=repo,
            check=True,
            capture_output=True,
        ).stdout
    except subprocess.CalledProcessError as error:
        raise ValueError(f"tracked input {path!r} is absent from commit {commit}") from error


def committed_file_identities(
    commit: str,
    tracked_paths: Mapping[str, str],
    *,
    repo: Path = REPO,
) -> dict[str, dict[str, str]]:
    """Hash tracked input bytes exactly as stored in one real commit."""
    resolved = resolve_commit(commit, repo=repo)
    return {
        name: {
            "path": path,
            "sha256": hashlib.sha256(
                _committed_bytes(resolved, path, repo=repo)
            ).hexdigest(),
        }
        for name, path in tracked_paths.items()
    }


def assert_tracked_inputs_match_commit(
    commit: str,
    tracked_paths: Mapping[str, str] = TRACKED_INPUT_PATHS,
    *,
    repo: Path = REPO,
) -> None:
    """Reject dirty/missing relevant inputs instead of misattributing their bytes."""
    identities = committed_file_identities(commit, tracked_paths, repo=repo)
    for name, identity in identities.items():
        path = identity["path"]
        current_path = repo / path
        current_hash = (
            hashlib.sha256(current_path.read_bytes()).hexdigest()
            if current_path.is_file()
            else None
        )
        if current_hash != identity["sha256"]:
            raise ValueError(
                f"dirty tracked input {path!r} does not byte-match implementation commit "
                f"{resolve_commit(commit, repo=repo)}"
            )


def current_commit() -> str:
    """Return the local source commit bound by a newly prepared pair."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def expected_shared_identity(commit: str) -> dict[str, Any]:
    """Build the exact locally-verifiable identity shared by both arms."""
    resolved = resolve_commit(commit)
    tracked = committed_file_identities(resolved, TRACKED_INPUT_PATHS)
    return {
        "implementation_commit": resolved,
        "source_base": tracked["source_base"],
        "executables": {
            name: tracked[name]
            for name in (
                "builder",
                "patch",
                "probe",
                "diagnostics",
                "runtime",
                "status",
                "config",
                "identity",
                "classifier",
                "preparer",
                "verifier",
            )
        },
        "notebook": {
            "contract_version": NOTEBOOK_CONTRACT_VERSION,
            "source": tracked["source_base"],
        },
        "model": dict(MODEL_IDENTITY),
        "bundle": dict(BUNDLE_IDENTITY),
    }


def validate_pair_manifest(value: Any) -> dict[str, Any]:
    """Validate and normalize a locally preregistered pair manifest."""
    if not isinstance(value, Mapping):
        raise ValueError("pair manifest must be a JSON object")
    manifest = dict(value)
    pair_id = manifest.get("pair_id")
    order = manifest.get("execution_order")
    positions = manifest.get("positions")
    if not isinstance(pair_id, str) or not pair_id.startswith("patch-closure-"):
        raise ValueError("pair manifest requires a patch-closure pair_id")
    if not isinstance(order, list) or sorted(order) != ["base", "candidate"] or len(order) != 2:
        raise ValueError("pair manifest execution_order must contain base and candidate exactly once")
    expected_positions = {arm: order.index(arm) + 1 for arm in order}
    if positions != expected_positions:
        raise ValueError("pair manifest positions must match its execution_order")
    if manifest.get("hypothesis") != HYPOTHESIS:
        raise ValueError("pair manifest has the wrong hypothesis")
    commit = manifest.get("shared_identity", {}).get("implementation_commit")
    if not isinstance(commit, str) or not commit:
        raise ValueError("pair manifest requires an implementation commit")
    if manifest.get("shared_identity") != expected_shared_identity(commit):
        raise ValueError("pair manifest shared identity does not match local immutable inputs")
    assert_tracked_inputs_match_commit(commit)
    expected_arms = {
        arm: {
            "hypothesis": ARM_HYPOTHESIS[arm],
            "expected_environment": dict(ARM_ENV[arm]),
        }
        for arm in ("base", "candidate")
    }
    if manifest.get("arms") != expected_arms:
        raise ValueError("pair manifest arm hypotheses or environments do not match local contracts")
    return manifest


def load_pair_manifest(path: Path = DEFAULT_PAIR_MANIFEST) -> dict[str, Any]:
    return validate_pair_manifest(json.loads(Path(path).read_text()))
