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
BUILDER = HERE / "build_patch_closure.py"

MODEL_IDENTITY = {
    "dataset_source": "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot",
    "served_model_name": "vrfai/Qwen3.6-27B-FP8",
    "max_model_len": 65536,
}
BUNDLE_IDENTITY = {
    "dataset_source": "ahmedmobasher86/taaf-src-hybrid",
    "marker": "taaf-kaggle-bundle.json",
}
NOTEBOOK_CONTRACT_VERSION = 2


def _file_identity(path: Path) -> dict[str, str]:
    return {
        "path": str(path.relative_to(REPO)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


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
    return {
        "implementation_commit": commit,
        "source_base": _file_identity(SOURCE_BASE),
        "executables": {
            "builder": _file_identity(BUILDER),
            "patch": _file_identity(PATCHES),
            "probe": _file_identity(PROBE),
            "diagnostics": _file_identity(DIAGNOSTICS),
        },
        "notebook": {
            "contract_version": NOTEBOOK_CONTRACT_VERSION,
            "source": _file_identity(SOURCE_BASE),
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
