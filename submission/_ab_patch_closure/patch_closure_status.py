"""Authenticated early status artifacts for generated patch-closure notebooks."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Mapping


STATUS_SCHEMA_VERSION = 1
NOTEBOOK_STARTED_SNAPSHOT = {
    "schema_version": 1,
    "capture_phase": "notebook_started",
}


def initial_status_artifact(
    contract: Mapping[str, Any], stage: str
) -> dict[str, Any]:
    """Return one immutable-identity-bound, incomplete status envelope."""
    return {
        **copy.deepcopy(dict(contract)),
        "identity": copy.deepcopy(contract["identity"]),
        "artifact_kind": "status",
        "status_schema_version": STATUS_SCHEMA_VERSION,
        "source_game_versions": {},
        "runtime_snapshot": copy.deepcopy(NOTEBOOK_STARTED_SNAPSHOT),
        "rows": [],
        "stage": str(stage),
        "completed": False,
        "error": None,
    }


def atomic_write_status(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically replace the public result path with complete JSON bytes."""
    result_path = Path(path)
    temporary = result_path.with_name(f".{result_path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    )
    os.replace(temporary, result_path)
