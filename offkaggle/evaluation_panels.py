"""Fail-closed panel splitting and one-use access accounting.

Public summaries deliberately omit environment and family identities.  The
manifest is the immutable authority; the ledger stores only its digest and a
hash-chained sequence of access events.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable


LEDGER_SCHEMA_VERSION = 1
PROTECTED_OFFICIAL_GAME_COUNT = 18


class PanelAccessError(RuntimeError):
    """Raised without embedding protected panel identities."""


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _content_sha256(path: Path) -> str:
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if not path.is_dir():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    files = sorted(
        item for item in path.rglob("*")
        if item.is_file()
        and "__pycache__" not in item.relative_to(path).parts
        and item.suffix != ".pyc"
    )
    if not files:
        raise ValueError("environment directory has no pinnable files")
    for item in files:
        relative = item.relative_to(path).as_posix().encode("utf-8")
        content = item.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


@dataclass(frozen=True)
class PinnedEnvironment:
    identity: str
    family: str
    path: Path
    content_sha256: str

    @classmethod
    def from_file(cls, *, identity: str, family: str, path: Path) -> "PinnedEnvironment":
        return cls.from_path(identity=identity, family=family, path=path)

    @classmethod
    def from_path(cls, *, identity: str, family: str, path: Path) -> "PinnedEnvironment":
        if not identity or not family:
            raise ValueError("identity and family must be nonempty")
        resolved = Path(path)
        return cls(
            identity=identity,
            family=family,
            path=resolved,
            content_sha256=_content_sha256(resolved),
        )

    def verify_content(self) -> bool:
        try:
            return _content_sha256(self.path) == self.content_sha256
        except (OSError, ValueError):
            return False


@dataclass(frozen=True)
class SplitManifest:
    records: tuple[PinnedEnvironment, ...]
    development_ids: tuple[str, ...]
    final_ids: tuple[str, ...]
    protected_official_ids: tuple[str, ...]
    protected_official_sha256: str
    status: str
    minimum_games_per_fold: int
    manifest_sha256: str

    @property
    def development_count(self) -> int:
        return len(self.development_ids)

    @property
    def final_count(self) -> int:
        return len(self.final_ids)

    @property
    def final_state(self) -> str:
        return "unopened"

    def verify_content(self) -> tuple[str, ...]:
        for record in self.records:
            if not record.path.exists():
                return ("content_unavailable",)
            if not record.verify_content():
                return ("content_hash_mismatch",)
        return ()

    def ordinary_summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "manifest_sha256": self.manifest_sha256,
            "candidate_game_count": len(self.records),
            "candidate_family_count": len({record.family for record in self.records}),
            "development_game_count": self.development_count,
            "final_game_count": self.final_count,
            "final_state": "unopened",
            "protected_official_validation": {
                "game_count": PROTECTED_OFFICIAL_GAME_COUNT,
                "classification": "protected_official_validation",
                "identity_exposure": "withheld",
            },
        }


def _manifest_payload(
    records: tuple[PinnedEnvironment, ...],
    development_ids: tuple[str, ...],
    final_ids: tuple[str, ...],
    protected_official_ids: tuple[str, ...],
    status: str,
    minimum_games_per_fold: int,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "records": [
            {
                "identity": record.identity,
                "family": record.family,
                "content_sha256": record.content_sha256,
            }
            for record in sorted(records, key=lambda item: item.identity)
        ],
        "development_ids": sorted(development_ids),
        "final_ids": sorted(final_ids),
        "protected_official_ids": sorted(protected_official_ids),
        "status": status,
        "minimum_games_per_fold": minimum_games_per_fold,
        "protected_official_validation": {
            "game_count": PROTECTED_OFFICIAL_GAME_COUNT,
            "classification": "protected_official_validation",
        },
    }


def _validated_records(records: Iterable[PinnedEnvironment]) -> tuple[PinnedEnvironment, ...]:
    frozen = tuple(records)
    identities = [record.identity for record in frozen]
    if len(set(identities)) != len(identities):
        raise ValueError("environment identities must be unique")
    for record in frozen:
        if len(record.content_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in record.content_sha256
        ):
            raise ValueError("content hash must be lowercase SHA-256")
    return frozen


def create_split_manifest(
    records: Iterable[PinnedEnvironment],
    *,
    development_ids: Iterable[str],
    final_ids: Iterable[str],
    protected_official_ids: Iterable[str],
    minimum_games_per_fold: int = 7,
) -> SplitManifest:
    """Create a pinned manifest, rejecting family leakage and weak folds."""
    frozen = _validated_records(records)
    development = tuple(development_ids)
    final = tuple(final_ids)
    official = tuple(protected_official_ids)
    if len(official) != PROTECTED_OFFICIAL_GAME_COUNT or len(set(official)) != len(official):
        raise ValueError("protected official validation requires exactly 18 unique games")
    if minimum_games_per_fold < 1:
        raise ValueError("minimum_games_per_fold must be positive")
    known = {record.identity for record in frozen}
    if set(development) & set(final):
        raise ValueError("an environment cannot occur in both folds")
    if set(development) | set(final) != known:
        raise ValueError("folds must partition every pinned environment")
    if len(development) < minimum_games_per_fold or len(final) < minimum_games_per_fold:
        raise ValueError("folds do not meet the minimum useful panel size")
    family_by_id = {record.identity: record.family for record in frozen}
    if {family_by_id[item] for item in development} & {family_by_id[item] for item in final}:
        raise ValueError("family leakage across development and final folds")
    status = "ready"
    digest = _canonical_sha256(
        _manifest_payload(
            frozen, development, final, official, status, minimum_games_per_fold
        )
    )
    return SplitManifest(
        records=frozen,
        development_ids=tuple(sorted(development)),
        final_ids=tuple(sorted(final)),
        protected_official_ids=tuple(sorted(official)),
        protected_official_sha256=hashlib.sha256(json.dumps(
            sorted(official), separators=(",", ":")
        ).encode("utf-8")).hexdigest(),
        status=status,
        minimum_games_per_fold=minimum_games_per_fold,
        manifest_sha256=digest,
    )


def audit_panel_capacity(
    records: Iterable[PinnedEnvironment],
    *,
    protected_official_ids: Iterable[str],
    minimum_games_per_fold: int = 7,
) -> SplitManifest:
    """Fail closed unless two family-separated folds can meet the frozen floor.

    Insufficient panels deliberately receive no fold assignment, keeping the
    prospective final fold unopened rather than silently weakening the design.
    """
    frozen = _validated_records(records)
    official = tuple(protected_official_ids)
    if len(official) != PROTECTED_OFFICIAL_GAME_COUNT or len(set(official)) != len(official):
        raise ValueError("protected official validation requires exactly 18 unique games")
    if minimum_games_per_fold < 1:
        raise ValueError("minimum_games_per_fold must be positive")
    family_count = len({record.family for record in frozen})
    if len(frozen) < 2 * minimum_games_per_fold or family_count < 2:
        status = "insufficient_panel"
        development: tuple[str, ...] = ()
        final: tuple[str, ...] = ()
        digest = _canonical_sha256(
            _manifest_payload(
                frozen, development, final, official, status, minimum_games_per_fold
            )
        )
        return SplitManifest(
            records=frozen,
            development_ids=development,
            final_ids=final,
            protected_official_ids=tuple(sorted(official)),
            protected_official_sha256=hashlib.sha256(json.dumps(
                sorted(official), separators=(",", ":")
            ).encode("utf-8")).hexdigest(),
            status=status,
            minimum_games_per_fold=minimum_games_per_fold,
            manifest_sha256=digest,
        )

    by_family: dict[str, list[PinnedEnvironment]] = {}
    for record in frozen:
        by_family.setdefault(record.family, []).append(record)
    ordered_families = sorted(
        by_family,
        key=lambda family: _canonical_sha256({
            "family": family,
            "pins": sorted(item.content_sha256 for item in by_family[family]),
        }),
    )
    development_list: list[str] = []
    final_list: list[str] = []
    for family in ordered_families:
        target = development_list if len(development_list) <= len(final_list) else final_list
        target.extend(record.identity for record in by_family[family])
    if min(len(development_list), len(final_list)) < minimum_games_per_fold:
        status = "insufficient_panel"
        development = ()
        final = ()
        digest = _canonical_sha256(
            _manifest_payload(
                frozen, development, final, official, status, minimum_games_per_fold
            )
        )
        return SplitManifest(
            records=frozen,
            development_ids=development,
            final_ids=final,
            protected_official_ids=tuple(sorted(official)),
            protected_official_sha256=hashlib.sha256(json.dumps(
                sorted(official), separators=(",", ":")
            ).encode("utf-8")).hexdigest(),
            status=status,
            minimum_games_per_fold=minimum_games_per_fold,
            manifest_sha256=digest,
        )
    return create_split_manifest(
        frozen,
        development_ids=development_list,
        final_ids=final_list,
        protected_official_ids=official,
        minimum_games_per_fold=minimum_games_per_fold,
    )


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


class AccessLedger:
    def __init__(self, path: Path):
        self.path = Path(path)

    def _read_verified(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PanelAccessError("access ledger is unavailable or malformed") from exc
        if payload.get("schema_version") != LEDGER_SCHEMA_VERSION:
            raise PanelAccessError("access ledger schema is invalid")
        events = payload.get("events")
        if not isinstance(events, list):
            raise PanelAccessError("access ledger event chain is invalid")
        previous = None
        for sequence, event in enumerate(events):
            if not isinstance(event, dict):
                raise PanelAccessError("access ledger event chain is invalid")
            supplied = event.get("event_sha256")
            body = {key: value for key, value in event.items() if key != "event_sha256"}
            if (
                body.get("sequence") != sequence
                or body.get("previous_event_sha256") != previous
                or supplied != _canonical_sha256(body)
            ):
                raise PanelAccessError("access ledger event chain is invalid")
            previous = supplied
        return payload

    def _append(self, payload: dict[str, Any], body: dict[str, Any]) -> None:
        events = payload["events"]
        previous = events[-1]["event_sha256"] if events else None
        event = {
            "sequence": len(events),
            "previous_event_sha256": previous,
            **body,
        }
        event["event_sha256"] = _canonical_sha256(event)
        events.append(event)
        _atomic_json(self.path, payload)

    def state_for(self, manifest: SplitManifest) -> str:
        payload = self._read_verified()
        retired = any(
            event.get("panel_manifest_sha256") == manifest.manifest_sha256
            and event.get("access") == "per_game_unblinding_retired"
            for event in payload["events"]
        )
        return "retired" if retired else "unopened"

    def _require_accessible(self, manifest: SplitManifest) -> dict[str, Any]:
        if manifest.status != "ready" or not manifest.final_ids:
            raise PanelAccessError("final fold is unavailable")
        payload = self._read_verified()
        if any(
            event.get("panel_manifest_sha256") == manifest.manifest_sha256
            and event.get("access") == "per_game_unblinding_retired"
            for event in payload["events"]
        ):
            raise PanelAccessError("final fold is retired")
        if manifest.verify_content():
            raise PanelAccessError("pinned panel content verification failed")
        return payload

    def record_aggregate_access(
        self,
        manifest: SplitManifest,
        *,
        control_mean: float,
        candidate_mean: float,
        exact_score_delta: float,
        game_count: int,
    ) -> dict[str, Any]:
        payload = self._require_accessible(manifest)
        values = (control_mean, candidate_mean, exact_score_delta)
        if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in values):
            raise PanelAccessError("aggregate metrics are invalid")
        if game_count != manifest.final_count:
            raise PanelAccessError("aggregate game count does not match the pinned fold")
        summary = {
            "access": "aggregate_only",
            "panel": "final",
            "game_count": game_count,
            "control_mean": float(control_mean),
            "candidate_mean": float(candidate_mean),
            "exact_score_delta": float(exact_score_delta),
            "final_state": "unopened",
        }
        self._append(payload, {
            "access": "aggregate_only",
            "panel_manifest_sha256": manifest.manifest_sha256,
            "aggregate_sha256": _canonical_sha256(summary),
        })
        return summary

    def unblind_per_game(self, manifest: SplitManifest) -> tuple[str, ...]:
        payload = self._require_accessible(manifest)
        # Persist retirement before identities cross the access boundary.
        self._append(payload, {
            "access": "per_game_unblinding_retired",
            "panel_manifest_sha256": manifest.manifest_sha256,
        })
        return manifest.final_ids
