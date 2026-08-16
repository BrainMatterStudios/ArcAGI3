"""Opaque panel views, privileged sealing, and CAS-anchored access control."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
import threading
from typing import Any, Iterable, Iterator, Mapping, Protocol


LEDGER_SCHEMA_VERSION = 2
PROTECTED_OFFICIAL_GAME_COUNT = 18
MINIMUM_USEFUL_FOLD_SIZE = 7


class AccessDenied(RuntimeError):
    """Fail-closed error which never echoes sealed identities."""


class StaleLedgerRoot(AccessDenied):
    """The caller attempted a transition from an obsolete anchored root."""


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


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
    def from_path(cls, *, identity: str, family: str, path: Path) -> "PinnedEnvironment":
        if not identity or not family:
            raise ValueError("identity and family must be nonempty")
        resolved = Path(path)
        return cls(identity, family, resolved, _content_sha256(resolved))

    @classmethod
    def from_file(cls, *, identity: str, family: str, path: Path) -> "PinnedEnvironment":
        return cls.from_path(identity=identity, family=family, path=path)

    def verify_content(self) -> bool:
        try:
            return hmac.compare_digest(_content_sha256(self.path), self.content_sha256)
        except (OSError, ValueError):
            return False


@dataclass(frozen=True)
class PanelView:
    opaque_panel_id: str
    status: str
    candidate_game_count: int
    candidate_family_count: int
    development_game_count: int
    final_game_count: int
    final_state: str = "unopened"

    def to_dict(self) -> dict[str, Any]:
        return {
            "opaque_panel_id": self.opaque_panel_id,
            "status": self.status,
            "candidate_game_count": self.candidate_game_count,
            "candidate_family_count": self.candidate_family_count,
            "development_game_count": self.development_game_count,
            "final_game_count": self.final_game_count,
            "final_state": self.final_state,
            "protected_official_validation": {
                "game_count": PROTECTED_OFFICIAL_GAME_COUNT,
                "classification": "protected_official_validation",
                "identity_exposure": "withheld",
            },
        }


@dataclass(frozen=True)
class SealedManifestHandle:
    opaque_panel_id: str
    keyed_commitment: str


@dataclass(frozen=True)
class PanelBundle:
    public_view: PanelView
    sealed_handle: SealedManifestHandle | None


@dataclass(frozen=True)
class _PrivateManifest:
    records: tuple[PinnedEnvironment, ...]
    development_ids: tuple[str, ...]
    final_ids: tuple[str, ...]
    protected_official_ids: tuple[str, ...]
    minimum_games_per_fold: int


class PrivilegedPanelStore:
    """Capability-gated identity store; ordinary handles contain no identities."""

    def __init__(
        self, *, external_key: bytes, capability_token: bytes, allow_unblinding: bool = False
    ) -> None:
        if len(external_key) < 24 or not capability_token:
            raise ValueError("external sealing key and capability are required")
        self._key = bytes(external_key)
        self._capability_digest = hashlib.sha256(capability_token).digest()
        self._allow_unblinding = allow_unblinding
        self._manifests: dict[str, tuple[_PrivateManifest, str]] = {}
        self._lock = threading.RLock()

    def _authorize(self, capability: bytes | None) -> None:
        supplied = hashlib.sha256(capability or b"").digest()
        if not hmac.compare_digest(supplied, self._capability_digest):
            raise AccessDenied("privileged panel capability is missing or invalid")

    def seal(
        self, *, opaque_panel_id: str, private: _PrivateManifest, capability: bytes | None
    ) -> SealedManifestHandle:
        self._authorize(capability)
        payload = {
            "opaque_panel_id": opaque_panel_id,
            "records": [
                (record.identity, record.family, record.content_sha256)
                for record in sorted(private.records, key=lambda item: item.identity)
            ],
            "development_ids": sorted(private.development_ids),
            "final_ids": sorted(private.final_ids),
            "protected_official_ids": sorted(private.protected_official_ids),
            "minimum_games_per_fold": private.minimum_games_per_fold,
        }
        commitment = hmac.new(self._key, _canonical_bytes(payload), hashlib.sha256).hexdigest()
        with self._lock:
            if opaque_panel_id in self._manifests:
                raise AccessDenied("opaque panel identifier collision")
            self._manifests[opaque_panel_id] = (private, commitment)
        return SealedManifestHandle(opaque_panel_id, commitment)

    def resolve_private(
        self, handle: SealedManifestHandle | None, *, capability: bytes | None
    ) -> _PrivateManifest:
        self._authorize(capability)
        if handle is None:
            raise AccessDenied("sealed panel is unavailable")
        with self._lock:
            stored = self._manifests.get(handle.opaque_panel_id)
        if stored is None:
            raise AccessDenied("sealed panel is unavailable")
        private, commitment = stored
        if not hmac.compare_digest(handle.keyed_commitment, commitment):
            raise AccessDenied("sealed manifest handle is invalid")
        return private

    def resolve_final_for_unblinding(
        self, handle: SealedManifestHandle | None, *, capability: bytes | None
    ) -> tuple[str, ...]:
        if not self._allow_unblinding:
            raise AccessDenied("panel store has no unblinding authority")
        return self.resolve_private(handle, capability=capability).final_ids


def _validated_records(records: Iterable[PinnedEnvironment]) -> tuple[PinnedEnvironment, ...]:
    frozen = tuple(records)
    identities = [record.identity for record in frozen]
    if len(set(identities)) != len(identities):
        raise ValueError("environment identities must be unique")
    if any(not record.verify_content() for record in frozen):
        raise ValueError("pinned environment content verification failed")
    return frozen


def _opaque_id() -> str:
    return "panel_" + secrets.token_urlsafe(24)


def create_split_manifest(
    records: Iterable[PinnedEnvironment],
    *,
    development_ids: Iterable[str],
    final_ids: Iterable[str],
    protected_official_ids: Iterable[str],
    minimum_games_per_fold: int,
    privileged_store: PrivilegedPanelStore,
    capability: bytes | None,
) -> PanelBundle:
    frozen = _validated_records(records)
    development = tuple(sorted(development_ids))
    final = tuple(sorted(final_ids))
    official = tuple(sorted(protected_official_ids))
    if len(official) != 18 or len(set(official)) != 18:
        raise ValueError("protected official validation requires exactly 18 unique games")
    if minimum_games_per_fold < 1:
        raise ValueError("minimum fold size must be positive")
    known = {record.identity for record in frozen}
    if set(development) & set(final) or set(development) | set(final) != known:
        raise ValueError("folds must be a disjoint complete partition")
    if min(len(development), len(final)) < minimum_games_per_fold:
        raise ValueError("folds do not meet the minimum useful panel size")
    family_by_id = {record.identity: record.family for record in frozen}
    if {family_by_id[item] for item in development} & {family_by_id[item] for item in final}:
        raise ValueError("family leakage across development and final folds")
    opaque = _opaque_id()
    private = _PrivateManifest(
        frozen, development, final, official, minimum_games_per_fold
    )
    handle = privileged_store.seal(
        opaque_panel_id=opaque, private=private, capability=capability
    )
    view = PanelView(
        opaque, "ready", len(frozen), len(set(family_by_id.values())),
        len(development), len(final),
    )
    return PanelBundle(view, handle)


def _exact_family_partition(
    records: tuple[PinnedEnvironment, ...], minimum: int
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    by_family: dict[str, list[str]] = {}
    for record in records:
        by_family.setdefault(record.family, []).append(record.identity)
    families = sorted(by_family)
    total = len(records)
    # Pseudopolynomial subset-sum DP. For each reachable game count, retain the
    # lexicographically smallest family tuple, which freezes the tie-break.
    reachable: dict[int, tuple[str, ...]] = {0: ()}
    for family in families:
        size = len(by_family[family])
        updated = dict(reachable)
        for subtotal, selected in reachable.items():
            new_total = subtotal + size
            candidate = selected + (family,)
            if new_total not in updated or candidate < updated[new_total]:
                updated[new_total] = candidate
        reachable = updated
    candidates = [
        (abs(total - 2 * selected_count), selected)
        for selected_count, selected in reachable.items()
        if selected_count >= minimum and total - selected_count >= minimum
    ]
    if not candidates:
        return None
    _, selected = min(candidates, key=lambda item: (item[0], item[1]))
    selected_set = set(selected)
    development = tuple(sorted(
        identity for family in families if family in selected_set for identity in by_family[family]
    ))
    final = tuple(sorted(
        identity for family in families if family not in selected_set for identity in by_family[family]
    ))
    return development, final


def audit_panel_capacity(
    records: Iterable[PinnedEnvironment],
    *,
    minimum_games_per_fold: int = MINIMUM_USEFUL_FOLD_SIZE,
    privileged_store: PrivilegedPanelStore | None = None,
    protected_official_ids: Iterable[str] | None = None,
    capability: bytes | None = None,
) -> PanelBundle:
    frozen = _validated_records(records)
    opaque = _opaque_id()
    partition = _exact_family_partition(frozen, minimum_games_per_fold)
    if partition is None:
        return PanelBundle(
            PanelView(
                opaque, "insufficient_panel", len(frozen),
                len({record.family for record in frozen}), 0, 0,
            ),
            None,
        )
    if privileged_store is None or protected_official_ids is None:
        raise AccessDenied("sufficient panels require privileged sealing authority")
    development, final = partition
    return create_split_manifest(
        frozen,
        development_ids=development,
        final_ids=final,
        protected_official_ids=protected_official_ids,
        minimum_games_per_fold=minimum_games_per_fold,
        privileged_store=privileged_store,
        capability=capability,
    )


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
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


class MemoryRootAnchor:
    """Testable stand-in for a root stored outside the replaceable ledger."""

    def __init__(self) -> None:
        self._root: str | None = None
        self._lock = threading.Lock()

    def initialize(self, root: str) -> None:
        with self._lock:
            if self._root is None:
                self._root = root
            elif self._root != root:
                raise AccessDenied("external anchor initialization mismatch")

    def read(self) -> str:
        with self._lock:
            if self._root is None:
                raise AccessDenied("external anchor is unavailable")
            return self._root

    def compare_and_set(self, expected: str, replacement: str) -> bool:
        with self._lock:
            if self._root != expected:
                return False
            self._root = replacement
            return True


class RootAnchor(Protocol):
    """Externally held root; production implementations must survive ledger replacement."""

    def initialize(self, root: str) -> None: ...
    def read(self) -> str: ...
    def compare_and_set(self, expected: str, replacement: str) -> bool: ...


@dataclass(frozen=True)
class AccessReceipt:
    panel_id: str
    action: str
    spec_sha256: str
    previous_root: str
    new_root: str
    authorization_tag: str


class LedgerAuthority(Protocol):
    """Privileged compare-and-append authority used by access controllers."""

    def commit_spec(
        self, *, panel_id: str, spec_sha256: str, expected_root: str,
        capability: bytes | None,
    ) -> AccessReceipt: ...

    def record_aggregate(
        self, *, panel_id: str, spec_sha256: str, expected_root: str,
        capability: bytes | None, aggregate_digest: str,
    ) -> AccessReceipt: ...

    def retire_unblinded(
        self, *, panel_id: str, spec_sha256: str, expected_root: str,
        capability: bytes | None,
    ) -> AccessReceipt: ...


class AnchoredLedgerBackend:
    """HMAC-authenticated append log with an external CAS root authority."""

    def __init__(
        self,
        path: Path,
        *,
        anchor: RootAnchor,
        signing_key: bytes,
        capability_token: bytes,
        allow_unblinding: bool = False,
    ) -> None:
        if len(signing_key) < 24 or not capability_token:
            raise ValueError("external signing key and capability are required")
        self.path = Path(path)
        self._lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self._anchor = anchor
        self._key = bytes(signing_key)
        self._capability_digest = hashlib.sha256(capability_token).digest()
        self._allow_unblinding = allow_unblinding
        self._thread_lock = threading.RLock()
        self._genesis = hmac.new(self._key, b"qwen38-panel-ledger-v2", hashlib.sha256).hexdigest()
        self._anchor.initialize(self._genesis)
        if not self.path.exists():
            _atomic_json(self.path, {"schema_version": 2, "events": []})

    def _authorize(self, capability: bytes | None) -> None:
        supplied = hashlib.sha256(capability or b"").digest()
        if not hmac.compare_digest(supplied, self._capability_digest):
            raise AccessDenied("ledger capability is missing or invalid")

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock, self._lock_path.open("a+b") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def _load_verified(self) -> tuple[dict[str, Any], str]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AccessDenied("ledger is unavailable or malformed") from exc
        if payload.get("schema_version") != 2 or not isinstance(payload.get("events"), list):
            raise AccessDenied("ledger schema is invalid")
        root = self._genesis
        for sequence, event in enumerate(payload["events"]):
            if not isinstance(event, dict):
                raise AccessDenied("ledger chain is invalid")
            body = {key: value for key, value in event.items() if key != "root"}
            expected = hmac.new(self._key, _canonical_bytes(body), hashlib.sha256).hexdigest()
            if (
                body.get("sequence") != sequence
                or body.get("previous_root") != root
                or not hmac.compare_digest(str(event.get("root", "")), expected)
            ):
                raise AccessDenied("ledger chain is invalid")
            root = expected
        if not hmac.compare_digest(root, self._anchor.read()):
            raise AccessDenied("ledger does not match the external anchor")
        return payload, root

    def current_root(self) -> str:
        with self._locked():
            _, root = self._load_verified()
            return root

    def _transition(
        self,
        *,
        action: str,
        panel_id: str,
        spec_sha256: str,
        expected_root: str,
        capability: bytes | None,
        payload_digest: str | None = None,
    ) -> AccessReceipt:
        self._authorize(capability)
        if len(spec_sha256) != 64:
            raise AccessDenied("decision spec commitment is invalid")
        with self._locked():
            payload, root = self._load_verified()
            if not hmac.compare_digest(root, expected_root):
                raise StaleLedgerRoot("ledger root is stale")
            events = [
                event for event in payload["events"] if event.get("panel_id") == panel_id
            ]
            specs = [event for event in events if event.get("action") == "commit_spec"]
            retired = any(event.get("action") == "retire_unblinded" for event in events)
            if action == "commit_spec":
                if events:
                    raise AccessDenied("decision spec is already committed")
            else:
                if len(specs) != 1 or specs[0].get("spec_sha256") != spec_sha256:
                    raise AccessDenied("decision spec is missing or does not match")
                if retired:
                    raise AccessDenied("panel is retired")
                if action == "retire_unblinded" and not self._allow_unblinding:
                    raise AccessDenied("local ledger lacks permanent authority for unblinding")
            body = {
                "sequence": len(payload["events"]),
                "previous_root": root,
                "action": action,
                "panel_id": panel_id,
                "spec_sha256": spec_sha256,
            }
            if payload_digest is not None:
                body["payload_digest"] = payload_digest
            new_root = hmac.new(self._key, _canonical_bytes(body), hashlib.sha256).hexdigest()
            event = {**body, "root": new_root}
            payload["events"].append(event)
            _atomic_json(self.path, payload)
            if not self._anchor.compare_and_set(root, new_root):
                payload["events"].pop()
                _atomic_json(self.path, payload)
                raise StaleLedgerRoot("external anchor compare-and-set failed")
            tag = hmac.new(
                self._key,
                _canonical_bytes((panel_id, action, spec_sha256, root, new_root)),
                hashlib.sha256,
            ).hexdigest()
            return AccessReceipt(panel_id, action, spec_sha256, root, new_root, tag)

    def commit_spec(
        self, *, panel_id: str, spec_sha256: str, expected_root: str,
        capability: bytes | None,
    ) -> AccessReceipt:
        return self._transition(
            action="commit_spec", panel_id=panel_id, spec_sha256=spec_sha256,
            expected_root=expected_root, capability=capability,
        )

    def authorize_evaluation(
        self,
        *,
        panel_id: str,
        panel_role: str,
        candidate_id: str,
        control_id: str,
        attempt: int,
        requested_alpha: float,
        observation_reference: str,
        spec_sha256: str,
        expected_root: str,
        capability: bytes | None,
    ) -> None:
        raise AccessDenied("protected evaluation requires an external service")

    def consume_evaluation(
        self,
        permit: Any,
        *,
        panel_id: str,
        panel_role: str,
        candidate_id: str,
        control_id: str,
        observation_reference: str,
        spec_sha256: str,
        capability: bytes | None,
    ) -> None:
        raise AccessDenied("protected evaluation requires an external service")

    def record_aggregate(
        self, *, panel_id: str, spec_sha256: str, expected_root: str,
        capability: bytes | None, aggregate_digest: str,
    ) -> AccessReceipt:
        return self._transition(
            action="aggregate", panel_id=panel_id, spec_sha256=spec_sha256,
            expected_root=expected_root, capability=capability,
            payload_digest=aggregate_digest,
        )

    def retire_unblinded(
        self, *, panel_id: str, spec_sha256: str, expected_root: str,
        capability: bytes | None,
    ) -> AccessReceipt:
        return self._transition(
            action="retire_unblinded", panel_id=panel_id, spec_sha256=spec_sha256,
            expected_root=expected_root, capability=capability,
        )

    def panel_state(self, panel_id: str) -> str:
        with self._locked():
            payload, _ = self._load_verified()
            actions = [
                event.get("action") for event in payload["events"]
                if event.get("panel_id") == panel_id
            ]
            if "retire_unblinded" in actions:
                return "retired"
            if "commit_spec" in actions:
                return "spec_committed"
            return "unopened"

    def verify_spec_receipt(
        self, receipt: AccessReceipt, *, spec_sha256: str, capability: bytes | None
    ) -> None:
        self._authorize(capability)
        if receipt.action != "commit_spec" or receipt.spec_sha256 != spec_sha256:
            raise AccessDenied("decision authorization does not match the frozen spec")
        expected = hmac.new(
            self._key,
            _canonical_bytes((
                receipt.panel_id, receipt.action, receipt.spec_sha256,
                receipt.previous_root, receipt.new_root,
            )),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(expected, receipt.authorization_tag):
            raise AccessDenied("decision authorization is invalid")
        with self._locked():
            payload, _ = self._load_verified()
            if not any(
                event.get("panel_id") == receipt.panel_id
                and event.get("action") == "commit_spec"
                and event.get("spec_sha256") == spec_sha256
                and event.get("root") == receipt.new_root
                for event in payload["events"]
            ):
                raise AccessDenied("decision authorization is not anchored")


class PanelAccessController:
    def __init__(
        self, *, store: PrivilegedPanelStore, backend: LedgerAuthority
    ) -> None:
        self.store = store
        self.backend = backend

    @staticmethod
    def _require_ready(bundle: PanelBundle) -> None:
        if bundle.public_view.status != "ready" or bundle.sealed_handle is None:
            raise AccessDenied("final fold is unavailable")

    def _verify_pins(self, bundle: PanelBundle, capability: bytes | None) -> None:
        private = self.store.resolve_private(bundle.sealed_handle, capability=capability)
        if any(not record.verify_content() for record in private.records):
            raise AccessDenied("sealed panel content verification failed")

    def commit_spec(
        self, bundle: PanelBundle, *, spec_sha256: str, expected_root: str,
        capability: bytes | None,
    ) -> AccessReceipt:
        self._require_ready(bundle)
        self._verify_pins(bundle, capability)
        return self.backend.commit_spec(
            panel_id=bundle.public_view.opaque_panel_id,
            spec_sha256=spec_sha256,
            expected_root=expected_root,
            capability=capability,
        )

    def record_aggregate_access(
        self,
        bundle: PanelBundle,
        *,
        spec_sha256: str,
        expected_root: str,
        capability: bytes | None,
        control_mean: float,
        candidate_mean: float,
        exact_score_delta: float,
        game_count: int,
    ) -> tuple[dict[str, Any], AccessReceipt]:
        self._require_ready(bundle)
        self._verify_pins(bundle, capability)
        metrics = (control_mean, candidate_mean, exact_score_delta)
        if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in metrics):
            raise AccessDenied("aggregate metrics are invalid")
        if game_count != bundle.public_view.final_game_count:
            raise AccessDenied("aggregate count does not match the sealed panel")
        summary = {
            "access": "aggregate_only",
            "panel": "final",
            "game_count": game_count,
            "control_mean": float(control_mean),
            "candidate_mean": float(candidate_mean),
            "exact_score_delta": float(exact_score_delta),
            "final_state": "unopened",
        }
        receipt = self.backend.record_aggregate(
            panel_id=bundle.public_view.opaque_panel_id,
            spec_sha256=spec_sha256,
            expected_root=expected_root,
            capability=capability,
            aggregate_digest=_sha256(summary),
        )
        return summary, receipt

    def unblind_per_game(
        self, bundle: PanelBundle, *, spec_sha256: str, expected_root: str,
        capability: bytes | None,
    ) -> tuple[str, ...]:
        self._require_ready(bundle)
        self._verify_pins(bundle, capability)
        # The irreversible authority commits retirement before identity release.
        self.backend.retire_unblinded(
            panel_id=bundle.public_view.opaque_panel_id,
            spec_sha256=spec_sha256,
            expected_root=expected_root,
            capability=capability,
        )
        return self.store.resolve_final_for_unblinding(
            bundle.sealed_handle, capability=capability
        )
