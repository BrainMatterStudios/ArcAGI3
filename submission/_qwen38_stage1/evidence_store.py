"""Durable, bounded, host-owned evidence for the Qwen3.8 Stage 1 patch.

The store is deliberately independent of the scored harness.  It persists one
immutable record per executed action and exposes only revision-bound, bounded
queries.  Raw grids are canonical uint4 byte strings: their shape and cell type
are part of the digest, and a matching digest is never trusted without an exact
byte comparison.

Snapshot acquisition performs a streaming O(frames + transitions + compressed
bytes) integrity audit.  Loop work is explicitly scan-bounded; the indexed
contradiction join has bounded output but data-dependent SQLite work.  SQLite's
native page cache is not introspectable as Python resident-object memory.

Multi-action batches use an opaque HMAC capability plus a request-specific
finalization receipt bound to a random durable store-instance nonce. Their
secret bytes exist only in host memory. A caller that supplies a 32-byte
recovery authority can recover an interrupted batch after reopening; without
that same authority the session remains fail-closed and must be abandoned
rather than identity-asserted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import fcntl
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import struct
import sys
from typing import Final
import zlib


SCHEMA_VERSION: Final = 1
MAX_GRID_SIDE: Final = 256
MAX_GRID_CELLS: Final = 65_536
MAX_VALID_ACTIONS: Final = 32
MAX_BATCH_SIZE: Final = 32
MAX_RAW_FRAMES: Final = 16
MAX_COMPACT_RECORDS: Final = 32
MAX_RESPONSE_BYTES: Final = 256 * 1024
MAX_INITIAL_PAYLOAD_BYTES: Final = 64 * 1024
MAX_QUERY_SCAN: Final = 1_024
MAX_ROLE_BINDINGS: Final = 32
ACTION_IDS: Final = frozenset({"UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE", "RESET", "ACTION7"})

_INITIAL_KEYS: Final = frozenset(
    {"level", "score", "valid_actions", "done", "game_over", "run_complete"}
)
_TRANSITION_KEYS: Final = frozenset(
    {
        "schema_version",
        "action",
        "action_origin",
        "data",
        "level",
        "score",
        "reward",
        "board_changed",
        "valid_actions",
        "done",
        "game_over",
        "level_completed",
        "run_complete",
        "batch_position",
    }
)
_QUERY_KEYS: Final = frozenset({"schema_version", "snapshot_revision", "query", "params"})
_QUERY_PARAM_KEYS: Final = {
    "frame": frozenset({"frame_indices"}),
    "transition": frozenset({"transition_indices"}),
    "repeated_states": frozenset({"frame_index", "limit"}),
    "prior_actions": frozenset({"before_transition", "limit", "action", "before_state", "role"}),
    "changes": frozenset({"start_transition", "end_transition", "limit"}),
    "ineffective_loops": frozenset({"before_transition", "limit", "max_period", "min_repeats", "scan_limit"}),
    "contradictions": frozenset({"before_transition", "limit"}),
    "avatar": frozenset(),
    "inventory": frozenset(),
    "same_role": frozenset({"role"}),
}

_ROLE_REQUEST_KEYS: Final = frozenset({"schema_version", "snapshot_revision", "bindings"})
_ROLE_BINDING_KEYS: Final = frozenset({"role", "value", "evidence_indices"})
_BATCH_AUTHORIZATION_KEYS: Final = frozenset({"schema_version", "snapshot_revision", "batch_capability", "batch_start_transition", "declared_size", "executed_count", "reason"})
_BATCH_FINALIZATION_KEYS: Final = frozenset({"schema_version", "snapshot_revision", "capability", "batch_start_transition", "declared_size", "executed_count", "reason"})
_BATCH_FINALIZATION_REASONS: Final = frozenset({"legality_change", "should_stop", "action_error"})
_CAPABILITY_GUARD: Final = object()


class _BatchCapability:
    """Opaque host-only bearer object; its secret bytes are never serialized."""

    __slots__ = ("_token",)

    def __init__(self, token: bytes, guard: object) -> None:
        if guard is not _CAPABILITY_GUARD or type(token) is not bytes or len(token) != 32:
            raise TypeError("batch capability cannot be constructed by callers")
        object.__setattr__(self, "_token", token)

    def __setattr__(self, name: str, value: object) -> None:
        if name == "_token" and hasattr(self, "_token"):
            raise AttributeError("batch capability is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("batch capability is immutable")

    def __repr__(self) -> str:
        return "<opaque batch capability>"

    def __copy__(self) -> object:
        raise TypeError("batch capability cannot be copied")

    def __deepcopy__(self, memo: object) -> object:
        raise TypeError("batch capability cannot be copied")

    def __reduce_ex__(self, protocol: int) -> object:
        raise TypeError("batch capability cannot be serialized")


class _BatchFinalizationReceipt:
    """Opaque one-use authorization for one exact finalization request."""

    __slots__ = ("_token",)

    def __init__(self, token: bytes, guard: object) -> None:
        if guard is not _CAPABILITY_GUARD or type(token) is not bytes or len(token) != 32:
            raise TypeError("batch finalization receipt cannot be constructed by callers")
        object.__setattr__(self, "_token", token)

    def __setattr__(self, name: str, value: object) -> None:
        if name == "_token" and hasattr(self, "_token"):
            raise AttributeError("batch finalization receipt is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("batch finalization receipt is immutable")

    def __repr__(self) -> str:
        return "<opaque batch finalization receipt>"

    def __copy__(self) -> object:
        raise TypeError("batch finalization receipt cannot be copied")

    def __deepcopy__(self, memo: object) -> object:
        raise TypeError("batch finalization receipt cannot be copied")

    def __reduce_ex__(self, protocol: int) -> object:
        raise TypeError("batch finalization receipt cannot be serialized")


@dataclass(frozen=True, slots=True)
class MutationResult:
    accepted: bool
    revision: int
    errors: tuple[str, ...] = ()
    batch_capability: _BatchCapability | None = field(default=None, repr=False, compare=False)


def _frame_digest(canonical: bytes) -> str:
    return hashlib.sha256(canonical).hexdigest()


def _is_int(value: object, *, minimum: int = 0, maximum: int | None = None) -> bool:
    return (
        type(value) is int
        and value >= minimum
        and (maximum is None or value <= maximum)
    )


def _exact_object(value: object, keys: frozenset[str], label: str) -> dict[str, object]:
    if type(value) is not dict or frozenset(value) != keys:
        raise ValueError(f"{label} must be an exact object")
    if any(type(key) is not str for key in value):
        raise ValueError(f"{label} keys must be strings")
    return value


def _validate_valid_actions(value: object) -> list[str]:
    if type(value) is not list or len(value) > MAX_VALID_ACTIONS:
        raise ValueError("valid_actions must be a bounded list")
    if any(type(item) is not str or item not in ACTION_IDS for item in value):
        raise ValueError("valid_actions contains an unknown action")
    if len(set(value)) != len(value):
        raise ValueError("valid_actions contains duplicates")
    return value


def _validate_initial(value: object) -> dict[str, object]:
    item = _exact_object(value, _INITIAL_KEYS, "initial metadata")
    if not _is_int(item["level"]):
        raise ValueError("level must be a nonnegative built-in integer")
    if not _is_int(item["score"]):
        raise ValueError("score must be a nonnegative built-in integer")
    _validate_valid_actions(item["valid_actions"])
    for key in ("done", "game_over", "run_complete"):
        if type(item[key]) is not bool:
            raise ValueError(f"{key} must be a built-in boolean")
    return item


def _validate_action(action: object, data: object) -> tuple[str, dict[str, object]]:
    if type(action) is not str or action not in ACTION_IDS:
        raise ValueError("action is unknown")
    required = frozenset({"row", "col"}) if action == "MOUSE" else frozenset()
    parsed = _exact_object(data, required, "action data")
    if action == "MOUSE" and (
        not _is_int(parsed["row"], maximum=63)
        or not _is_int(parsed["col"], maximum=63)
    ):
        raise ValueError("mouse coordinates must be bounded built-in integers")
    return action, parsed


def _validate_transition(value: object) -> dict[str, object]:
    item = _exact_object(value, _TRANSITION_KEYS, "transition metadata")
    if item["schema_version"] != SCHEMA_VERSION or type(item["schema_version"]) is not int:
        raise ValueError("schema_version is unsupported")
    _validate_action(item["action"], item["data"])
    if type(item["action_origin"]) is not str or item["action_origin"] not in {"model", "engine_auto_reset"}:
        raise ValueError("action_origin is invalid")
    if item["action_origin"] == "engine_auto_reset" and item["action"] != "RESET":
        raise ValueError("engine auto-reset origin requires RESET")
    if not _is_int(item["level"]):
        raise ValueError("level must be a nonnegative built-in integer")
    if not _is_int(item["score"]):
        raise ValueError("score must be a nonnegative built-in integer")
    if type(item["reward"]) is not float or not math.isfinite(item["reward"]):
        raise ValueError("reward must be a finite built-in float")
    _validate_valid_actions(item["valid_actions"])
    for key in ("board_changed", "done", "game_over", "level_completed", "run_complete"):
        if type(item[key]) is not bool:
            raise ValueError(f"{key} must be a built-in boolean")
    if item["done"] is not item["run_complete"]:
        raise ValueError("done and run_complete must agree")
    if item["game_over"] and item["done"]:
        raise ValueError("game_over and run_complete are mutually exclusive")
    if item["level_completed"] and (item["done"] or item["game_over"]):
        raise ValueError("level_completed cannot also be terminal")
    batch = _exact_object(item["batch_position"], frozenset({"index", "size"}), "batch_position")
    if not _is_int(batch["size"], minimum=1, maximum=MAX_BATCH_SIZE):
        raise ValueError("batch size is out of range")
    if not _is_int(batch["index"], minimum=1, maximum=batch["size"]):
        raise ValueError("batch index is out of range")
    return item


def _canonical_frame(grid: object) -> tuple[bytes, int, int]:
    if type(grid) is not list or not 1 <= len(grid) <= MAX_GRID_SIDE:
        raise ValueError("grid must be a nonempty bounded list")
    if any(type(row) is not list for row in grid):
        raise ValueError("grid rows must be exact lists")
    columns = len(grid[0]) if grid else 0
    if not 1 <= columns <= MAX_GRID_SIDE or any(len(row) != columns for row in grid):
        raise ValueError("grid must be rectangular and bounded")
    if len(grid) * columns > MAX_GRID_CELLS:
        raise ValueError("grid has too many cells")
    cells: list[int] = []
    for row in grid:
        for cell in row:
            if type(cell) is not int or not 0 <= cell <= 15:
                raise ValueError("grid cells must be built-in integers from 0 through 15")
            cells.append(cell)
    packed = bytearray((len(cells) + 1) // 2)
    for index in range(0, len(cells), 2):
        high = cells[index]
        low = cells[index + 1] if index + 1 < len(cells) else 0
        packed[index // 2] = (high << 4) | low
    header = struct.pack(">4sHHB", b"EVD1", len(grid), columns, 1)
    return header + bytes(packed), len(grid), columns


def _decode_frame(canonical: bytes) -> tuple[list[list[int]], int, int]:
    if len(canonical) < 9:
        raise ValueError("stored frame is truncated")
    magic, rows, columns, type_code = struct.unpack(">4sHHB", canonical[:9])
    if magic != b"EVD1" or type_code != 1 or not rows or not columns:
        raise ValueError("stored frame header is invalid")
    expected = (rows * columns + 1) // 2
    if len(canonical) != 9 + expected:
        raise ValueError("stored frame length is invalid")
    cells: list[int] = []
    for byte in canonical[9:]:
        cells.extend((byte >> 4, byte & 15))
    cells = cells[: rows * columns]
    return [cells[offset : offset + columns] for offset in range(0, len(cells), columns)], rows, columns


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_digest(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _initial_integrity(session_id: str, metadata: dict[str, object], frame_hash: str, recovery_authority_hash: str, store_instance_nonce: str) -> str:
    return _sha256(_json_bytes({"session_id": session_id, "metadata": metadata, "frame_hash": frame_hash, "recovery_authority_hash": recovery_authority_hash, "store_instance_nonce": store_instance_nonce}))


def _transition_integrity(previous: str, payload: dict[str, object]) -> str:
    return _sha256(previous.encode("ascii") + b"\n" + _json_bytes(payload))


def _root_integrity(previous: str, revision: int, kind: str, object_hash: str) -> str:
    return _sha256(_json_bytes({"previous": previous, "revision": revision, "kind": kind, "object_hash": object_hash}))


def _validate_json_tree(value: object, *, depth: int = 0, nodes: list[int] | None = None) -> None:
    if nodes is None:
        nodes = [0]
    nodes[0] += 1
    if nodes[0] > 256 or depth > 6:
        raise ValueError("typed role value is oversized")
    if value is None or type(value) in {str, int, bool}:
        if type(value) is str and len(value.encode("utf-8")) > 512:
            raise ValueError("typed role string is oversized")
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("typed role value must be finite")
        return
    if type(value) is list:
        if len(value) > 64:
            raise ValueError("typed role list is oversized")
        for item in value:
            _validate_json_tree(item, depth=depth + 1, nodes=nodes)
        return
    if type(value) is dict:
        if len(value) > 64 or any(type(key) is not str or len(key) > 64 for key in value):
            raise ValueError("typed role object is oversized")
        for item in value.values():
            _validate_json_tree(item, depth=depth + 1, nodes=nodes)
        return
    raise ValueError("typed role value must be exact JSON")


class EvidenceStore:
    """SQLite-backed immutable evidence with no in-memory history cache."""

    __slots__ = (
        "_root",
        "_database_path",
        "_seal_path",
        "_lock_path",
        "_connection",
        "_session_id",
        "_revision",
        "_transition_count",
        "_frame_count",
        "_initialized",
        "_sealed",
        "_recovery_key",
        "_recovery_authority_hash",
        "_store_instance_nonce",
    )

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"_session_id", "_recovery_key", "_recovery_authority_hash", "_store_instance_nonce"} and hasattr(self, name):
            raise AttributeError("store authority is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in {"_session_id", "_recovery_key", "_recovery_authority_hash", "_store_instance_nonce"}:
            raise AttributeError("store authority is immutable")
        object.__delattr__(self, name)

    def __init__(
        self,
        root: str | os.PathLike[str],
        session_id: str,
        *,
        recovery_key: bytes | bytearray | None = None,
    ) -> None:
        if type(session_id) is not str or not session_id or len(session_id.encode("utf-8")) > 128:
            raise ValueError("session_id must be a nonempty bounded string")
        if recovery_key is not None and (
            type(recovery_key) not in {bytes, bytearray} or len(recovery_key) != 32
        ):
            raise ValueError("recovery_key must be exactly 32 host-owned bytes")
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._database_path = self._root / "evidence.sqlite3"
        self._seal_path = self._root / "evidence.seal.json"
        self._lock_path = self._root / ".evidence.writer.lock"
        presealed = self._seal_path.exists()
        self._connection = (
            sqlite3.connect(f"file:{self._database_path}?mode=ro", uri=True, isolation_level=None)
            if presealed
            else sqlite3.connect(self._database_path, isolation_level=None)
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        if not presealed:
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.execute("PRAGMA synchronous = FULL")
            self._create_schema()
        persisted = self._connection.execute("SELECT value FROM store_meta WHERE key='session_id'").fetchone()
        new_store = persisted is None
        if persisted is None:
            self._connection.execute("INSERT INTO store_meta(key,value) VALUES('session_id',?)", (session_id,))
        elif persisted[0] != session_id:
            self._connection.close()
            raise ValueError("session identity does not match durable evidence")
        authority_key = bytearray(
            recovery_key if recovery_key is not None else secrets.token_bytes(32)
        )
        try:
            authority_digest = _sha256(authority_key)
            persisted_authority = self._connection.execute(
                "SELECT value FROM store_meta WHERE key='recovery_authority_hash'"
            ).fetchone()
            if persisted_authority is None:
                if not new_store:
                    raise ValueError("recovery authority metadata is missing")
                self._connection.execute(
                    "INSERT INTO store_meta(key,value) VALUES('recovery_authority_hash',?)",
                    (authority_digest,),
                )
                persisted_authority = (authority_digest,)
            elif recovery_key is not None and not hmac.compare_digest(
                persisted_authority[0], authority_digest
            ):
                raise ValueError("recovery authority does not match durable evidence")
            persisted_nonce = self._connection.execute(
                "SELECT value FROM store_meta WHERE key='store_instance_nonce'"
            ).fetchone()
            if persisted_nonce is None:
                if not new_store:
                    raise ValueError("store instance nonce is missing")
                nonce = secrets.token_hex(32)
                self._connection.execute(
                    "INSERT INTO store_meta(key,value) VALUES('store_instance_nonce',?)",
                    (nonce,),
                )
                persisted_nonce = (nonce,)
            elif not _is_digest(persisted_nonce[0]):
                raise ValueError("store instance nonce is invalid")
            self._session_id = session_id
            self._recovery_key = authority_key
            self._recovery_authority_hash = persisted_authority[0]
            self._store_instance_nonce = persisted_nonce[0]
            self._sealed = presealed
            try:
                self._audit_database()
                if presealed:
                    self._read_seal_receipt()
            except Exception:
                self._destroy_recovery_authority()
                raise
        except Exception:
            if type(getattr(self, "_recovery_key", None)) is bytearray:
                self._destroy_recovery_authority()
            authority_key[:] = b"\x00" * len(authority_key)
            self._connection.close()
            raise

    def _create_schema(self) -> None:
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS store_meta (
                key TEXT PRIMARY KEY NOT NULL,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS frame_blobs (
                content_hash TEXT PRIMARY KEY NOT NULL,
                rows INTEGER NOT NULL,
                columns INTEGER NOT NULL,
                cell_type TEXT NOT NULL CHECK(cell_type = 'uint4'),
                canonical_size INTEGER NOT NULL,
                compressed BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS frame_occurrences (
                frame_index INTEGER PRIMARY KEY NOT NULL,
                content_hash TEXT NOT NULL REFERENCES frame_blobs(content_hash)
            );
            CREATE TABLE IF NOT EXISTS transitions (
                transition_index INTEGER PRIMARY KEY NOT NULL,
                before_frame_index INTEGER NOT NULL REFERENCES frame_occurrences(frame_index),
                after_frame_index INTEGER NOT NULL REFERENCES frame_occurrences(frame_index),
                before_frame_hash TEXT NOT NULL,
                after_frame_hash TEXT NOT NULL,
                action_json TEXT NOT NULL,
                action_origin TEXT NOT NULL,
                before_level INTEGER NOT NULL,
                after_level INTEGER NOT NULL,
                before_score INTEGER NOT NULL,
                after_score INTEGER NOT NULL,
                reward REAL NOT NULL,
                board_changed INTEGER NOT NULL,
                before_valid_actions_json TEXT NOT NULL,
                valid_actions_json TEXT NOT NULL,
                done INTEGER NOT NULL,
                game_over INTEGER NOT NULL,
                level_completed INTEGER NOT NULL,
                run_complete INTEGER NOT NULL,
                batch_index INTEGER NOT NULL,
                batch_size INTEGER NOT NULL,
                snapshot_revision INTEGER NOT NULL,
                integrity_hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS role_bindings (
                binding_index INTEGER PRIMARY KEY NOT NULL,
                snapshot_revision INTEGER NOT NULL,
                role TEXT NOT NULL,
                value_json TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                integrity_hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS integrity_roots (
                snapshot_revision INTEGER PRIMARY KEY NOT NULL,
                kind TEXT NOT NULL,
                object_hash TEXT NOT NULL,
                chain_hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_finalizations (
                finalization_index INTEGER PRIMARY KEY NOT NULL,
                snapshot_revision INTEGER UNIQUE NOT NULL,
                batch_start_transition INTEGER UNIQUE NOT NULL,
                declared_size INTEGER NOT NULL,
                executed_count INTEGER NOT NULL,
                reason TEXT NOT NULL,
                source TEXT NOT NULL,
                integrity_hash TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS frame_occurrences_hash ON frame_occurrences(content_hash, frame_index);
            CREATE INDEX IF NOT EXISTS transitions_before_hash ON transitions(before_frame_hash, transition_index);
            CREATE INDEX IF NOT EXISTS transitions_state_action ON transitions(before_frame_hash, action_json, before_valid_actions_json, transition_index);
            CREATE TRIGGER IF NOT EXISTS frame_blobs_no_update BEFORE UPDATE ON frame_blobs BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS frame_blobs_no_delete BEFORE DELETE ON frame_blobs BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS frame_occurrences_no_update BEFORE UPDATE ON frame_occurrences BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS frame_occurrences_no_delete BEFORE DELETE ON frame_occurrences BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS transitions_no_update BEFORE UPDATE ON transitions BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS transitions_no_delete BEFORE DELETE ON transitions BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS role_bindings_no_update BEFORE UPDATE ON role_bindings BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS role_bindings_no_delete BEFORE DELETE ON role_bindings BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS integrity_roots_no_update BEFORE UPDATE ON integrity_roots BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS integrity_roots_no_delete BEFORE DELETE ON integrity_roots BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS batch_finalizations_no_update BEFORE UPDATE ON batch_finalizations BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS batch_finalizations_no_delete BEFORE DELETE ON batch_finalizations BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS store_meta_no_update BEFORE UPDATE ON store_meta BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS store_meta_no_delete BEFORE DELETE ON store_meta BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            """
        )

    def _read_seal_receipt(self) -> dict[str, object]:
        try:
            receipt = json.loads(self._seal_path.read_text(encoding="utf-8"))
        except Exception as error:
            raise ValueError("sealed receipt is unreadable") from error
        expected_keys = {"schema_version", "path", "size", "sha256", "wal"}
        if type(receipt) is not dict or set(receipt) != expected_keys or receipt["schema_version"] != SCHEMA_VERSION:
            raise ValueError("sealed receipt schema is invalid")
        raw = self._database_path.read_bytes()
        wal_path = Path(str(self._database_path) + "-wal")
        if (
            receipt["path"] != "evidence.sqlite3"
            or type(receipt["size"]) is not int
            or receipt["size"] != len(raw)
            or not _is_digest(receipt["sha256"])
            or receipt["sha256"] != _sha256(raw)
            or receipt["wal"] != {"present": False}
            or (wal_path.exists() and wal_path.stat().st_size)
        ):
            raise ValueError("sealed artifact digest verification failed")
        return receipt

    def _refresh_sealed(self) -> bool:
        if self._seal_path.exists():
            self._read_seal_receipt()
            self._sealed = True
        return self._sealed

    def _publish_seal_receipt(self, receipt: dict[str, object]) -> None:
        temporary = self._seal_path.with_name(f".{self._seal_path.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("xb") as handle:
                handle.write(_json_bytes(receipt))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self._seal_path)
            directory_fd = os.open(self._root, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _acquire_writer_lock(self) -> int:
        descriptor = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        return descriptor

    @staticmethod
    def _release_writer_lock(descriptor: int | None) -> None:
        if descriptor is not None:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _audit_database(self) -> None:
        """Deeply consume every durable row before it can become authority.

        This detects ordinary API or on-disk mutations.  It is not a signature
        against an attacker who can rewrite the database and this source code;
        the sealed artifact digest is the external trust anchor for that case.
        """
        meta_rows = {row["key"]: row["value"] for row in self._connection.execute("SELECT key,value FROM store_meta")}
        if set(meta_rows) - {"session_id", "recovery_authority_hash", "store_instance_nonce", "initial_metadata", "initial_integrity", "sealed"}:
            raise ValueError("store metadata schema is invalid")
        if meta_rows.get("session_id") != self._session_id:
            raise ValueError("session identity integrity failed")
        if (
            not _is_digest(meta_rows.get("recovery_authority_hash"))
            or meta_rows["recovery_authority_hash"] != self._recovery_authority_hash
        ):
            raise ValueError("recovery authority integrity failed")
        if (
            not _is_digest(meta_rows.get("store_instance_nonce"))
            or meta_rows["store_instance_nonce"] != self._store_instance_nonce
        ):
            raise ValueError("store instance integrity failed")
        if "sealed" in meta_rows and meta_rows["sealed"] != "1":
            raise ValueError("sealed metadata is invalid")
        self._sealed = "sealed" in meta_rows or self._seal_path.exists()
        frame_count = self._connection.execute("SELECT COUNT(*) FROM frame_occurrences").fetchone()[0]
        transition_count = self._connection.execute("SELECT COUNT(*) FROM transitions").fetchone()[0]
        role_count = self._connection.execute("SELECT COUNT(*) FROM role_bindings").fetchone()[0]
        finalization_count = self._connection.execute("SELECT COUNT(*) FROM batch_finalizations").fetchone()[0]
        revision_rows = self._connection.execute(
            """SELECT snapshot_revision FROM transitions
               UNION ALL SELECT snapshot_revision FROM role_bindings
               UNION ALL SELECT snapshot_revision FROM batch_finalizations
               ORDER BY snapshot_revision"""
        )
        for expected_revision, row in enumerate(revision_rows, start=1):
            if row[0] != expected_revision:
                raise ValueError("snapshot revisions are not contiguous")
        if frame_count not in (0, transition_count + 1):
            raise ValueError("frame and transition counts are inconsistent")
        if not frame_count:
            root_count = self._connection.execute("SELECT COUNT(*) FROM integrity_roots").fetchone()[0]
            if set(meta_rows) != {"session_id", "recovery_authority_hash", "store_instance_nonce"} or transition_count or role_count or finalization_count or root_count:
                raise ValueError("empty store metadata is inconsistent")
            self._revision, self._transition_count, self._frame_count, self._initialized = 0, 0, 0, False
            return

        def validate_frame(row: sqlite3.Row, expected_index: int) -> tuple[str, bytes]:
            if row["frame_index"] != expected_index:
                raise ValueError("frame indices are not contiguous")
            if any(type(row[key]) is not int for key in ("frame_index", "rows", "columns", "canonical_size")) or not _is_digest(row["content_hash"]) or type(row["compressed"]) is not bytes:
                raise ValueError("frame storage types are invalid")
            try:
                canonical = zlib.decompress(row["compressed"])
            except Exception as error:
                raise ValueError("frame compression integrity failed") from error
            grid, rows, columns = _decode_frame(canonical)
            if (rows, columns, row["cell_type"], len(canonical)) != (
                row["rows"], row["columns"], "uint4", row["canonical_size"]
            ) or _frame_digest(canonical) != row["content_hash"]:
                raise ValueError("frame byte or metadata integrity failed")
            if _canonical_frame(grid)[0] != canonical:
                raise ValueError("frame uint4 padding is noncanonical")
            return row["content_hash"], canonical

        occurrence_cursor = iter(self._connection.execute(
            """SELECT o.frame_index,o.content_hash,b.rows,b.columns,b.cell_type,b.canonical_size,b.compressed
               FROM frame_occurrences o JOIN frame_blobs b USING(content_hash) ORDER BY o.frame_index"""
        ))
        before_hash, before_canonical = validate_frame(next(occurrence_cursor), 0)
        try:
            initial = _validate_initial(json.loads(meta_rows["initial_metadata"]))
        except Exception as error:
            raise ValueError("initial metadata integrity failed") from error
        chain = _initial_integrity(
            self._session_id,
            initial,
            before_hash,
            self._recovery_authority_hash,
            self._store_instance_nonce,
        )
        if meta_rows.get("initial_integrity") != chain:
            raise ValueError("session or initial integrity chain failed")
        level, score = initial["level"], initial["score"]
        valid_actions = initial["valid_actions"]
        terminal = initial["done"] or initial["game_over"] or initial["run_complete"]
        previous_game_over = initial["game_over"]
        pending_size = pending_next = pending_start = None
        for index, row in enumerate(self._connection.execute("SELECT * FROM transitions ORDER BY transition_index")):
            after_hash, after_canonical = validate_frame(next(occurrence_cursor), index + 1)
            try:
                integer_fields = ("transition_index", "before_frame_index", "after_frame_index", "before_level", "after_level", "before_score", "after_score", "batch_index", "batch_size", "snapshot_revision")
                boolean_fields = ("board_changed", "done", "game_over", "level_completed", "run_complete")
                if any(type(row[key]) is not int for key in integer_fields):
                    raise ValueError("integer storage type is invalid")
                if any(type(row[key]) is not int or row[key] not in (0, 1) for key in boolean_fields):
                    raise ValueError("boolean storage type is invalid")
                if type(row["reward"]) is not float or not math.isfinite(row["reward"]):
                    raise ValueError("reward storage type is invalid")
                for key in ("before_frame_hash", "after_frame_hash", "action_json", "action_origin", "before_valid_actions_json", "valid_actions_json", "integrity_hash"):
                    if type(row[key]) is not str:
                        raise ValueError("text storage type is invalid")
                if not all(_is_digest(row[key]) for key in ("before_frame_hash", "after_frame_hash", "integrity_hash")):
                    raise ValueError("digest storage value is invalid")
                action = json.loads(row["action_json"])
                valid = json.loads(row["valid_actions_json"])
                item = _validate_transition({
                    "schema_version": 1,
                    "action": action["action"],
                    "action_origin": row["action_origin"],
                    "data": action["data"],
                    "level": row["after_level"],
                    "score": row["after_score"],
                    "reward": row["reward"],
                    "board_changed": bool(row["board_changed"]),
                    "valid_actions": valid,
                    "done": bool(row["done"]),
                    "game_over": bool(row["game_over"]),
                    "level_completed": bool(row["level_completed"]),
                    "run_complete": bool(row["run_complete"]),
                    "batch_position": {"index": row["batch_index"], "size": row["batch_size"]},
                })
            except Exception as error:
                raise ValueError(f"transition {index} typed metadata integrity failed") from error
            if row["transition_index"] != index or set(action) != {"action", "data"} or row["before_frame_index"] != index or row["after_frame_index"] != index + 1:
                raise ValueError(f"transition {index} frame links are invalid")
            if row["before_frame_hash"] != before_hash or row["after_frame_hash"] != after_hash:
                raise ValueError(f"transition {index} frame hashes are invalid")
            if row["before_level"] != level or row["before_score"] != score:
                raise ValueError(f"transition {index} before metadata is invalid")
            if json.loads(row["before_valid_actions_json"]) != valid_actions:
                raise ValueError(f"transition {index} before valid actions are invalid")
            if bool(row["board_changed"]) != (before_canonical != after_canonical):
                raise ValueError(f"transition {index} board_changed is invalid")
            auto_reset = previous_game_over and item["action_origin"] == "engine_auto_reset" and item["action"] == "RESET"
            if (terminal and not auto_reset) or (not terminal and (item["action_origin"] != "model" or item["action"] not in valid_actions)):
                raise ValueError(f"transition {index} action authority is invalid")
            batch = item["batch_position"]
            if pending_next is not None:
                finalization = self._connection.execute(
                    "SELECT snapshot_revision FROM batch_finalizations WHERE batch_start_transition=?",
                    (pending_start,),
                ).fetchone()
                if finalization is not None and finalization["snapshot_revision"] < row["snapshot_revision"]:
                    pending_size = pending_next = pending_start = None
            if pending_next is None:
                if batch["index"] != 1:
                    raise ValueError(f"transition {index} batch does not start at one")
                pending_start = index
            elif batch["size"] != pending_size or batch["index"] != pending_next:
                raise ValueError(f"transition {index} batch continuity is invalid")
            pending_size = batch["size"]
            pending_next = (
                batch["index"] + 1
                if batch["index"] < batch["size"]
                and not (item["done"] or item["game_over"] or item["run_complete"] or item["level_completed"])
                else None
            )
            if pending_next is None:
                pending_start = None
            payload = self._integrity_payload(index, row)
            chain = _transition_integrity(chain, payload)
            if row["integrity_hash"] != chain:
                raise ValueError(f"transition {index} integrity chain failed")
            level, score, valid_actions = item["level"], item["score"], item["valid_actions"]
            terminal = item["done"] or item["game_over"] or item["run_complete"]
            previous_game_over = item["game_over"]
            before_hash, before_canonical = after_hash, after_canonical
        blob_count = self._connection.execute("SELECT COUNT(*) FROM frame_blobs").fetchone()[0]
        referenced_blobs = self._connection.execute("SELECT COUNT(DISTINCT content_hash) FROM frame_occurrences").fetchone()[0]
        if blob_count != referenced_blobs:
            raise ValueError("orphan or duplicate frame blobs exist")
        total_revision = transition_count + role_count + finalization_count
        self._validate_role_rows(transition_count, total_revision)
        self._validate_batch_finalizations(transition_count, total_revision)
        self._validate_integrity_roots(meta_rows["initial_integrity"], total_revision)
        self._transition_count = transition_count
        self._revision, self._frame_count, self._initialized = total_revision, frame_count, True

    @staticmethod
    def _integrity_payload(index: int, row: sqlite3.Row) -> dict[str, object]:
        return {
            "transition_index": index,
            "before_frame_index": row["before_frame_index"], "after_frame_index": row["after_frame_index"],
            "before_frame_hash": row["before_frame_hash"], "after_frame_hash": row["after_frame_hash"],
            "action": json.loads(row["action_json"]), "before_level": row["before_level"],
            "action_origin": row["action_origin"],
            "after_level": row["after_level"], "before_score": row["before_score"],
            "after_score": row["after_score"], "reward": row["reward"],
            "board_changed": bool(row["board_changed"]), "before_valid_actions": json.loads(row["before_valid_actions_json"]),
            "valid_actions": json.loads(row["valid_actions_json"]),
            "done": bool(row["done"]), "game_over": bool(row["game_over"]),
            "level_completed": bool(row["level_completed"]), "run_complete": bool(row["run_complete"]),
            "batch_position": {"index": row["batch_index"], "size": row["batch_size"]},
            "snapshot_revision": row["snapshot_revision"],
        }

    def _validate_role_rows(self, transition_count: int, revision: int) -> None:
        for expected, row in enumerate(self._connection.execute("SELECT * FROM role_bindings ORDER BY binding_index")):
            if row["binding_index"] != expected:
                raise ValueError("role binding indices are not contiguous")
            if not _is_int(row["snapshot_revision"]) or row["snapshot_revision"] > revision:
                raise ValueError("role binding revision is invalid")
            value, evidence = json.loads(row["value_json"]), json.loads(row["evidence_json"])
            _validate_json_tree(value)
            if type(row["role"]) is not str or not row["role"] or len(row["role"]) > 64:
                raise ValueError("role binding role is invalid")
            if type(evidence) is not list or not evidence or len(evidence) > 32 or len(set(evidence)) != len(evidence) or any(not _is_int(i) or i >= transition_count for i in evidence):
                raise ValueError("role binding evidence is invalid")
            expected = _sha256(_json_bytes({"session_id": self._session_id, "index": row["binding_index"], "revision": row["snapshot_revision"], "role": row["role"], "value": value, "evidence": evidence}))
            if row["integrity_hash"] != expected:
                raise ValueError("role binding integrity failed")

    def _validate_batch_finalizations(self, transition_count: int, revision: int) -> None:
        for expected_index, row in enumerate(
            self._connection.execute("SELECT * FROM batch_finalizations ORDER BY finalization_index")
        ):
            integer_fields = (
                "finalization_index",
                "snapshot_revision",
                "batch_start_transition",
                "declared_size",
                "executed_count",
            )
            if any(type(row[key]) is not int for key in integer_fields):
                raise ValueError("batch finalization integer storage type is invalid")
            if row["finalization_index"] != expected_index:
                raise ValueError("batch finalization indices are not contiguous")
            if not 1 <= row["snapshot_revision"] <= revision:
                raise ValueError("batch finalization revision is invalid")
            if row["source"] != "batch_capability" or row["reason"] not in _BATCH_FINALIZATION_REASONS:
                raise ValueError("batch finalization authority is invalid")
            if not _is_int(row["declared_size"], minimum=2, maximum=MAX_BATCH_SIZE):
                raise ValueError("batch finalization declared size is invalid")
            if not _is_int(row["executed_count"], minimum=1, maximum=row["declared_size"] - 1):
                raise ValueError("batch finalization executed count is invalid")
            start = row["batch_start_transition"]
            end = start + row["executed_count"] - 1
            if not _is_int(start) or end >= transition_count:
                raise ValueError("batch finalization transition range is invalid")
            transitions = list(self._connection.execute(
                """SELECT transition_index,batch_index,batch_size,snapshot_revision,
                          done,game_over,run_complete,level_completed
                   FROM transitions WHERE transition_index BETWEEN ? AND ?
                   ORDER BY transition_index""",
                (start, end),
            ))
            if len(transitions) != row["executed_count"] or any(
                transition["transition_index"] != start + offset
                or transition["batch_index"] != offset + 1
                or transition["batch_size"] != row["declared_size"]
                for offset, transition in enumerate(transitions)
            ):
                raise ValueError("batch finalization does not identify an executed batch prefix")
            last = transitions[-1]
            if any(last[key] for key in ("done", "game_over", "run_complete", "level_completed")):
                raise ValueError("batch finalization cannot replace a terminal batch boundary")
            if row["snapshot_revision"] <= last["snapshot_revision"]:
                raise ValueError("batch finalization precedes its executed batch prefix")
            next_transition = self._connection.execute(
                "SELECT snapshot_revision,batch_index FROM transitions WHERE transition_index=?",
                (end + 1,),
            ).fetchone()
            if next_transition is not None and (
                next_transition["snapshot_revision"] <= row["snapshot_revision"]
                or next_transition["batch_index"] != 1
            ):
                raise ValueError("batch finalization does not precede a new batch")
            payload = {
                "session_id": self._session_id,
                "index": row["finalization_index"],
                "revision": row["snapshot_revision"],
                "source": row["source"],
                "batch_start_transition": start,
                "declared_size": row["declared_size"],
                "executed_count": row["executed_count"],
                "reason": row["reason"],
            }
            if type(row["integrity_hash"]) is not str or row["integrity_hash"] != _sha256(_json_bytes(payload)):
                raise ValueError("batch finalization integrity failed")

    def _validate_integrity_roots(self, initial_hash: str, revision: int) -> None:
        roots = iter(self._connection.execute("SELECT * FROM integrity_roots ORDER BY snapshot_revision"))
        try:
            first = next(roots)
        except StopIteration as error:
            raise ValueError("integrity root is missing") from error
        chain = _root_integrity("0" * 64, 0, "initial", initial_hash)
        if (first["snapshot_revision"], first["kind"], first["object_hash"], first["chain_hash"]) != (0, "initial", initial_hash, chain):
            raise ValueError("initial integrity root failed")
        mutations = self._connection.execute(
            """SELECT snapshot_revision,'transition' AS kind,integrity_hash AS object_hash FROM transitions
               UNION ALL
               SELECT snapshot_revision,'role_binding' AS kind,integrity_hash AS object_hash FROM role_bindings
               UNION ALL
               SELECT snapshot_revision,'batch_finalization' AS kind,integrity_hash AS object_hash FROM batch_finalizations
               ORDER BY snapshot_revision"""
        )
        for expected, mutation in enumerate(mutations, start=1):
            try:
                root = next(roots)
            except StopIteration as error:
                raise ValueError("integrity root is truncated") from error
            chain = _root_integrity(chain, expected, mutation["kind"], mutation["object_hash"])
            if (
                mutation["snapshot_revision"] != expected
                or root["snapshot_revision"] != expected
                or root["kind"] != mutation["kind"]
                or root["object_hash"] != mutation["object_hash"]
                or root["chain_hash"] != chain
            ):
                raise ValueError("integrity root chain failed")
        if revision and expected != revision:
            raise ValueError("integrity root revision failed")
        try:
            next(roots)
        except StopIteration:
            return
        raise ValueError("integrity root has extra rows")

    def _refresh_writer(self) -> None:
        """Refresh append coordinates while holding ``BEGIN IMMEDIATE``.

        This is intentionally O(1): full historical consumption happens on
        open, query, and seal, while the integrity-linked tail and counts make
        concurrent ordinary writers safe without making 10k appends quadratic.
        """
        meta = {row["key"]: row["value"] for row in self._connection.execute("SELECT key,value FROM store_meta")}
        if meta.get("session_id") != self._session_id:
            raise ValueError("session identity integrity failed")
        if meta.get("recovery_authority_hash") != self._recovery_authority_hash:
            raise ValueError("recovery authority integrity failed")
        if meta.get("store_instance_nonce") != self._store_instance_nonce:
            raise ValueError("store instance integrity failed")
        self._refresh_sealed()
        self._sealed = self._sealed or "sealed" in meta
        if self._sealed:
            raise ValueError("store is sealed")
        frames = self._connection.execute("SELECT COUNT(*) FROM frame_occurrences").fetchone()[0]
        transitions = self._connection.execute("SELECT COUNT(*) FROM transitions").fetchone()[0]
        if frames != transitions + 1:
            raise ValueError("writer coordinates are inconsistent")
        roles = self._connection.execute("SELECT COUNT(*) FROM role_bindings").fetchone()[0]
        finalizations = self._connection.execute("SELECT COUNT(*) FROM batch_finalizations").fetchone()[0]
        self._frame_count, self._transition_count, self._revision, self._initialized = frames, transitions, transitions + roles + finalizations, frames > 0
        root_count = self._connection.execute("SELECT COUNT(*) FROM integrity_roots").fetchone()[0]
        if root_count != self._revision + 1:
            raise ValueError("writer integrity root count failed")
        if self._revision:
            root = self._connection.execute("SELECT * FROM integrity_roots WHERE snapshot_revision=?", (self._revision,)).fetchone()
            previous_root = self._connection.execute("SELECT chain_hash FROM integrity_roots WHERE snapshot_revision=?", (self._revision - 1,)).fetchone()[0]
            mutation = self._connection.execute(
                """SELECT 'transition' AS kind,integrity_hash FROM transitions WHERE snapshot_revision=?
                   UNION ALL SELECT 'role_binding' AS kind,integrity_hash FROM role_bindings WHERE snapshot_revision=?
                   UNION ALL SELECT 'batch_finalization' AS kind,integrity_hash FROM batch_finalizations WHERE snapshot_revision=?""",
                (self._revision, self._revision, self._revision),
            ).fetchone()
            if mutation is None or root["kind"] != mutation["kind"] or root["object_hash"] != mutation["integrity_hash"] or root["chain_hash"] != _root_integrity(previous_root, self._revision, mutation["kind"], mutation["integrity_hash"]):
                raise ValueError("writer integrity root tail failed")
        if transitions:
            row = self._connection.execute("SELECT * FROM transitions ORDER BY transition_index DESC LIMIT 1").fetchone()
            previous = (
                self._connection.execute("SELECT integrity_hash FROM transitions WHERE transition_index=?", (transitions - 2,)).fetchone()[0]
                if transitions > 1 else meta.get("initial_integrity")
            )
            if row["transition_index"] != transitions - 1 or row["integrity_hash"] != _transition_integrity(previous, self._integrity_payload(transitions - 1, row)):
                raise ValueError("writer tail integrity failed")

    @property
    def revision(self) -> int:
        if self._refresh_sealed():
            raise ValueError("store is sealed")
        return self._revision

    @property
    def session_id(self) -> str:
        if self._refresh_sealed():
            raise ValueError("store is sealed")
        return self._session_id

    @staticmethod
    def validate_batch_size(value: object) -> bool:
        """Validate the host's pre-execution analyzer batch-size contract."""
        return _is_int(value, minimum=1, maximum=MAX_BATCH_SIZE)

    def close(self) -> None:
        try:
            self._connection.close()
        finally:
            self._destroy_recovery_authority()

    def _destroy_recovery_authority(self) -> None:
        authority = self._recovery_key
        if type(authority) is bytearray:
            authority[:] = b"\x00" * len(authority)
        object.__setattr__(self, "_recovery_key", None)

    def _mutation_failure(self, message: str) -> MutationResult:
        return MutationResult(False, self._revision, (message,))

    def _insert_or_verify_frame(self, canonical: bytes, rows: int, columns: int) -> str:
        digest = _frame_digest(canonical)
        existing = self._connection.execute(
            "SELECT canonical_size, compressed FROM frame_blobs WHERE content_hash=?", (digest,)
        ).fetchone()
        if existing is not None:
            try:
                prior = zlib.decompress(existing["compressed"])
            except Exception as error:
                raise ValueError("stored frame compression is corrupt") from error
            if existing["canonical_size"] != len(canonical) or prior != canonical:
                raise ValueError("frame digest collision failed exact byte verification")
            return digest
        compressed = zlib.compress(canonical, level=9)
        self._connection.execute(
            "INSERT INTO frame_blobs VALUES(?,?,?,?,?,?)",
            (digest, rows, columns, "uint4", len(canonical), compressed),
        )
        return digest

    def record_initial_frame(self, grid: object, metadata: object) -> MutationResult:
        if self._refresh_sealed():
            return self._mutation_failure("store is sealed")
        if self._initialized:
            return self._mutation_failure("frame 0 already exists")
        lock_descriptor = None
        try:
            parsed = _validate_initial(metadata)
            canonical, rows, columns = _canonical_frame(grid)
            lock_descriptor = self._acquire_writer_lock()
            self._connection.execute("BEGIN IMMEDIATE")
            if self._refresh_sealed():
                raise ValueError("store is sealed")
            digest = self._insert_or_verify_frame(canonical, rows, columns)
            self._connection.execute("INSERT INTO frame_occurrences VALUES(0,?)", (digest,))
            self._connection.execute(
                "INSERT INTO store_meta(key,value) VALUES('initial_metadata',?)",
                (_json_bytes(parsed).decode("utf-8"),),
            )
            initial_hash = _initial_integrity(
                self._session_id,
                parsed,
                digest,
                self._recovery_authority_hash,
                self._store_instance_nonce,
            )
            self._connection.execute(
                "INSERT INTO store_meta(key,value) VALUES('initial_integrity',?)",
                (initial_hash,),
            )
            self._connection.execute(
                "INSERT INTO integrity_roots VALUES(0,'initial',?,?)",
                (initial_hash, _root_integrity("0" * 64, 0, "initial", initial_hash)),
            )
            self._connection.execute("COMMIT")
        except Exception as error:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            return self._mutation_failure(str(error) or "invalid initial frame")
        finally:
            self._release_writer_lock(lock_descriptor)
        self._initialized = True
        self._frame_count = 1
        return MutationResult(True, self._revision)

    def _latest_state(self) -> tuple[int, float, str, bytes]:
        if self._transition_count == 0:
            metadata_row = self._connection.execute(
                "SELECT value FROM store_meta WHERE key='initial_metadata'"
            ).fetchone()
            metadata = json.loads(metadata_row[0])
            frame = self._connection.execute(
                "SELECT o.content_hash,b.compressed FROM frame_occurrences o JOIN frame_blobs b USING(content_hash) WHERE o.frame_index=0"
            ).fetchone()
            return metadata["level"], metadata["score"], frame["content_hash"], zlib.decompress(frame["compressed"])
        row = self._connection.execute(
            """SELECT t.after_level,t.after_score,t.after_frame_hash,b.compressed
               FROM transitions t JOIN frame_blobs b ON b.content_hash=t.after_frame_hash
               WHERE t.transition_index=?""",
            (self._transition_count - 1,),
        ).fetchone()
        return row["after_level"], row["after_score"], row["after_frame_hash"], zlib.decompress(row["compressed"])

    def _latest_authority(self) -> tuple[list[str], bool, bool, int | None, int | None, str]:
        if self._transition_count == 0:
            metadata = json.loads(self._connection.execute("SELECT value FROM store_meta WHERE key='initial_metadata'").fetchone()[0])
            chain = self._connection.execute("SELECT value FROM store_meta WHERE key='initial_integrity'").fetchone()[0]
            return metadata["valid_actions"], bool(metadata["done"] or metadata["game_over"] or metadata["run_complete"]), bool(metadata["game_over"]), None, None, chain
        row = self._connection.execute("SELECT * FROM transitions WHERE transition_index=?", (self._transition_count - 1,)).fetchone()
        pending_next = (
            row["batch_index"] + 1
            if row["batch_index"] < row["batch_size"]
            and not (row["done"] or row["game_over"] or row["run_complete"] or row["level_completed"])
            else None
        )
        if pending_next is not None:
            batch_start = row["transition_index"] - row["batch_index"] + 1
            finalized = self._connection.execute(
                "SELECT 1 FROM batch_finalizations WHERE batch_start_transition=?",
                (batch_start,),
            ).fetchone()
            if finalized is not None:
                pending_next = None
        return json.loads(row["valid_actions_json"]), bool(row["done"] or row["game_over"] or row["run_complete"]), bool(row["game_over"]), row["batch_size"] if pending_next else None, pending_next, row["integrity_hash"]

    def _active_pending_batch(self) -> tuple[int, int, int] | None:
        if not self._transition_count:
            return None
        row = self._connection.execute(
            "SELECT * FROM transitions WHERE transition_index=?", (self._transition_count - 1,)
        ).fetchone()
        if (
            row["batch_index"] >= row["batch_size"]
            or any(row[key] for key in ("done", "game_over", "run_complete", "level_completed"))
        ):
            return None
        start = row["transition_index"] - row["batch_index"] + 1
        finalized = self._connection.execute(
            "SELECT 1 FROM batch_finalizations WHERE batch_start_transition=?", (start,)
        ).fetchone()
        if finalized is not None:
            return None
        return start, row["batch_size"], row["batch_index"]

    def _derive_batch_capability(self, start: int, declared_size: int) -> _BatchCapability:
        if not hmac.compare_digest(_sha256(self._recovery_key), self._recovery_authority_hash):
            raise ValueError("batch finalization authorization failed")
        row = self._connection.execute(
            "SELECT snapshot_revision FROM transitions WHERE transition_index=?", (start,)
        ).fetchone()
        if row is None:
            raise ValueError("batch finalization authorization failed")
        initial_integrity = self._connection.execute(
            "SELECT value FROM store_meta WHERE key='initial_integrity'"
        ).fetchone()[0]
        message = _json_bytes({
            "domain": "qwen38-batch-capability-v1",
            "store_instance_nonce": self._store_instance_nonce,
            "session_id": self._session_id,
            "initial_integrity": initial_integrity,
            "batch_start_transition": start,
            "declared_size": declared_size,
            "start_snapshot_revision": row["snapshot_revision"],
        })
        return _BatchCapability(
            hmac.new(self._recovery_key, message, hashlib.sha256).digest(),
            _CAPABILITY_GUARD,
        )

    def _derive_finalization_receipt(
        self,
        batch_capability: _BatchCapability,
        *,
        snapshot_revision: int,
        batch_start_transition: int,
        declared_size: int,
        executed_count: int,
        reason: str,
    ) -> _BatchFinalizationReceipt:
        if not hmac.compare_digest(_sha256(self._recovery_key), self._recovery_authority_hash):
            raise ValueError("batch finalization authorization failed")
        message = _json_bytes({
            "domain": "qwen38-batch-finalization-v1",
            "store_instance_nonce": self._store_instance_nonce,
            "session_id": self._session_id,
            "batch_capability_hash": _sha256(batch_capability._token),
            "snapshot_revision": snapshot_revision,
            "batch_start_transition": batch_start_transition,
            "declared_size": declared_size,
            "executed_count": executed_count,
            "reason": reason,
        })
        return _BatchFinalizationReceipt(
            hmac.new(self._recovery_key, message, hashlib.sha256).digest(),
            _CAPABILITY_GUARD,
        )

    def authorize_batch_finalization(self, request: object) -> _BatchFinalizationReceipt:
        """Mint a host-only receipt for one exact current finalization request."""
        root = _exact_object(request, _BATCH_AUTHORIZATION_KEYS, "batch finalization authorization")
        if type(root["schema_version"]) is not int or root["schema_version"] != SCHEMA_VERSION:
            raise ValueError("batch finalization authorization schema is unsupported")
        if not _is_int(root["snapshot_revision"]):
            raise ValueError("batch finalization authorization snapshot is invalid")
        if type(root["batch_capability"]) is not _BatchCapability:
            raise ValueError("batch finalization authorization failed")
        if type(root["reason"]) is not str or root["reason"] not in _BATCH_FINALIZATION_REASONS:
            raise ValueError("batch finalization reason is unsupported")
        if not _is_int(root["batch_start_transition"]):
            raise ValueError("batch finalization start is invalid")
        if not _is_int(root["declared_size"], minimum=2, maximum=MAX_BATCH_SIZE):
            raise ValueError("batch finalization declared size is invalid")
        if not _is_int(root["executed_count"], minimum=1, maximum=root["declared_size"] - 1):
            raise ValueError("batch finalization executed count is invalid")
        descriptor = self._acquire_writer_lock()
        try:
            self._connection.execute("BEGIN")
            self._audit_database()
            if self._refresh_sealed():
                raise ValueError("store is sealed")
            if root["snapshot_revision"] != self._revision:
                raise ValueError("batch finalization authorization snapshot is stale")
            pending = self._active_pending_batch()
            expected = (
                root["batch_start_transition"],
                root["declared_size"],
                root["executed_count"],
            )
            if pending is None or pending != expected:
                raise ValueError("batch finalization authorization failed")
            expected_batch = self._derive_batch_capability(pending[0], pending[1])
            if not hmac.compare_digest(root["batch_capability"]._token, expected_batch._token):
                raise ValueError("batch finalization authorization failed")
            receipt = self._derive_finalization_receipt(
                root["batch_capability"],
                snapshot_revision=root["snapshot_revision"],
                batch_start_transition=root["batch_start_transition"],
                declared_size=root["declared_size"],
                executed_count=root["executed_count"],
                reason=root["reason"],
            )
            self._connection.execute("COMMIT")
            return receipt
        except Exception:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            raise
        finally:
            self._release_writer_lock(descriptor)

    def recover_pending_batch_capability(self) -> _BatchCapability:
        """Recover only with the same 256-bit host authority supplied at creation.

        A default ephemeral authority deliberately makes an interrupted batch
        unrecoverable after process loss. The host must then abandon that
        session; no caller-asserted identity can override the incomplete batch.
        """
        if self._refresh_sealed():
            raise ValueError("store is sealed")
        descriptor = self._acquire_writer_lock()
        try:
            self._connection.execute("BEGIN")
            self._audit_database()
            if not hmac.compare_digest(_sha256(self._recovery_key), self._recovery_authority_hash):
                raise ValueError("host recovery authority is unavailable")
            pending = self._active_pending_batch()
            if pending is None:
                raise ValueError("no incomplete batch is recoverable")
            capability = self._derive_batch_capability(pending[0], pending[1])
            self._connection.execute("COMMIT")
            return capability
        except Exception:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            raise
        finally:
            self._release_writer_lock(descriptor)

    def finalize_batch(self, request: object) -> MutationResult:
        """Record why the capability-holding host stopped an incomplete batch."""
        if self._refresh_sealed():
            return self._mutation_failure("store is sealed")
        lock_descriptor = None
        try:
            root = _exact_object(request, _BATCH_FINALIZATION_KEYS, "batch finalization")
            if type(root["schema_version"]) is not int or root["schema_version"] != SCHEMA_VERSION:
                raise ValueError("batch finalization schema is unsupported")
            if not _is_int(root["snapshot_revision"]):
                raise ValueError("batch finalization snapshot is invalid")
            if type(root["capability"]) is not _BatchFinalizationReceipt:
                raise ValueError("batch finalization authorization failed")
            if type(root["reason"]) is not str or root["reason"] not in _BATCH_FINALIZATION_REASONS:
                raise ValueError("batch finalization reason is unsupported")
            if not _is_int(root["batch_start_transition"]):
                raise ValueError("batch finalization start is invalid")
            if not _is_int(root["declared_size"], minimum=2, maximum=MAX_BATCH_SIZE):
                raise ValueError("batch finalization declared size is invalid")
            if not _is_int(root["executed_count"], minimum=1, maximum=root["declared_size"] - 1):
                raise ValueError("batch finalization executed count is invalid")
            lock_descriptor = self._acquire_writer_lock()
            self._connection.execute("BEGIN IMMEDIATE")
            self._audit_database()
            if self._refresh_sealed():
                raise ValueError("store is sealed")
            if root["snapshot_revision"] != self._revision:
                raise ValueError("batch finalization snapshot is stale")
            pending = self._active_pending_batch()
            expected = (
                root["batch_start_transition"],
                root["declared_size"],
                root["executed_count"],
            )
            if pending is None or pending != expected:
                raise ValueError("batch finalization authorization failed")
            batch_capability = self._derive_batch_capability(pending[0], pending[1])
            expected_receipt = self._derive_finalization_receipt(
                batch_capability,
                snapshot_revision=root["snapshot_revision"],
                batch_start_transition=root["batch_start_transition"],
                declared_size=root["declared_size"],
                executed_count=root["executed_count"],
                reason=root["reason"],
            )
            if not hmac.compare_digest(root["capability"]._token, expected_receipt._token):
                raise ValueError("batch finalization authorization failed")
            finalization_index = self._connection.execute(
                "SELECT COUNT(*) FROM batch_finalizations"
            ).fetchone()[0]
            finalization_revision = self._revision + 1
            payload = {
                "session_id": self._session_id,
                "index": finalization_index,
                "revision": finalization_revision,
                "source": "batch_capability",
                "batch_start_transition": root["batch_start_transition"],
                "declared_size": root["declared_size"],
                "executed_count": root["executed_count"],
                "reason": root["reason"],
            }
            integrity = _sha256(_json_bytes(payload))
            self._connection.execute(
                "INSERT INTO batch_finalizations VALUES(?,?,?,?,?,?,?,?)",
                (
                    finalization_index,
                    finalization_revision,
                    root["batch_start_transition"],
                    root["declared_size"],
                    root["executed_count"],
                    root["reason"],
                    "batch_capability",
                    integrity,
                ),
            )
            previous_root = self._connection.execute(
                "SELECT chain_hash FROM integrity_roots WHERE snapshot_revision=?", (self._revision,)
            ).fetchone()[0]
            self._connection.execute(
                "INSERT INTO integrity_roots VALUES(?,?,?,?)",
                (
                    finalization_revision,
                    "batch_finalization",
                    integrity,
                    _root_integrity(
                        previous_root,
                        finalization_revision,
                        "batch_finalization",
                        integrity,
                    ),
                ),
            )
            self._connection.execute("COMMIT")
            self._revision = finalization_revision
            return MutationResult(True, self._revision)
        except Exception as error:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            return self._mutation_failure(str(error) or "invalid batch finalization")
        finally:
            self._release_writer_lock(lock_descriptor)

    def append_transition(self, metadata: object, grid: object) -> MutationResult:
        if self._refresh_sealed():
            return self._mutation_failure("store is sealed")
        if not self._initialized:
            return self._mutation_failure("frame 0 must be recorded first")
        lock_descriptor = None
        batch_capability = None
        try:
            item = _validate_transition(metadata)
            canonical, rows, columns = _canonical_frame(grid)
            lock_descriptor = self._acquire_writer_lock()
            self._connection.execute("BEGIN IMMEDIATE")
            self._refresh_writer()
            before_level, before_score, before_hash, before_canonical = self._latest_state()
            allowed, terminal, previous_game_over, pending_size, pending_next, previous_integrity = self._latest_authority()
            if item["board_changed"] is not (canonical != before_canonical):
                raise ValueError("board_changed disagrees with exact frame bytes")
            transition_index = self._transition_count
            after_frame_index = self._frame_count
            action, data = _validate_action(item["action"], item["data"])
            batch = item["batch_position"]
            auto_reset = previous_game_over and item["action_origin"] == "engine_auto_reset" and action == "RESET"
            if terminal and not auto_reset:
                raise ValueError("cannot append an action after a terminal transition")
            if not terminal and (item["action_origin"] != "model" or action not in allowed):
                raise ValueError("action was not allowed by the previous authoritative state")
            if pending_next is None and batch["index"] != 1:
                raise ValueError("batch must start at position 1")
            if pending_next is not None and (batch["index"] != pending_next or batch["size"] != pending_size):
                raise ValueError("batch continuity is invalid")
            opens_pending_batch = (
                batch["index"] == 1
                and batch["size"] > 1
                and not any(item[key] for key in ("done", "game_over", "run_complete", "level_completed"))
            )
            if opens_pending_batch and not hmac.compare_digest(
                _sha256(self._recovery_key), self._recovery_authority_hash
            ):
                raise ValueError("host recovery authority is unavailable for a new multi-action batch")
            after_hash = self._insert_or_verify_frame(canonical, rows, columns)
            self._connection.execute(
                "INSERT INTO frame_occurrences VALUES(?,?)", (after_frame_index, after_hash)
            )
            values = (
                    transition_index,
                    transition_index,
                    after_frame_index,
                    before_hash,
                    after_hash,
                    _json_bytes({"action": action, "data": data}).decode("utf-8"),
                    item["action_origin"],
                    before_level,
                    item["level"],
                    before_score,
                    item["score"],
                    item["reward"],
                    int(item["board_changed"]),
                    _json_bytes(allowed).decode("utf-8"),
                    _json_bytes(item["valid_actions"]).decode("utf-8"),
                    int(item["done"]),
                    int(item["game_over"]),
                    int(item["level_completed"]),
                    int(item["run_complete"]),
                    batch["index"],
                    batch["size"],
                    self._revision + 1,
            )
            payload = {
                "transition_index": transition_index, "before_frame_index": transition_index,
                "after_frame_index": after_frame_index, "before_frame_hash": before_hash,
                "after_frame_hash": after_hash, "action": {"action": action, "data": data},
                "action_origin": item["action_origin"],
                "before_level": before_level, "after_level": item["level"],
                "before_score": before_score, "after_score": item["score"], "reward": item["reward"],
                "board_changed": item["board_changed"], "before_valid_actions": allowed,
                "valid_actions": item["valid_actions"],
                "done": item["done"], "game_over": item["game_over"],
                "level_completed": item["level_completed"], "run_complete": item["run_complete"],
                "batch_position": {"index": batch["index"], "size": batch["size"]},
                "snapshot_revision": self._revision + 1,
            }
            integrity = _transition_integrity(previous_integrity, payload)
            self._connection.execute(
                "INSERT INTO transitions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                values + (integrity,),
            )
            previous_root = self._connection.execute(
                "SELECT chain_hash FROM integrity_roots WHERE snapshot_revision=?", (self._revision,)
            ).fetchone()[0]
            self._connection.execute(
                "INSERT INTO integrity_roots VALUES(?,?,?,?)",
                (self._revision + 1, "transition", integrity, _root_integrity(previous_root, self._revision + 1, "transition", integrity)),
            )
            if opens_pending_batch:
                batch_capability = self._derive_batch_capability(
                    transition_index, batch["size"]
                )
            self._connection.execute("COMMIT")
        except Exception as error:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            return self._mutation_failure(str(error) or "invalid transition")
        finally:
            self._release_writer_lock(lock_descriptor)
        self._revision += 1
        self._transition_count += 1
        self._frame_count += 1
        return MutationResult(True, self._revision, batch_capability=batch_capability)

    def stats(self) -> dict[str, int]:
        if self._refresh_sealed():
            raise ValueError("store is sealed")
        descriptor = self._acquire_writer_lock()
        try:
            if self._refresh_sealed():
                raise ValueError("store is sealed")
            self._connection.execute("BEGIN")
            self._audit_database()
            if self._refresh_sealed():
                raise ValueError("store is sealed")
            unique = self._connection.execute("SELECT COUNT(*) FROM frame_blobs").fetchone()[0]
            result = {"frame_occurrences": self._frame_count, "transitions": self._transition_count, "unique_frame_blobs": int(unique)}
            self._connection.execute("COMMIT")
            return result
        except Exception:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            raise
        finally:
            self._release_writer_lock(descriptor)

    def _error_response(self, message: str) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "ok": False,
            "snapshot_revision": self._revision,
            "error": message[:1024],
        }

    def _success_response(self, data: object) -> dict[str, object]:
        response = {
            "schema_version": SCHEMA_VERSION,
            "ok": True,
            "snapshot_revision": self._revision,
            "data": data,
        }
        if len(_json_bytes(response)) > MAX_RESPONSE_BYTES:
            return self._error_response("query response exceeds 256 KiB ceiling")
        return response

    def _validate_query(self, request: object) -> tuple[str, dict[str, object]]:
        root = _exact_object(request, _QUERY_KEYS, "query")
        if type(root["schema_version"]) is not int or root["schema_version"] != SCHEMA_VERSION:
            raise ValueError("query schema_version is unsupported")
        if not _is_int(root["snapshot_revision"]):
            raise ValueError("snapshot_revision must be a nonnegative built-in integer")
        if root["snapshot_revision"] != self._revision:
            raise ValueError("snapshot revision is stale")
        name = root["query"]
        if type(name) is not str or name not in _QUERY_PARAM_KEYS:
            raise ValueError("query name is unsupported")
        params = _exact_object(root["params"], _QUERY_PARAM_KEYS[name], f"{name} params")
        self._validate_query_params(name, params)
        return name, params

    def _validate_indices(self, value: object, *, ceiling: int, upper: int, label: str) -> list[int]:
        if type(value) is not list or not 1 <= len(value) <= ceiling:
            raise ValueError(f"{label} must contain 1 through {ceiling} indices")
        if any(not _is_int(index) or index >= upper for index in value):
            raise ValueError(f"{label} contains an out-of-range index")
        if len(set(value)) != len(value):
            raise ValueError(f"{label} contains duplicates")
        return value

    def _validate_query_params(self, name: str, params: dict[str, object]) -> None:
        if name == "frame":
            self._validate_indices(params["frame_indices"], ceiling=MAX_RAW_FRAMES, upper=self._frame_count, label="frame_indices")
        elif name == "transition":
            self._validate_indices(params["transition_indices"], ceiling=MAX_COMPACT_RECORDS, upper=self._transition_count, label="transition_indices")
        elif name == "repeated_states":
            if not _is_int(params["frame_index"]) or params["frame_index"] >= self._frame_count:
                raise ValueError("frame_index is out of range")
            self._validate_limit(params["limit"])
        elif name in {"prior_actions", "ineffective_loops", "contradictions"}:
            if not _is_int(params["before_transition"]) or params["before_transition"] > self._transition_count:
                raise ValueError("before_transition is out of range")
            self._validate_limit(params["limit"])
            if name == "prior_actions":
                if params["action"] is not None:
                    action = params["action"]
                    if type(action) is not dict or set(action) != {"action", "data"}:
                        raise ValueError("prior action filter is invalid")
                    _validate_action(action["action"], action["data"])
                if params["before_state"] is not None and not _is_digest(params["before_state"]):
                    raise ValueError("before_state filter is invalid")
                if params["role"] is not None and (
                    type(params["role"]) is not str or not params["role"] or len(params["role"]) > 64
                ):
                    raise ValueError("role filter is invalid")
            elif name == "ineffective_loops":
                if not _is_int(params["max_period"], minimum=1, maximum=4):
                    raise ValueError("max_period must be 1 through 4")
                if not _is_int(params["min_repeats"], minimum=2, maximum=16):
                    raise ValueError("min_repeats must be 2 through 16")
                if not _is_int(params["scan_limit"], minimum=2, maximum=MAX_QUERY_SCAN):
                    raise ValueError("scan_limit is out of range")
        elif name == "changes":
            start, end = params["start_transition"], params["end_transition"]
            if not _is_int(start) or not _is_int(end) or start > end or end >= self._transition_count:
                raise ValueError("transition range is out of range")
            self._validate_limit(params["limit"])
        elif name == "same_role":
            if type(params["role"]) is not str or not params["role"] or len(params["role"]) > 64:
                raise ValueError("same_role role is invalid")

    @staticmethod
    def _validate_limit(value: object) -> None:
        if not _is_int(value, minimum=1, maximum=MAX_COMPACT_RECORDS):
            raise ValueError(f"limit must be a built-in integer from 1 through {MAX_COMPACT_RECORDS}")

    def query(self, request: object) -> dict[str, object]:
        if self._refresh_sealed():
            return self._error_response("store is sealed")
        lock_descriptor = None
        try:
            lock_descriptor = self._acquire_writer_lock()
            if self._refresh_sealed():
                raise ValueError("store is sealed")
            self._connection.execute("BEGIN")
            self._audit_database()
            if self._refresh_sealed():
                raise ValueError("store is sealed")
            name, params = self._validate_query(request)
            if name == "frame":
                data = self._query_frames(params["frame_indices"])
            elif name == "transition":
                data = self._query_transitions(params["transition_indices"])
            elif name == "repeated_states":
                data = self._query_repeated(params["frame_index"], params["limit"])
            elif name == "prior_actions":
                data = self._query_prior(params)
            elif name == "changes":
                data = self._query_changes(params["start_transition"], params["end_transition"], params["limit"])
            elif name == "ineffective_loops":
                data = self._query_loops(params)
            elif name == "contradictions":
                data = self._query_contradictions(params["before_transition"], params["limit"])
            else:
                role = name if name in {"avatar", "inventory"} else params["role"]
                data = self._query_role(role)
            response = self._success_response(data)
            self._connection.execute("COMMIT")
            return response
        except Exception as error:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            return self._error_response(str(error) or "malformed query")
        finally:
            self._release_writer_lock(lock_descriptor)

    def _query_frames(self, indices: list[int]) -> list[dict[str, object]]:
        result = []
        for index in indices:
            row = self._connection.execute(
                """SELECT o.frame_index,o.content_hash,b.rows,b.columns,b.cell_type,b.compressed
                   FROM frame_occurrences o JOIN frame_blobs b USING(content_hash)
                   WHERE o.frame_index=?""",
                (index,),
            ).fetchone()
            canonical = zlib.decompress(row["compressed"])
            if _frame_digest(canonical) != row["content_hash"]:
                raise ValueError("stored frame digest verification failed")
            grid, rows, columns = _decode_frame(canonical)
            if rows != row["rows"] or columns != row["columns"] or row["cell_type"] != "uint4":
                raise ValueError("stored frame metadata verification failed")
            result.append(
                {
                    "frame_index": row["frame_index"],
                    "content_hash": row["content_hash"],
                    "rows": rows,
                    "columns": columns,
                    "cell_type": "uint4",
                    "grid": grid,
                }
            )
        return result

    @staticmethod
    def _transition_dict(row: sqlite3.Row) -> dict[str, object]:
        return {
            "transition_index": row["transition_index"],
            "before_frame_index": row["before_frame_index"],
            "after_frame_index": row["after_frame_index"],
            "before_frame_hash": row["before_frame_hash"],
            "after_frame_hash": row["after_frame_hash"],
            "action": json.loads(row["action_json"]),
            "action_origin": row["action_origin"],
            "before_level": row["before_level"],
            "after_level": row["after_level"],
            "before_score": row["before_score"],
            "after_score": row["after_score"],
            "reward": row["reward"],
            "board_changed": bool(row["board_changed"]),
            "before_valid_actions": json.loads(row["before_valid_actions_json"]),
            "valid_actions": json.loads(row["valid_actions_json"]),
            "done": bool(row["done"]),
            "game_over": bool(row["game_over"]),
            "level_completed": bool(row["level_completed"]),
            "run_complete": bool(row["run_complete"]),
            "batch_position": {"index": row["batch_index"], "size": row["batch_size"]},
            "snapshot_revision": row["snapshot_revision"],
        }

    def _query_transitions(self, indices: list[int]) -> list[dict[str, object]]:
        return [
            self._transition_dict(
                self._connection.execute("SELECT * FROM transitions WHERE transition_index=?", (index,)).fetchone()
            )
            for index in indices
        ]

    def _query_repeated(self, frame_index: int, limit: int) -> dict[str, object]:
        content_hash = self._connection.execute(
            "SELECT content_hash FROM frame_occurrences WHERE frame_index=?", (frame_index,)
        ).fetchone()[0]
        indices = [
            row[0]
            for row in self._connection.execute(
                "SELECT frame_index FROM frame_occurrences WHERE content_hash=? ORDER BY frame_index LIMIT ?",
                (content_hash, limit),
            )
        ]
        return {"content_hash": content_hash, "frame_indices": indices}

    def _query_prior(self, params: dict[str, object]) -> object:
        before, limit = params["before_transition"], params["limit"]
        clauses = ["transition_index < ?"]
        arguments: list[object] = [before]
        if params["action"] is not None:
            clauses.append("action_json = ?")
            arguments.append(_json_bytes(params["action"]).decode("utf-8"))
        if params["before_state"] is not None:
            clauses.append("before_frame_hash = ?")
            arguments.append(params["before_state"])
        if params["role"] is not None:
            binding = self._query_role(params["role"])
            if binding["status"] != "available":
                return binding
            evidence = sorted({index for item in binding["bindings"] for index in item["evidence_indices"] if index < before})
            if not evidence:
                return []
            clauses.append("transition_index IN (%s)" % ",".join("?" for _ in evidence))
            arguments.extend(evidence)
        arguments.append(limit)
        rows = list(self._connection.execute(
            f"SELECT * FROM transitions WHERE {' AND '.join(clauses)} ORDER BY transition_index DESC LIMIT ?",
            arguments,
        ))
        rows.reverse()
        return [self._transition_dict(row) for row in rows]

    def _query_role(self, role: str) -> dict[str, object]:
        rows = list(self._connection.execute(
            "SELECT value_json,evidence_json FROM role_bindings WHERE role=? AND snapshot_revision <= ? ORDER BY binding_index DESC LIMIT ?",
            (role, self._revision, MAX_COMPACT_RECORDS),
        ))
        if not rows:
            return {"status": "unavailable", "reason": "no authoritative typed role binding"}
        rows.reverse()
        bindings = [{"value": json.loads(row["value_json"]), "evidence_indices": json.loads(row["evidence_json"])} for row in rows]
        summary = self._connection.execute(
            "SELECT COUNT(*) AS total,COUNT(DISTINCT value_json) AS identities FROM role_bindings WHERE role=? AND snapshot_revision <= ?",
            (role, self._revision),
        ).fetchone()
        return {
            "status": "available" if summary["identities"] == 1 else "ambiguous",
            "bindings": bindings,
            "total_bindings": summary["total"],
            "truncated": summary["total"] > len(bindings),
        }

    def bind_roles(self, request: object) -> MutationResult:
        if self._refresh_sealed():
            return self._mutation_failure("store is sealed")
        lock_descriptor = None
        try:
            root = _exact_object(request, _ROLE_REQUEST_KEYS, "role binding request")
            if type(root["schema_version"]) is not int or root["schema_version"] != 1:
                raise ValueError("role binding schema is unsupported")
            if not _is_int(root["snapshot_revision"]):
                raise ValueError("role binding revision is invalid")
            bindings = root["bindings"]
            if type(bindings) is not list or not 1 <= len(bindings) <= MAX_ROLE_BINDINGS:
                raise ValueError("bindings must be a nonempty bounded list")
            parsed = []
            for raw in bindings:
                item = _exact_object(raw, _ROLE_BINDING_KEYS, "role binding")
                if type(item["role"]) is not str or not item["role"] or len(item["role"]) > 64:
                    raise ValueError("role is invalid")
                _validate_json_tree(item["value"])
                evidence = item["evidence_indices"]
                if type(evidence) is not list or not evidence or len(evidence) > 32 or len(set(evidence)) != len(evidence):
                    raise ValueError("role evidence is invalid")
                parsed.append(item)
            lock_descriptor = self._acquire_writer_lock()
            self._connection.execute("BEGIN IMMEDIATE")
            self._audit_database()
            if self._refresh_sealed():
                raise ValueError("store is sealed")
            if root["snapshot_revision"] != self._revision:
                raise ValueError("role binding snapshot is stale")
            start = self._connection.execute("SELECT COUNT(*) FROM role_bindings").fetchone()[0]
            if start + len(parsed) > MAX_ROLE_BINDINGS:
                raise ValueError("total role binding limit exceeded")
            previous_root = self._connection.execute(
                "SELECT chain_hash FROM integrity_roots WHERE snapshot_revision=?", (self._revision,)
            ).fetchone()[0]
            for offset, item in enumerate(parsed):
                evidence = item["evidence_indices"]
                if any(not _is_int(index) or index >= self._transition_count for index in evidence):
                    raise ValueError("role evidence is future or out of range")
                index = start + offset
                binding_revision = self._revision + offset + 1
                payload = {"session_id": self._session_id, "index": index, "revision": binding_revision, "role": item["role"], "value": item["value"], "evidence": evidence}
                binding_hash = _sha256(_json_bytes(payload))
                self._connection.execute("INSERT INTO role_bindings VALUES(?,?,?,?,?,?)", (
                    index, binding_revision, item["role"], _json_bytes(item["value"]).decode(),
                    _json_bytes(evidence).decode(), binding_hash,
                ))
                next_root = _root_integrity(previous_root, binding_revision, "role_binding", binding_hash)
                self._connection.execute(
                    "INSERT INTO integrity_roots VALUES(?,?,?,?)",
                    (binding_revision, "role_binding", binding_hash, next_root),
                )
                previous_root = next_root
            self._connection.execute("COMMIT")
            self._revision += len(parsed)
            return MutationResult(True, self._revision)
        except Exception as error:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            return self._mutation_failure(str(error) or "invalid role binding")
        finally:
            self._release_writer_lock(lock_descriptor)

    def _query_changes(self, start: int, end: int, limit: int) -> list[dict[str, object]]:
        rows = self._connection.execute(
            """SELECT transition_index,before_score,after_score,before_level,after_level
               FROM transitions WHERE transition_index BETWEEN ? AND ?
               AND (before_score != after_score OR before_level != after_level)
               ORDER BY transition_index LIMIT ?""",
            (start, end, limit),
        )
        return [
            {
                "transition_index": row["transition_index"],
                "score_changed": row["before_score"] != row["after_score"],
                "level_changed": row["before_level"] != row["after_level"],
                "before_score": row["before_score"],
                "after_score": row["after_score"],
                "before_level": row["before_level"],
                "after_level": row["after_level"],
            }
            for row in rows
        ]

    def _query_loops(self, params: dict[str, object]) -> list[dict[str, object]]:
        before, limit = params["before_transition"], params["limit"]
        scan = min(params["scan_limit"], before)
        rows = list(self._connection.execute(
            "SELECT * FROM transitions WHERE transition_index < ? ORDER BY transition_index DESC LIMIT ?",
            (before, scan),
        ))
        rows.reverse()
        signatures = [
            (row["before_frame_hash"], row["action_json"], row["after_frame_hash"])
            if row["before_score"] == row["after_score"]
            and row["before_level"] == row["after_level"]
            and row["reward"] == 0.0
            and frozenset(json.loads(row["before_valid_actions_json"]))
            == frozenset(json.loads(row["valid_actions_json"]))
            and not (row["done"] or row["game_over"] or row["level_completed"] or row["run_complete"])
            else None
            for row in rows
        ]
        found: list[dict[str, object]] = []
        for start in range(len(rows)):
            for period in range(1, params["max_period"] + 1):
                if start + period * params["min_repeats"] > len(rows):
                    continue
                block = signatures[start : start + period]
                if None in block:
                    continue
                if any(period % smaller == 0 and block == block[:smaller] * (period // smaller) for smaller in range(1, period)):
                    continue
                repeats = 1
                while start + (repeats + 1) * period <= len(rows) and signatures[start + repeats * period : start + (repeats + 1) * period] == block:
                    repeats += 1
                if repeats < params["min_repeats"]:
                    continue
                if start >= period and signatures[start - period : start] == block:
                    continue
                found.append({
                    "period": period, "repeats": repeats,
                    "start_transition": rows[start]["transition_index"],
                    "end_transition": rows[start + repeats * period - 1]["transition_index"],
                })
                if len(found) == limit:
                    return found
        return found

    def _query_contradictions(self, before: int, limit: int) -> list[dict[str, int]]:
        # The indexed self-join keeps the Python resident result bounded; it
        # compares only exact state/action matches and all recorded outcomes.
        rows = self._connection.execute(
            """
            SELECT left_row.transition_index AS left_transition,
                   right_row.transition_index AS right_transition
            FROM transitions AS left_row INDEXED BY transitions_state_action
            JOIN transitions AS right_row INDEXED BY transitions_state_action
             ON right_row.before_frame_hash=left_row.before_frame_hash
             AND right_row.action_json=left_row.action_json
             AND right_row.before_valid_actions_json=left_row.before_valid_actions_json
             AND right_row.transition_index > left_row.transition_index
            WHERE left_row.transition_index < ? AND right_row.transition_index < ?
              AND (left_row.after_frame_hash != right_row.after_frame_hash
                OR left_row.after_level != right_row.after_level
                OR left_row.after_score != right_row.after_score
                OR left_row.reward != right_row.reward
                OR left_row.valid_actions_json != right_row.valid_actions_json
                OR left_row.done != right_row.done
                OR left_row.game_over != right_row.game_over
                OR left_row.level_completed != right_row.level_completed
                OR left_row.run_complete != right_row.run_complete)
            ORDER BY right_row.transition_index,left_row.transition_index LIMIT ?
            """,
            (before, before, limit),
        )
        return [
            {
                "left_transition": row["left_transition"],
                "right_transition": row["right_transition"],
            }
            for row in rows
        ]

    def initial_payload(self) -> dict[str, object]:
        if self._refresh_sealed():
            raise ValueError("store is sealed")
        descriptor = self._acquire_writer_lock()
        try:
            if self._refresh_sealed():
                raise ValueError("store is sealed")
            self._connection.execute("BEGIN")
            self._audit_database()
            if self._refresh_sealed():
                raise ValueError("store is sealed")
            payload = self._initial_payload_unlocked()
            self._connection.execute("COMMIT")
            return payload
        except Exception:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            raise
        finally:
            self._release_writer_lock(descriptor)

    def _initial_payload_unlocked(self) -> dict[str, object]:
        latest: dict[str, object] | None = None
        if self._initialized:
            frame_index = self._frame_count - 1
            content_hash = self._connection.execute(
                "SELECT content_hash FROM frame_occurrences WHERE frame_index=?", (frame_index,)
            ).fetchone()[0]
            if self._transition_count:
                row = self._connection.execute(
                    "SELECT after_level,after_score,valid_actions_json,done,game_over,run_complete FROM transitions WHERE transition_index=?",
                    (self._transition_count - 1,),
                ).fetchone()
                level, score = row["after_level"], row["after_score"]
                valid_actions = json.loads(row["valid_actions_json"])
                done, game_over, run_complete = bool(row["done"]), bool(row["game_over"]), bool(row["run_complete"])
            else:
                initial = json.loads(self._connection.execute("SELECT value FROM store_meta WHERE key='initial_metadata'").fetchone()[0])
                level, score, valid_actions = initial["level"], initial["score"], initial["valid_actions"]
                done, game_over, run_complete = initial["done"], initial["game_over"], initial["run_complete"]
            latest = {
                "frame_index": frame_index,
                "content_hash": content_hash,
                "level": level,
                "score": score,
                "valid_actions": valid_actions,
                "done": done,
                "game_over": game_over,
                "run_complete": run_complete,
            }
        payload = {
            "schema_version": SCHEMA_VERSION,
            "session_id": self._session_id,
            "snapshot_revision": self._revision,
            "frame_count": self._frame_count,
            "transition_count": self._transition_count,
            "latest": latest,
        }
        if len(_json_bytes(payload)) > MAX_INITIAL_PAYLOAD_BYTES:
            raise ValueError("initial payload exceeds 64 KiB ceiling")
        return payload

    def seal(self) -> dict[str, object]:
        """Checkpoint to one immutable logical artifact and forbid further access.

        The returned SHA-256 must be recorded outside this directory.  Local
        integrity chains detect accidental/ordinary mutation; they are not a
        cryptographic signature against an actor able to rewrite code and data.
        """
        if self._refresh_sealed():
            raise ValueError("store is already sealed")
        descriptor = self._acquire_writer_lock()
        try:
            if self._refresh_sealed():
                raise ValueError("store is already sealed")
            self._connection.execute("BEGIN")
            self._audit_database()
            if [row[0] for row in self._connection.execute("PRAGMA integrity_check")] != ["ok"]:
                raise ValueError("SQLite integrity check failed")
            if self._active_pending_batch() is not None:
                raise ValueError("cannot seal an incomplete batch")
            self._connection.execute("COMMIT")
            checkpoint = self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if checkpoint is None or checkpoint[0] != 0:
                raise ValueError("WAL checkpoint is busy; store remains unsealed")
            self._connection.execute("BEGIN IMMEDIATE")
            self._audit_database()
            if self._refresh_sealed():
                raise ValueError("store is already sealed")
            wal_path = Path(str(self._database_path) + "-wal")
            if wal_path.exists() and wal_path.stat().st_size:
                raise ValueError("WAL checkpoint did not produce a single artifact")
            database_fd = os.open(self._database_path, os.O_RDONLY)
            try:
                os.fsync(database_fd)
            finally:
                os.close(database_fd)
            raw = self._database_path.read_bytes()
            artifact = {
                "schema_version": SCHEMA_VERSION,
                "path": "evidence.sqlite3",
                "size": len(raw),
                "sha256": _sha256(raw),
                "wal": {"present": False},
            }
            self._publish_seal_receipt(artifact)
            self._connection.execute("COMMIT")
            self._sealed = True
            receipt = self._read_seal_receipt()
            self._destroy_recovery_authority()
            return receipt
        except Exception:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            if self._seal_path.exists():
                try:
                    artifact = self._read_seal_receipt()
                except Exception:
                    self._seal_path.unlink(missing_ok=True)
                else:
                    self._sealed = True
                    self._destroy_recovery_authority()
                    return artifact
            self._sealed = False
            raise
        finally:
            self._release_writer_lock(descriptor)

    def seal_and_close(self) -> dict[str, object]:
        artifact = self.seal()
        self.close()
        raw = self._database_path.read_bytes()
        if len(raw) != artifact["size"] or _sha256(raw) != artifact["sha256"]:
            raise ValueError("sealed artifact changed while closing")
        wal_path = Path(str(self._database_path) + "-wal")
        if wal_path.exists() and wal_path.stat().st_size:
            raise ValueError("sealed artifact retained a WAL sidecar")
        self._lock_path.unlink(missing_ok=True)
        directory_fd = os.open(self._root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return artifact

    def resident_metadata_bytes(self) -> int:
        """Recursively count all Python-owned store metadata, excluding SQLite C state.

        The SQLite connection is deliberately reported separately by omission:
        Python cannot introspect its native page cache.  The result still counts
        every Python container and scalar retained by this object, so no growing
        history list can be hidden by a shallow ``getsizeof(self)`` measurement.
        """

        if self._refresh_sealed():
            raise ValueError("store is sealed")
        seen: set[int] = set()

        def measure(value: object) -> int:
            identity = id(value)
            if identity in seen or isinstance(value, sqlite3.Connection):
                return 0
            seen.add(identity)
            total = sys.getsizeof(value)
            if isinstance(value, dict):
                total += sum(measure(key) + measure(item) for key, item in value.items())
            elif isinstance(value, (tuple, list, set, frozenset)):
                total += sum(measure(item) for item in value)
            elif hasattr(value, "__dict__"):
                total += measure(vars(value))
            elif hasattr(value, "__slots__"):
                total += sum(measure(getattr(value, name)) for name in value.__slots__ if hasattr(value, name))
            return total

        return measure(self)
