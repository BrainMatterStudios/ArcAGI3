"""Durable, bounded, host-owned evidence for the Qwen3.8 Stage 1 patch.

The store is deliberately independent of the scored harness.  It persists one
immutable record per executed action and exposes only revision-bound, bounded
queries.  Raw grids are canonical uint4 byte strings: their shape and cell type
are part of the digest, and a matching digest is never trusted without an exact
byte comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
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
ACTION_IDS: Final = frozenset({"UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE", "RESET"})

_INITIAL_KEYS: Final = frozenset(
    {"level", "score", "valid_actions", "done", "game_over", "run_complete"}
)
_TRANSITION_KEYS: Final = frozenset(
    {
        "schema_version",
        "action",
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
    "prior_actions": frozenset({"before_transition", "limit"}),
    "changes": frozenset({"start_transition", "end_transition", "limit"}),
    "ineffective_loops": frozenset({"before_transition", "limit"}),
    "contradictions": frozenset({"before_transition", "limit"}),
    "avatar": frozenset(),
    "inventory": frozenset(),
    "same_role": frozenset(),
}


@dataclass(frozen=True, slots=True)
class MutationResult:
    accepted: bool
    revision: int
    errors: tuple[str, ...] = ()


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
        not _is_int(parsed["row"], maximum=1_000_000)
        or not _is_int(parsed["col"], maximum=1_000_000)
    ):
        raise ValueError("mouse coordinates must be bounded built-in integers")
    return action, parsed


def _validate_transition(value: object) -> dict[str, object]:
    item = _exact_object(value, _TRANSITION_KEYS, "transition metadata")
    if item["schema_version"] != SCHEMA_VERSION or type(item["schema_version"]) is not int:
        raise ValueError("schema_version is unsupported")
    _validate_action(item["action"], item["data"])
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


class EvidenceStore:
    """SQLite-backed immutable evidence with no in-memory history cache."""

    __slots__ = (
        "_root",
        "_database_path",
        "_connection",
        "_session_id",
        "_revision",
        "_frame_count",
        "_initialized",
    )

    def __init__(self, root: str | os.PathLike[str], session_id: str) -> None:
        if type(session_id) is not str or not session_id or len(session_id.encode("utf-8")) > 128:
            raise ValueError("session_id must be a nonempty bounded string")
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._database_path = self._root / "evidence.sqlite3"
        self._connection = sqlite3.connect(self._database_path, isolation_level=None)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute("PRAGMA synchronous = FULL")
        self._create_schema()
        persisted = self._connection.execute("SELECT value FROM store_meta WHERE key='session_id'").fetchone()
        if persisted is None:
            self._connection.execute("INSERT INTO store_meta(key,value) VALUES('session_id',?)", (session_id,))
        elif persisted[0] != session_id:
            self._connection.close()
            raise ValueError("session identity does not match durable evidence")
        self._session_id = session_id
        row = self._connection.execute(
            "SELECT COUNT(*) AS frames, (SELECT COUNT(*) FROM transitions) AS transitions FROM frame_occurrences"
        ).fetchone()
        self._frame_count = int(row["frames"])
        self._revision = int(row["transitions"])
        self._initialized = self._frame_count > 0
        if self._frame_count not in (0, self._revision + 1):
            self._connection.close()
            raise ValueError("durable evidence indices are inconsistent")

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
                before_level INTEGER NOT NULL,
                after_level INTEGER NOT NULL,
                before_score INTEGER NOT NULL,
                after_score INTEGER NOT NULL,
                reward REAL NOT NULL,
                board_changed INTEGER NOT NULL,
                valid_actions_json TEXT NOT NULL,
                done INTEGER NOT NULL,
                game_over INTEGER NOT NULL,
                level_completed INTEGER NOT NULL,
                run_complete INTEGER NOT NULL,
                batch_index INTEGER NOT NULL,
                batch_size INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS frame_occurrences_hash ON frame_occurrences(content_hash, frame_index);
            CREATE INDEX IF NOT EXISTS transitions_before_hash ON transitions(before_frame_hash, transition_index);
            CREATE INDEX IF NOT EXISTS transitions_state_action ON transitions(before_frame_hash, action_json, transition_index);
            CREATE TRIGGER IF NOT EXISTS frame_blobs_no_update BEFORE UPDATE ON frame_blobs BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS frame_blobs_no_delete BEFORE DELETE ON frame_blobs BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS frame_occurrences_no_update BEFORE UPDATE ON frame_occurrences BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS frame_occurrences_no_delete BEFORE DELETE ON frame_occurrences BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS transitions_no_update BEFORE UPDATE ON transitions BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS transitions_no_delete BEFORE DELETE ON transitions BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            """
        )

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def session_id(self) -> str:
        return self._session_id

    def close(self) -> None:
        self._connection.close()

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
        if self._initialized:
            return self._mutation_failure("frame 0 already exists")
        try:
            parsed = _validate_initial(metadata)
            canonical, rows, columns = _canonical_frame(grid)
            self._connection.execute("BEGIN IMMEDIATE")
            digest = self._insert_or_verify_frame(canonical, rows, columns)
            self._connection.execute("INSERT INTO frame_occurrences VALUES(0,?)", (digest,))
            self._connection.execute(
                "INSERT INTO store_meta(key,value) VALUES('initial_metadata',?)",
                (_json_bytes(parsed).decode("utf-8"),),
            )
            self._connection.execute("COMMIT")
        except Exception as error:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            return self._mutation_failure(str(error) or "invalid initial frame")
        self._initialized = True
        self._frame_count = 1
        return MutationResult(True, self._revision)

    def _latest_state(self) -> tuple[int, float, str, bytes]:
        if self._revision == 0:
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
            (self._revision - 1,),
        ).fetchone()
        return row["after_level"], row["after_score"], row["after_frame_hash"], zlib.decompress(row["compressed"])

    def append_transition(self, metadata: object, grid: object) -> MutationResult:
        if not self._initialized:
            return self._mutation_failure("frame 0 must be recorded first")
        try:
            item = _validate_transition(metadata)
            canonical, rows, columns = _canonical_frame(grid)
            before_level, before_score, before_hash, before_canonical = self._latest_state()
            if item["board_changed"] is not (canonical != before_canonical):
                raise ValueError("board_changed disagrees with exact frame bytes")
            transition_index = self._revision
            after_frame_index = self._frame_count
            action, data = _validate_action(item["action"], item["data"])
            batch = item["batch_position"]
            self._connection.execute("BEGIN IMMEDIATE")
            after_hash = self._insert_or_verify_frame(canonical, rows, columns)
            self._connection.execute(
                "INSERT INTO frame_occurrences VALUES(?,?)", (after_frame_index, after_hash)
            )
            self._connection.execute(
                "INSERT INTO transitions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    transition_index,
                    transition_index,
                    after_frame_index,
                    before_hash,
                    after_hash,
                    _json_bytes({"action": action, "data": data}).decode("utf-8"),
                    before_level,
                    item["level"],
                    before_score,
                    item["score"],
                    item["reward"],
                    int(item["board_changed"]),
                    _json_bytes(item["valid_actions"]).decode("utf-8"),
                    int(item["done"]),
                    int(item["game_over"]),
                    int(item["level_completed"]),
                    int(item["run_complete"]),
                    batch["index"],
                    batch["size"],
                ),
            )
            self._connection.execute("COMMIT")
        except Exception as error:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            return self._mutation_failure(str(error) or "invalid transition")
        self._revision += 1
        self._frame_count += 1
        return MutationResult(True, self._revision)

    def stats(self) -> dict[str, int]:
        unique = self._connection.execute("SELECT COUNT(*) FROM frame_blobs").fetchone()[0]
        return {
            "frame_occurrences": self._frame_count,
            "transitions": self._revision,
            "unique_frame_blobs": int(unique),
        }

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
            self._validate_indices(params["transition_indices"], ceiling=MAX_COMPACT_RECORDS, upper=self._revision, label="transition_indices")
        elif name == "repeated_states":
            if not _is_int(params["frame_index"]) or params["frame_index"] >= self._frame_count:
                raise ValueError("frame_index is out of range")
            self._validate_limit(params["limit"])
        elif name in {"prior_actions", "ineffective_loops", "contradictions"}:
            if not _is_int(params["before_transition"]) or params["before_transition"] > self._revision:
                raise ValueError("before_transition is out of range")
            self._validate_limit(params["limit"])
        elif name == "changes":
            start, end = params["start_transition"], params["end_transition"]
            if not _is_int(start) or not _is_int(end) or start > end or end >= self._revision:
                raise ValueError("transition range is out of range")
            self._validate_limit(params["limit"])

    @staticmethod
    def _validate_limit(value: object) -> None:
        if not _is_int(value, minimum=1, maximum=MAX_COMPACT_RECORDS):
            raise ValueError(f"limit must be a built-in integer from 1 through {MAX_COMPACT_RECORDS}")

    def query(self, request: object) -> dict[str, object]:
        try:
            name, params = self._validate_query(request)
            if name == "frame":
                data = self._query_frames(params["frame_indices"])
            elif name == "transition":
                data = self._query_transitions(params["transition_indices"])
            elif name == "repeated_states":
                data = self._query_repeated(params["frame_index"], params["limit"])
            elif name == "prior_actions":
                data = self._query_prior(params["before_transition"], params["limit"])
            elif name == "changes":
                data = self._query_changes(params["start_transition"], params["end_transition"], params["limit"])
            elif name == "ineffective_loops":
                data = self._query_loops(params["before_transition"], params["limit"])
            elif name == "contradictions":
                data = self._query_contradictions(params["before_transition"], params["limit"])
            else:
                data = {
                    "status": "unavailable",
                    "reason": "no authoritative typed role binding",
                }
            return self._success_response(data)
        except Exception as error:
            return self._error_response(str(error) or "malformed query")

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
            "before_level": row["before_level"],
            "after_level": row["after_level"],
            "before_score": row["before_score"],
            "after_score": row["after_score"],
            "reward": row["reward"],
            "board_changed": bool(row["board_changed"]),
            "valid_actions": json.loads(row["valid_actions_json"]),
            "done": bool(row["done"]),
            "game_over": bool(row["game_over"]),
            "level_completed": bool(row["level_completed"]),
            "run_complete": bool(row["run_complete"]),
            "batch_position": {"index": row["batch_index"], "size": row["batch_size"]},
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

    def _query_prior(self, before: int, limit: int) -> list[dict[str, object]]:
        rows = list(
            self._connection.execute(
                "SELECT * FROM transitions WHERE transition_index < ? ORDER BY transition_index DESC LIMIT ?",
                (before, limit),
            )
        )
        rows.reverse()
        return [self._transition_dict(row) for row in rows]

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

    def _query_loops(self, before: int, limit: int) -> list[dict[str, object]]:
        # Window functions identify consecutive islands inside SQLite.  Only
        # the bounded result crosses into Python, independent of run length.
        rows = list(
            self._connection.execute(
                """
                WITH ordered AS (
                    SELECT transition_index,before_frame_hash,after_frame_hash,action_json,board_changed,
                           CASE WHEN board_changed=0 AND before_frame_hash=after_frame_hash
                                  AND LAG(transition_index) OVER win = transition_index-1
                                  AND LAG(before_frame_hash) OVER win = before_frame_hash
                                  AND LAG(action_json) OVER win = action_json
                                  AND LAG(board_changed) OVER win = 0
                                  AND LAG(before_frame_hash) OVER win = LAG(after_frame_hash) OVER win
                                THEN 0 ELSE 1 END AS starts_island
                    FROM transitions WHERE transition_index < ?
                    WINDOW win AS (ORDER BY transition_index)
                ), grouped AS (
                    SELECT *,SUM(starts_island) OVER (ORDER BY transition_index) AS island
                    FROM ordered
                )
                SELECT action_json,before_frame_hash,
                       MIN(transition_index) AS start_transition,
                       MAX(transition_index) AS end_transition,
                       COUNT(*) AS count
                FROM grouped
                WHERE board_changed=0 AND before_frame_hash=after_frame_hash
                GROUP BY island,action_json,before_frame_hash
                HAVING COUNT(*) >= 2
                ORDER BY end_transition DESC LIMIT ?
                """,
                (before, limit),
            )
        )
        rows.reverse()
        return [
            {
                "action": json.loads(row["action_json"]),
                "content_hash": row["before_frame_hash"],
                "start_transition": row["start_transition"],
                "end_transition": row["end_transition"],
                "count": row["count"],
            }
            for row in rows
        ]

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
             AND right_row.transition_index > left_row.transition_index
            WHERE left_row.transition_index < ? AND right_row.transition_index < ?
              AND (left_row.after_frame_hash != right_row.after_frame_hash
                OR left_row.after_level != right_row.after_level
                OR left_row.after_score != right_row.after_score
                OR left_row.reward != right_row.reward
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
        latest: dict[str, object] | None = None
        if self._initialized:
            frame_index = self._frame_count - 1
            content_hash = self._connection.execute(
                "SELECT content_hash FROM frame_occurrences WHERE frame_index=?", (frame_index,)
            ).fetchone()[0]
            if self._revision:
                row = self._connection.execute(
                    "SELECT after_level,after_score,valid_actions_json,done,game_over,run_complete FROM transitions WHERE transition_index=?",
                    (self._revision - 1,),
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
            "transition_count": self._revision,
            "latest": latest,
        }
        if len(_json_bytes(payload)) > MAX_INITIAL_PAYLOAD_BYTES:
            raise ValueError("initial payload exceeds 64 KiB ceiling")
        return payload

    def resident_metadata_bytes(self) -> int:
        """Recursively count all Python-owned store metadata, excluding SQLite C state.

        The SQLite connection is deliberately reported separately by omission:
        Python cannot introspect its native page cache.  The result still counts
        every Python container and scalar retained by this object, so no growing
        history list can be hidden by a shallow ``getsizeof(self)`` measurement.
        """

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
