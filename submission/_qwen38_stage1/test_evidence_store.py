"""Behavioral tests for the durable Stage 1 indexed evidence store."""

from __future__ import annotations

import copy
import json
import math
import sys

import pytest

from submission._qwen38_stage1 import evidence_store as module
from submission._qwen38_stage1.evidence_store import EvidenceStore


def _initial(*, level: int = 1, score: int = 0) -> dict[str, object]:
    return {
        "level": level,
        "score": score,
        "valid_actions": ["UP", "DOWN", "RESET"],
        "done": False,
        "game_over": False,
        "run_complete": False,
    }


def _transition(
    action: str = "UP",
    *,
    level: int = 1,
    score: int = 0,
    reward: float = 0.0,
    changed: bool = True,
    batch_index: int = 1,
    batch_size: int = 1,
    **terminal: object,
) -> dict[str, object]:
    data: dict[str, object] = {}
    if action == "MOUSE":
        data = {"row": 2, "col": 3}
    return {
        "schema_version": 1,
        "action": action,
        "data": data,
        "level": level,
        "score": score,
        "reward": reward,
        "board_changed": changed,
        "valid_actions": ["UP", "DOWN", "RESET"],
        "done": terminal.get("done", False),
        "game_over": terminal.get("game_over", False),
        "level_completed": terminal.get("level_completed", False),
        "run_complete": terminal.get("run_complete", False),
        "batch_position": {"index": batch_index, "size": batch_size},
    }


def _query(
    store: EvidenceStore,
    name: str,
    params: dict[str, object],
    *,
    revision: int | None = None,
) -> dict[str, object]:
    return store.query(
        {
            "schema_version": 1,
            "snapshot_revision": store.revision if revision is None else revision,
            "query": name,
            "params": params,
        }
    )


def _size(value: object, seen: set[int] | None = None) -> int:
    """Independent recursive Python-object accounting for the stress test."""
    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    total = sys.getsizeof(value)
    if isinstance(value, dict):
        total += sum(_size(key, seen) + _size(item, seen) for key, item in value.items())
    elif isinstance(value, (tuple, list, set, frozenset)):
        total += sum(_size(item, seen) for item in value)
    elif hasattr(value, "__dict__"):
        total += _size(vars(value), seen)
    elif hasattr(value, "__slots__"):
        for name in value.__slots__:
            if hasattr(value, name):
                total += _size(getattr(value, name), seen)
    return total


def test_frame_zero_and_each_action_have_stable_monotonic_indices(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    assert store.record_initial_frame([[0, 1], [2, 3]], _initial()).accepted
    assert store.append_transition(_transition("UP"), [[0, 1], [3, 2]]).accepted
    assert store.append_transition(_transition("DOWN"), [[0, 1], [2, 3]]).accepted

    frames = _query(store, "frame", {"frame_indices": [0, 1, 2]})
    transitions = _query(store, "transition", {"transition_indices": [0, 1]})

    assert frames["ok"] is True
    assert [item["frame_index"] for item in frames["data"]] == [0, 1, 2]
    assert [item["grid"] for item in frames["data"]] == [
        [[0, 1], [2, 3]],
        [[0, 1], [3, 2]],
        [[0, 1], [2, 3]],
    ]
    assert [(item["before_frame_index"], item["after_frame_index"]) for item in transitions["data"]] == [(0, 1), (1, 2)]
    assert transitions["data"][0]["action"] == {"action": "UP", "data": {}}


def test_reset_and_batch_members_are_individual_authoritative_records(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial(level=2, score=4))

    first = store.append_transition(
        _transition("LEFT", level=2, score=4, changed=False, batch_index=1, batch_size=2),
        [[1]],
    )
    reset = store.append_transition(
        _transition("RESET", level=1, score=0, batch_index=2, batch_size=2),
        [[0]],
    )

    assert first.accepted and reset.accepted
    result = _query(store, "transition", {"transition_indices": [0, 1]})
    assert [item["batch_position"] for item in result["data"]] == [
        {"index": 1, "size": 2},
        {"index": 2, "size": 2},
    ]
    assert result["data"][1]["action"] == {"action": "RESET", "data": {}}
    assert result["data"][1]["before_level"] == 2
    assert result["data"][1]["after_level"] == 1


def test_terminal_transition_preserves_an_empty_authoritative_action_set(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    event = _transition("UP", done=True, run_complete=True)
    event["valid_actions"] = []

    appended = store.append_transition(event, [[2]])

    assert appended.accepted is True
    result = _query(store, "transition", {"transition_indices": [0]})
    assert result["data"][0]["valid_actions"] == []
    assert result["data"][0]["done"] is True
    assert result["data"][0]["run_complete"] is True


def test_exact_frame_content_is_deduplicated_but_occurrences_are_not_evicted(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1, 2, 3]], _initial())
    store.append_transition(_transition(changed=False), [[1, 2, 3]])

    repeated = _query(store, "repeated_states", {"frame_index": 1, "limit": 32})
    transitions = _query(store, "transition", {"transition_indices": [0]})

    assert repeated["data"] == {"content_hash": transitions["data"][0]["after_frame_hash"], "frame_indices": [0, 1]}
    assert transitions["data"][0]["before_frame_hash"] == transitions["data"][0]["after_frame_hash"]
    assert store.stats()["unique_frame_blobs"] == 1


def test_odd_pixel_u4_packing_round_trips_and_binds_shape(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[0, 15, 7]], _initial())
    store.append_transition(_transition(), [[0], [15], [7]])

    result = _query(store, "frame", {"frame_indices": [0, 1]})

    assert [item["grid"] for item in result["data"]] == [[[0, 15, 7]], [[0], [15], [7]]]
    assert result["data"][0]["content_hash"] != result["data"][1]["content_hash"]
    assert all(item["cell_type"] == "uint4" for item in result["data"])


def test_digest_collision_is_byte_verified_and_rejected_atomically(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(module, "_frame_digest", lambda canonical: "0" * 64)
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    assert store.record_initial_frame([[1]], _initial()).accepted
    before = store.stats()

    rejected = store.append_transition(_transition(), [[2]])

    assert rejected.accepted is False
    assert "digest collision" in rejected.errors[0]
    assert store.stats() == before


def test_reopen_preserves_exact_rows_revision_and_session_identity(tmp_path) -> None:
    root = tmp_path / "evidence"
    store = EvidenceStore(root, "session-a")
    store.record_initial_frame([[1]], _initial())
    store.append_transition(_transition("MOUSE", score=2, reward=0.5), [[2]])
    store.close()

    reopened = EvidenceStore(root, "session-a")
    result = _query(reopened, "transition", {"transition_indices": [0]})

    assert reopened.revision == 1
    assert result["data"][0]["action"] == {"action": "MOUSE", "data": {"row": 2, "col": 3}}
    assert result["data"][0]["after_score"] == 2
    assert type(result["data"][0]["after_score"]) is int
    assert result["data"][0]["reward"] == 0.5
    assert type(result["data"][0]["reward"]) is float
    with pytest.raises(ValueError, match="session identity"):
        EvidenceStore(root, "different-session")


def test_failed_append_does_not_advance_revision_or_leave_a_frame(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    bad = _transition()
    bad["board_changed"] = 1

    rejected = store.append_transition(bad, [[2]])

    assert rejected.accepted is False
    assert store.revision == 0
    assert store.stats() == {"frame_occurrences": 1, "transitions": 0, "unique_frame_blobs": 1}


@pytest.mark.parametrize(
    ("field", "value"),
    [("score", 0.0), ("score", True), ("reward", 0), ("reward", math.nan)],
)
def test_pinned_harness_numeric_types_are_not_coerced(tmp_path, field, value) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    event = _transition(changed=False)
    event[field] = value

    rejected = store.append_transition(event, [[1]])

    assert rejected.accepted is False
    assert store.revision == 0


def test_prior_actions_changes_and_ineffective_loops_are_exact_and_bounded(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    store.append_transition(_transition("UP", changed=False), [[1]])
    store.append_transition(_transition("UP", changed=False), [[1]])
    store.append_transition(_transition("DOWN", score=1, reward=1.0), [[2]])
    store.append_transition(_transition("RESET", level=2, score=0), [[3]])

    prior = _query(store, "prior_actions", {"before_transition": 4, "limit": 3})
    changes = _query(store, "changes", {"start_transition": 0, "end_transition": 3, "limit": 32})
    loops = _query(store, "ineffective_loops", {"before_transition": 4, "limit": 32})

    assert [item["transition_index"] for item in prior["data"]] == [1, 2, 3]
    assert [(item["transition_index"], item["score_changed"], item["level_changed"]) for item in changes["data"]] == [(2, True, False), (3, True, True)]
    assert loops["data"] == [{"action": {"action": "UP", "data": {}}, "content_hash": loops["data"][0]["content_hash"], "start_transition": 0, "end_transition": 1, "count": 2}]


def test_contradictions_require_same_exact_state_and_action_with_different_outcome(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    store.append_transition(_transition("UP"), [[2]])
    store.append_transition(_transition("DOWN"), [[1]])
    store.append_transition(_transition("UP", changed=False), [[1]])

    result = _query(store, "contradictions", {"before_transition": 3, "limit": 32})

    assert result["data"] == [{"left_transition": 0, "right_transition": 2}]


@pytest.mark.parametrize("query_name", ["avatar", "inventory", "same_role"])
def test_semantic_role_queries_return_unavailable_without_typed_bindings(tmp_path, query_name) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())

    result = _query(store, query_name, {})

    assert result["ok"] is True
    assert result["data"] == {"status": "unavailable", "reason": "no authoritative typed role binding"}


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.update(extra=True),
        lambda value: value.update(schema_version=True),
        lambda value: value.update(snapshot_revision=-1),
        lambda value: value.update(snapshot_revision=math.nan),
        lambda value: value.update(params=[]),
        lambda value: value.update(query="unknown"),
        lambda value: value["params"].update(limit=33),
        lambda value: value["params"].update(before_transition=True),
    ],
    ids=["unknown-key", "bool-version", "negative-revision", "nan", "non-object-params", "unknown-query", "limit", "bool-index"],
)
def test_malformed_queries_fail_closed_without_raising_or_mutating(tmp_path, mutation) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    request = {"schema_version": 1, "snapshot_revision": 0, "query": "prior_actions", "params": {"before_transition": 0, "limit": 1}}
    mutation(request)
    before = store.stats()

    result = store.query(request)

    assert result["ok"] is False
    assert store.stats() == before
    assert len(json.dumps(result, allow_nan=False).encode()) <= 256 * 1024


@pytest.mark.parametrize(
    ("grid", "metadata_mutation"),
    [
        ([[True]], None),
        ([[16]], None),
        ([[-1]], None),
        ([[1], [2, 3]], None),
        ([[math.nan]], None),
        ([[1]], lambda value: value.update(score=math.inf)),
        ([[1]], lambda value: value.update(level=True)),
        ([[1]], lambda value: value.update(valid_actions=["UP"] * 33)),
        ([[1]], lambda value: value.update(extra="no")),
    ],
)
def test_malformed_frames_and_metadata_fail_closed(tmp_path, grid, metadata_mutation) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    metadata = _initial()
    if metadata_mutation:
        metadata_mutation(metadata)

    result = store.record_initial_frame(grid, metadata)

    assert result.accepted is False
    assert store.stats() == {"frame_occurrences": 0, "transitions": 0, "unique_frame_blobs": 0}


def test_raw_frame_limit_and_response_byte_ceiling_fail_instead_of_truncating(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    large = [[index % 16 for index in range(256)] for _ in range(256)]
    store.record_initial_frame(large, _initial())
    for _ in range(15):
        store.append_transition(_transition(changed=False), large)

    too_many = _query(store, "frame", {"frame_indices": list(range(17))})
    too_large = _query(store, "frame", {"frame_indices": list(range(16))})

    assert too_many["ok"] is False
    assert "16" in too_many["error"]
    assert too_large["ok"] is False
    assert "response" in too_large["error"]
    assert len(json.dumps(too_large, allow_nan=False).encode()) <= 256 * 1024


def test_stale_snapshot_and_out_of_range_indices_fail_closed(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    store.append_transition(_transition(), [[2]])

    stale = _query(store, "frame", {"frame_indices": [0]}, revision=0)
    missing = _query(store, "transition", {"transition_indices": [1]})

    assert stale["ok"] is False and "stale" in stale["error"]
    assert missing["ok"] is False and "range" in missing["error"]


def test_ten_thousand_transitions_keep_resident_state_and_initial_payload_bounded(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[0]], _initial())
    for index in range(10_000):
        value = index % 16
        store.append_transition(
            _transition(
                "UP" if index % 2 else "DOWN",
                changed=index > 0 and value != (index - 1) % 16,
            ),
            [[value]],
        )

    resident_bytes = _size(store)
    payload = store.initial_payload()
    payload_bytes = len(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode())
    oldest = _query(store, "transition", {"transition_indices": [0]})

    assert store.stats() == {"frame_occurrences": 10_001, "transitions": 10_000, "unique_frame_blobs": 16}
    assert resident_bytes <= 512 * 1024
    assert store.resident_metadata_bytes() <= resident_bytes
    assert payload_bytes <= 64 * 1024
    assert payload["transition_count"] == 10_000
    assert oldest["ok"] is True
    assert oldest["data"][0]["transition_index"] == 0


def test_initial_payload_is_constant_shape_and_never_serializes_raw_history(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1, 2]], _initial())
    for _ in range(40):
        store.append_transition(_transition(changed=False), [[1, 2]])

    payload = store.initial_payload()

    assert set(payload) == {"schema_version", "session_id", "snapshot_revision", "frame_count", "transition_count", "latest"}
    assert payload["latest"]["frame_index"] == 40
    assert "grid" not in json.dumps(payload)
    assert len(json.dumps(payload).encode()) < 4096


def test_query_schemas_are_exact_for_every_supported_query(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    store.append_transition(_transition(), [[2]])
    valid = {
        "frame": {"frame_indices": [0]},
        "transition": {"transition_indices": [0]},
        "repeated_states": {"frame_index": 0, "limit": 1},
        "prior_actions": {"before_transition": 1, "limit": 1},
        "changes": {"start_transition": 0, "end_transition": 0, "limit": 1},
        "ineffective_loops": {"before_transition": 1, "limit": 1},
        "contradictions": {"before_transition": 1, "limit": 1},
        "avatar": {},
        "inventory": {},
        "same_role": {},
    }
    for name, params in valid.items():
        assert _query(store, name, params)["ok"] is True
        malformed = copy.deepcopy(params)
        malformed["extra"] = 1
        assert _query(store, name, malformed)["ok"] is False
