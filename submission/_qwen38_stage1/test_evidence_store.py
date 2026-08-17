"""Behavioral tests for the durable Stage 1 indexed evidence store."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys

import pytest

from submission._qwen38_stage1 import evidence_store as module
from submission._qwen38_stage1.evidence_store import EvidenceStore


def _initial(*, level: int = 1, score: int = 0) -> dict[str, object]:
    return {
        "level": level,
        "score": score,
        "valid_actions": ["UP", "DOWN", "LEFT", "RIGHT", "MOUSE", "RESET"],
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
        "action_origin": "model",
        "data": data,
        "level": level,
        "score": score,
        "reward": reward,
        "board_changed": changed,
        "valid_actions": ["UP", "DOWN", "LEFT", "RIGHT", "MOUSE", "RESET"],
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


def _finalization(capability: object, **overrides: object) -> dict[str, object]:
    request = {
        "schema_version": 1,
        "snapshot_revision": 1,
        "capability": capability,
        "batch_start_transition": 0,
        "declared_size": 3,
        "executed_count": 1,
        "reason": "should_stop",
    }
    request.update(overrides)
    return request


def _authorization(capability: object, **overrides: object) -> dict[str, object]:
    request = _finalization(capability, **overrides)
    request["batch_capability"] = request.pop("capability")
    return request


def _authorized_finalization(
    store: EvidenceStore, batch_capability: object, **overrides: object
) -> dict[str, object]:
    receipt = store.authorize_batch_finalization(
        _authorization(batch_capability, **overrides)
    )
    return _finalization(receipt, **overrides)


def _prior_params(**overrides: object) -> dict[str, object]:
    return {
        "before_transition": 0,
        "limit": 1,
        "action": None,
        "before_state": None,
        "role": None,
        **overrides,
    }


def _loop_params(**overrides: object) -> dict[str, object]:
    return {
        "before_transition": 0,
        "limit": 1,
        "max_period": 4,
        "min_repeats": 2,
        "scan_limit": 128,
        **overrides,
    }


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

    prior = _query(store, "prior_actions", _prior_params(before_transition=4, limit=3))
    changes = _query(store, "changes", {"start_transition": 0, "end_transition": 3, "limit": 32})
    loops = _query(store, "ineffective_loops", _loop_params(before_transition=4, limit=32))

    assert [item["transition_index"] for item in prior["data"]] == [1, 2, 3]
    assert [(item["transition_index"], item["score_changed"], item["level_changed"]) for item in changes["data"]] == [(2, True, False), (3, True, True)]
    assert loops["data"] == [{"period": 1, "repeats": 2, "start_transition": 0, "end_transition": 1}]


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

    result = _query(store, query_name, {"role": "avatar"} if query_name == "same_role" else {})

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
    request = {"schema_version": 1, "snapshot_revision": 0, "query": "prior_actions", "params": _prior_params()}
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
    root = tmp_path / "evidence"
    store = EvidenceStore(root, "session-a")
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
    store.close()
    reopened = EvidenceStore(root, "session-a")
    assert reopened.revision == 10_000
    assert _query(reopened, "transition", {"transition_indices": [0]})["data"][0]["transition_index"] == 0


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
        "prior_actions": _prior_params(before_transition=1),
        "changes": {"start_transition": 0, "end_transition": 0, "limit": 1},
        "ineffective_loops": _loop_params(before_transition=1),
        "contradictions": {"before_transition": 1, "limit": 1},
        "avatar": {},
        "inventory": {},
        "same_role": {"role": "avatar"},
    }
    for name, params in valid.items():
        assert _query(store, name, params)["ok"] is True
        malformed = copy.deepcopy(params)
        malformed["extra"] = 1
        assert _query(store, name, malformed)["ok"] is False


def test_cross_writer_query_never_labels_new_rows_with_an_old_snapshot(tmp_path) -> None:
    root = tmp_path / "evidence"
    writer = EvidenceStore(root, "session-a")
    writer.record_initial_frame([[1]], _initial())
    reader = EvidenceStore(root, "session-a")
    assert writer.append_transition(_transition(), [[2]]).accepted

    stale = _query(reader, "frame", {"frame_indices": [0]}, revision=0)

    assert stale["ok"] is False
    assert "stale" in stale["error"]


def test_second_writer_refreshes_state_and_cannot_overwrite_an_index(tmp_path) -> None:
    root = tmp_path / "evidence"
    first = EvidenceStore(root, "session-a")
    first.record_initial_frame([[1]], _initial())
    second = EvidenceStore(root, "session-a")
    assert first.append_transition(_transition("UP"), [[2]]).accepted

    appended = second.append_transition(_transition("DOWN"), [[3]])

    assert appended.accepted is True
    assert second.revision == 2


def test_reopen_detects_deep_transition_and_session_tampering(tmp_path) -> None:
    root = tmp_path / "evidence"
    store = EvidenceStore(root, "session-a")
    store.record_initial_frame([[1]], _initial())
    store.append_transition(_transition(), [[2]])
    store.close()
    connection = module.sqlite3.connect(root / "evidence.sqlite3")
    connection.execute("DROP TRIGGER transitions_no_update")
    connection.execute("UPDATE transitions SET valid_actions_json='[\"LEFT\",\"LEFT\"]' WHERE transition_index=0")
    connection.commit()
    connection.close()

    with pytest.raises(ValueError, match="integrity|valid_actions"):
        EvidenceStore(root, "session-a")


def test_store_meta_is_immutable_and_session_tampering_breaks_integrity(tmp_path) -> None:
    root = tmp_path / "evidence"
    store = EvidenceStore(root, "session-a")
    store.record_initial_frame([[1]], _initial())
    with pytest.raises(module.sqlite3.DatabaseError, match="append-only"):
        store._connection.execute("UPDATE store_meta SET value='session-b' WHERE key='session_id'")
    with pytest.raises(AttributeError, match="immutable"):
        store._session_id = "session-b"
    with pytest.raises(AttributeError, match="immutable"):
        del store._session_id
    store.close()


def test_batch_must_be_contiguous_and_terminal_or_illegal_actions_cannot_continue(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    assert store.append_transition(_transition("UP", batch_index=1, batch_size=2), [[2]]).accepted
    assert not store.append_transition(_transition("DOWN", batch_index=1, batch_size=1), [[3]]).accepted
    second = _transition("DOWN", batch_index=2, batch_size=2)
    second["valid_actions"] = ["UP", "DOWN", "RESET"]
    assert store.append_transition(second, [[3]]).accepted
    illegal = store.append_transition(_transition("LEFT"), [[4]])
    assert illegal.accepted is False and "allowed" in illegal.errors[0]

    terminal = EvidenceStore(tmp_path / "terminal", "session-b")
    terminal.record_initial_frame([[1]], _initial())
    event = _transition("UP", done=True, run_complete=True)
    event["valid_actions"] = []
    assert terminal.append_transition(event, [[2]]).accepted
    assert not terminal.append_transition(_transition("UP"), [[3]]).accepted


def test_reset_requires_previous_authoritative_valid_actions(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    initial = _initial()
    initial["valid_actions"] = ["UP"]
    store.record_initial_frame([[1]], initial)
    assert not store.append_transition(_transition("RESET"), [[2]]).accepted


def test_ineffective_loop_detects_period_two_but_not_progress(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    for action, grid in [("UP", [[2]]), ("DOWN", [[1]]), ("UP", [[2]]), ("DOWN", [[1]])]:
        assert store.append_transition(_transition(action), grid).accepted
    result = _query(store, "ineffective_loops", _loop_params(before_transition=4, max_period=2))
    assert result["data"] == [{"period": 2, "repeats": 2, "start_transition": 0, "end_transition": 3}]

    progress = EvidenceStore(tmp_path / "progress", "session-b")
    progress.record_initial_frame([[1]], _initial())
    progress.append_transition(_transition("UP", score=1, reward=1.0), [[2]])
    progress.append_transition(_transition("DOWN", score=1), [[1]])
    progress.append_transition(_transition("UP", score=1), [[2]])
    progress.append_transition(_transition("DOWN", score=1), [[1]])
    assert _query(progress, "ineffective_loops", _loop_params(before_transition=4, max_period=2))["data"] == []


def test_contradictions_include_valid_actions_in_authoritative_outcome(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    store.append_transition(_transition("UP"), [[2]])
    store.append_transition(_transition("DOWN"), [[1]])
    event = _transition("UP")
    event["valid_actions"] = ["LEFT", "RESET"]
    store.append_transition(event, [[2]])
    result = _query(store, "contradictions", {"before_transition": 3, "limit": 32})
    assert result["data"] == [{"left_transition": 0, "right_transition": 2}]


def test_typed_role_bindings_enable_role_queries_and_filtered_prior_actions(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    store.append_transition(_transition("UP"), [[2]])
    bound = store.bind_roles({
        "schema_version": 1,
        "snapshot_revision": 1,
        "bindings": [{"role": "avatar", "value": {"color": 2}, "evidence_indices": [0]}],
    })
    assert bound.accepted
    avatar = _query(store, "avatar", {})
    same = _query(store, "same_role", {"role": "avatar"})
    prior = _query(store, "prior_actions", _prior_params(before_transition=1, role="avatar"))
    assert avatar["data"]["status"] == "available"
    assert same["data"]["bindings"][0]["evidence_indices"] == [0]
    assert [item["transition_index"] for item in prior["data"]] == [0]


def test_conflicting_typed_role_bindings_are_explicitly_ambiguous(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    store.append_transition(_transition("UP"), [[2]])
    assert store.bind_roles({"schema_version": 1, "snapshot_revision": 1, "bindings": [
        {"role": "inventory", "value": {"items": [1]}, "evidence_indices": [0]},
        {"role": "inventory", "value": {"items": [2]}, "evidence_indices": [0]},
    ]}).accepted
    assert _query(store, "inventory", {})["data"]["status"] == "ambiguous"


def test_mouse_coordinates_are_limited_to_real_grid_bounds(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    initial = _initial(); initial["valid_actions"] = ["MOUSE"]
    store.record_initial_frame([[1]], initial)
    event = _transition("MOUSE"); event["data"] = {"row": 64, "col": 0}
    assert not store.append_transition(event, [[2]]).accepted


def test_seal_checkpoints_to_one_digest_and_forbids_further_access(tmp_path) -> None:
    root = tmp_path / "evidence"
    store = EvidenceStore(root, "session-a")
    store.record_initial_frame([[1]], _initial())
    artifact = store.seal()
    assert set(artifact) == {"schema_version", "path", "size", "sha256", "wal"}
    assert artifact["wal"] == {"present": False}
    assert len(artifact["sha256"]) == 64
    assert not store.append_transition(_transition(), [[2]]).accepted
    assert store.query({"schema_version": 1, "snapshot_revision": 0, "query": "avatar", "params": {}})["ok"] is False


def test_stale_open_store_cannot_mutate_after_another_store_seals(tmp_path) -> None:
    root = tmp_path / "evidence"
    sealer = EvidenceStore(root, "session-a")
    sealer.record_initial_frame([[1]], _initial())
    sealer.append_transition(_transition("UP"), [[2]])
    stale = EvidenceStore(root, "session-a")
    artifact = sealer.seal_and_close()
    before = (root / artifact["path"]).read_bytes()

    rejected = stale.bind_roles({
        "schema_version": 1,
        "snapshot_revision": 1,
        "bindings": [{"role": "avatar", "value": {"color": 2}, "evidence_indices": [0]}],
    })
    stale.close()

    after = (root / artifact["path"]).read_bytes()
    assert rejected.accepted is False and "sealed" in rejected.errors[0]
    assert after == before
    assert module.hashlib.sha256(after).hexdigest() == artifact["sha256"]
    assert not (root / (artifact["path"] + "-wal")).exists()


def test_busy_checkpoint_leaves_store_unsealed_and_retryable(tmp_path) -> None:
    root = tmp_path / "evidence"
    store = EvidenceStore(root, "session-a")
    store.record_initial_frame([[1]], _initial())
    reader = module.sqlite3.connect(root / "evidence.sqlite3")
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM frame_occurrences").fetchall()
    store.append_transition(_transition("UP"), [[2]])

    with pytest.raises((ValueError, module.sqlite3.DatabaseError), match="checkpoint|locked|busy"):
        store.seal()

    reader.rollback(); reader.close()
    assert store.append_transition(_transition("DOWN"), [[3]]).accepted
    artifact = store.seal_and_close()
    assert module.hashlib.sha256((root / artifact["path"]).read_bytes()).hexdigest() == artifact["sha256"]


def test_only_authenticated_engine_auto_reset_can_follow_game_over(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    terminal = _transition("UP", game_over=True)
    terminal["valid_actions"] = []
    assert store.append_transition(terminal, [[2]]).accepted
    assert not store.append_transition(_transition("RESET"), [[1]]).accepted

    reset = _transition("RESET")
    reset["action_origin"] = "engine_auto_reset"
    assert store.append_transition(reset, [[1]]).accepted


def test_affordance_change_is_progress_not_an_ineffective_periodic_loop(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    initial = _initial(); initial["valid_actions"] = ["UP", "DOWN"]
    store.record_initial_frame([[1]], initial)
    events = [
        ("UP", [[2]], ["UP", "DOWN", "LEFT"]),
        ("DOWN", [[1]], ["UP", "DOWN"]),
        ("UP", [[2]], ["UP", "DOWN", "LEFT"]),
        ("DOWN", [[1]], ["UP", "DOWN"]),
    ]
    for action, grid, valid_actions in events:
        event = _transition(action); event["valid_actions"] = valid_actions
        assert store.append_transition(event, grid).accepted
    result = _query(store, "ineffective_loops", _loop_params(before_transition=4, max_period=2))
    assert result["data"] == []


def test_pinned_generic_action7_is_recorded_exactly_with_empty_data(tmp_path) -> None:
    """The pinned solver transcripts contain generic ACTION7, not a direction alias."""
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    initial = _initial(); initial["valid_actions"] = ["ACTION7"]
    store.record_initial_frame([[1]], initial)
    event = _transition("ACTION7")
    assert store.append_transition(event, [[2]]).accepted
    row = _query(store, "transition", {"transition_indices": [0]})["data"][0]
    assert row["action"] == {"action": "ACTION7", "data": {}}

    for action, data in [("ACTION7", {"x": 1}), ("ACTION8", {})]:
        malformed = _transition("UP"); malformed["action"] = action; malformed["data"] = data
        assert not store.append_transition(malformed, [[3]]).accepted


@pytest.mark.parametrize("reason", ["legality_change", "should_stop", "action_error"])
def test_authenticated_partial_batch_finalization_permits_next_analyzer_batch(tmp_path, reason) -> None:
    store = EvidenceStore(tmp_path / "evidence", f"session-{reason}")
    store.record_initial_frame([[1]], _initial())
    started = store.append_transition(_transition("UP", batch_index=1, batch_size=3), [[2]])
    assert started.accepted and started.batch_capability is not None
    request = _authorized_finalization(store, started.batch_capability, reason=reason)
    finalized = store.finalize_batch(request)
    assert finalized.accepted and finalized.revision == 2
    assert store.append_transition(_transition("DOWN", batch_index=1, batch_size=1), [[3]]).accepted
    store.close()
    reopened = EvidenceStore(tmp_path / "evidence", f"session-{reason}")
    rows = _query(reopened, "transition", {"transition_indices": [0, 1]})["data"]
    assert [row["transition_index"] for row in rows] == [0, 1]


def test_partial_batch_without_finalization_blocks_next_batch_and_seal(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    assert store.append_transition(_transition("UP", batch_index=1, batch_size=2), [[2]]).accepted
    assert not store.append_transition(_transition("DOWN", batch_index=1, batch_size=1), [[3]]).accepted
    with pytest.raises(ValueError, match="incomplete batch"):
        store.seal()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.update(snapshot_revision=0),
        lambda value: value.update(source="model"),
        lambda value: value.update(batch_start_transition=1),
        lambda value: value.update(declared_size=2),
        lambda value: value.update(executed_count=2),
        lambda value: value.update(reason="unknown"),
        lambda value: value.update(extra=True),
    ],
)
def test_invalid_batch_finalization_fails_closed(tmp_path, mutation) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    started = store.append_transition(_transition("UP", batch_index=1, batch_size=3), [[2]])
    request = _authorized_finalization(store, started.batch_capability)
    mutation(request)
    rejected = store.finalize_batch(request)
    assert rejected.accepted is False and store.revision == 1


def test_duplicate_batch_finalization_is_rejected(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    started = store.append_transition(_transition("UP", batch_index=1, batch_size=3), [[2]])
    request = _authorized_finalization(store, started.batch_capability, reason="action_error")
    assert store.finalize_batch(request).accepted
    duplicate = dict(request); duplicate["snapshot_revision"] = 2
    assert not store.finalize_batch(duplicate).accepted


def test_batch_capability_is_opaque_uncopyable_and_rejects_forgery(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence-a", "session-a")
    store.record_initial_frame([[1]], _initial())
    started = store.append_transition(_transition("UP", batch_index=1, batch_size=3), [[2]])
    capability = started.batch_capability
    assert repr(capability) == "<opaque batch capability>"
    assert "capability" not in repr(started)
    with pytest.raises(TypeError, match="copied"):
        copy.copy(capability)
    with pytest.raises(AttributeError, match="immutable"):
        capability._token = b"x" * 32

    other = EvidenceStore(tmp_path / "evidence-b", "session-b")
    other.record_initial_frame([[1]], _initial())
    other_capability = other.append_transition(
        _transition("UP", batch_index=1, batch_size=3), [[2]]
    ).batch_capability
    for forged in (None, b"x" * 32, object(), other_capability):
        with pytest.raises(ValueError, match="authorization failed"):
            store.authorize_batch_finalization(_authorization(forged))
        assert store.revision == 1

    missing = _authorization(capability); missing.pop("batch_capability")
    asserted_identity = _authorization(capability); asserted_identity.pop("batch_capability"); asserted_identity["source"] = "host_solver"
    with pytest.raises(ValueError):
        store.authorize_batch_finalization(missing)
    with pytest.raises(ValueError):
        store.authorize_batch_finalization(asserted_identity)


def test_capability_secret_is_absent_from_queries_repr_and_durable_artifacts(tmp_path) -> None:
    root = tmp_path / "evidence"
    store = EvidenceStore(root, "session-a")
    store.record_initial_frame([[1]], _initial())
    started = store.append_transition(_transition("UP", batch_index=1, batch_size=2), [[2]])
    capability = started.batch_capability
    token = capability._token
    assert token not in (root / "evidence.sqlite3").read_bytes()
    assert token.hex() not in json.dumps(_query(store, "transition", {"transition_indices": [0]}))
    assert token.hex() not in repr(started)
    receipt = store.authorize_batch_finalization(
        _authorization(capability, declared_size=2)
    )
    assert receipt._token not in (root / "evidence.sqlite3").read_bytes()
    assert receipt._token.hex() not in repr(receipt)
    with pytest.raises(TypeError, match="copied"):
        copy.copy(receipt)
    assert store.finalize_batch(_finalization(receipt, declared_size=2)).accepted
    artifact = store.seal_and_close()
    assert token not in (root / artifact["path"]).read_bytes()
    assert receipt._token not in (root / artifact["path"]).read_bytes()
    assert token.hex() not in json.dumps(artifact)
    assert receipt._token.hex() not in json.dumps(artifact)


def test_crash_recovery_requires_the_original_host_authority(tmp_path) -> None:
    root = tmp_path / "evidence"
    recovery_key = module.secrets.token_bytes(32)
    store = EvidenceStore(root, "session-a", recovery_key=recovery_key)
    store.record_initial_frame([[1]], _initial())
    started = store.append_transition(_transition("UP", batch_index=1, batch_size=3), [[2]])
    store.close()

    without_authority = EvidenceStore(root, "session-a")
    with pytest.raises(ValueError, match="authority is unavailable"):
        without_authority.recover_pending_batch_capability()
    with pytest.raises(ValueError, match="authorization failed"):
        without_authority.authorize_batch_finalization(
            _authorization(started.batch_capability)
        )
    without_authority.close()
    with pytest.raises(ValueError, match="recovery authority"):
        EvidenceStore(root, "session-a", recovery_key=b"w" * 32)

    recovered_store = EvidenceStore(root, "session-a", recovery_key=recovery_key)
    recovered_capability = recovered_store.recover_pending_batch_capability()
    request = _authorized_finalization(recovered_store, recovered_capability)
    assert recovered_store.finalize_batch(request).accepted


def test_stale_hosts_cannot_race_two_finalizations_for_one_batch(tmp_path) -> None:
    root = tmp_path / "evidence"
    recovery_key = module.secrets.token_bytes(32)
    winner = EvidenceStore(root, "session-a", recovery_key=recovery_key)
    winner.record_initial_frame([[1]], _initial())
    started = winner.append_transition(_transition("UP", batch_index=1, batch_size=3), [[2]])
    loser = EvidenceStore(root, "session-a", recovery_key=recovery_key)
    request = _authorized_finalization(winner, started.batch_capability, reason="action_error")

    assert winner.finalize_batch(request).accepted
    rejected = loser.finalize_batch(request)

    assert rejected.accepted is False
    assert rejected.revision == 2
    assert "stale" in rejected.errors[0]


def test_finalized_partial_batch_can_be_sealed_and_tampering_is_detected(tmp_path) -> None:
    root = tmp_path / "evidence"
    store = EvidenceStore(root, "session-a")
    store.record_initial_frame([[1]], _initial())
    started = store.append_transition(_transition("UP", batch_index=1, batch_size=3), [[2]])
    assert started.accepted
    assert store.append_transition(_transition("DOWN", batch_index=2, batch_size=3), [[3]]).accepted
    request = _authorized_finalization(
        store, started.batch_capability, snapshot_revision=2, executed_count=2
    )
    assert store.finalize_batch(request).accepted
    artifact = store.seal_and_close()
    assert module.hashlib.sha256((root / artifact["path"]).read_bytes()).hexdigest() == artifact["sha256"]

    # The external seal is authoritative even if SQLite's append-only trigger is bypassed.
    connection = module.sqlite3.connect(root / "evidence.sqlite3")
    connection.execute("DROP TRIGGER batch_finalizations_no_update")
    connection.execute("UPDATE batch_finalizations SET reason='action_error'")
    connection.commit(); connection.close()
    with pytest.raises(ValueError, match="integrity|digest"):
        EvidenceStore(root, "session-a")


def test_declared_batch_size_is_rejected_before_store_execution_boundary(tmp_path) -> None:
    assert EvidenceStore.validate_batch_size(32) is True
    for value in (0, 33, True, 1.0, None):
        assert EvidenceStore.validate_batch_size(value) is False
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    assert not store.append_transition(_transition("UP", batch_index=1, batch_size=33), [[2]]).accepted


def test_finalization_receipt_binds_reason_count_and_current_snapshot(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    started = store.append_transition(_transition("UP", batch_index=1, batch_size=3), [[2]])
    receipt = store.authorize_batch_finalization(
        _authorization(started.batch_capability, reason="should_stop")
    )

    for mutation in (
        {"reason": "action_error"},
        {"executed_count": 2},
        {"snapshot_revision": 0},
    ):
        request = _finalization(receipt)
        request.update(mutation)
        rejected = store.finalize_batch(request)
        assert rejected.accepted is False and store.revision == 1

    assert store.finalize_batch(_finalization(receipt)).accepted


def test_finalization_receipt_becomes_stale_after_any_revision_change(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    started = store.append_transition(_transition("UP", batch_index=1, batch_size=3), [[2]])
    receipt = store.authorize_batch_finalization(_authorization(started.batch_capability))
    assert store.bind_roles({
        "schema_version": 1,
        "snapshot_revision": 1,
        "bindings": [{"role": "avatar", "value": {"color": 2}, "evidence_indices": [0]}],
    }).accepted

    stale_request = _finalization(receipt, snapshot_revision=2)
    rejected = store.finalize_batch(stale_request)
    assert rejected.accepted is False and "authorization failed" in rejected.errors[0]
    with pytest.raises(ValueError, match="snapshot is stale"):
        store.authorize_batch_finalization(_authorization(started.batch_capability))

    current = _authorized_finalization(
        store, started.batch_capability, snapshot_revision=2
    )
    assert store.finalize_batch(current).accepted


def test_recovery_authority_is_mutable_owned_and_destroyed_on_close(tmp_path) -> None:
    supplied = bytearray(b"r" * 32)
    store = EvidenceStore(tmp_path / "evidence", "session-a", recovery_key=supplied)
    owned = store._recovery_key

    assert type(owned) is bytearray
    assert owned is not supplied
    store.close()

    assert owned == bytearray(32)
    assert store._recovery_key is None


def test_seal_destroys_recovery_authority_and_forgets_batch_capability(tmp_path) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    started = store.append_transition(_transition("UP"), [[2]])
    assert started.accepted
    owned = store._recovery_key

    store.seal()

    assert owned == bytearray(32)
    assert store._recovery_key is None


def test_constructor_audit_failure_wipes_owned_recovery_authority(
    tmp_path, monkeypatch
) -> None:
    captured: dict[str, object] = {}
    original_destroy = module.EvidenceStore._destroy_recovery_authority

    def record_destroy(self):
        captured["owned"] = self._recovery_key
        original_destroy(self)

    monkeypatch.setattr(module.EvidenceStore, "_destroy_recovery_authority", record_destroy)
    monkeypatch.setattr(
        module.EvidenceStore,
        "_audit_database",
        lambda self: (_ for _ in ()).throw(ValueError("audit failed")),
    )

    with pytest.raises(ValueError, match="audit failed"):
        EvidenceStore(
            tmp_path / "evidence",
            "session-a",
            recovery_key=bytearray(b"r" * 32),
        )

    assert captured["owned"] == bytearray(32)


def test_seal_receipt_recovery_return_still_destroys_authority(
    tmp_path, monkeypatch
) -> None:
    store = EvidenceStore(tmp_path / "evidence", "session-a")
    store.record_initial_frame([[1]], _initial())
    owned = store._recovery_key
    original_read = store._read_seal_receipt
    calls = 0

    def fail_first_read():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("post-publication read failed")
        return original_read()

    monkeypatch.setattr(module.EvidenceStore, "_read_seal_receipt", lambda self: fail_first_read())

    receipt = store.seal()

    assert receipt["path"] == "evidence.sqlite3"
    assert calls == 2
    assert owned == bytearray(32)
    assert store._recovery_key is None


def test_identical_independent_roots_cannot_cross_replay_finalization_receipts(tmp_path) -> None:
    recovery_key = module.secrets.token_bytes(32)
    stores = []
    receipts = []
    for name in ("a", "b"):
        store = EvidenceStore(tmp_path / name, "same-session", recovery_key=recovery_key)
        store.record_initial_frame([[1]], _initial())
        started = store.append_transition(_transition("UP", batch_index=1, batch_size=3), [[2]])
        stores.append(store)
        receipts.append(store.authorize_batch_finalization(_authorization(started.batch_capability)))

    assert stores[0]._store_instance_nonce != stores[1]._store_instance_nonce
    replayed = stores[1].finalize_batch(_finalization(receipts[0]))
    assert replayed.accepted is False and stores[1].revision == 1
    assert stores[1].finalize_batch(_finalization(receipts[1])).accepted
