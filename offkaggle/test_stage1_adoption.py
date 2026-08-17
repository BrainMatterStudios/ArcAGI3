"""Adversarial tests for Stage 1 adoption and request-attempt reliability."""

from __future__ import annotations

import copy
from dataclasses import asdict, replace
import hashlib
import hmac
import inspect
import json
import math
import random

import pytest

import offkaggle.stage1_adoption as adoption
from offkaggle.stage1_adoption import evaluate_adoption


_TEST_VERIFIER_KEY = hashlib.sha256(b"ephemeral-test-receipt-authority").digest()
_SESSION_SEAL_SHA256 = hashlib.sha256(b"sealed-session-a").hexdigest()


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _action(name: str = "UP") -> dict[str, object]:
    return {"action": name}


def _item(
    item_id: str = "rule-1",
    *,
    statement: str = "up moves avatar",
    evidence: list[int] | None = None,
    scope: str = "game",
    kind: str = "confirmed_rule",
) -> dict[str, object]:
    return {
        "item_id": item_id,
        "item_kind": kind,
        "scope": scope,
        "statement": statement,
        "evidence_indices": [0] if evidence is None else evidence,
        "subject_role": "avatar",
        "relation": "moves",
        "condition": "up",
    }


def _identity(item: dict[str, object]) -> dict[str, object]:
    return {
        key: item[key]
        for key in ("item_kind", "scope", "statement", "subject_role", "relation", "condition")
    }


def _update(
    revision: int,
    operations: list[dict[str, object]],
    *,
    observed: int = 0,
    used: list[str] | None = None,
    planned: list[dict[str, object]] | None = None,
    predicted: str = "avatar moves",
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "base_revision": revision,
        "observed_through_transition": observed,
        "operations": operations,
        "used_item_ids": [] if used is None else used,
        "planned_action_prefix": [_action()] if planned is None else planned,
        "predicted_effect": predicted,
    }


def _add(item: dict[str, object], supersedes: list[str] | None = None) -> dict[str, object]:
    result: dict[str, object] = {"operation": "add", "item": item}
    if supersedes is not None:
        result["supersedes_item_ids"] = supersedes
    return result


def _amend(
    item: dict[str, object], *, supersedes_current: bool | None = None
) -> dict[str, object]:
    result: dict[str, object] = {"operation": "amend", "item_id": item["item_id"], "item": item}
    if supersedes_current is not None:
        result["supersedes_current"] = supersedes_current
    return result


def _retract(item_id: str) -> dict[str, object]:
    return {"operation": "retract", "item_id": item_id}


def _attempt(
    turn_id: int,
    attempt_index: int = 0,
    *,
    session: str = "session-a",
    game: str = "game-a",
    request_sequence: int | None = None,
    response_sequence: int | None = None,
    status: str = "valid_tool_call",
    source: str = "native",
    attempt_kind: str | None = None,
) -> dict[str, object]:
    request = turn_id * 100 + attempt_index * 10 + 1 if request_sequence is None else request_sequence
    response = request + 1 if response_sequence is None else response_sequence
    if status == "request_error":
        response = None
        source = "none"
    elif status == "missing_tool_call":
        source = "none"
    return {
        "schema_version": 1,
        "event_type": "model_attempt",
        "session_id": session,
        "game_id": game,
        "turn_id": turn_id,
        "attempt_index": attempt_index,
        "attempt_kind": ("initial" if attempt_index == 0 else "tool_continuation")
        if attempt_kind is None
        else attempt_kind,
        "request_sequence": request,
        "response_sequence": response,
        "raw_response_present": status != "request_error",
        "status": status,
        "call_source": source,
    }


def _turn(
    turn_id: int,
    *,
    session: str = "session-a",
    game: str = "game-a",
    accepted_attempt: int | None = 0,
    action_attempt: int | None = -1,
    observed: int | None = None,
    update: dict[str, object] | None = None,
    receipt_ids: list[str] | None = None,
    actions: list[dict[str, object]] | None = None,
    terminal: bool = False,
    finalization_sequence: int | None = None,
    first_action_sequence: int | None = None,
    lifecycle: list[dict[str, object]] | None = None,
    action_outcome_ids: list[str] | None = None,
    completion_sequence: int | None = None,
) -> dict[str, object]:
    finalize = turn_id * 100 + 90 if finalization_sequence is None else finalization_sequence
    executed = [_action()] if actions is None else actions
    first_action = (finalize + 1 if executed else None) if first_action_sequence is None else first_action_sequence
    completion = finalize + 5 if completion_sequence is None else completion_sequence
    accepted_update_attempt = accepted_attempt if update is not None else None
    bound_action_attempt = (
        (accepted_attempt if executed else None)
        if action_attempt == -1
        else action_attempt
    )
    result = {
        "schema_version": 1,
        "event_type": "finalized_turn",
        "session_id": session,
        "game_id": game,
        "turn_id": turn_id,
        "terminal": terminal,
        "accepted_attempt_index": accepted_update_attempt,
        "action_attempt_index": bound_action_attempt,
        "observed_through_transition": 0 if observed is None else observed,
        "accepted_update": update,
        "receipt_ids": [] if receipt_ids is None else receipt_ids,
        "executed_actions": executed,
        "finalization_sequence": finalize,
        "first_action_sequence": first_action,
        "completion_sequence": completion,
        "lifecycle_events": [] if lifecycle is None else lifecycle,
        "action_outcome_ids": (
            [f"outcome-{session}-{turn_id}-{index}" for index in range(len(executed))]
            if action_outcome_ids is None
            else action_outcome_ids
        ),
    }
    if observed is None:
        result["_auto_observed"] = True
    return result


def _owner(session: str = "session-a", game: str = "game-a") -> list[dict[str, object]]:
    return [{"transition_index": 0, "session_id": session, "game_id": game}]


def _receipt(
    item: dict[str, object],
    update: dict[str, object],
    *,
    receipt_id: str = "receipt-1",
    turn_id: int = 1,
    attempt_index: int = 0,
    session: str = "session-a",
    game: str = "game-a",
    typed_state_revision: int = 1,
    evidence_snapshot_revision: int | None = None,
    issued_sequence: int = 103,
    query_kind: str = "role_action_effect",
) -> dict[str, object]:
    evidence = item["evidence_indices"]
    evidence_snapshot = (
        (max(evidence) + 1) if evidence else 0
    ) if evidence_snapshot_revision is None else evidence_snapshot_revision
    identity = _identity(item)
    args = {
        "query_kind": query_kind,
        "item_id": item["item_id"],
        "typed_state_revision": typed_state_revision,
        "evidence_snapshot_revision": evidence_snapshot,
        "evidence_indices": evidence,
        "action": update["planned_action_prefix"][0],
        "role": identity["subject_role"],
        "relation": identity["relation"],
        "predicted_effect_signature": _digest(update["predicted_effect"]),
    }
    binding = {
        "item_identity": identity,
        "planned_action_prefix": update["planned_action_prefix"],
        "predicted_effect": update["predicted_effect"],
    }
    result_payload = {
        "derivation": "host_typed_query_v1",
        "item_id": item["item_id"],
        "item_identity": identity,
        "evidence_indices": evidence,
        "action": update["planned_action_prefix"][0],
        "applicable_condition_action": update["planned_action_prefix"][0],
        "role": identity["subject_role"],
        "relation": identity["relation"],
        "predicted_effect_signature": _digest(update["predicted_effect"]),
    }
    effect = {
        "transition_index": evidence[0] if evidence else 0,
        "action": update["planned_action_prefix"][0],
        "before_frame_digest": _digest({"frame": "before", "index": evidence[0] if evidence else 0}),
        "after_frame_digest": _digest({"frame": "after", "index": evidence[0] if evidence else 0}),
        "changed": True,
    }
    result_payload["effect"] = effect
    result_payload["effect_signature"] = _digest(effect)
    return {
        "schema_version": 1,
        "authority": "stage1_evidence_store",
        "authority_version": 1,
        "receipt_id": receipt_id,
        "session_id": session,
        "game_id": game,
        "turn_id": turn_id,
        "attempt_index": attempt_index,
        "typed_state_revision": typed_state_revision,
        "evidence_snapshot_revision": evidence_snapshot,
        "query_kind": query_kind,
        "canonical_args_digest": _digest(args),
        "result_digest": _digest(result_payload),
        "result_payload": result_payload,
        "decision_binding_digest": _digest(binding),
        "issued_sequence": issued_sequence,
        "item_id": item["item_id"],
        "item_identity": identity,
        "evidence_indices": evidence,
    }


def _outcome(turn: dict[str, object], action_index: int) -> dict[str, object]:
    action = turn["executed_actions"][action_index]
    reset = action == {"action": "RESET"}
    payload = {
        "action": action,
        "transition_index": turn["turn_id"] + action_index,
        "reset": reset,
        "level_completed": False,
        "terminal": {"done": False, "game_over": False, "run_complete": False},
    }
    return {
        "schema_version": 1,
        "authority": "stage1_evidence_store",
        "authority_version": 1,
        "outcome_id": turn["action_outcome_ids"][action_index],
        "session_id": turn["session_id"],
        "game_id": turn["game_id"],
        "turn_id": turn["turn_id"],
        "attempt_index": turn["action_attempt_index"],
        "action_index": action_index,
        "issued_sequence": turn["first_action_sequence"] + action_index + 1,
        "result_digest": _digest(payload),
        "result_payload": payload,
    }


def _engine_auto_reset(
    turn: dict[str, object], event_id: str = "engine-reset-1"
) -> dict[str, object]:
    payload = {
        "event": "engine_auto_reset",
        "trigger": "engine_deadline_cleanup_v1",
        "after_turn_id": turn["turn_id"],
    }
    return {
        "schema_version": 1,
        "authority": "stage1_evidence_store",
        "authority_version": 1,
        "event_id": event_id,
        "session_id": turn["session_id"],
        "game_id": turn["game_id"],
        "issued_sequence": turn["completion_sequence"] - 2,
        "result_digest": _digest(payload),
        "result_payload": payload,
    }


def _registry(
    receipts: object,
    outcomes: object | None = None,
    engine_events: object | None = None,
    *,
    key: bytes = _TEST_VERIFIER_KEY,
) -> dict[str, object]:
    body = {
        "schema_version": 1,
        "authority": "stage1_evidence_store",
        "authority_version": 1,
        "query_receipts": receipts,
        "action_outcomes": [] if outcomes is None else outcomes,
        "engine_events": [] if engine_events is None else engine_events,
    }
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return {**body, "registry_mac": hmac.new(key, encoded, hashlib.sha256).hexdigest()}


def _evaluate(
    attempts: object,
    turns: object,
    receipts: object | None = None,
    owners: object | None = None,
    control: object | None = None,
    outcomes: object | None = None,
    engine_events: object | None = None,
):
    prepared_turns = copy.deepcopy(turns)
    if type(prepared_turns) is list:
        completed_by_session: dict[str, int] = {}
        for turn in prepared_turns:
            if turn.pop("_auto_observed", False):
                observed = max(0, completed_by_session.get(turn["session_id"], -1))
                turn["observed_through_transition"] = observed
                if turn["accepted_update"] is not None:
                    turn["accepted_update"]["observed_through_transition"] = observed
            completed_by_session[turn["session_id"]] = completed_by_session.get(
                turn["session_id"], -1
            ) + len(turn["executed_actions"])
    generated_outcomes = [
        _outcome(turn, action_index)
        for turn in prepared_turns
        for action_index in range(len(turn["executed_actions"]))
    ] if outcomes is None and type(turns) is list else outcomes
    if outcomes is None and type(generated_outcomes) is list:
        next_transition: dict[str, int] = {}
        for outcome in generated_outcomes:
            session = outcome["session_id"]
            transition = next_transition.get(session, 0)
            outcome["result_payload"]["transition_index"] = transition
            outcome["result_digest"] = _digest(outcome["result_payload"])
            next_transition[session] = transition + 1
    if owners is None and type(prepared_turns) is list:
        owner_records = {
            (
                outcome["result_payload"]["transition_index"],
                outcome["session_id"],
                outcome["game_id"],
            )
            for outcome in generated_outcomes
        }
        owner_records.add((0, "session-a", "game-a"))
        owners = [
            {"transition_index": index, "session_id": session, "game_id": game}
            for index, session, game in sorted(
                owner_records, key=lambda record: (record[1], record[2], record[0])
            )
        ]
    return evaluate_adoption(
        attempts,
        prepared_turns,
        _registry(
            [] if receipts is None else receipts,
            generated_outcomes,
            [] if engine_events is None else engine_events,
        ),
        owners,
        attempts if control is None else control,
        _TEST_VERIFIER_KEY,
    )


class _RegistryVerifier:
    def __init__(
        self,
        key: bytes = _TEST_VERIFIER_KEY,
        session_seal_sha256: str | None = _SESSION_SEAL_SHA256,
    ) -> None:
        self._key = key
        self._session_seal_sha256 = session_seal_sha256
        self.calls = 0

    def verify_registry(self, registry: object) -> str | None:
        self.calls += 1
        assert self.calls == 1
        body = {key: value for key, value in registry.items() if key != "registry_mac"}
        encoded = json.dumps(
            body,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        expected = hmac.new(self._key, encoded, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(registry["registry_mac"], expected):
            return None
        return self._session_seal_sha256


def _evaluate_candidate(
    attempts: object,
    turns: object,
    receipts: object | None = None,
    owners: object | None = None,
    outcomes: object | None = None,
    engine_events: object | None = None,
    verifier: object | None = None,
):
    prepared_turns = copy.deepcopy(turns)
    if type(prepared_turns) is list:
        completed_by_session: dict[str, int] = {}
        for turn in prepared_turns:
            if turn.pop("_auto_observed", False):
                observed = max(0, completed_by_session.get(turn["session_id"], -1))
                turn["observed_through_transition"] = observed
                if turn["accepted_update"] is not None:
                    turn["accepted_update"]["observed_through_transition"] = observed
            completed_by_session[turn["session_id"]] = completed_by_session.get(
                turn["session_id"], -1
            ) + len(turn["executed_actions"])
    generated_outcomes = (
        [
            _outcome(turn, action_index)
            for turn in prepared_turns
            for action_index in range(len(turn["executed_actions"]))
        ]
        if outcomes is None and type(prepared_turns) is list
        else outcomes
    )
    if outcomes is None and type(generated_outcomes) is list:
        next_transition: dict[str, int] = {}
        for outcome in generated_outcomes:
            session = outcome["session_id"]
            transition = next_transition.get(session, 0)
            outcome["result_payload"]["transition_index"] = transition
            outcome["result_digest"] = _digest(outcome["result_payload"])
            next_transition[session] = transition + 1
    if owners is None and type(prepared_turns) is list:
        owner_records = {
            (
                outcome["result_payload"]["transition_index"],
                outcome["session_id"],
                outcome["game_id"],
            )
            for outcome in generated_outcomes
        }
        owners = [
            {"transition_index": index, "session_id": session, "game_id": game}
            for index, session, game in sorted(
                owner_records, key=lambda record: (record[1], record[2], record[0])
            )
        ]
    authority = _RegistryVerifier() if verifier is None else verifier
    report = adoption.evaluate_candidate_adoption(
        attempts,
        prepared_turns,
        _registry(
            [] if receipts is None else receipts,
            generated_outcomes,
            [] if engine_events is None else engine_events,
        ),
        owners,
        authority,
    )
    return report, authority


def test_attempts_are_distinct_from_finalized_turns_and_count_282_over_220() -> None:
    attempts = []
    turns = []
    for turn_id in range(220):
        count = 2 if turn_id < 62 else 1
        attempts.extend(
            _attempt(
                turn_id,
                index,
                attempt_kind="context_retry" if index else "initial",
            )
            for index in range(count)
        )
        turns.append(_turn(turn_id, accepted_attempt=count - 1))
    report = _evaluate(attempts, turns)
    assert report.valid
    assert report.attempt_count == 282
    assert report.finalized_turn_count == 220
    assert report.counters["raw_responses"] == 282
    assert report.counters["context_retries"] == 62


@pytest.mark.parametrize("update_source", ["native", "markup"])
def test_update_query_continuation_can_bind_a_later_action_attempt(
    update_source: str,
) -> None:
    item = _item()
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    attempts = [
        _attempt(0),
        _attempt(1),
        _attempt(2, 0, source=update_source),
        _attempt(2, 1, attempt_kind="tool_continuation"),
    ]
    turns = [
        _turn(0),
        _turn(1, update=_update(0, [_add(item)])),
        _turn(
            2,
            accepted_attempt=0,
            action_attempt=1,
            update=reuse,
            receipt_ids=["receipt-1"],
        ),
    ]
    report = _evaluate(attempts, turns, [receipt])
    assert report.valid
    assert report.direct_useful_turn_ids == ("session-a:2",)
    assert report.counters["raw_responses"] == 4
    assert report.counters["markup_recoveries"] == (update_source == "markup")


def test_update_query_continuation_can_finalize_without_an_action() -> None:
    item = _item()
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    report = _evaluate(
        [
            _attempt(0),
            _attempt(1),
            _attempt(2, 0),
            _attempt(2, 1, attempt_kind="tool_continuation"),
        ],
        [
            _turn(0),
            _turn(1, update=_update(0, [_add(item)])),
            _turn(
                2,
                accepted_attempt=0,
                action_attempt=None,
                update=reuse,
                receipt_ids=["receipt-1"],
                actions=[],
            ),
        ],
        [receipt],
    )
    assert report.valid
    assert report.counters["raw_responses"] == 4
    assert report.counters["actionless_turns"] == 1


def test_malformed_attempt_can_interleave_before_later_action_attempt() -> None:
    turn = _turn(
        0,
        accepted_attempt=0,
        action_attempt=2,
        update=_update(0, []),
    )
    report = _evaluate(
        [
            _attempt(0, 0),
            _attempt(0, 1, status="malformed_args", attempt_kind="tool_continuation"),
            _attempt(0, 2, attempt_kind="tool_continuation"),
        ],
        [turn],
    )
    assert report.valid
    assert report.counters["raw_responses"] == 3
    assert report.counters["malformed_args"] == 1


def test_update_after_action_bearing_attempt_and_wrong_outcome_attempt_are_rejected() -> None:
    turn = _turn(
        0,
        accepted_attempt=2,
        action_attempt=1,
        update=_update(0, []),
    )
    attempts = [
        _attempt(0, 0),
        _attempt(0, 1, attempt_kind="tool_continuation"),
        _attempt(0, 2, attempt_kind="tool_continuation"),
    ]
    assert not _evaluate(attempts, [turn]).valid

    correctly_ordered = _turn(
        0,
        accepted_attempt=0,
        action_attempt=1,
        update=_update(0, []),
    )
    wrong_outcome = _outcome(correctly_ordered, 0)
    wrong_outcome["attempt_index"] = 0
    assert not _evaluate(
        attempts[:2], [correctly_ordered], outcomes=[wrong_outcome]
    ).valid


@pytest.mark.parametrize("bad_authority", ["update", "action"])
def test_update_and_action_attempt_authorities_require_valid_tool_responses(
    bad_authority: str,
) -> None:
    turn = _turn(
        0,
        accepted_attempt=0,
        action_attempt=1,
        update=_update(0, []),
    )
    attempts = [
        _attempt(0, 0),
        _attempt(0, 1, attempt_kind="tool_continuation"),
    ]
    position = 0 if bad_authority == "update" else 1
    attempts[position] = _attempt(
        0,
        position,
        status="malformed_args",
        attempt_kind="initial" if position == 0 else "tool_continuation",
    )
    assert not _evaluate(attempts, [turn]).valid


@pytest.mark.parametrize(
    "later_status",
    ["valid_tool_call", "malformed_args", "missing_tool_call", "request_error"],
)
def test_action_attempt_must_be_final_even_if_later_attempt_is_not_valid(
    later_status: str,
) -> None:
    turn = _turn(0, action_attempt=0)
    attempts = [
        _attempt(0, 0),
        _attempt(0, 1, status=later_status, attempt_kind="tool_continuation"),
    ]
    assert not _evaluate(attempts, [turn]).valid


def test_action_attempt_rejects_later_query_and_continuation_attempts() -> None:
    turn = _turn(
        0,
        accepted_attempt=0,
        action_attempt=1,
        update=_update(0, []),
        receipt_ids=["receipt-1"],
    )
    receipt = _receipt(
        _item(),
        _update(0, [], used=["rule-1"]),
        turn_id=0,
        attempt_index=2,
        issued_sequence=23,
    )
    attempts = [
        _attempt(0, 0),
        _attempt(0, 1, attempt_kind="tool_continuation"),
        _attempt(0, 2, attempt_kind="tool_continuation"),
        _attempt(0, 3, attempt_kind="tool_continuation"),
    ]
    assert not _evaluate(attempts, [turn], [receipt]).valid


@pytest.mark.parametrize(
    "failure_status",
    [
        "malformed_args",
        "missing_tool_call",
        "request_error",
        "invalid_python",
        "unknown_tool",
        "schema_rejected",
    ],
)
def test_actionless_update_is_rolled_back_after_any_later_failed_attempt(
    failure_status: str,
) -> None:
    attempts = [
        _attempt(0, 0),
        _attempt(0, 1, status=failure_status, attempt_kind="tool_continuation"),
    ]
    retained = _turn(
        0,
        accepted_attempt=0,
        action_attempt=None,
        update=_update(0, []),
        actions=[],
    )
    assert not _evaluate(attempts, [retained]).valid

    rolled_back = _turn(0, accepted_attempt=None, actions=[])
    next_update = _turn(
        1,
        accepted_attempt=0,
        action_attempt=None,
        update=_update(0, []),
        actions=[],
    )
    report = _evaluate(
        attempts + [_attempt(1)],
        [rolled_back, next_update],
    )
    assert report.valid
    assert report.counters["raw_responses"] == (
        2 if failure_status == "request_error" else 3
    )


def test_attempt_outcomes_are_separate_and_missing_is_a_successful_raw_completion() -> None:
    statuses = [
        ("valid_tool_call", "native"),
        ("missing_tool_call", "none"),
        ("malformed_args", "native"),
        ("invalid_python", "native"),
        ("unknown_tool", "native"),
        ("schema_rejected", "native"),
        ("request_error", "none"),
        ("valid_tool_call", "markup"),
    ]
    attempts = [_attempt(i, status=status, source=source) for i, (status, source) in enumerate(statuses)]
    turns = [
        _turn(i, accepted_attempt=0 if status == "valid_tool_call" else None, actions=[] if status != "valid_tool_call" else None)
        for i, (status, _) in enumerate(statuses)
    ]
    report = _evaluate(attempts, turns)
    assert report.counters == {
        "raw_responses": 7,
        "missing_tool_calls": 1,
        "malformed_args": 1,
        "invalid_python": 1,
        "unknown_tools": 1,
        "markup_recoveries": 1,
        "schema_rejections": 1,
        "request_errors": 1,
        "context_retries": 0,
        "actionless_turns": 6,
        "invalid_markup_calls": 0,
    }


def test_schema_rejected_markup_attempt_is_logged_without_execution_or_recovery() -> None:
    attempt = _attempt(0, status="schema_rejected", source="markup")
    turn = _turn(0, accepted_attempt=None, actions=[])
    report = _evaluate([attempt], [turn])
    assert report.valid
    assert report.counters["schema_rejections"] == 1
    assert report.counters["invalid_markup_calls"] == 1
    assert report.counters["markup_recoveries"] == 0


def test_attempt_schema_forbids_update_or_actions_and_failed_final_attempt_forbids_actions() -> None:
    attempt = _attempt(0, status="missing_tool_call")
    attempt["accepted_update"] = None
    assert not _evaluate([attempt], [_turn(0, accepted_attempt=None, actions=[])]).valid

    malformed = _attempt(0, status="malformed_args")
    assert not _evaluate([malformed], [_turn(0, accepted_attempt=None)]).valid


def test_receipt_backed_prior_reuse_and_creator_credit() -> None:
    item = _item()
    create = _update(0, [_add(item)])
    reuse = _update(1, [], used=["rule-1"], planned=[_action("UP")], predicted="avatar moves")
    receipt = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    attempts = [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)]
    turns = [
        _turn(0),
        _turn(1, update=create),
        _turn(2, accepted_attempt=0, action_attempt=1, update=reuse, receipt_ids=["receipt-1"]),
    ]
    report = _evaluate(attempts, turns, [receipt])
    assert report.valid
    assert report.direct_useful_turn_ids == ("session-a:2",)
    assert report.retrospective_useful_turn_ids == ("session-a:1",)
    assert report.useful_turns == 2


@pytest.mark.parametrize(
    "change",
    [
        lambda r, u, t: r.update(authority="fake"),
        lambda r, u, t: r.update(typed_state_revision=2),
        lambda r, u, t: r.update(issued_sequence=291),
        lambda r, u, t: r.update(item_id="foreign"),
        lambda r, u, t: r.update(result_digest="z" * 64),
        lambda r, u, t: r.update(canonical_args_digest="0" * 64),
        lambda r, u, t: r.update(decision_binding_digest="0" * 64),
        lambda r, u, t: u.update(planned_action_prefix=[_action("LEFT")]),
        lambda r, u, t: t.update(executed_actions=[_action("LEFT")]),
    ],
    ids=["authority", "snapshot", "late", "foreign", "bad-result-digest", "args-binding", "decision-binding", "changed-plan", "action-mismatch"],
)
def test_forged_stale_late_foreign_or_action_mismatched_receipt_gets_no_credit(change) -> None:
    item = _item()
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    turn = _turn(2, accepted_attempt=0, action_attempt=1, update=reuse, receipt_ids=["receipt-1"])
    change(receipt, reuse, turn)
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)],
        [_turn(0), _turn(1, update=_update(0, [_add(item)])), turn],
        [receipt],
    )
    assert not report.direct_useful_turn_ids


def test_caller_supplied_relevance_or_timing_booleans_are_schema_rejected() -> None:
    item = _item()
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse)
    receipt["relevant"] = True
    report = _evaluate(
        [_attempt(0), _attempt(1, 0), _attempt(1, 1)],
        [_turn(0, update=_update(0, [_add(item)])), _turn(1, accepted_attempt=1, update=reuse)],
        [receipt],
    )
    assert not report.valid


def test_registry_receipts_are_one_use_and_turn_can_only_name_issued_receipts() -> None:
    item = _item()
    reuse1 = _update(1, [], used=["rule-1"])
    reuse2 = _update(2, [], used=["rule-1"])
    receipt = _receipt(item, reuse1, turn_id=2, issued_sequence=203)
    attempts = [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1), _attempt(3, 0)]
    turns = [
        _turn(0),
        _turn(1, update=_update(0, [_add(item)])),
        _turn(2, accepted_attempt=0, action_attempt=1, update=reuse1, receipt_ids=["receipt-1"]),
        _turn(3, update=reuse2, receipt_ids=["receipt-1"]),
    ]
    assert not _evaluate(attempts, turns, [receipt]).valid
    turns[3]["receipt_ids"] = ["not-issued"]
    assert not _evaluate(attempts, turns, [receipt]).valid


def test_registry_envelope_is_tamper_evident_and_exact() -> None:
    registry = _registry([])
    registry["query_receipts"] = [{"forged": True}]
    report = evaluate_adoption(
        [_attempt(0)], [_turn(0, actions=[])], registry, _owner(), [_attempt(0)], _TEST_VERIFIER_KEY
    )
    assert not report.valid

    wrong_key = evaluate_adoption(
        [_attempt(0)], [_turn(0, actions=[])], _registry([]), _owner(), [_attempt(0)], b"x" * 32
    )
    assert not wrong_key.valid
    assert _TEST_VERIFIER_KEY.hex() not in " ".join(wrong_key.validation_errors)
    short_key = evaluate_adoption(
        [_attempt(0)], [_turn(0, actions=[])], _registry([]), _owner(), [_attempt(0)], b"x" * 31
    )
    assert not short_key.valid
    mutable_key = evaluate_adoption(
        [_attempt(0)],
        [_turn(0, actions=[])],
        _registry([]),
        _owner(),
        [_attempt(0)],
        bytearray(_TEST_VERIFIER_KEY),
    )
    assert not mutable_key.valid


def test_unused_issued_receipt_is_rejected_by_exact_registry_consumption() -> None:
    item = _item()
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)],
        [_turn(0), _turn(1, update=_update(0, [_add(item)])), _turn(2, accepted_attempt=1, update=reuse)],
        [receipt],
    )
    assert not report.valid


def test_authoritative_evidence_ownership_and_observed_transition_are_enforced() -> None:
    future = _item(evidence=[1])
    attempts = [_attempt(0)]
    turns = [_turn(0, observed=0, update=_update(0, [_add(future)], observed=0))]
    assert not _evaluate(
        attempts,
        turns,
        owners=[{"transition_index": 1, "session_id": "session-a", "game_id": "game-a"}],
    ).valid
    foreign = [{"transition_index": 0, "session_id": "other", "game_id": "game-a"}]
    assert not _evaluate(attempts, [_turn(0, update=_update(0, [_add(_item())]))], owners=foreign).valid


def test_evidence_owner_records_survive_json_roundtrip_and_are_sorted_unique() -> None:
    owners = json.loads(json.dumps(_owner()))
    assert _evaluate([_attempt(0)], [_turn(0)], owners=owners).valid
    duplicate = owners + copy.deepcopy(owners)
    assert not _evaluate([_attempt(0)], [_turn(0)], owners=duplicate).valid
    out_of_order = [
        {"transition_index": 1, "session_id": "session-a", "game_id": "game-a"},
        {"transition_index": 0, "session_id": "session-a", "game_id": "game-a"},
    ]
    assert not _evaluate([_attempt(0)], [_turn(0)], owners=out_of_order).valid


def test_evidence_snapshot_revision_is_transition_count_not_maximum_index() -> None:
    item = _item(evidence=[0])
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse)
    receipt["evidence_snapshot_revision"] = 0
    report = _evaluate(
        [_attempt(0), _attempt(1, 0), _attempt(1, 1)],
        [_turn(0, update=_update(0, [_add(item)])), _turn(1, accepted_attempt=1, update=reuse, receipt_ids=["receipt-1"])],
        [receipt],
    )
    assert not report.valid


def test_typed_state_and_evidence_snapshot_revisions_are_independent_domains() -> None:
    item = _item()
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(
        item,
        reuse,
        typed_state_revision=1,
        evidence_snapshot_revision=17,
        turn_id=2,
        issued_sequence=203,
    )
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)],
        [_turn(0), _turn(1, update=_update(0, [_add(item)])), _turn(2, accepted_attempt=0, action_attempt=1, update=reuse, receipt_ids=["receipt-1"])],
        [receipt],
    )
    assert report.valid
    assert report.direct_useful_turn_ids == ("session-a:2",)


def test_session_is_bound_to_exactly_one_game_across_all_evidence() -> None:
    report = _evaluate(
        [_attempt(0), _attempt(1, game="other")],
        [_turn(0), _turn(1, game="other")],
    )
    assert not report.valid


def test_update_applies_before_reuse_so_same_update_retract_has_no_credit() -> None:
    item = _item()
    reuse = _update(1, [_retract("rule-1")], used=["rule-1"])
    receipt = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)],
        [_turn(0), _turn(1, update=_update(0, [_add(item)])), _turn(2, accepted_attempt=0, action_attempt=1, update=reuse, receipt_ids=["receipt-1"])],
        [receipt],
    )
    assert report.valid
    assert not report.direct_useful_turn_ids


def test_same_identity_amend_and_explicit_typed_supersession_preserve_ancestry() -> None:
    original = _item()
    amended = _item(evidence=[0])
    replacement = _item("rule-2", statement="up reliably moves avatar")
    attempts = [_attempt(0), _attempt(1), _attempt(2), _attempt(3), _attempt(4, 0), _attempt(4, 1)]
    reuse = _update(3, [], used=["rule-2"], planned=[_action("UP")], predicted="moves up")
    receipt = _receipt(replacement, reuse, turn_id=4, typed_state_revision=3, issued_sequence=403)
    turns = [
        _turn(0),
        _turn(1, update=_update(0, [_add(original)])),
        _turn(2, update=_update(1, [_amend(amended)])),
        _turn(3, update=_update(2, [_add(replacement, supersedes=["rule-1"])])),
        _turn(4, accepted_attempt=0, action_attempt=1, update=reuse, receipt_ids=["receipt-1"], actions=[_action("UP")]),
    ]
    report = _evaluate(attempts, turns, [receipt])
    assert report.valid
    assert report.direct_useful_turn_ids == ("session-a:4",)
    assert report.retrospective_useful_turn_ids == ("session-a:1", "session-a:2", "session-a:3")


def test_identity_changing_amend_requires_supersedes_current_and_clear_level_removes_item() -> None:
    level_item = _item(scope="level")
    changed = _item(statement="down moves avatar", scope="level")
    changed["condition"] = "down"
    bad = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2)],
        [_turn(0), _turn(1, update=_update(0, [_add(level_item)])), _turn(2, update=_update(1, [_amend(changed)]))],
    )
    assert not bad.valid

    clear = {
        "event": "clear_level",
        "reason": "level_transition",
        "base_revision": 1,
        "new_revision": 2,
        "applied_sequence": 193,
        "authority_event_id": None,
    }
    reuse = _update(2, [], used=["rule-1"])
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)],
        [
            _turn(0),
            _turn(1, update=_update(0, [_add(level_item)]), lifecycle=[clear]),
            _turn(2, accepted_attempt=1, update=reuse),
        ],
    )
    assert not report.valid  # accepted typed update cannot name an inactive cleared ID


def test_identity_changing_amend_with_explicit_marker_preserves_ancestry_until_reuse() -> None:
    original = _item()
    changed = _item(statement="up moves avatar exactly one cell")
    reuse = _update(2, [], used=["rule-1"])
    receipt = _receipt(changed, reuse, turn_id=3, typed_state_revision=2, issued_sequence=303)
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2), _attempt(3, 0), _attempt(3, 1)],
        [
            _turn(0),
            _turn(1, update=_update(0, [_add(original)])),
            _turn(2, update=_update(1, [_amend(changed, supersedes_current=True)])),
            _turn(3, accepted_attempt=0, action_attempt=1, update=reuse, receipt_ids=["receipt-1"]),
        ],
        [receipt],
    )
    assert report.valid
    assert report.retrospective_useful_turn_ids == ("session-a:1", "session-a:2")


def test_tombstone_and_reid_duplicate_are_rejected_by_actual_typed_ledger_replay() -> None:
    item = _item()
    tombstone = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2), _attempt(3)],
        [
            _turn(0),
            _turn(1, update=_update(0, [_add(item)])),
            _turn(2, update=_update(1, [_retract("rule-1")])),
            _turn(3, update=_update(2, [_add(_item())])),
        ],
    )
    assert not tombstone.valid

    reid = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2)],
        [
            _turn(0),
            _turn(1, update=_update(0, [_add(item)])),
            _turn(2, update=_update(1, [_add(_item("copy"))])),
        ],
    )
    assert not reid.valid


def test_receipt_query_attempt_must_itself_be_a_successful_tool_call() -> None:
    item = _item()
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2, 0, status="missing_tool_call"), _attempt(2, 1)],
        [_turn(0), _turn(1, update=_update(0, [_add(item)])), _turn(2, accepted_attempt=1, action_attempt=1, update=reuse, receipt_ids=["receipt-1"])],
        [receipt],
    )
    assert report.valid
    assert not report.direct_useful_turn_ids


def test_generic_metadata_relation_cannot_claim_causal_relevance() -> None:
    item = _item(statement="sky is blue")
    item["subject_role"] = "sky"
    item["relation"] = "color"
    item["condition"] = "visible"
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)],
        [_turn(0), _turn(1, update=_update(0, [_add(item)])), _turn(2, accepted_attempt=0, action_attempt=1, update=reuse, receipt_ids=["receipt-1"])],
        [receipt],
    )
    assert report.valid
    assert not report.direct_useful_turn_ids


@pytest.mark.parametrize("failure", ["condition", "ungrounded-kind", "effect"])
def test_causal_receipt_requires_grounded_action_condition_and_concrete_transition_effect(failure: str) -> None:
    item = _item(kind="hypothesis" if failure == "ungrounded-kind" else "confirmed_rule")
    if failure == "condition":
        item["condition"] = "down"
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    if failure == "effect":
        effect = receipt["result_payload"]["effect"]
        effect["transition_index"] = 999
        receipt["result_payload"]["effect_signature"] = _digest(effect)
        receipt["result_digest"] = _digest(receipt["result_payload"])
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)],
        [_turn(0), _turn(1, update=_update(0, [_add(item)])), _turn(2, accepted_attempt=0, action_attempt=1, update=reuse, receipt_ids=["receipt-1"])],
        [receipt],
    )
    assert report.valid
    assert not report.direct_useful_turn_ids


def test_turn_terminal_is_derived_from_authenticated_terminal_flags() -> None:
    terminal_turn = _turn(0, terminal=True)
    assert not _evaluate([_attempt(0)], [terminal_turn]).valid

    outcome = _outcome(terminal_turn, 0)
    outcome["result_payload"]["terminal"]["done"] = True
    outcome["result_payload"]["terminal"]["run_complete"] = True
    outcome["result_digest"] = _digest(outcome["result_payload"])
    report = _evaluate([_attempt(0)], [terminal_turn], outcomes=[outcome])
    assert report.valid
    assert report.eligible_turns == 1


def _game_over_reset_trace() -> tuple[
    dict[str, object], dict[str, object], dict[str, object]
]:
    turn = _turn(0, terminal=True)
    outcome = _outcome(turn, 0)
    outcome["result_payload"]["terminal"]["game_over"] = True
    outcome["result_digest"] = _digest(outcome["result_payload"])
    event = _engine_auto_reset(turn)
    turn["lifecycle_events"] = [
        {
            "event": "clear_level",
            "reason": "engine_auto_reset",
            "base_revision": 0,
            "new_revision": 1,
            "applied_sequence": event["issued_sequence"],
            "authority_event_id": event["event_id"],
        }
    ]
    return turn, outcome, event


def test_game_over_auto_reset_trace_continues_and_terminal_decision_is_eligible() -> None:
    game_over_turn, game_over_outcome, reset_event = _game_over_reset_trace()
    continuation = _turn(1)
    report = _evaluate(
        [_attempt(0), _attempt(1)],
        [game_over_turn, continuation],
        outcomes=[game_over_outcome, _outcome(continuation, 0)],
        engine_events=[reset_event],
    )
    assert report.valid
    assert report.eligible_turns == 2


def test_game_over_requires_immediate_authenticated_reset_before_analyzer_continuation() -> None:
    game_over_turn, game_over_outcome, reset_event = _game_over_reset_trace()
    omitted = copy.deepcopy(game_over_turn)
    omitted["lifecycle_events"] = []
    assert not _evaluate(
        [_attempt(0)], [omitted], outcomes=[game_over_outcome]
    ).valid

    continuation = _turn(1)
    assert not _evaluate(
        [_attempt(0), _attempt(1)],
        [omitted, continuation],
        outcomes=[game_over_outcome, _outcome(continuation, 0)],
        engine_events=[reset_event],
    ).valid


def test_game_over_reset_rejects_wrong_frontier_intervening_action_or_receipt() -> None:
    game_over_turn, game_over_outcome, reset_event = _game_over_reset_trace()
    wrong_event = copy.deepcopy(reset_event)
    wrong_event["result_payload"]["after_turn_id"] = 1
    wrong_event["result_digest"] = _digest(wrong_event["result_payload"])
    assert not _evaluate(
        [_attempt(0)],
        [game_over_turn],
        outcomes=[game_over_outcome],
        engine_events=[wrong_event],
    ).valid

    two_actions = _turn(
        0,
        terminal=True,
        actions=[_action("UP"), _action("LEFT")],
    )
    first = _outcome(two_actions, 0)
    second = _outcome(two_actions, 1)
    first["result_payload"]["terminal"]["game_over"] = True
    first["result_digest"] = _digest(first["result_payload"])
    assert not _evaluate(
        [_attempt(0)], [two_actions], outcomes=[first, second]
    ).valid

    intervening_receipt_turn = copy.deepcopy(game_over_turn)
    intervening_receipt_turn["receipt_ids"] = ["receipt-1"]
    intervening_receipt = _receipt(
        _item(),
        _update(0, [], used=["rule-1"]),
        turn_id=0,
        issued_sequence=game_over_outcome["issued_sequence"] + 1,
    )
    delayed_event = copy.deepcopy(reset_event)
    delayed_event["issued_sequence"] += 1
    intervening_receipt_turn["lifecycle_events"][0]["applied_sequence"] = delayed_event[
        "issued_sequence"
    ]
    assert not _evaluate(
        [_attempt(0)],
        [intervening_receipt_turn],
        receipts=[intervening_receipt],
        outcomes=[game_over_outcome],
        engine_events=[delayed_event],
    ).valid


def test_game_over_engine_reset_authority_is_one_use() -> None:
    game_over_turn, game_over_outcome, reset_event = _game_over_reset_trace()
    replay_turn = _turn(1, actions=[])
    replay_turn["lifecycle_events"] = [
        {
            "event": "clear_level",
            "reason": "engine_auto_reset",
            "base_revision": 1,
            "new_revision": 2,
            "applied_sequence": reset_event["issued_sequence"],
            "authority_event_id": reset_event["event_id"],
        }
    ]
    assert not _evaluate(
        [_attempt(0), _attempt(1)],
        [game_over_turn, replay_turn],
        outcomes=[game_over_outcome],
        engine_events=[reset_event],
    ).valid


@pytest.mark.parametrize(
    "terminal,level_completed",
    [
        ({"done": True, "game_over": False, "run_complete": False}, False),
        ({"done": False, "game_over": False, "run_complete": True}, False),
        ({"done": True, "game_over": True, "run_complete": True}, False),
        ({"done": True, "game_over": False, "run_complete": True}, True),
        ({"done": False, "game_over": True, "run_complete": False}, True),
    ],
)
def test_terminal_boolean_invariants_are_exact(
    terminal: dict[str, bool], level_completed: bool
) -> None:
    turn = _turn(0, terminal=any(terminal.values()))
    outcome = _outcome(turn, 0)
    outcome["result_payload"]["terminal"] = terminal
    outcome["result_payload"]["level_completed"] = level_completed
    outcome["result_digest"] = _digest(outcome["result_payload"])
    assert not _evaluate([_attempt(0)], [turn], outcomes=[outcome]).valid


def test_reset_cannot_also_claim_terminal_or_level_completion() -> None:
    turn = _turn(0, terminal=True, actions=[_action("RESET")])
    outcome = _outcome(turn, 0)
    outcome["result_payload"]["terminal"]["game_over"] = True
    outcome["result_digest"] = _digest(outcome["result_payload"])
    assert not _evaluate([_attempt(0)], [turn], outcomes=[outcome]).valid


@pytest.mark.parametrize("terminal_kind", ["run_complete", "game_over"])
def test_no_normal_turn_may_follow_authenticated_session_terminal(
    terminal_kind: str,
) -> None:
    terminal_turn = _turn(0, terminal=True)
    terminal_outcome = _outcome(terminal_turn, 0)
    if terminal_kind == "run_complete":
        terminal_outcome["result_payload"]["terminal"].update(
            done=True, run_complete=True
        )
    else:
        terminal_outcome["result_payload"]["terminal"]["game_over"] = True
    terminal_outcome["result_digest"] = _digest(terminal_outcome["result_payload"])
    later_turn = _turn(1)
    assert not _evaluate(
        [_attempt(0), _attempt(1)],
        [terminal_turn, later_turn],
        outcomes=[terminal_outcome, _outcome(later_turn, 0)],
    ).valid


def test_terminal_frontier_rejects_orphan_later_attempt_outcome_and_owner() -> None:
    terminal_turn = _turn(0, terminal=True)
    terminal_outcome = _outcome(terminal_turn, 0)
    terminal_outcome["result_payload"]["terminal"].update(
        done=True, run_complete=True
    )
    terminal_outcome["result_digest"] = _digest(terminal_outcome["result_payload"])

    later_turn = _turn(1)
    assert not _evaluate(
        [_attempt(0), _attempt(1)], [terminal_turn], outcomes=[terminal_outcome]
    ).valid
    assert not _evaluate(
        [_attempt(0)],
        [terminal_turn],
        outcomes=[terminal_outcome, _outcome(later_turn, 0)],
    ).valid
    owners = [
        {"transition_index": 0, "session_id": "session-a", "game_id": "game-a"},
        {"transition_index": 1, "session_id": "session-a", "game_id": "game-a"},
    ]
    assert not _evaluate(
        [_attempt(0)], [terminal_turn], outcomes=[terminal_outcome], owners=owners
    ).valid
    ghost_item = _item()
    ghost_update = _update(0, [], used=["rule-1"])
    ghost_receipt = _receipt(
        ghost_item,
        ghost_update,
        turn_id=1,
        typed_state_revision=0,
        issued_sequence=103,
    )
    assert not _evaluate(
        [_attempt(0)],
        [terminal_turn],
        receipts=[ghost_receipt],
        outcomes=[terminal_outcome],
    ).valid


def test_reset_and_level_completion_require_exactly_one_matching_clear_event() -> None:
    reset_turn = _turn(0, actions=[_action("RESET")])
    assert not _evaluate([_attempt(0)], [reset_turn]).valid
    clear_reset = {
        "event": "clear_level",
        "reason": "reset",
        "base_revision": 0,
        "new_revision": 1,
        "applied_sequence": 93,
        "authority_event_id": None,
    }
    reset_turn["lifecycle_events"] = [clear_reset]
    assert _evaluate([_attempt(0)], [reset_turn]).valid

    completed_turn = _turn(0)
    completed_outcome = _outcome(completed_turn, 0)
    completed_outcome["result_payload"]["level_completed"] = True
    completed_outcome["result_digest"] = _digest(completed_outcome["result_payload"])
    clear_level = {
        "event": "clear_level",
        "reason": "level_transition",
        "base_revision": 0,
        "new_revision": 1,
        "applied_sequence": 93,
        "authority_event_id": None,
    }
    completed_turn["lifecycle_events"] = [clear_level]
    assert _evaluate([_attempt(0)], [completed_turn], outcomes=[completed_outcome]).valid
    completed_turn["lifecycle_events"] = []
    assert not _evaluate([_attempt(0)], [completed_turn], outcomes=[completed_outcome]).valid


def test_authenticated_engine_auto_reset_can_clear_between_analyzer_turns() -> None:
    bootstrap = _turn(0)
    first_turn = _turn(1, update=_update(0, [_add(_item(scope="level"))]))
    engine_event = _engine_auto_reset(first_turn)
    first_turn["lifecycle_events"] = [
        {
            "event": "clear_level",
            "reason": "engine_auto_reset",
            "base_revision": 1,
            "new_revision": 2,
            "applied_sequence": engine_event["issued_sequence"],
            "authority_event_id": engine_event["event_id"],
        }
    ]
    second_turn = _turn(2, update=_update(2, []))
    assert _evaluate(
        [_attempt(0), _attempt(1), _attempt(2)],
        [bootstrap, first_turn, second_turn],
        engine_events=[engine_event],
    ).valid

    assert not _evaluate(
        [_attempt(0), _attempt(1)], [bootstrap, first_turn], engine_events=[]
    ).valid
    forged = copy.deepcopy(engine_event)
    forged["session_id"] = "other"
    assert not _evaluate(
        [_attempt(0), _attempt(1)],
        [bootstrap, first_turn],
        engine_events=[forged],
    ).valid


def test_signed_action_outcome_payload_is_exact_and_one_transition_cannot_back_two_actions() -> None:
    turn = _turn(0, actions=[_action("UP"), _action("LEFT")])
    outcomes = [_outcome(turn, 0), _outcome(turn, 1)]
    outcomes[1]["result_payload"]["transition_index"] = 0
    outcomes[1]["result_digest"] = _digest(outcomes[1]["result_payload"])
    assert not _evaluate([_attempt(0)], [turn], outcomes=outcomes).valid

    malformed = _outcome(_turn(0), 0)
    malformed["result_payload"]["level_completed"] = 1
    malformed["result_digest"] = _digest(malformed["result_payload"])
    assert not _evaluate([_attempt(0)], [_turn(0)], outcomes=[malformed]).valid

    assert not _evaluate([_attempt(0)], [_turn(0)], outcomes=[]).valid


def test_action7_planned_prefix_and_authenticated_outcome_roundtrip() -> None:
    action = _action("ACTION7")
    turn = _turn(
        0,
        update=_update(0, [], planned=[action]),
        actions=[action],
    )
    assert _evaluate([_attempt(0)], [turn]).valid


@pytest.mark.parametrize(
    "action",
    [
        {"action": "ACTION8"},
        {"action": "ACTION7", "value": 1},
    ],
    ids=["unknown-action8", "nonempty-action7"],
)
def test_unknown_or_nonempty_action7_payload_is_rejected(
    action: dict[str, object],
) -> None:
    turn = _turn(
        0,
        update=_update(0, [], planned=[action]),
        actions=[action],
    )
    assert not _evaluate([_attempt(0)], [turn]).valid


def test_reset_or_completion_must_be_final_and_cleanup_immediately_follows() -> None:
    reset_then_up = _turn(0, actions=[_action("RESET"), _action("UP")])
    reset_outcomes = [_outcome(reset_then_up, 0), _outcome(reset_then_up, 1)]
    reset_then_up["lifecycle_events"] = [
        {
            "event": "clear_level",
            "reason": "reset",
            "base_revision": 0,
            "new_revision": 1,
            "applied_sequence": reset_outcomes[0]["issued_sequence"] + 1,
            "authority_event_id": None,
        }
    ]
    assert not _evaluate([_attempt(0)], [reset_then_up], outcomes=reset_outcomes).valid

    completed_then_left = _turn(0, actions=[_action("UP"), _action("LEFT")])
    completed_outcomes = [_outcome(completed_then_left, 0), _outcome(completed_then_left, 1)]
    completed_outcomes[0]["result_payload"]["level_completed"] = True
    completed_outcomes[0]["result_digest"] = _digest(completed_outcomes[0]["result_payload"])
    completed_then_left["lifecycle_events"] = [
        {
            "event": "clear_level",
            "reason": "level_transition",
            "base_revision": 0,
            "new_revision": 1,
            "applied_sequence": completed_outcomes[0]["issued_sequence"] + 1,
            "authority_event_id": None,
        }
    ]
    assert not _evaluate([_attempt(0)], [completed_then_left], outcomes=completed_outcomes).valid

    reset_only = _turn(0, actions=[_action("RESET")])
    reset_only_outcome = _outcome(reset_only, 0)
    reset_only["lifecycle_events"] = [
        {
            "event": "clear_level",
            "reason": "reset",
            "base_revision": 0,
            "new_revision": 1,
            "applied_sequence": reset_only_outcome["issued_sequence"] + 2,
            "authority_event_id": None,
        }
    ]
    assert not _evaluate([_attempt(0)], [reset_only], outcomes=[reset_only_outcome]).valid


def test_authenticated_artifacts_and_owner_records_survive_json_roundtrip() -> None:
    attempts = [_attempt(0)]
    turns = [_turn(0, observed=0)]
    outcomes = [_outcome(turns[0], 0)]
    owners = _owner()
    registry = _registry([], outcomes)
    report = evaluate_adoption(
        json.loads(json.dumps(attempts)),
        json.loads(json.dumps(turns)),
        json.loads(json.dumps(registry)),
        json.loads(json.dumps(owners)),
        json.loads(json.dumps(attempts)),
        _TEST_VERIFIER_KEY,
    )
    assert report.valid


def test_observed_transition_never_regresses_even_on_update_free_turns() -> None:
    report = _evaluate(
        [_attempt(0), _attempt(1)],
        [_turn(0, observed=2), _turn(1, observed=1)],
    )
    assert not report.valid


def test_zero_cell_newcombe_is_finite_and_sensitivity_is_actual_perturbation() -> None:
    attempts = [_attempt(i) for i in range(100)]
    turns = [_turn(i) for i in range(100)]
    report = _evaluate(attempts, turns)
    comparison = report.missing_response_comparison
    assert math.isfinite(comparison.one_sided_upper)
    assert comparison.candidate_missing == 0
    assert comparison.sensitivity_candidate_missing == 1
    assert comparison.sensitivity_candidate_total == 100
    assert comparison.sensitivity_one_sided_upper > comparison.one_sided_upper
    perturbed_attempts = [_attempt(0, status="missing_tool_call")] + [_attempt(i) for i in range(1, 100)]
    perturbed_turns = [_turn(0, accepted_attempt=None, actions=[])] + turns[1:]
    perturbed = _evaluate(perturbed_attempts, perturbed_turns, control=attempts).missing_response_comparison
    assert comparison.sensitivity_one_sided_upper == perturbed.one_sided_upper


def test_preregistered_one_percent_margin_is_gate_and_zero_margin_is_report_only() -> None:
    attempts = [_attempt(i) for i in range(300)]
    turns = [_turn(i) for i in range(300)]
    report = _evaluate(attempts, turns)
    comparison = report.missing_response_comparison
    assert comparison.one_sided_upper <= 0.01
    assert comparison.noninferior
    assert not comparison.zero_margin_noninferior
    assert report.gates["missing_response_noninferiority"]
    assert not comparison.plus_one_per_100_sensitivity


def test_missing_rate_uses_raw_completions_not_turns_or_request_errors() -> None:
    candidate = [_attempt(0, status="missing_tool_call"), _attempt(1, status="request_error")]
    turns = [_turn(0, accepted_attempt=None, actions=[]), _turn(1, accepted_attempt=None, actions=[])]
    control = [_attempt(0), _attempt(1)]
    report = _evaluate(candidate, turns, control=control)
    comparison = report.missing_response_comparison
    assert comparison.candidate_missing == 1
    assert comparison.candidate_total == 1
    assert report.counters["request_errors"] == 1


@pytest.mark.parametrize(
    "mutation",
    [
        lambda a, t: a.update(extra=1),
        lambda a, t: a.update(attempt_index=True),
        lambda a, t: a.update(response_sequence=math.nan),
        lambda a, t: a.update(raw_response_present=False),
        lambda a, t: a.update(attempt_kind="invented"),
        lambda a, t: t.update(extra=1),
        lambda a, t: t.update(turn_id=False),
        lambda a, t: t.update(first_action_sequence=True),
        lambda a, t: t.update(action_attempt_index=True),
        lambda a, t: t["accepted_update"].update(schema_version=True),
        lambda a, t: t["accepted_update"]["operations"][0]["item"].update(extra=1),
    ],
)
def test_exact_schemas_fail_closed(mutation) -> None:
    attempt = _attempt(0)
    turn = _turn(0, update=_update(0, [_add(_item())]))
    mutation(attempt, turn)
    report = _evaluate([attempt], [turn])
    assert not report.valid
    assert report.validation_errors


def test_attempt_indices_must_be_contiguous_and_request_order_authoritative() -> None:
    turns = [_turn(0, accepted_attempt=1)]
    assert not _evaluate([_attempt(0, 1)], turns).valid
    assert not _evaluate([_attempt(0, 0, request_sequence=5), _attempt(0, 1, request_sequence=4)], turns).valid


@pytest.mark.parametrize("mutation", ["gap", "duplicate", "reorder"])
def test_cross_turn_action_transition_frontier_rejects_gap_duplicate_and_reorder(
    mutation: str,
) -> None:
    if mutation == "reorder":
        turns = [_turn(0, actions=[_action("UP"), _action("LEFT")])]
        attempts = [_attempt(0)]
        outcomes = [_outcome(turns[0], 0), _outcome(turns[0], 1)]
        transitions = [1, 0]
    else:
        turns = [_turn(0), _turn(1)]
        attempts = [_attempt(0), _attempt(1)]
        outcomes = [_outcome(turns[0], 0), _outcome(turns[1], 0)]
        transitions = [0, 2 if mutation == "gap" else 0]
    for outcome, transition in zip(outcomes, transitions):
        outcome["result_payload"]["transition_index"] = transition
        outcome["result_digest"] = _digest(outcome["result_payload"])
    assert not _evaluate(attempts, turns, outcomes=outcomes).valid


def test_actionless_turn_and_engine_auto_reset_do_not_advance_action_frontier() -> None:
    first = _turn(0)
    event = _engine_auto_reset(first)
    first["lifecycle_events"] = [
        {
            "event": "clear_level",
            "reason": "engine_auto_reset",
            "base_revision": 0,
            "new_revision": 1,
            "applied_sequence": event["issued_sequence"],
            "authority_event_id": event["event_id"],
        }
    ]
    actionless = _turn(1, accepted_attempt=0, actions=[])
    final = _turn(2)
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2)],
        [first, actionless, final],
        engine_events=[event],
    )
    assert report.valid

    mismatched = copy.deepcopy([first, actionless, final])
    mismatched[1].pop("_auto_observed")
    mismatched[1]["observed_through_transition"] = 1
    assert not _evaluate(
        [_attempt(0), _attempt(1), _attempt(2)],
        mismatched,
        engine_events=[event],
    ).valid


def test_actionless_bootstrap_turn_cannot_cite_future_transition_zero() -> None:
    future_owner = [
        {
            "transition_index": 0,
            "session_id": "session-a",
            "game_id": "game-a",
        }
    ]
    turn = _turn(
        0,
        actions=[],
        update=_update(0, [_add(_item(evidence=[0]))]),
    )
    assert not _evaluate([_attempt(0)], [turn], owners=future_owner).valid


def test_bootstrap_update_cannot_cite_its_own_later_action_transition_zero() -> None:
    turn = _turn(0, update=_update(0, [_add(_item(evidence=[0]))]))
    assert not _evaluate([_attempt(0)], [turn]).valid


def test_randomized_bootstrap_future_owner_is_never_available_to_update() -> None:
    rng = random.Random(20260819)
    for case in range(80):
        session = f"future-session-{case}"
        game = f"future-game-{rng.randrange(7)}"
        action_count = rng.randrange(4)
        actions = [
            _action(rng.choice(("UP", "DOWN", "LEFT", "RIGHT")))
            for _ in range(action_count)
        ]
        item = _item(
            item_id=f"future-rule-{case}",
            evidence=[0],
            kind=rng.choice(("confirmed_rule", "recent_effect", "level_geometry")),
        )
        turn = _turn(
            0,
            session=session,
            game=game,
            actions=actions,
            update=_update(0, [_add(item)]),
        )
        owners = [
            {"transition_index": 0, "session_id": session, "game_id": game}
        ]
        assert not _evaluate(
            [_attempt(0, session=session, game=game)],
            [turn],
            owners=owners,
        ).valid, case


def test_randomized_cross_turn_transition_frontier_is_exact() -> None:
    rng = random.Random(20260818)
    for case in range(40):
        turns = []
        attempts = []
        outcomes = []
        transition = 0
        for turn_id in range(12):
            action_count = rng.randrange(3)
            actions = [_action("UP" if index % 2 == 0 else "LEFT") for index in range(action_count)]
            turn = _turn(turn_id, actions=actions)
            turns.append(turn)
            attempts.append(_attempt(turn_id))
            for action_index in range(action_count):
                outcome = _outcome(turn, action_index)
                outcome["result_payload"]["transition_index"] = transition
                outcome["result_digest"] = _digest(outcome["result_payload"])
                outcomes.append(outcome)
                transition += 1
        assert _evaluate(attempts, turns, outcomes=outcomes).valid, case
        if outcomes:
            mutated = copy.deepcopy(outcomes)
            position = rng.randrange(len(mutated))
            mutated[position]["result_payload"]["transition_index"] += 1
            mutated[position]["result_digest"] = _digest(mutated[position]["result_payload"])
            assert not _evaluate(attempts, turns, outcomes=mutated).valid


def test_control_attempt_sessions_are_also_bound_to_one_game() -> None:
    control = [_attempt(0, session="control", game="a"), _attempt(1, session="control", game="b")]
    assert not _evaluate([_attempt(0)], [_turn(0)], control=control).valid


def test_malformed_recursive_trees_and_cycles_never_raise() -> None:
    rng = random.Random(20260817)
    values: list[object] = [None, True, -1, 0, math.nan, math.inf, "", object()]
    for _ in range(1_500):
        constructor = list if rng.randrange(2) else dict
        if constructor is list:
            values.append([rng.choice(values) for _ in range(rng.randrange(4))])
        else:
            values.append({str(i): rng.choice(values) for i in range(rng.randrange(4))})
    for value in values:
        assert not evaluate_adoption(value, [], _registry([]), [], [], _TEST_VERIFIER_KEY).valid
    cycle: list[object] = []
    cycle.append(cycle)
    assert not evaluate_adoption(cycle, [], _registry([]), [], [], _TEST_VERIFIER_KEY).valid


def test_inputs_are_not_mutated() -> None:
    attempts = [_attempt(0)]
    turns = [_turn(0)]
    before = copy.deepcopy((attempts, turns))
    _evaluate(attempts, turns)
    assert (attempts, turns) == before


def test_legacy_evaluate_adoption_golden_output_is_frozen() -> None:
    report = _evaluate([_attempt(0)], [_turn(0)])
    assert report.valid is True
    assert report.validation_errors == ()
    assert (
        report.attempt_count,
        report.finalized_turn_count,
        report.eligible_turns,
        report.useful_turns,
        report.overall_rate,
    ) == (1, 1, 1, 0, 0.0)
    assert dict(report.per_game_rates) == {"game-a": 0.0}
    assert report.direct_useful_turn_ids == ()
    assert report.retrospective_useful_turn_ids == ()
    assert dict(report.counters) == {
        "raw_responses": 1,
        "missing_tool_calls": 0,
        "malformed_args": 0,
        "invalid_python": 0,
        "unknown_tools": 0,
        "markup_recoveries": 0,
        "invalid_markup_calls": 0,
        "schema_rejections": 0,
        "request_errors": 0,
        "context_retries": 0,
        "actionless_turns": 0,
    }
    assert dict(report.control_counters) == dict(report.counters)
    assert report.malformed_calls == report.control_malformed_calls == 0
    assert dict(report.gates) == {
        "overall_usefulness": False,
        "per_game_usefulness": True,
        "early_usefulness": True,
        "candidate_malformed": True,
        "missing_response_noninferiority": False,
    }
    assert report.passed is False


def test_legacy_validation_error_precedence_is_frozen() -> None:
    report = evaluate_adoption(
        [{"bad": True}],
        [],
        {"bad": True},
        [],
        [],
        b"short",
    )
    assert report.validation_errors == (
        "attempt_events[0] does not match its exact schema",
    )


def test_legacy_rich_causal_projection_golden_is_frozen() -> None:
    item = _item()
    create = _update(0, [_add(item)])
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)],
        [
            _turn(0),
            _turn(1, update=create),
            _turn(
                2,
                accepted_attempt=0,
                action_attempt=1,
                update=reuse,
                receipt_ids=["receipt-1"],
            ),
        ],
        [receipt],
    )
    assert report.valid
    assert (
        report.attempt_count,
        report.finalized_turn_count,
        report.eligible_turns,
        report.useful_turns,
        report.overall_rate,
    ) == (4, 3, 3, 2, 2 / 3)
    assert dict(report.per_game_rates) == {"game-a": 2 / 3}
    assert report.direct_useful_turn_ids == ("session-a:2",)
    assert report.retrospective_useful_turn_ids == ("session-a:1",)
    assert dict(report.gates) == {
        "overall_usefulness": False,
        "per_game_usefulness": True,
        "early_usefulness": True,
        "candidate_malformed": True,
        "missing_response_noninferiority": False,
    }
    assert report.passed is False


def test_candidate_evaluator_has_no_control_and_never_compares(monkeypatch) -> None:
    assert tuple(inspect.signature(adoption.evaluate_candidate_adoption).parameters) == (
        "attempt_events",
        "finalized_turn_events",
        "issued_receipt_registry",
        "evidence_owners",
        "registry_verifier",
    )
    monkeypatch.setattr(
        adoption,
        "_compare",
        lambda *_args, **_kwargs: pytest.fail("candidate-local evaluation compared control"),
    )
    report, verifier = _evaluate_candidate([_attempt(0)], [_turn(0)])
    assert report.valid
    assert verifier.calls == 1
    assert not hasattr(report, "passed")
    assert not hasattr(report, "control_counters")
    assert not hasattr(report, "missing_response_comparison")
    assert not hasattr(report, "overall_rate")


def test_candidate_evaluator_rejects_raw_key_and_is_total() -> None:
    report, _ = _evaluate_candidate(
        [_attempt(0)],
        [_turn(0)],
        verifier=_TEST_VERIFIER_KEY,
    )
    assert not report.valid
    assert report.validation_errors == ("candidate registry verification unavailable",)

    sentinel = "verifier-secret-sentinel"
    for failure in (
        RuntimeError(sentinel),
        adoption._InvalidEvidence(sentinel),
        KeyboardInterrupt(sentinel),
        SystemExit(sentinel),
    ):
        explosive = type(
            "ExplosiveVerifier",
            (),
            {"verify_registry": lambda self, registry, error=failure: (_ for _ in ()).throw(error)},
        )()
        report, _ = _evaluate_candidate([_attempt(0)], [_turn(0)], verifier=explosive)
        assert not report.valid
        assert report.validation_errors == (
            "candidate registry verification unavailable",
        )
        assert sentinel not in repr(report)


@pytest.mark.parametrize(
    "digest",
    [
        None,
        "0" * 63,
        "A" * 64,
        str.__new__(type("DigestSubclass", (str,), {}), "0" * 64),
    ],
    ids=["none", "short", "uppercase", "str-subclass"],
)
def test_candidate_verifier_requires_exact_builtin_session_seal_digest(digest) -> None:
    report, verifier = _evaluate_candidate(
        [_attempt(0)],
        [_turn(0)],
        verifier=_RegistryVerifier(session_seal_sha256=digest),
    )
    assert verifier.calls == 1
    assert not report.valid
    assert report.validation_errors == (
        "candidate registry verification unavailable",
    )


def test_candidate_outer_registry_is_prevalidated_before_capability() -> None:
    class MustNotRun:
        calls = 0

        def verify_registry(self, registry):
            self.calls += 1
            raise AssertionError("capability reached malformed outer registry")

    malformed = _registry([])
    malformed["extra"] = True
    authority = MustNotRun()
    turn = _turn(0)
    turn.pop("_auto_observed")
    report = adoption.evaluate_candidate_adoption(
        [_attempt(0)], [turn], malformed, _owner(), authority
    )
    assert not report.valid
    assert authority.calls == 0
    assert report.validation_errors == (
        "issued_receipt_registry does not match its exact schema",
    )


@pytest.mark.parametrize("second_game", [False, True], ids=["second-session", "second-game"])
def test_candidate_evaluator_requires_exactly_one_session_and_game(second_game: bool) -> None:
    attempts = [
        _attempt(0),
        _attempt(0, session="session-b", game="game-b" if second_game else "game-a"),
    ]
    turns = [
        _turn(0),
        _turn(0, session="session-b", game="game-b" if second_game else "game-a"),
    ]
    report, verifier = _evaluate_candidate(attempts, turns)
    assert not report.valid
    assert verifier.calls == 1
    assert report.validation_errors == (
        "candidate projection requires exactly one session and one game",
    )


def test_candidate_report_is_integer_authoritative_and_candidate_local() -> None:
    report, _ = _evaluate_candidate([_attempt(0)], [_turn(0)])
    assert report.valid
    assert report.session_id == "session-a"
    assert report.game_id == "game-a"
    assert report.session_seal_sha256 == _SESSION_SEAL_SHA256
    assert report.attempt_count == 1
    assert report.finalized_turn_count == 1
    assert report.eligible_turns == 1
    assert report.useful_turns == 0
    assert report.eligible_turn_ids == ("session-a:0",)
    assert report.eligible_completion_order == ((95, "session-a:0"),)
    assert report.useful_turn_ids == ()
    assert dict(report.local_gates) == {
        "overall_usefulness": False,
        "per_game_usefulness": True,
        "early_usefulness": True,
    }
    assert all(type(value) is int for value in report.counters.values())
    assert all(type(value) is bool for value in report.local_gates.values())


def test_candidate_registry_is_authenticated_and_consumed_exactly_once() -> None:
    item = _item()
    reuse = _update(1, [], used=["rule-1"])
    unused = _receipt(item, reuse, turn_id=2, issued_sequence=203)
    report, verifier = _evaluate_candidate(
        [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)],
        [
            _turn(0),
            _turn(1, update=_update(0, [_add(item)])),
            _turn(2, accepted_attempt=1, update=reuse),
        ],
        receipts=[unused],
    )
    assert verifier.calls == 1
    assert not report.valid
    assert report.validation_errors == (
        "issued receipt registry is not consumed exactly once",
    )


def _candidate_report(
    session_id: str,
    game_id: str,
    *,
    eligible: int,
    useful_ids: tuple[str, ...],
    malformed: int = 0,
    completion_start: int | None = None,
):
    counters = {
        "raw_responses": eligible,
        "missing_tool_calls": 0,
        "malformed_args": malformed,
        "invalid_python": 0,
        "unknown_tools": 0,
        "markup_recoveries": 0,
        "invalid_markup_calls": 0,
        "schema_rejections": 0,
        "request_errors": 0,
        "context_retries": 0,
        "actionless_turns": 0,
    }
    eligible_ids = tuple(f"{session_id}:{index}" for index in range(eligible))
    if completion_start is None:
        completion_start = int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16) * 100
    useful = len(useful_ids)
    return adoption.CandidateAdoptionReport(
        valid=True,
        validation_errors=(),
        session_id=session_id,
        game_id=game_id,
        session_seal_sha256=hashlib.sha256(
            f"{session_id}:{game_id}".encode()
        ).hexdigest(),
        attempt_count=eligible,
        finalized_turn_count=eligible,
        eligible_turns=eligible,
        useful_turns=useful,
        eligible_turn_ids=eligible_ids,
        eligible_completion_order=tuple(
            (completion_start + index, turn_id)
            for index, turn_id in enumerate(eligible_ids)
        ),
        direct_useful_turn_ids=useful_ids,
        retrospective_useful_turn_ids=(),
        useful_turn_ids=useful_ids,
        counters=counters,
        local_gates={
            "overall_usefulness": eligible > 0 and 5 * useful >= 4 * eligible,
            "per_game_usefulness": eligible < 10 or 10 * useful >= 7 * eligible,
            "early_usefulness": eligible < 3 or bool(set(eligible_ids[:3]) & set(useful_ids)),
        },
    )


def test_candidate_aggregation_uses_exact_weighted_integer_counts_and_overlap_once() -> None:
    first = _candidate_report("session-z", "game-a", eligible=1, useful_ids=("session-z:0",))
    second = _candidate_report("session-a", "game-a", eligible=9, useful_ids=())
    overlapping = adoption.CandidateAdoptionReport(
        **{
            **asdict(_candidate_report("session-b", "game-b", eligible=1, useful_ids=("session-b:0",))),
            "direct_useful_turn_ids": ("session-b:0",),
            "retrospective_useful_turn_ids": ("session-b:0",),
            "useful_turn_ids": ("session-b:0",),
        }
    )
    projection = adoption.aggregate_candidate_reports([first, second, overlapping])
    assert projection["totals"] == {
        "attempts": 11,
        "finalized_turns": 11,
        "eligible_turns": 11,
        "useful_turns": 2,
        "counters": {
            "raw_responses": 11,
            "missing_tool_calls": 0,
            "malformed_args": 0,
            "invalid_python": 0,
            "unknown_tools": 0,
            "markup_recoveries": 0,
            "invalid_markup_calls": 0,
            "schema_rejections": 0,
            "request_errors": 0,
            "context_retries": 0,
            "actionless_turns": 0,
        },
    }
    assert projection["games"][0]["game_id"] == "game-a"
    assert projection["games"][0]["eligible_turns"] == 10
    assert projection["games"][0]["useful_turns"] == 1
    assert projection["games"][0]["local_gates"]["per_game_usefulness"] is False
    assert projection["local_gates"]["overall_usefulness"] is False
    assert projection["useful_turn_ids"]["union"] == ["session-b:0", "session-z:0"]


def test_candidate_projection_has_exact_json_schema_order_and_builtin_types() -> None:
    reports = [
        _candidate_report("session-z", "game-b", eligible=1, useful_ids=("session-z:0",)),
        _candidate_report("session-a", "game-a", eligible=1, useful_ids=()),
    ]
    projection = adoption.aggregate_candidate_reports(reversed(reports))
    assert set(projection) == {
        "schema_version",
        "projection_type",
        "sessions",
        "games",
        "totals",
        "useful_turn_ids",
        "local_gates",
    }
    assert projection["projection_type"] == "candidate_local"
    assert [(item["game_id"], item["session_id"]) for item in projection["sessions"]] == [
        ("game-a", "session-a"),
        ("game-b", "session-z"),
    ]
    assert [item["game_id"] for item in projection["games"]] == ["game-a", "game-b"]
    assert all(
        set(item) == {"session_id", "game_id", "session_seal_sha256"}
        for item in projection["sessions"]
    )
    assert all(
        set(item) == {"game_id", "eligible_turns", "useful_turns", "local_gates"}
        for item in projection["games"]
    )
    assert set(projection["totals"]) == {
        "attempts",
        "finalized_turns",
        "eligible_turns",
        "useful_turns",
        "counters",
    }
    assert set(projection["useful_turn_ids"]) == {
        "direct",
        "retrospective",
        "union",
    }
    assert set(projection["local_gates"]) == {
        "overall_usefulness",
        "per_game_usefulness",
        "early_usefulness",
    }
    encoded = json.dumps(
        projection,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    assert json.loads(encoded) == projection
    assert all(
        forbidden not in encoded
        for forbidden in (
            '"passed"',
            '"control',
            '"noninferiority',
            '"overall_rate"',
            '"candidate_malformed"',
        )
    )

    def assert_exact_json(value: object) -> None:
        assert type(value) in (type(None), bool, int, str, list, dict)
        assert type(value) is not float
        if type(value) is list:
            for item in value:
                assert_exact_json(item)
        elif type(value) is dict:
            assert all(type(key) is str for key in value)
            for item in value.values():
                assert_exact_json(item)

    assert_exact_json(projection)


def test_candidate_projection_literal_schema_and_permutation_canonical_bytes() -> None:
    report = _candidate_report(
        "session-a", "game-a", eligible=1, useful_ids=(), completion_start=7
    )
    expected = {
        "schema_version": 1,
        "projection_type": "candidate_local",
        "sessions": [
            {
                "session_id": "session-a",
                "game_id": "game-a",
                "session_seal_sha256": hashlib.sha256(
                    b"session-a:game-a"
                ).hexdigest(),
            }
        ],
        "games": [
            {
                "game_id": "game-a",
                "eligible_turns": 1,
                "useful_turns": 0,
                "local_gates": {
                    "per_game_usefulness": True,
                    "early_usefulness": True,
                },
            }
        ],
        "totals": {
            "attempts": 1,
            "finalized_turns": 1,
            "eligible_turns": 1,
            "useful_turns": 0,
            "counters": {
                "raw_responses": 1,
                "missing_tool_calls": 0,
                "malformed_args": 0,
                "invalid_python": 0,
                "unknown_tools": 0,
                "markup_recoveries": 0,
                "invalid_markup_calls": 0,
                "schema_rejections": 0,
                "request_errors": 0,
                "context_retries": 0,
                "actionless_turns": 0,
            },
        },
        "useful_turn_ids": {"direct": [], "retrospective": [], "union": []},
        "local_gates": {
            "overall_usefulness": False,
            "per_game_usefulness": True,
            "early_usefulness": True,
        },
    }
    assert adoption.aggregate_candidate_reports([report]) == expected

    other = _candidate_report(
        "session-b", "game-b", eligible=1, useful_ids=(), completion_start=8
    )
    projections = [
        adoption.aggregate_candidate_reports(order)
        for order in ([report, other], [other, report])
    ]
    canonical = [
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
        for value in projections
    ]
    assert projections[0] == projections[1]
    assert canonical[0] == canonical[1]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda report: replace(report, attempt_count=0),
        lambda report: replace(report, finalized_turn_count=2),
        lambda report: replace(report, eligible_turns=0),
        lambda report: replace(report, useful_turns=2),
        lambda report: replace(
            report,
            counters={**dict(report.counters), "raw_responses": 0},
        ),
        lambda report: replace(
            report,
            counters={**dict(report.counters), "request_errors": True},
        ),
        lambda report: replace(
            report,
            counters={**dict(report.counters), "missing_tool_calls": 2},
        ),
        lambda report: replace(
            report,
            counters={
                **dict(report.counters),
                "markup_recoveries": 1,
                "invalid_markup_calls": 1,
            },
        ),
        lambda report: replace(
            report,
            counters={**dict(report.counters), "context_retries": 2},
        ),
        lambda report: replace(report, attempt_count=adoption.MAX_EVENTS + 1),
        lambda report: replace(
            report,
            eligible_turn_ids=(
                str.__new__(type("TurnIdSubclass", (str,), {}), "session-a:0"),
            ),
        ),
        lambda report: replace(
            report,
            eligible_completion_order=((7, "session-a:wrong"),),
        ),
        lambda report: replace(
            report,
            eligible_completion_order=((True, "session-a:0"),),
        ),
        lambda report: replace(report, session_seal_sha256="A" * 64),
        lambda report: replace(
            report,
            session_seal_sha256=str.__new__(
                type("SealSubclass", (str,), {}), "0" * 64
            ),
        ),
    ],
    ids=[
        "attempt-vs-counter",
        "finalized-over-attempt",
        "eligible-vs-actionless",
        "useful-over-eligible",
        "raw-response-accounting",
        "bool-counter",
        "outcome-statuses-over-raw",
        "markup-statuses-over-raw",
        "context-retries-over-attempts",
        "event-bound",
        "str-subclass-id",
        "completion-id-mismatch",
        "bool-completion-sequence",
        "uppercase-seal-digest",
        "str-subclass-seal-digest",
    ],
)
def test_candidate_aggregate_rejects_cross_field_inconsistency(mutation) -> None:
    report = _candidate_report(
        "session-a", "game-a", eligible=1, useful_ids=(), completion_start=7
    )
    with pytest.raises(ValueError):
        adoption.aggregate_candidate_reports([mutation(report)])


def test_candidate_aggregation_rejects_one_session_bound_to_two_games() -> None:
    reports = [
        _candidate_report("session-a", "game-a", eligible=1, useful_ids=()),
        _candidate_report("session-a", "game-b", eligible=1, useful_ids=()),
    ]
    with pytest.raises(ValueError, match="repeat a session"):
        adoption.aggregate_candidate_reports(reports)


def test_candidate_early_gate_uses_turn_order_while_serializing_ids_lexically() -> None:
    report = _candidate_report(
        "session-a", "game-a", eligible=11, useful_ids=("session-a:2",)
    )
    report = adoption.CandidateAdoptionReport(
        **{
            **asdict(report),
            "eligible_turn_ids": tuple(sorted(report.eligible_turn_ids)),
            "eligible_completion_order": tuple(
                sorted(report.eligible_completion_order)
            ),
            "local_gates": {
                **dict(report.local_gates),
                "early_usefulness": True,
            },
        }
    )
    projection = adoption.aggregate_candidate_reports([report])
    assert projection["games"][0]["local_gates"]["early_usefulness"] is True


def test_candidate_early_gate_is_recomputed_per_game_not_averaged_per_session() -> None:
    early = _candidate_report(
        "session-a",
        "game-a",
        eligible=3,
        useful_ids=("session-a:0",),
        completion_start=100,
    )
    late = _candidate_report(
        "session-z", "game-a", eligible=3, useful_ids=(), completion_start=200
    )
    projection = adoption.aggregate_candidate_reports([late, early])
    assert projection["games"][0]["local_gates"]["early_usefulness"] is True
    assert projection["local_gates"]["early_usefulness"] is True


def test_candidate_early_gate_uses_authenticated_completion_not_lexical_session_order() -> None:
    lexical_first_but_late = _candidate_report(
        "session-a", "game-a", eligible=3, useful_ids=(), completion_start=200
    )
    lexical_last_but_early = _candidate_report(
        "session-z",
        "game-a",
        eligible=3,
        useful_ids=("session-z:0",),
        completion_start=100,
    )
    projection = adoption.aggregate_candidate_reports(
        [lexical_first_but_late, lexical_last_but_early]
    )
    assert projection["games"][0]["local_gates"]["early_usefulness"] is True


def test_candidate_aggregation_rejects_duplicate_global_completion_sequence() -> None:
    reports = [
        _candidate_report(
            "session-a", "game-a", eligible=1, useful_ids=(), completion_start=7
        ),
        _candidate_report(
            "session-b", "game-b", eligible=1, useful_ids=(), completion_start=7
        ),
    ]
    with pytest.raises(ValueError, match="completion sequences"):
        adoption.aggregate_candidate_reports(reports)


def test_candidate_aggregation_rejects_misordered_or_duplicate_report_completion_order() -> None:
    report = _candidate_report(
        "session-a", "game-a", eligible=2, useful_ids=(), completion_start=7
    )
    for order in (
        tuple(reversed(report.eligible_completion_order)),
        ((7, "session-a:0"), (7, "session-a:1")),
    ):
        with pytest.raises(ValueError, match="completion order"):
            adoption.aggregate_candidate_reports(
                [replace(report, eligible_completion_order=order)]
            )


def test_candidate_aggregation_rejects_one_seal_digest_claimed_by_two_sessions() -> None:
    first = _candidate_report(
        "session-a", "game-a", eligible=1, useful_ids=(), completion_start=7
    )
    second = _candidate_report(
        "session-b", "game-b", eligible=1, useful_ids=(), completion_start=8
    )
    with pytest.raises(ValueError, match="seal digest"):
        adoption.aggregate_candidate_reports(
            [second, replace(first, session_seal_sha256=second.session_seal_sha256)]
        )


def test_candidate_evaluator_adapter_exposes_both_injected_operations() -> None:
    adapter = adoption.CandidateAdoptionEvaluator()
    assert adapter.evaluate_candidate_adoption is adoption.evaluate_candidate_adoption
    assert adapter.aggregate_candidate_reports is adoption.aggregate_candidate_reports
