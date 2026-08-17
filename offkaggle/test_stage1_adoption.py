"""Adversarial tests for Stage 1 adoption and request-attempt reliability."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random

import pytest

from offkaggle.stage1_adoption import evaluate_adoption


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
) -> dict[str, object]:
    return {
        "item_id": item_id,
        "item_kind": "confirmed_rule",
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
    observed: int = 0,
    update: dict[str, object] | None = None,
    receipt_ids: list[str] | None = None,
    actions: list[dict[str, object]] | None = None,
    terminal: bool = False,
    finalization_sequence: int | None = None,
    first_action_sequence: int | None = None,
    lifecycle: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    finalize = turn_id * 100 + 90 if finalization_sequence is None else finalization_sequence
    executed = [_action()] if actions is None else actions
    first_action = (finalize + 1 if executed else None) if first_action_sequence is None else first_action_sequence
    return {
        "schema_version": 1,
        "event_type": "finalized_turn",
        "session_id": session,
        "game_id": game,
        "turn_id": turn_id,
        "terminal": terminal,
        "accepted_attempt_index": accepted_attempt,
        "observed_through_transition": observed,
        "accepted_update": update,
        "receipt_ids": [] if receipt_ids is None else receipt_ids,
        "executed_actions": executed,
        "finalization_sequence": finalize,
        "first_action_sequence": first_action,
        "lifecycle_events": [] if lifecycle is None else lifecycle,
    }


def _owner(session: str = "session-a", game: str = "game-a") -> dict[int, dict[str, str]]:
    return {0: {"session_id": session, "game_id": game}}


def _receipt(
    item: dict[str, object],
    update: dict[str, object],
    *,
    receipt_id: str = "receipt-1",
    turn_id: int = 1,
    attempt_index: int = 0,
    session: str = "session-a",
    game: str = "game-a",
    snapshot_revision: int = 1,
    issued_sequence: int = 103,
    query_kind: str = "item_evidence",
) -> dict[str, object]:
    evidence = item["evidence_indices"]
    identity = _identity(item)
    args = {
        "query_kind": query_kind,
        "item_id": item["item_id"],
        "snapshot_revision": snapshot_revision,
        "evidence_indices": evidence,
    }
    binding = {
        "item_identity": identity,
        "planned_action_prefix": update["planned_action_prefix"],
        "predicted_effect": update["predicted_effect"],
    }
    return {
        "schema_version": 1,
        "authority": "stage1_evidence_store",
        "authority_version": 1,
        "receipt_id": receipt_id,
        "session_id": session,
        "game_id": game,
        "turn_id": turn_id,
        "attempt_index": attempt_index,
        "snapshot_revision": snapshot_revision,
        "evidence_revision": max(evidence) if evidence else 0,
        "query_kind": query_kind,
        "canonical_args_digest": _digest(args),
        "result_digest": "a" * 64,
        "decision_binding_digest": _digest(binding),
        "issued_sequence": issued_sequence,
        "item_id": item["item_id"],
        "item_identity": identity,
        "evidence_indices": evidence,
    }


def _registry(receipts: object) -> dict[str, object]:
    body = {
        "schema_version": 1,
        "authority": "stage1_evidence_store",
        "authority_version": 1,
        "receipts": receipts,
    }
    return {**body, "registry_digest": _digest(body)}


def _evaluate(
    attempts: object,
    turns: object,
    receipts: object | None = None,
    owners: object | None = None,
    control: object | None = None,
):
    return evaluate_adoption(
        attempts,
        turns,
        _registry([] if receipts is None else receipts),
        _owner() if owners is None else owners,
        attempts if control is None else control,
    )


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
    }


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
    receipt = _receipt(item, reuse)
    attempts = [_attempt(0), _attempt(1, 0), _attempt(1, 1)]
    turns = [
        _turn(0, update=create),
        _turn(1, accepted_attempt=1, update=reuse, receipt_ids=["receipt-1"]),
    ]
    report = _evaluate(attempts, turns, [receipt])
    assert report.valid
    assert report.direct_useful_turn_ids == ("session-a:1",)
    assert report.retrospective_useful_turn_ids == ("session-a:0",)
    assert report.useful_turns == 2


@pytest.mark.parametrize(
    "change",
    [
        lambda r, u, t: r.update(authority="fake"),
        lambda r, u, t: r.update(snapshot_revision=2),
        lambda r, u, t: r.update(issued_sequence=191),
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
    receipt = _receipt(item, reuse)
    turn = _turn(1, accepted_attempt=1, update=reuse, receipt_ids=["receipt-1"])
    change(receipt, reuse, turn)
    report = _evaluate(
        [_attempt(0), _attempt(1, 0), _attempt(1, 1)],
        [_turn(0, update=_update(0, [_add(item)])), turn],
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
    receipt = _receipt(item, reuse1)
    attempts = [_attempt(0), _attempt(1, 0), _attempt(1, 1), _attempt(2, 0)]
    turns = [
        _turn(0, update=_update(0, [_add(item)])),
        _turn(1, accepted_attempt=1, update=reuse1, receipt_ids=["receipt-1"]),
        _turn(2, update=reuse2, receipt_ids=["receipt-1"]),
    ]
    assert not _evaluate(attempts, turns, [receipt]).valid
    turns[2]["receipt_ids"] = ["not-issued"]
    assert not _evaluate(attempts, turns, [receipt]).valid


def test_registry_envelope_is_tamper_evident_and_exact() -> None:
    registry = _registry([])
    registry["receipts"] = [{"forged": True}]
    report = evaluate_adoption([_attempt(0)], [_turn(0)], registry, _owner(), [_attempt(0)])
    assert not report.valid


def test_unused_issued_receipt_is_rejected_by_exact_registry_consumption() -> None:
    item = _item()
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse)
    report = _evaluate(
        [_attempt(0), _attempt(1, 0), _attempt(1, 1)],
        [_turn(0, update=_update(0, [_add(item)])), _turn(1, accepted_attempt=1, update=reuse)],
        [receipt],
    )
    assert not report.valid


def test_authoritative_evidence_ownership_and_observed_transition_are_enforced() -> None:
    future = _item(evidence=[1])
    attempts = [_attempt(0)]
    turns = [_turn(0, observed=0, update=_update(0, [_add(future)], observed=0))]
    assert not _evaluate(attempts, turns, owners={1: {"session_id": "session-a", "game_id": "game-a"}}).valid
    foreign = {0: {"session_id": "other", "game_id": "game-a"}}
    assert not _evaluate(attempts, [_turn(0, update=_update(0, [_add(_item())]))], owners=foreign).valid


def test_session_is_bound_to_exactly_one_game_across_all_evidence() -> None:
    report = _evaluate(
        [_attempt(0), _attempt(1, game="other")],
        [_turn(0), _turn(1, game="other")],
    )
    assert not report.valid


def test_update_applies_before_reuse_so_same_update_retract_has_no_credit() -> None:
    item = _item()
    reuse = _update(1, [_retract("rule-1")], used=["rule-1"])
    receipt = _receipt(item, reuse)
    report = _evaluate(
        [_attempt(0), _attempt(1, 0), _attempt(1, 1)],
        [_turn(0, update=_update(0, [_add(item)])), _turn(1, accepted_attempt=1, update=reuse, receipt_ids=["receipt-1"])],
        [receipt],
    )
    assert report.valid
    assert not report.direct_useful_turn_ids


def test_same_identity_amend_and_explicit_typed_supersession_preserve_ancestry() -> None:
    original = _item()
    amended = _item(evidence=[0])
    replacement = _item("rule-2", statement="up reliably moves avatar")
    attempts = [_attempt(0), _attempt(1), _attempt(2), _attempt(3, 0), _attempt(3, 1)]
    reuse = _update(3, [], used=["rule-2"], planned=[_action("LEFT")], predicted="moves left")
    receipt = _receipt(replacement, reuse, turn_id=3, snapshot_revision=3, issued_sequence=303)
    turns = [
        _turn(0, update=_update(0, [_add(original)])),
        _turn(1, update=_update(1, [_amend(amended)])),
        _turn(2, update=_update(2, [_add(replacement, supersedes=["rule-1"])])),
        _turn(3, accepted_attempt=1, update=reuse, receipt_ids=["receipt-1"], actions=[_action("LEFT")]),
    ]
    report = _evaluate(attempts, turns, [receipt])
    assert report.valid
    assert report.direct_useful_turn_ids == ("session-a:3",)
    assert report.retrospective_useful_turn_ids == ("session-a:0", "session-a:1", "session-a:2")


def test_identity_changing_amend_requires_supersedes_current_and_clear_level_removes_item() -> None:
    level_item = _item(scope="level")
    changed = _item(statement="down moves avatar", scope="level")
    changed["condition"] = "down"
    bad = _evaluate(
        [_attempt(0), _attempt(1)],
        [_turn(0, update=_update(0, [_add(level_item)])), _turn(1, update=_update(1, [_amend(changed)]))],
    )
    assert not bad.valid

    clear = {"event": "clear_level", "reason": "level_transition", "base_revision": 1, "new_revision": 2}
    reuse = _update(2, [], used=["rule-1"])
    report = _evaluate(
        [_attempt(0), _attempt(1, 0), _attempt(1, 1)],
        [
            _turn(0, update=_update(0, [_add(level_item)]), lifecycle=[clear]),
            _turn(1, accepted_attempt=1, update=reuse),
        ],
    )
    assert not report.valid  # accepted typed update cannot name an inactive cleared ID


def test_identity_changing_amend_with_explicit_marker_preserves_ancestry_until_reuse() -> None:
    original = _item()
    changed = _item(statement="up moves avatar exactly one cell")
    reuse = _update(2, [], used=["rule-1"])
    receipt = _receipt(changed, reuse, turn_id=2, snapshot_revision=2, issued_sequence=203)
    report = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2, 0), _attempt(2, 1)],
        [
            _turn(0, update=_update(0, [_add(original)])),
            _turn(1, update=_update(1, [_amend(changed, supersedes_current=True)])),
            _turn(2, accepted_attempt=1, update=reuse, receipt_ids=["receipt-1"]),
        ],
        [receipt],
    )
    assert report.valid
    assert report.retrospective_useful_turn_ids == ("session-a:0", "session-a:1")


def test_tombstone_and_reid_duplicate_are_rejected_by_actual_typed_ledger_replay() -> None:
    item = _item()
    tombstone = _evaluate(
        [_attempt(0), _attempt(1), _attempt(2)],
        [
            _turn(0, update=_update(0, [_add(item)])),
            _turn(1, update=_update(1, [_retract("rule-1")])),
            _turn(2, update=_update(2, [_add(_item())])),
        ],
    )
    assert not tombstone.valid

    reid = _evaluate(
        [_attempt(0), _attempt(1)],
        [
            _turn(0, update=_update(0, [_add(item)])),
            _turn(1, update=_update(1, [_add(_item("copy"))])),
        ],
    )
    assert not reid.valid


def test_receipt_query_attempt_must_itself_be_a_successful_tool_call() -> None:
    item = _item()
    reuse = _update(1, [], used=["rule-1"])
    receipt = _receipt(item, reuse)
    report = _evaluate(
        [_attempt(0), _attempt(1, 0, status="missing_tool_call"), _attempt(1, 1)],
        [_turn(0, update=_update(0, [_add(item)])), _turn(1, accepted_attempt=1, update=reuse, receipt_ids=["receipt-1"])],
        [receipt],
    )
    assert report.valid
    assert not report.direct_useful_turn_ids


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
        assert not evaluate_adoption(value, [], _registry([]), {}, []).valid
    cycle: list[object] = []
    cycle.append(cycle)
    assert not evaluate_adoption(cycle, [], _registry([]), {}, []).valid


def test_inputs_are_not_mutated() -> None:
    attempts = [_attempt(0)]
    turns = [_turn(0)]
    before = copy.deepcopy((attempts, turns))
    _evaluate(attempts, turns)
    assert (attempts, turns) == before
