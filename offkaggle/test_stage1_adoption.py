"""Tests for the Stage 1 adoption and raw-reliability evaluator."""

from __future__ import annotations

import copy
import math
import random

import pytest

from offkaggle.stage1_adoption import evaluate_adoption


def _action(name: str = "UP") -> dict[str, object]:
    return {"action": name}


def _operation(
    operation_id: str,
    kind: str,
    item_id: str,
    semantic_key: str,
    *,
    evidence: list[int] | None = None,
    replacement: str | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        "operation_id": operation_id,
        "operation": kind,
        "item_id": item_id,
        "semantic_key": semantic_key,
        "evidence_indices": [0] if evidence is None else evidence,
    }
    if kind == "retract":
        result["replacement_item_id"] = replacement
    return result


def _update(
    base: int,
    operations: list[dict[str, object]],
    *,
    used: list[str] | None = None,
    planned: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "accepted": True,
        "base_revision": base,
        "new_revision": base + 1,
        "operations": operations,
        "used_item_ids": [] if used is None else used,
        "planned_action_prefix": [_action()] if planned is None else planned,
    }


def _receipt(
    item_id: str,
    revision: int,
    *,
    evidence: list[int] | None = None,
    relevant: bool = True,
    before: bool = True,
) -> dict[str, object]:
    return {
        "query_id": f"query-{item_id}-{revision}",
        "item_id": item_id,
        "revision": revision,
        "evidence_indices": [0] if evidence is None else evidence,
        "relevant": relevant,
        "issued_before_action": before,
    }


def _turn(
    index: int,
    *,
    game: str = "game-a",
    session: str = "session-a",
    terminal: bool = False,
    raw: bool = True,
    request_error: bool = False,
    retries: int = 0,
    status: str = "valid",
    source: str = "native",
    update: dict[str, object] | None = None,
    receipts: list[dict[str, object]] | None = None,
    actions: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "event_type": "decision_turn",
        "session_id": session,
        "game_id": game,
        "turn_index": index,
        "terminal": terminal,
        "raw_response_present": raw,
        "request_error": request_error,
        "context_retries": retries,
        "call_status": status,
        "call_source": source,
        "submitted_update": update,
        "query_receipts": [] if receipts is None else receipts,
        "executed_actions": [_action()] if actions is None else actions,
    }


def _control(n: int, *, missing: set[int] = frozenset()) -> list[dict[str, object]]:
    return [
        _turn(
            i,
            game="control-game",
            session="control",
            raw=i not in missing,
            status="missing" if i in missing else "valid",
            source="none" if i in missing else "native",
            update=None,
        )
        for i in range(n)
    ]


def test_causal_prior_item_reuse_and_exact_action_prefix_are_useful() -> None:
    events = [
        _turn(0, update=_update(0, [_operation("op-0", "add", "rule-1", "move-left")])),
        _turn(
            1,
            update=_update(1, [], used=["rule-1"], planned=[_action("UP"), _action("LEFT")]),
            receipts=[_receipt("rule-1", 1)],
            actions=[_action("UP"), _action("LEFT"), _action("DOWN")],
        ),
    ]

    report = evaluate_adoption(events, _control(2))

    assert report.valid
    assert report.eligible_turns == 2
    assert report.useful_turns == 2  # creator credited retrospectively
    assert report.direct_useful_turn_ids == ("session-a:1",)
    assert report.retrospective_useful_turn_ids == ("session-a:0",)


def test_creator_amender_and_retractor_credit_require_later_causal_reuse() -> None:
    events = [
        _turn(0, update=_update(0, [_operation("create", "add", "old", "key-a")])),
        _turn(1, update=_update(1, [_operation("amend", "amend", "old", "key-b")])),
        _turn(
            2,
            update=_update(
                2,
                [
                    _operation("replacement", "add", "new", "key-c"),
                    _operation("retire", "retract", "old", "key-b", replacement="new"),
                ],
            ),
        ),
        _turn(
            3,
            update=_update(3, [], used=["new"]),
            receipts=[_receipt("new", 3)],
        ),
    ]
    report = evaluate_adoption(events, _control(4))
    assert report.useful_turns == 4
    assert report.direct_useful_turn_ids == ("session-a:3",)
    assert report.retrospective_useful_turn_ids == (
        "session-a:0",
        "session-a:1",
        "session-a:2",
    )

    never_reused = evaluate_adoption(events[:-1], _control(3))
    assert never_reused.useful_turns == 0


@pytest.mark.parametrize(
    "mutator",
    [
        lambda es: es[1]["submitted_update"].update(used_item_ids=["copy"]),
        lambda es: es[1].update(query_receipts=[_receipt("copy", 1)]),
        lambda es: es[1]["submitted_update"].update(planned_action_prefix=[_action("LEFT")]),
        lambda es: es[1].update(query_receipts=[_receipt("rule-1", 2)]),
        lambda es: es[1].update(query_receipts=[_receipt("rule-1", 1, relevant=False)]),
        lambda es: es[1].update(query_receipts=[_receipt("rule-1", 1, before=False)]),
        lambda es: es[1].update(session_id="foreign-session"),
    ],
    ids=["unknown-copy", "re-id", "action-mismatch", "future-revision", "irrelevant", "after-action", "foreign"],
)
def test_anti_gaming_reuse_receives_no_direct_credit(mutator) -> None:
    events = [
        _turn(0, update=_update(0, [_operation("op-0", "add", "rule-1", "same-fact")])),
        _turn(1, update=_update(1, [], used=["rule-1"]), receipts=[_receipt("rule-1", 1)]),
    ]
    mutator(events)
    report = evaluate_adoption(events, _control(2))
    assert report.direct_useful_turn_ids == ()


def test_copy_reorder_reid_same_turn_and_use_after_retract_receive_no_credit() -> None:
    events = [
        _turn(0, update=_update(0, [_operation("a", "add", "a", "canonical-fact")])),
        _turn(1, update=_update(1, [_operation("b", "add", "b", "canonical-fact")])),
        _turn(2, update=_update(2, [_operation("c", "add", "c", "tokens:abc")])),
        _turn(3, update=_update(3, [_operation("d", "add", "d", "tokens:abc")])),
        _turn(
            4,
            update=_update(4, [_operation("self", "add", "self", "new")], used=["self"]),
            receipts=[_receipt("self", 5)],
        ),
        _turn(5, update=_update(5, [_operation("r", "retract", "a", "canonical-fact")])),
        _turn(6, update=_update(6, [], used=["a"]), receipts=[_receipt("a", 1)]),
        _turn(7, update=_update(7, [], used=["b"]), receipts=[_receipt("b", 2)]),
    ]
    report = evaluate_adoption(events, _control(8))
    assert report.direct_useful_turn_ids == ()
    assert report.useful_turns == 0


def test_stale_update_and_empty_delta_do_not_create_credit() -> None:
    events = [
        _turn(0, update=_update(0, [_operation("a", "add", "a", "fact-a")])),
        _turn(1, update=_update(0, [_operation("b", "add", "b", "fact-b")])),
        _turn(2, update=_update(1, [], used=["b"]), receipts=[_receipt("b", 2)]),
    ]
    report = evaluate_adoption(events, _control(3))
    assert report.useful_turns == 0
    assert report.logical_rejections == 1


def test_terminal_and_actionless_turns_are_not_eligible_but_are_reported() -> None:
    events = [
        _turn(0, actions=[]),
        _turn(1, terminal=True),
        _turn(2),
    ]
    report = evaluate_adoption(events, _control(3))
    assert report.eligible_turns == 1
    assert report.counters["actionless_turns"] == 1


def test_raw_reliability_categories_are_separate_and_markup_is_not_malformed() -> None:
    statuses = [
        ("missing", "none", False, False),
        ("malformed_args", "native", True, False),
        ("invalid_python", "native", True, False),
        ("unknown_tool", "native", True, False),
        ("schema_rejected", "native", True, False),
        ("request_error", "none", False, True),
        ("valid", "markup", True, False),
    ]
    events = [
        _turn(i, status=status, source=source, raw=raw, request_error=error, retries=i)
        for i, (status, source, raw, error) in enumerate(statuses)
    ]
    report = evaluate_adoption(events, _control(7))
    assert report.counters == {
        "raw_responses": 5,
        "missing_calls": 1,
        "malformed_args": 1,
        "invalid_python": 1,
        "unknown_tools": 1,
        "markup_recoveries": 1,
        "schema_rejections": 1,
        "request_errors": 1,
        "context_retries": sum(range(7)),
        "actionless_turns": 0,
    }
    assert report.malformed_calls == 4


def test_usefulness_gates_cover_overall_per_game_and_first_three() -> None:
    # Game a: 10/10 direct or retrospective; game b: 7/10 useful. Overall 17/20.
    events: list[dict[str, object]] = []
    for game, useful_count in (("a", 10), ("b", 7)):
        events.append(_turn(0, game=game, session=game, update=_update(0, [_operation(f"{game}0", "add", "rule", f"fact-{game}")])))
        for i in range(1, 10):
            useful = i < useful_count
            events.append(
                _turn(
                    i,
                    game=game,
                    session=game,
                    update=_update(i, [], used=["rule"] if useful else []),
                    receipts=[_receipt("rule", 1)] if useful else [],
                )
            )
    report = evaluate_adoption(events, _control(20))
    assert report.overall_rate == pytest.approx(0.85)
    assert report.per_game_rates == {"a": 1.0, "b": 0.7}
    assert report.gates["overall_usefulness"]
    assert report.gates["per_game_usefulness"]
    assert report.gates["early_usefulness"]
    assert report.gates["candidate_malformed"]


def test_zero_useful_in_first_three_fails_even_when_later_rate_is_high() -> None:
    events = [_turn(i, game="late", session="late") for i in range(3)]
    events += [
        _turn(3, game="late", session="late", update=_update(0, [_operation("a", "add", "a", "fact")])),
        _turn(4, game="late", session="late", update=_update(1, [], used=["a"]), receipts=[_receipt("a", 1)]),
    ]
    report = evaluate_adoption(events, _control(5))
    assert report.gates["early_usefulness"] is False


def test_candidate_malformed_gate_applies_only_when_control_is_zero() -> None:
    candidate = [_turn(0, status="invalid_python")]
    clean = evaluate_adoption(candidate, _control(1))
    assert clean.gates["candidate_malformed"] is False
    dirty_control = [_turn(0, game="c", session="c", status="invalid_python")]
    dirty = evaluate_adoption(candidate, dirty_control)
    assert dirty.gates["candidate_malformed"] is True


def test_missing_response_interval_and_plus_one_percent_sensitivity_are_deterministic() -> None:
    candidate = _control(100, missing=set())
    report = evaluate_adoption(candidate, _control(100, missing=set()))
    reliability = report.missing_response_comparison
    assert reliability.candidate_rate == 0
    assert reliability.control_rate == 0
    assert reliability.difference == 0
    assert reliability.one_sided_upper == 0
    assert reliability.noninferior
    assert reliability.plus_one_per_100_sensitivity

    worse = evaluate_adoption(_control(100, missing={0, 1}), _control(100))
    assert worse.missing_response_comparison.one_sided_upper > 0.01
    assert not worse.missing_response_comparison.noninferior
    assert not worse.missing_response_comparison.plus_one_per_100_sensitivity


@pytest.mark.parametrize(
    "mutation",
    [
        lambda e: e.update(extra=1),
        lambda e: e.update(schema_version=True),
        lambda e: e.update(turn_index=False),
        lambda e: e.update(context_retries=-1),
        lambda e: e.update(raw_response_present=1),
        lambda e: e.update(call_status="other"),
        lambda e: e.update(call_source="other"),
        lambda e: e.update(raw_response_present=False),
        lambda e: e.update(query_receipts=[{"x": 1}]),
        lambda e: e.update(executed_actions=[{"action": "MOUSE", "row": True, "col": 0}]),
        lambda e: e["submitted_update"].update(extra=1),
        lambda e: e["submitted_update"].update(base_revision=True),
        lambda e: e["submitted_update"]["operations"][0].update(extra=1),
        lambda e: e["submitted_update"]["operations"][0].update(evidence_indices=[math.nan]),
    ],
)
def test_event_schema_is_exact_total_and_fail_closed(mutation) -> None:
    event = _turn(0, update=_update(0, [_operation("a", "add", "a", "fact")]))
    mutation(event)
    report = evaluate_adoption([event], _control(1))
    assert report.valid is False
    assert report.validation_errors
    assert report.eligible_turns == 0


def test_duplicate_or_out_of_order_turn_keys_fail_closed() -> None:
    event = _turn(0)
    assert not evaluate_adoption([event, copy.deepcopy(event)], _control(2)).valid
    assert not evaluate_adoption([_turn(1), _turn(0)], _control(2)).valid


def test_randomized_event_order_property_accepts_only_monotonic_session_orders() -> None:
    rng = random.Random(8172026)
    ordered = [_turn(i) for i in range(7)]
    assert evaluate_adoption(ordered, _control(7)).valid
    for _ in range(250):
        permutation = list(range(7))
        rng.shuffle(permutation)
        events = [copy.deepcopy(ordered[index]) for index in permutation]
        report = evaluate_adoption(events, _control(7))
        assert report.valid is (permutation == sorted(permutation))


def test_cyclic_event_tree_is_rejected_without_raising() -> None:
    cycle: list[object] = []
    cycle.append(cycle)
    report = evaluate_adoption(cycle, _control(1))
    assert not report.valid
    assert report.validation_errors


def test_malformed_event_trees_never_raise() -> None:
    rng = random.Random(20260817)
    leaves: list[object] = [None, True, False, -1, 0, 1, math.nan, math.inf, "", "x", object()]
    values = list(leaves)
    for _ in range(1_000):
        if rng.randrange(2):
            values.append([rng.choice(values) for _ in range(rng.randrange(4))])
        else:
            values.append({str(i): rng.choice(values) for i in range(rng.randrange(4))})
    for value in values:
        report = evaluate_adoption(value, [])
        assert report.valid is False
        assert report.validation_errors


def test_input_is_not_mutated() -> None:
    candidate = [_turn(0)]
    before = copy.deepcopy(candidate)
    evaluate_adoption(candidate, _control(1))
    assert candidate == before
