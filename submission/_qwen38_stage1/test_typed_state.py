"""Behavioral tests for the bounded Stage 1 typed-state ledger."""

from __future__ import annotations

import copy
import math

import pytest

from submission._qwen38_stage1.typed_state import TypedStateLedger


def _item(
    item_id: str = "rule-1",
    *,
    kind: str = "confirmed_rule",
    scope: str = "game",
    statement: str = "ACTION1 moves the avatar left",
    evidence: list[int] | None = None,
    **extra: object,
) -> dict[str, object]:
    return {
        "item_id": item_id,
        "item_kind": kind,
        "scope": scope,
        "statement": statement,
        "evidence_indices": [1] if evidence is None else evidence,
        **extra,
    }


def _update(
    revision: int = 0,
    *,
    observed: int = 1,
    operations: list[dict[str, object]] | None = None,
    used: list[str] | None = None,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "base_revision": revision,
        "observed_through_transition": observed,
        "operations": [{"operation": "add", "item": _item()}]
        if operations is None
        else operations,
        "used_item_ids": [] if used is None else used,
        "planned_action_prefix": [
            {"action": "UP"},
            {"action": "MOUSE", "row": 2, "col": 3},
        ],
        "predicted_effect": "avatar shifts one cell left",
    }


def _apply(
    ledger: TypedStateLedger,
    update: object,
    *,
    current: int = 1,
    owners: object | None = None,
):
    if owners is None:
        owners = {1: ledger.session_id}
    return ledger.apply_update(
        update,
        current_transition=current,
        evidence_owners=owners,
    )


def test_valid_add_produces_immutable_record_and_advances_revision() -> None:
    ledger = TypedStateLedger("session-a")

    result = _apply(ledger, _update())

    assert result.accepted is True
    assert result.revision == 1
    assert result.errors == ()
    assert ledger.revision == 1
    assert ledger.items[0].item_id == "rule-1"
    assert ledger.items[0].evidence_indices == (1,)
    with pytest.raises((AttributeError, TypeError)):
        ledger.items[0].statement = "mutated"  # type: ignore[misc]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda u: u.update(extra=True),
        lambda u: u["operations"][0].update(extra=True),
        lambda u: u["operations"][0]["item"].update(extra=True),
        lambda u: u.update(schema_version=True),
        lambda u: u.update(base_revision=False),
        lambda u: u.update(observed_through_transition=True),
        lambda u: u.update(predicted_effect=math.nan),
        lambda u: u.update(predicted_effect=math.inf),
        lambda u: u.update(predicted_effect="x" * 241),
        lambda u: u.update(
            operations=[
                {"operation": "add", "item": _item(f"item-{n}", statement=f"fact {n}")}
                for n in range(7)
            ]
        ),
        lambda u: u.update(used_item_ids=[f"x{n}" for n in range(7)]),
        lambda u: u.update(planned_action_prefix=[{"action": "UP"}] * 9),
        lambda u: u["operations"][0]["item"].update(statement="x" * 241),
        lambda u: u["operations"][0]["item"].update(evidence_indices=list(range(9))),
        lambda u: u["operations"][0]["item"].update(item_id="x" * 65),
        lambda u: u.update(planned_action_prefix=[[[[[[[[["deep"]]]]]]]]]),
    ],
    ids=[
        "unknown-top-key",
        "unknown-operation-key",
        "unknown-item-key",
        "bool-schema-version",
        "bool-base-revision",
        "bool-observed-transition",
        "nan",
        "infinity",
        "excessive-top-string",
        "excessive-operations",
        "excessive-used-items",
        "excessive-action-prefix",
        "excessive-item-string",
        "excessive-evidence",
        "excessive-id",
        "excessive-depth",
    ],
)
def test_exact_schema_and_bounds_reject_malformed_values(mutation) -> None:
    ledger = TypedStateLedger("session-a")
    update = _update()
    mutation(update)

    result = _apply(ledger, update)

    assert result.accepted is False
    assert result.errors
    assert ledger.revision == 0
    assert ledger.items == ()


@pytest.mark.parametrize(
    "value",
    [None, True, 1, 1.0, "update", [], (), {"schema_version": 1}],
)
def test_non_object_or_incomplete_update_is_rejected_without_raising(value: object) -> None:
    ledger = TypedStateLedger("session-a")

    result = _apply(ledger, value)

    assert result.accepted is False
    assert result.errors
    assert ledger.revision == 0


def test_fourth_active_hypothesis_is_rejected_atomically() -> None:
    ledger = TypedStateLedger("session-a")
    first = _update(
        operations=[
            {"operation": "add", "item": _item(f"h-{n}", kind="hypothesis", statement=f"theory {n}")}
            for n in range(3)
        ]
    )
    assert _apply(ledger, first).accepted is True
    before = ledger.items

    result = _apply(
        ledger,
        _update(1, operations=[{"operation": "add", "item": _item("h-4", kind="hypothesis")}]),
    )

    assert result.accepted is False
    assert ledger.revision == 1
    assert ledger.items == before


@pytest.mark.parametrize("kind", ["goal", "subgoal"])
def test_only_one_active_goal_or_subgoal_is_allowed(kind: str) -> None:
    ledger = TypedStateLedger("session-a")
    operations = [
        {"operation": "add", "item": _item(f"{kind}-1", kind=kind, statement="first")},
        {"operation": "add", "item": _item(f"{kind}-2", kind=kind, statement="second")},
    ]

    result = _apply(ledger, _update(operations=operations))

    assert result.accepted is False
    assert ledger.items == ()


def test_total_active_item_bound_applies_across_revisions() -> None:
    ledger = TypedStateLedger("session-a")
    kinds = ["confirmed_rule", "recent_effect", "contradiction", "failed_plan"]
    owners: dict[int, str] = {}
    revision = 0
    number = 0
    while number < 32:
        operations = []
        for _ in range(min(6, 32 - number)):
            number += 1
            owners[number] = "session-a"
            operations.append(
                {
                    "operation": "add",
                    "item": _item(
                        f"item-{number}",
                        kind=kinds[(number - 1) // 8],
                        statement=f"fact {number}",
                        evidence=[number],
                    ),
                }
            )
        assert _apply(
            ledger,
            _update(revision, observed=number, operations=operations),
            current=number,
            owners=owners,
        ).accepted
        revision += 1
    owners[33] = "session-a"

    result = _apply(
        ledger,
        _update(
            revision,
            observed=33,
            operations=[
                {
                    "operation": "add",
                    "item": _item(
                        "overflow", kind="level_geometry", statement="fact 33", evidence=[33]
                    ),
                }
            ],
        ),
        current=33,
        owners=owners,
    )

    assert result.accepted is False
    assert len(ledger.items) == 32


def test_add_amend_and_retract_are_revisioned() -> None:
    ledger = TypedStateLedger("session-a")
    assert _apply(ledger, _update()).accepted
    amended = _item("rule-1", statement="ACTION1 moves the avatar one cell left", evidence=[1, 2])
    assert _apply(
        ledger,
        _update(
            1,
            observed=2,
            operations=[
                {
                    "operation": "amend",
                    "item_id": "rule-1",
                    "item": amended,
                    "supersedes_current": True,
                }
            ],
        ),
        current=2,
        owners={1: "session-a", 2: "session-a"},
    ).accepted
    assert ledger.items[0].statement.endswith("one cell left")
    assert ledger.items[0].evidence_count == 2

    result = _apply(
        ledger,
        _update(2, observed=2, operations=[{"operation": "retract", "item_id": "rule-1"}]),
        current=2,
        owners={1: "session-a", 2: "session-a"},
    )

    assert result.accepted
    assert ledger.revision == 3
    assert ledger.items == ()


def test_reid_and_reordered_evidence_duplicates_are_rejected() -> None:
    ledger = TypedStateLedger("session-a")
    original = _item(
        "rule-1",
        statement="  ACTION1   moves left ",
        evidence=[1, 2],
        subject_role=" Avatar ",
        relation=" MOVES ",
    )
    assert _apply(
        ledger,
        _update(operations=[{"operation": "add", "item": original}], observed=2),
        current=2,
        owners={1: "session-a", 2: "session-a"},
    ).accepted
    duplicate = _item(
        "different-id",
        statement="action1 moves left",
        evidence=[2, 1],
        subject_role="avatar",
        relation="moves",
    )

    result = _apply(
        ledger,
        _update(1, operations=[{"operation": "add", "item": duplicate}], observed=2),
        current=2,
        owners={1: "session-a", 2: "session-a"},
    )

    assert result.accepted is False
    assert ledger.revision == 1
    assert len(ledger.items) == 1


def test_reid_duplicate_cannot_be_disguised_as_supersession() -> None:
    ledger = TypedStateLedger("session-a")
    assert _apply(ledger, _update()).accepted
    duplicate = _item("rule-2", statement="action1 moves the avatar left")

    result = _apply(
        ledger,
        _update(
            1,
            operations=[
                {"operation": "add", "item": duplicate, "supersedes_item_ids": ["rule-1"]}
            ],
        ),
    )

    assert result.accepted is False
    assert [item.item_id for item in ledger.items] == ["rule-1"]


def test_retracted_identity_cannot_be_reintroduced_under_a_new_id() -> None:
    ledger = TypedStateLedger("session-a")
    assert _apply(ledger, _update()).accepted
    assert _apply(
        ledger,
        _update(1, operations=[{"operation": "retract", "item_id": "rule-1"}]),
    ).accepted

    result = _apply(
        ledger,
        _update(2, operations=[{"operation": "add", "item": _item("rule-renamed")}]),
    )

    assert result.accepted is False
    assert ledger.items == ()


def test_failed_delta_does_not_poison_duplicate_history() -> None:
    ledger = TypedStateLedger("session-a")
    proposed = _item("new-rule", statement="new fact")
    failed = _apply(
        ledger,
        _update(
            operations=[
                {"operation": "add", "item": proposed},
                {"operation": "retract", "item_id": "missing"},
            ]
        ),
    )
    accepted = _apply(
        ledger,
        _update(operations=[{"operation": "add", "item": proposed}]),
    )

    assert failed.accepted is False
    assert accepted.accepted is True


def test_every_superseded_item_must_be_a_real_conflict() -> None:
    ledger = TypedStateLedger("session-a")
    operations = [
        {
            "operation": "add",
            "item": _item(
                "rule-1", subject_role="avatar", relation="ACTION1", statement="moves left"
            ),
        },
        {"operation": "add", "item": _item("unrelated", statement="ACTION2 moves down")},
    ]
    assert _apply(ledger, _update(operations=operations)).accepted
    replacement = _item(
        "rule-2", subject_role="avatar", relation="ACTION1", statement="moves right"
    )

    result = _apply(
        ledger,
        _update(
            1,
            operations=[
                {
                    "operation": "add",
                    "item": replacement,
                    "supersedes_item_ids": ["rule-1", "unrelated"],
                }
            ],
        ),
    )

    assert result.accepted is False
    assert [item.item_id for item in ledger.items] == ["rule-1", "unrelated"]


def test_stale_revision_foreign_and_future_evidence_fail_closed() -> None:
    ledger = TypedStateLedger("session-a")
    assert _apply(ledger, _update()).accepted

    stale = _apply(ledger, _update(0))
    foreign = _apply(
        ledger,
        _update(1, operations=[{"operation": "add", "item": _item("foreign", evidence=[2])}], observed=2),
        current=2,
        owners={1: "session-a", 2: "session-b"},
    )
    future = _apply(
        ledger,
        _update(1, operations=[{"operation": "add", "item": _item("future", evidence=[2])}], observed=1),
        current=2,
        owners={1: "session-a", 2: "session-a"},
    )
    future_observation = _apply(ledger, _update(1, observed=2), current=1)

    assert [r.accepted for r in (stale, foreign, future, future_observation)] == [False] * 4
    assert ledger.revision == 1
    assert [i.item_id for i in ledger.items] == ["rule-1"]


def test_conflicting_fact_requires_exact_explicit_supersession() -> None:
    ledger = TypedStateLedger("session-a")
    original = _item(
        subject_role="avatar", relation="ACTION1", condition="on floor", statement="moves left"
    )
    assert _apply(ledger, _update(operations=[{"operation": "add", "item": original}])).accepted
    conflict = _item(
        "rule-2",
        subject_role="avatar",
        relation="ACTION1",
        condition="on floor",
        statement="moves right",
    )

    rejected = _apply(
        ledger,
        _update(1, operations=[{"operation": "add", "item": conflict}]),
    )
    accepted = _apply(
        ledger,
        _update(
            1,
            operations=[
                {"operation": "add", "item": conflict, "supersedes_item_ids": ["rule-1"]}
            ],
        ),
    )

    assert rejected.accepted is False
    assert accepted.accepted is True
    assert [item.item_id for item in ledger.items] == ["rule-2"]


def test_failed_multi_operation_update_rolls_back_every_change() -> None:
    ledger = TypedStateLedger("session-a")
    assert _apply(ledger, _update()).accepted
    before = ledger.items
    operations = [
        {"operation": "add", "item": _item("goal-1", kind="goal", scope="level")},
        {"operation": "retract", "item_id": "missing"},
    ]

    result = _apply(ledger, _update(1, operations=operations))

    assert result.accepted is False
    assert ledger.revision == 1
    assert ledger.items == before


def test_ledgers_are_session_isolated_and_reject_cross_session_item_use() -> None:
    first = TypedStateLedger("session-a")
    second = TypedStateLedger("session-b")
    assert _apply(first, _update()).accepted

    use_foreign = _apply(second, _update(used=["rule-1"]), owners={1: "session-b"})

    assert use_foreign.accepted is False
    assert first.revision == 1
    assert second.revision == 0
    assert second.items == ()


def test_level_transition_clears_local_items_but_preserves_game_rules() -> None:
    ledger = TypedStateLedger("session-a")
    operations = [
        {"operation": "add", "item": _item("rule", scope="game")},
        {
            "operation": "add",
            "item": _item("geometry", kind="level_geometry", scope="level", statement="wall at x=4"),
        },
        {
            "operation": "add",
            "item": _item("goal", kind="goal", scope="level", statement="reach x=4"),
        },
    ]
    assert _apply(ledger, _update(operations=operations)).accepted

    result = ledger.clear_level_local()

    assert result.accepted
    assert result.revision == 2
    assert [item.item_id for item in ledger.items] == ["rule"]


def test_reset_clears_level_local_items_with_the_same_contract() -> None:
    ledger = TypedStateLedger("session-a")
    operations = [
        {"operation": "add", "item": _item("rule", scope="game")},
        {"operation": "add", "item": _item("effect", kind="recent_effect", scope="level")},
    ]
    assert _apply(ledger, _update(operations=operations)).accepted

    result = ledger.reset_level()

    assert result.accepted
    assert [item.item_id for item in ledger.items] == ["rule"]


def test_level_event_advances_revision_even_when_no_local_item_exists() -> None:
    ledger = TypedStateLedger("session-a")
    assert _apply(ledger, _update()).accepted

    result = ledger.clear_level_local()

    assert result.revision == 2


def test_hidden_oversized_strings_in_action_prefix_are_rejected() -> None:
    ledger = TypedStateLedger("session-a")
    update = _update()
    update["planned_action_prefix"] = [{"action": "x" * 241}]

    result = _apply(ledger, update)

    assert result.accepted is False
    assert ledger.revision == 0


@pytest.mark.parametrize(
    "prefix",
    [
        [1],
        [{"action": "ACTION1"}],
        [{"action": "UP", "row": 1}],
        [{"action": "MOUSE", "row": True, "col": 2}],
        [{"action": "MOUSE", "row": 64, "col": 2}],
        [{"action": "MOUSE", "row": 1}],
        [{"action": "MOUSE", "x": 1, "y": 2}],
        [{"action": "RESET", "extra": 1}],
    ],
)
def test_action_prefix_requires_exact_normalized_actions(prefix: object) -> None:
    ledger = TypedStateLedger("session-a")
    update = _update()
    update["planned_action_prefix"] = prefix

    result = _apply(ledger, update)

    assert result.accepted is False
    assert ledger.revision == 0


def test_pinned_generic_action7_is_an_exact_empty_data_action() -> None:
    """Pinned transcripts expose ACTION7 verbatim; it has no payload fields."""
    ledger = TypedStateLedger("session-a")
    update = _update()
    update["planned_action_prefix"] = [{"action": "ACTION7"}]
    assert _apply(ledger, update).accepted is True

    for malformed in ({"action": "ACTION7", "data": {}}, {"action": "ACTION7", "x": 1}, {"action": "ACTION8"}):
        other = TypedStateLedger("session-b")
        candidate = _update()
        candidate["planned_action_prefix"] = [malformed]
        assert _apply(other, candidate).accepted is False


def test_retracted_item_id_is_permanently_tombstoned() -> None:
    ledger = TypedStateLedger("session-a")
    assert _apply(ledger, _update()).accepted
    assert _apply(
        ledger, _update(1, operations=[{"operation": "retract", "item_id": "rule-1"}])
    ).accepted

    resurrected = _apply(
        ledger,
        _update(
            2,
            operations=[
                {"operation": "add", "item": _item("rule-1", statement="different fact")}
            ],
        ),
    )

    assert resurrected.accepted is False
    assert ledger.items == ()


@pytest.mark.parametrize(
    "kind",
    ["confirmed_rule", "recent_effect", "contradiction", "failed_plan", "level_geometry"],
)
def test_grounded_item_kinds_require_nonempty_evidence(kind: str) -> None:
    ledger = TypedStateLedger("session-a")

    result = _apply(
        ledger,
        _update(operations=[{"operation": "add", "item": _item(kind=kind, evidence=[])}]),
    )

    assert result.accepted is False
    assert ledger.items == ()


@pytest.mark.parametrize("kind", ["hypothesis", "goal", "subgoal"])
def test_inferential_item_kinds_may_begin_without_evidence(kind: str) -> None:
    ledger = TypedStateLedger("session-a")

    result = _apply(
        ledger,
        _update(operations=[{"operation": "add", "item": _item(kind=kind, evidence=[])}]),
    )

    assert result.accepted is True


def test_observed_transition_must_not_regress_after_an_accepted_update() -> None:
    ledger = TypedStateLedger("session-a")
    assert _apply(ledger, _update(observed=2), current=2, owners={1: "session-a"}).accepted

    result = _apply(
        ledger,
        _update(1, observed=1, operations=[]),
        current=2,
        owners={1: "session-a", 2: "session-a"},
    )

    assert result.accepted is False
    assert ledger.last_observed_transition == 2
    assert ledger.revision == 1


def test_identity_changing_amend_requires_explicit_current_supersession() -> None:
    ledger = TypedStateLedger("session-a")
    original = _item(subject_role="avatar", relation="moves", condition="floor")
    assert _apply(ledger, _update(operations=[{"operation": "add", "item": original}])).accepted
    amended = _item(
        statement="ACTION1 moves right",
        subject_role="avatar",
        relation="moves",
        condition="floor",
    )

    rejected = _apply(
        ledger,
        _update(1, operations=[{"operation": "amend", "item_id": "rule-1", "item": amended}]),
    )
    accepted = _apply(
        ledger,
        _update(
            1,
            operations=[
                {
                    "operation": "amend",
                    "item_id": "rule-1",
                    "item": amended,
                    "supersedes_current": True,
                }
            ],
        ),
    )

    assert rejected.accepted is False
    assert accepted.accepted is True
    assert ledger.items[0].statement == "ACTION1 moves right"


def test_supersedes_current_is_not_an_ambiguous_bypass() -> None:
    ledger = TypedStateLedger("session-a")
    assert _apply(ledger, _update()).accepted
    same_identity = _item(evidence=[1])

    false_marker = _apply(
        ledger,
        _update(
            1,
            operations=[
                {
                    "operation": "amend",
                    "item_id": "rule-1",
                    "item": same_identity,
                    "supersedes_current": False,
                }
            ],
        ),
    )
    needless_marker = _apply(
        ledger,
        _update(
            1,
            operations=[
                {
                    "operation": "amend",
                    "item_id": "rule-1",
                    "item": same_identity,
                    "supersedes_current": True,
                }
            ],
        ),
    )

    assert false_marker.accepted is False
    assert needless_marker.accepted is False
    assert ledger.revision == 1


def test_session_identity_is_private_read_only() -> None:
    ledger = TypedStateLedger("session-a")

    with pytest.raises(AttributeError):
        ledger.session_id = "session-b"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        ledger._session_id = "session-b"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del ledger._session_id

    assert ledger.session_id == "session-a"


@pytest.mark.parametrize(
    ("current", "owners"),
    [
        (True, {1: "session-a"}),
        (math.nan, {1: "session-a"}),
        (1, [(1, "session-a")]),
        (1, {True: "session-a"}),
        (1, {1: object()}),
    ],
)
def test_host_boundary_arguments_also_fail_closed(current: object, owners: object) -> None:
    ledger = TypedStateLedger("session-a")

    result = _apply(ledger, _update(), current=current, owners=owners)

    assert result.accepted is False
    assert ledger.revision == 0


def test_all_public_validators_are_total_for_recursive_malformed_trees() -> None:
    ledger = TypedStateLedger("session-a")
    hostile_values: list[object] = [
        None,
        True,
        0,
        1.5,
        math.nan,
        math.inf,
        "x" * 10_000,
        b"bytes",
        object(),
        [None] * 100,
        {"x": {"y": {"z": [[[[[[[[None]]]]]]]]}}},
    ]
    base = _update()
    candidates = hostile_values[:]
    for key in base:
        for value in hostile_values:
            candidate = copy.deepcopy(base)
            candidate[key] = value
            candidates.append(candidate)
    for candidate in candidates:
        result = _apply(ledger, candidate)
        assert type(result.accepted) is bool
        assert type(result.revision) is int
        assert type(result.errors) is tuple
        if result.accepted:
            # Only a valid candidate can mutate; start the next probe from its revision.
            ledger = TypedStateLedger("session-a")
