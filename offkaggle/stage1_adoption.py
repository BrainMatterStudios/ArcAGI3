"""Fail-closed Stage 1 usefulness and raw-reliability projection.

The inputs to this module are host-authored audit events, not model output.
Exact schemas intentionally bind the state revision, semantic fingerprint,
indexed-evidence receipt, planned action prefix, and actions that really ran.
An unvalidated or internally inconsistent event tree produces an invalid empty
report; it never produces partial usefulness credit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from types import MappingProxyType
from typing import Final, Mapping


SCHEMA_VERSION: Final = 1
ONE_SIDED_Z: Final = 1.6448536269514722
MAX_EVENTS: Final = 100_000
MAX_OPERATIONS: Final = 6
MAX_USED_ITEMS: Final = 6
MAX_RECEIPTS: Final = 12
MAX_ACTIONS: Final = 32
MAX_EVIDENCE: Final = 8
MAX_RETRIES: Final = 100
MAX_TREE_DEPTH: Final = 8
MAX_TREE_NODES: Final = 1_000_000

CALL_STATUSES: Final = frozenset(
    {
        "valid",
        "missing",
        "malformed_args",
        "invalid_python",
        "unknown_tool",
        "schema_rejected",
        "request_error",
    }
)
CALL_SOURCES: Final = frozenset({"native", "markup", "none"})
MALFORMED_STATUSES: Final = frozenset(
    {"malformed_args", "invalid_python", "unknown_tool", "schema_rejected"}
)
ACTION_IDS: Final = frozenset(
    {"UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE", "RESET"}
)
_ID_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")

_TURN_KEYS: Final = frozenset(
    {
        "schema_version",
        "event_type",
        "session_id",
        "game_id",
        "turn_index",
        "terminal",
        "raw_response_present",
        "request_error",
        "context_retries",
        "call_status",
        "call_source",
        "submitted_update",
        "query_receipts",
        "executed_actions",
    }
)
_UPDATE_KEYS: Final = frozenset(
    {
        "accepted",
        "base_revision",
        "new_revision",
        "operations",
        "used_item_ids",
        "planned_action_prefix",
    }
)
_OPERATION_KEYS: Final = frozenset(
    {"operation_id", "operation", "item_id", "semantic_key", "evidence_indices"}
)
_RETRACT_KEYS: Final = _OPERATION_KEYS | {"replacement_item_id"}
_RECEIPT_KEYS: Final = frozenset(
    {
        "query_id",
        "item_id",
        "revision",
        "evidence_indices",
        "relevant",
        "issued_before_action",
    }
)


class _InvalidEvidence(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class MissingResponseComparison:
    candidate_missing: int
    candidate_total: int
    control_missing: int
    control_total: int
    candidate_rate: float
    control_rate: float
    difference: float
    one_sided_upper: float
    noninferior: bool
    plus_one_per_100_sensitivity: bool


@dataclass(frozen=True, slots=True)
class AdoptionReport:
    valid: bool
    validation_errors: tuple[str, ...]
    eligible_turns: int
    useful_turns: int
    overall_rate: float
    per_game_rates: Mapping[str, float]
    direct_useful_turn_ids: tuple[str, ...]
    retrospective_useful_turn_ids: tuple[str, ...]
    logical_rejections: int
    counters: Mapping[str, int]
    control_counters: Mapping[str, int]
    malformed_calls: int
    control_malformed_calls: int
    missing_response_comparison: MissingResponseComparison
    gates: Mapping[str, bool]
    passed: bool


@dataclass(frozen=True, slots=True)
class _Operation:
    operation_id: str
    operation: str
    item_id: str
    semantic_key: str
    evidence_indices: tuple[int, ...]
    replacement_item_id: str | None


@dataclass(frozen=True, slots=True)
class _Update:
    base_revision: int
    new_revision: int
    operations: tuple[_Operation, ...]
    used_item_ids: tuple[str, ...]
    planned_action_prefix: tuple[tuple[object, ...], ...]


@dataclass(frozen=True, slots=True)
class _Receipt:
    query_id: str
    item_id: str
    revision: int
    evidence_indices: tuple[int, ...]
    relevant: bool
    issued_before_action: bool


@dataclass(frozen=True, slots=True)
class _Turn:
    session_id: str
    game_id: str
    turn_index: int
    terminal: bool
    raw_response_present: bool
    request_error: bool
    context_retries: int
    call_status: str
    call_source: str
    update: _Update | None
    receipts: tuple[_Receipt, ...]
    actions: tuple[tuple[object, ...], ...]

    @property
    def turn_id(self) -> str:
        return f"{self.session_id}:{self.turn_index}"

    @property
    def eligible(self) -> bool:
        return not self.terminal and bool(self.actions)


@dataclass(slots=True)
class _Item:
    item_id: str
    semantic_key: str
    evidence_indices: tuple[int, ...]
    revision: int
    created_turn: int
    contributors: set[str] = field(default_factory=set)
    tainted_duplicate: bool = False


@dataclass(slots=True)
class _Session:
    revision: int = 0
    items: dict[str, _Item] = field(default_factory=dict)
    seen_semantics: dict[str, str] = field(default_factory=dict)
    operation_ids: set[str] = field(default_factory=set)


def _empty_counts() -> dict[str, int]:
    return {
        "raw_responses": 0,
        "missing_calls": 0,
        "malformed_args": 0,
        "invalid_python": 0,
        "unknown_tools": 0,
        "markup_recoveries": 0,
        "schema_rejections": 0,
        "request_errors": 0,
        "context_retries": 0,
        "actionless_turns": 0,
    }


def _empty_comparison() -> MissingResponseComparison:
    return MissingResponseComparison(0, 0, 0, 0, 0.0, 0.0, 0.0, math.inf, False, False)


def _invalid_report(errors: tuple[str, ...]) -> AdoptionReport:
    empty_counts = MappingProxyType(_empty_counts())
    return AdoptionReport(
        valid=False,
        validation_errors=errors or ("invalid event evidence",),
        eligible_turns=0,
        useful_turns=0,
        overall_rate=0.0,
        per_game_rates=MappingProxyType({}),
        direct_useful_turn_ids=(),
        retrospective_useful_turn_ids=(),
        logical_rejections=0,
        counters=empty_counts,
        control_counters=MappingProxyType(_empty_counts()),
        malformed_calls=0,
        control_malformed_calls=0,
        missing_response_comparison=_empty_comparison(),
        gates=MappingProxyType({}),
        passed=False,
    )


def _bounded_tree(value: object) -> None:
    """Reject cycles, exotic containers/scalars, huge trees and nonfinite floats."""

    stack: list[tuple[object, int]] = [(value, 0)]
    active: set[int] = set()
    exits: list[tuple[int, int]] = []
    nodes = 0
    while stack or exits:
        if exits and (not stack or exits[-1][1] >= len(stack)):
            active.discard(exits.pop()[0])
            continue
        node, depth = stack.pop()
        nodes += 1
        if nodes > MAX_TREE_NODES or depth > MAX_TREE_DEPTH:
            raise _InvalidEvidence("event tree exceeds size or depth bound")
        node_type = type(node)
        if node_type in (str, int, bool, type(None)):
            if node_type is str and len(node) > 512:
                raise _InvalidEvidence("event string exceeds length bound")
            continue
        if node_type is float:
            if not math.isfinite(node):
                raise _InvalidEvidence("non-finite event number")
            continue
        if node_type not in (list, dict):
            raise _InvalidEvidence("event tree contains a non-JSON value")
        identity = id(node)
        if identity in active:
            raise _InvalidEvidence("cyclic event tree")
        active.add(identity)
        children: list[object]
        if node_type is list:
            children = list(node)
        else:
            children = []
            for key, child in node.items():
                if type(key) is not str:
                    raise _InvalidEvidence("event object key is not an exact string")
                children.append(child)
        marker = len(stack)
        exits.append((identity, marker))
        stack.extend((child, depth + 1) for child in children)


def _exact_int(value: object, path: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise _InvalidEvidence(f"{path} must be an exact integer >= {minimum}")
    return value


def _exact_bool(value: object, path: str) -> bool:
    if type(value) is not bool:
        raise _InvalidEvidence(f"{path} must be an exact boolean")
    return value


def _string(value: object, path: str, maximum: int = 128) -> str:
    if type(value) is not str or not value or len(value) > maximum:
        raise _InvalidEvidence(f"{path} must be a nonempty bounded exact string")
    return value


def _identifier(value: object, path: str) -> str:
    result = _string(value, path, 64)
    if _ID_RE.fullmatch(result) is None:
        raise _InvalidEvidence(f"{path} has invalid identifier characters")
    return result


def _exact_keys(value: object, keys: frozenset[str], path: str) -> dict[str, object]:
    if type(value) is not dict or frozenset(value) != keys:
        raise _InvalidEvidence(f"{path} must have the exact frozen schema")
    return value


def _string_list(value: object, path: str, maximum: int) -> tuple[str, ...]:
    if type(value) is not list or len(value) > maximum:
        raise _InvalidEvidence(f"{path} must be a bounded exact list")
    result = tuple(_identifier(item, f"{path}[]") for item in value)
    if len(set(result)) != len(result):
        raise _InvalidEvidence(f"{path} contains duplicates")
    return result


def _evidence(value: object, path: str) -> tuple[int, ...]:
    if type(value) is not list or len(value) > MAX_EVIDENCE:
        raise _InvalidEvidence(f"{path} must be a bounded exact list")
    result = tuple(_exact_int(item, f"{path}[]") for item in value)
    if tuple(sorted(set(result))) != result:
        raise _InvalidEvidence(f"{path} must be sorted and unique")
    return result


def _action(value: object, path: str) -> tuple[object, ...]:
    if type(value) is not dict or "action" not in value:
        raise _InvalidEvidence(f"{path} is not an exact normalized action")
    name = value["action"]
    if type(name) is not str or name not in ACTION_IDS:
        raise _InvalidEvidence(f"{path}.action is unknown")
    if name == "MOUSE":
        if frozenset(value) != {"action", "row", "col"}:
            raise _InvalidEvidence(f"{path} has invalid MOUSE fields")
        row = _exact_int(value["row"], f"{path}.row")
        col = _exact_int(value["col"], f"{path}.col")
        if row > 63 or col > 63:
            raise _InvalidEvidence(f"{path} has out-of-range MOUSE coordinates")
        return (name, row, col)
    if frozenset(value) != {"action"}:
        raise _InvalidEvidence(f"{path} has unexpected action fields")
    return (name,)


def _actions(value: object, path: str) -> tuple[tuple[object, ...], ...]:
    if type(value) is not list or len(value) > MAX_ACTIONS:
        raise _InvalidEvidence(f"{path} must be a bounded exact list")
    return tuple(_action(item, f"{path}[{position}]") for position, item in enumerate(value))


def _parse_operation(value: object, path: str) -> _Operation:
    if type(value) is not dict:
        raise _InvalidEvidence(f"{path} must be an exact object")
    operation = value.get("operation")
    expected = _RETRACT_KEYS if operation == "retract" else _OPERATION_KEYS
    data = _exact_keys(value, expected, path)
    if operation not in {"add", "amend", "retract"}:
        raise _InvalidEvidence(f"{path}.operation is unknown")
    semantic_key = _string(data["semantic_key"], f"{path}.semantic_key", 256)
    replacement: str | None = None
    if operation == "retract":
        raw_replacement = data["replacement_item_id"]
        if raw_replacement is not None:
            replacement = _identifier(raw_replacement, f"{path}.replacement_item_id")
    return _Operation(
        operation_id=_identifier(data["operation_id"], f"{path}.operation_id"),
        operation=operation,
        item_id=_identifier(data["item_id"], f"{path}.item_id"),
        semantic_key=semantic_key,
        evidence_indices=_evidence(data["evidence_indices"], f"{path}.evidence_indices"),
        replacement_item_id=replacement,
    )


def _parse_update(value: object, path: str) -> _Update:
    data = _exact_keys(value, _UPDATE_KEYS, path)
    if _exact_bool(data["accepted"], f"{path}.accepted") is not True:
        raise _InvalidEvidence(f"{path}.accepted must be true for a submitted valid update")
    base = _exact_int(data["base_revision"], f"{path}.base_revision")
    new = _exact_int(data["new_revision"], f"{path}.new_revision")
    if new != base + 1:
        raise _InvalidEvidence(f"{path}.new_revision must equal base_revision + 1")
    raw_operations = data["operations"]
    if type(raw_operations) is not list or len(raw_operations) > MAX_OPERATIONS:
        raise _InvalidEvidence(f"{path}.operations must be a bounded exact list")
    operations = tuple(
        _parse_operation(item, f"{path}.operations[{position}]")
        for position, item in enumerate(raw_operations)
    )
    operation_ids = tuple(operation.operation_id for operation in operations)
    if len(set(operation_ids)) != len(operation_ids):
        raise _InvalidEvidence(f"{path}.operations repeats an operation ID")
    planned = _actions(data["planned_action_prefix"], f"{path}.planned_action_prefix")
    if len(planned) > 8:
        raise _InvalidEvidence(f"{path}.planned_action_prefix exceeds the state contract")
    return _Update(
        base_revision=base,
        new_revision=new,
        operations=operations,
        used_item_ids=_string_list(data["used_item_ids"], f"{path}.used_item_ids", MAX_USED_ITEMS),
        planned_action_prefix=planned,
    )


def _parse_receipt(value: object, path: str) -> _Receipt:
    data = _exact_keys(value, _RECEIPT_KEYS, path)
    return _Receipt(
        query_id=_identifier(data["query_id"], f"{path}.query_id"),
        item_id=_identifier(data["item_id"], f"{path}.item_id"),
        revision=_exact_int(data["revision"], f"{path}.revision"),
        evidence_indices=_evidence(data["evidence_indices"], f"{path}.evidence_indices"),
        relevant=_exact_bool(data["relevant"], f"{path}.relevant"),
        issued_before_action=_exact_bool(data["issued_before_action"], f"{path}.issued_before_action"),
    )


def _parse_turn(value: object, path: str) -> _Turn:
    data = _exact_keys(value, _TURN_KEYS, path)
    if _exact_int(data["schema_version"], f"{path}.schema_version") != SCHEMA_VERSION:
        raise _InvalidEvidence(f"{path}.schema_version is unsupported")
    if data["event_type"] != "decision_turn" or type(data["event_type"]) is not str:
        raise _InvalidEvidence(f"{path}.event_type is unsupported")
    raw = _exact_bool(data["raw_response_present"], f"{path}.raw_response_present")
    request_error = _exact_bool(data["request_error"], f"{path}.request_error")
    status = _string(data["call_status"], f"{path}.call_status", 32)
    source = _string(data["call_source"], f"{path}.call_source", 16)
    if status not in CALL_STATUSES or source not in CALL_SOURCES:
        raise _InvalidEvidence(f"{path} has unknown call status or source")
    if request_error != (status == "request_error"):
        raise _InvalidEvidence(f"{path} has inconsistent request-error evidence")
    if raw != (status not in {"missing", "request_error"}):
        raise _InvalidEvidence(f"{path} has inconsistent raw-response evidence")
    if (source == "none") != (status in {"missing", "request_error"}):
        raise _InvalidEvidence(f"{path} has inconsistent call-source evidence")
    if source == "markup" and status != "valid":
        raise _InvalidEvidence(f"{path} only permits markup source after successful recovery")
    raw_update = data["submitted_update"]
    if raw_update is not None and status != "valid":
        raise _InvalidEvidence(f"{path} attaches an update to a non-valid call")
    update = _parse_update(raw_update, f"{path}.submitted_update") if raw_update is not None else None
    raw_receipts = data["query_receipts"]
    if type(raw_receipts) is not list or len(raw_receipts) > MAX_RECEIPTS:
        raise _InvalidEvidence(f"{path}.query_receipts must be a bounded exact list")
    receipts = tuple(
        _parse_receipt(item, f"{path}.query_receipts[{position}]")
        for position, item in enumerate(raw_receipts)
    )
    query_ids = tuple(receipt.query_id for receipt in receipts)
    if len(set(query_ids)) != len(query_ids):
        raise _InvalidEvidence(f"{path}.query_receipts repeats a query ID")
    return _Turn(
        session_id=_identifier(data["session_id"], f"{path}.session_id"),
        game_id=_identifier(data["game_id"], f"{path}.game_id"),
        turn_index=_exact_int(data["turn_index"], f"{path}.turn_index"),
        terminal=_exact_bool(data["terminal"], f"{path}.terminal"),
        raw_response_present=raw,
        request_error=request_error,
        context_retries=_exact_int(data["context_retries"], f"{path}.context_retries"),
        call_status=status,
        call_source=source,
        update=update,
        receipts=receipts,
        actions=_actions(data["executed_actions"], f"{path}.executed_actions"),
    )


def _parse_events(value: object, name: str) -> tuple[_Turn, ...]:
    _bounded_tree(value)
    if type(value) is not list or not value or len(value) > MAX_EVENTS:
        raise _InvalidEvidence(f"{name} must be a nonempty bounded exact list")
    turns = tuple(_parse_turn(item, f"{name}[{position}]") for position, item in enumerate(value))
    last: dict[str, int] = {}
    keys: set[tuple[str, int]] = set()
    for turn in turns:
        key = (turn.session_id, turn.turn_index)
        if key in keys:
            raise _InvalidEvidence(f"{name} repeats a session/turn key")
        keys.add(key)
        if turn.session_id in last and turn.turn_index <= last[turn.session_id]:
            raise _InvalidEvidence(f"{name} has non-monotonic session turns")
        last[turn.session_id] = turn.turn_index
        if turn.context_retries > MAX_RETRIES:
            raise _InvalidEvidence(f"{name} has an excessive context retry count")
    return turns


def _counts(turns: tuple[_Turn, ...]) -> dict[str, int]:
    result = _empty_counts()
    for turn in turns:
        result["raw_responses"] += int(turn.raw_response_present)
        result["missing_calls"] += int(turn.call_status == "missing")
        result["malformed_args"] += int(turn.call_status == "malformed_args")
        result["invalid_python"] += int(turn.call_status == "invalid_python")
        result["unknown_tools"] += int(turn.call_status == "unknown_tool")
        result["markup_recoveries"] += int(turn.call_source == "markup")
        result["schema_rejections"] += int(turn.call_status == "schema_rejected")
        result["request_errors"] += int(turn.request_error)
        result["context_retries"] += turn.context_retries
        result["actionless_turns"] += int(not turn.actions)
    return result


def _malformed(counts: Mapping[str, int]) -> int:
    return sum(
        counts[key]
        for key in ("malformed_args", "invalid_python", "unknown_tools", "schema_rejections")
    )


def _comparison(candidate_missing: int, candidate_total: int, control_missing: int, control_total: int) -> MissingResponseComparison:
    if candidate_total == 0 or control_total == 0:
        return MissingResponseComparison(
            candidate_missing, candidate_total, control_missing, control_total,
            0.0, 0.0, 0.0, math.inf, False, False,
        )
    candidate_rate = candidate_missing / candidate_total
    control_rate = control_missing / control_total
    difference = candidate_rate - control_rate
    standard_error = math.sqrt(
        candidate_rate * (1.0 - candidate_rate) / candidate_total
        + control_rate * (1.0 - control_rate) / control_total
    )
    upper = difference + ONE_SIDED_Z * standard_error
    return MissingResponseComparison(
        candidate_missing=candidate_missing,
        candidate_total=candidate_total,
        control_missing=control_missing,
        control_total=control_total,
        candidate_rate=candidate_rate,
        control_rate=control_rate,
        difference=difference,
        one_sided_upper=upper,
        noninferior=upper <= 0.0,
        plus_one_per_100_sensitivity=upper <= 0.01,
    )


def _prefix_matches(planned: tuple[tuple[object, ...], ...], actions: tuple[tuple[object, ...], ...]) -> bool:
    return bool(planned) and len(planned) <= len(actions) and actions[: len(planned)] == planned


def _apply_update(session: _Session, turn: _Turn) -> bool:
    """Atomically apply host-attested lifecycle data; false is logical rejection."""

    update = turn.update
    if update is None:
        return True
    if update.base_revision != session.revision:
        return False
    if any(op.operation_id in session.operation_ids for op in update.operations):
        return False
    if any(index > turn.turn_index for op in update.operations for index in op.evidence_indices):
        return False

    items = {
        key: _Item(
            item_id=item.item_id,
            semantic_key=item.semantic_key,
            evidence_indices=item.evidence_indices,
            revision=item.revision,
            created_turn=item.created_turn,
            contributors=set(item.contributors),
            tainted_duplicate=item.tainted_duplicate,
        )
        for key, item in session.items.items()
    }
    semantics = dict(session.seen_semantics)
    deferred_retractions: list[tuple[_Operation, set[str]]] = []
    for operation in update.operations:
        if operation.operation == "add":
            if operation.item_id in items:
                return False
            previous_owner = semantics.get(operation.semantic_key)
            tainted = previous_owner is not None and previous_owner != operation.item_id
            items[operation.item_id] = _Item(
                item_id=operation.item_id,
                semantic_key=operation.semantic_key,
                evidence_indices=operation.evidence_indices,
                revision=update.new_revision,
                created_turn=turn.turn_index,
                contributors={turn.turn_id},
                tainted_duplicate=tainted,
            )
            semantics.setdefault(operation.semantic_key, operation.item_id)
        elif operation.operation == "amend":
            item = items.get(operation.item_id)
            if item is None:
                return False
            previous_owner = semantics.get(operation.semantic_key)
            item.semantic_key = operation.semantic_key
            item.evidence_indices = operation.evidence_indices
            item.revision = update.new_revision
            item.contributors.add(turn.turn_id)
            item.tainted_duplicate |= previous_owner is not None and previous_owner != operation.item_id
            semantics.setdefault(operation.semantic_key, operation.item_id)
        else:
            item = items.get(operation.item_id)
            if item is None or item.semantic_key != operation.semantic_key:
                return False
            del items[operation.item_id]
            if operation.replacement_item_id is not None:
                deferred_retractions.append(
                    (operation, set(item.contributors) | {turn.turn_id})
                )
    for operation, contributors in deferred_retractions:
        replacement = items.get(operation.replacement_item_id or "")
        if replacement is None:
            return False
        replacement.contributors.update(contributors)

    session.items = items
    session.seen_semantics = semantics
    session.operation_ids.update(op.operation_id for op in update.operations)
    session.revision = update.new_revision
    return True


def _direct_reuse(turn: _Turn, session: _Session, prior_items: Mapping[str, _Item]) -> tuple[bool, set[str]]:
    update = turn.update
    if not turn.eligible or update is None or not update.used_item_ids:
        return False, set()
    if not _prefix_matches(update.planned_action_prefix, turn.actions):
        return False, set()
    contributors: set[str] = set()
    found = False
    for used_id in update.used_item_ids:
        item = prior_items.get(used_id)
        if item is None or item.tainted_duplicate or item.created_turn >= turn.turn_index:
            continue
        matching = [
            receipt
            for receipt in turn.receipts
            if receipt.item_id == used_id
            and receipt.revision == item.revision
            and receipt.evidence_indices == item.evidence_indices
            and receipt.relevant
            and receipt.issued_before_action
        ]
        if len(matching) != 1:
            continue
        found = True
        contributors.update(item.contributors)
    return found, contributors


def evaluate_adoption(candidate_events: object, control_events: object) -> AdoptionReport:
    """Validate and project Stage 1 usefulness without ever raising on evidence.

    The one-sided missing-response interval is the deterministic unpooled Wald
    upper bound for ``candidate_rate - control_rate`` at 95% one-sided
    confidence. The frozen zero-margin gate and +0.01 sensitivity are both
    reported; the strict zero-margin result participates in ``passed``.
    """

    try:
        candidate = _parse_events(candidate_events, "candidate_events")
        control = _parse_events(control_events, "control_events")
    except Exception as error:  # total boundary, including malicious objects
        return _invalid_report((str(error) or type(error).__name__,))

    candidate_counts = _counts(candidate)
    control_counts = _counts(control)
    candidate_malformed = _malformed(candidate_counts)
    control_malformed = _malformed(control_counts)
    comparison = _comparison(
        candidate_counts["missing_calls"] + candidate_counts["request_errors"],
        len(candidate),
        control_counts["missing_calls"] + control_counts["request_errors"],
        len(control),
    )

    sessions: dict[str, _Session] = {}
    direct: set[str] = set()
    retrospective: set[str] = set()
    logical_rejections = 0
    eligible_by_game: dict[str, list[str]] = {}
    for turn in candidate:
        session = sessions.setdefault(turn.session_id, _Session())
        prior_items = dict(session.items)
        direct_credit, contributors = _direct_reuse(turn, session, prior_items)
        accepted = _apply_update(session, turn)
        if not accepted:
            logical_rejections += 1
            direct_credit = False
            contributors.clear()
        if turn.eligible:
            eligible_by_game.setdefault(turn.game_id, []).append(turn.turn_id)
        if direct_credit:
            direct.add(turn.turn_id)
            retrospective.update(contributor for contributor in contributors if contributor != turn.turn_id)

    eligible_ids = {turn_id for turn_ids in eligible_by_game.values() for turn_id in turn_ids}
    useful_ids = (direct | retrospective) & eligible_ids
    eligible_count = len(eligible_ids)
    useful_count = len(useful_ids)
    overall_rate = useful_count / eligible_count if eligible_count else 0.0
    per_game = {
        game: sum(turn_id in useful_ids for turn_id in turn_ids) / len(turn_ids)
        for game, turn_ids in sorted(eligible_by_game.items())
    }
    per_game_gate = all(
        len(turn_ids) < 10
        or sum(turn_id in useful_ids for turn_id in turn_ids) / len(turn_ids) >= 0.70
        for turn_ids in eligible_by_game.values()
    )
    early_gate = all(
        len(turn_ids) < 3 or any(turn_id in useful_ids for turn_id in turn_ids[:3])
        for turn_ids in eligible_by_game.values()
    )
    malformed_gate = control_malformed != 0 or candidate_malformed == 0
    gates = {
        "overall_usefulness": eligible_count > 0 and overall_rate >= 0.80,
        "per_game_usefulness": bool(eligible_by_game) and per_game_gate,
        "early_usefulness": bool(eligible_by_game) and early_gate,
        "candidate_malformed": malformed_gate,
        "missing_response_noninferiority": comparison.noninferior,
    }
    return AdoptionReport(
        valid=True,
        validation_errors=(),
        eligible_turns=eligible_count,
        useful_turns=useful_count,
        overall_rate=overall_rate,
        per_game_rates=MappingProxyType(per_game),
        direct_useful_turn_ids=tuple(sorted(direct & eligible_ids)),
        retrospective_useful_turn_ids=tuple(sorted(retrospective & eligible_ids)),
        logical_rejections=logical_rejections,
        counters=MappingProxyType(candidate_counts),
        control_counters=MappingProxyType(control_counts),
        malformed_calls=candidate_malformed,
        control_malformed_calls=control_malformed,
        missing_response_comparison=comparison,
        gates=MappingProxyType(gates),
        passed=all(gates.values()),
    )


__all__ = [
    "AdoptionReport",
    "MissingResponseComparison",
    "evaluate_adoption",
]
