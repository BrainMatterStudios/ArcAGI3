"""Fail-closed Stage 1 adoption and per-attempt reliability evaluation.

Raw model attempts, finalized decision turns, evidence ownership, and issued
query receipts are separate host-authored authorities.  No model-supplied
relevance or timing assertion participates in usefulness credit.

The causal rule is deliberately narrower than semantic proof: only an
authenticated host derivation for a controlled role/action-effect or action
precondition relation can qualify.  This blocks generic metadata citations;
the later contradiction shadow audit remains responsible for testing whether
nominally qualified use truly changes decisions.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import re
from types import MappingProxyType
from typing import Final, Mapping, Protocol, cast
import unicodedata

from submission._qwen38_stage1.typed_state import StateItem, TypedStateLedger


SCHEMA_VERSION: Final = 1
RECEIPT_AUTHORITY: Final = "stage1_evidence_store"
RECEIPT_AUTHORITY_VERSION: Final = 1
NONINFERIORITY_MARGIN: Final = 0.01
ONE_SIDED_Z: Final = 1.6448536269514722
MAX_EVENTS: Final = 100_000
MAX_RECEIPTS: Final = 200_000
MAX_TREE_DEPTH: Final = 9
MAX_TREE_NODES: Final = 1_000_000
MAX_ACTIONS: Final = 32
MAX_RECEIPTS_PER_TURN: Final = 12
MAX_STRING: Final = 512
_MAPPING_PROXY_TYPE: Final = type(MappingProxyType({}))

ATTEMPT_STATUSES: Final = frozenset(
    {
        "valid_tool_call",
        "missing_tool_call",
        "malformed_args",
        "invalid_python",
        "unknown_tool",
        "schema_rejected",
        "request_error",
    }
)
MALFORMED_STATUSES: Final = frozenset(
    {"malformed_args", "invalid_python", "unknown_tool", "schema_rejected"}
)
ACTION_IDS: Final = frozenset(
    {"UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE", "RESET", "ACTION7"}
)
ITEM_KINDS: Final = frozenset(
    {
        "confirmed_rule",
        "hypothesis",
        "goal",
        "subgoal",
        "recent_effect",
        "contradiction",
        "failed_plan",
        "level_geometry",
    }
)
ROLE_EFFECT_RELATIONS: Final = frozenset(
    {"moves", "opens", "consumes", "reveals", "changes", "reaches"}
)
PRECONDITION_RELATIONS: Final = frozenset({"blocks", "requires"})
GROUNDED_ITEM_KINDS: Final = frozenset(
    {
        "confirmed_rule",
        "recent_effect",
        "contradiction",
        "failed_plan",
        "level_geometry",
    }
)
_ID_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_DIGEST_RE: Final = re.compile(r"^[0-9a-f]{64}$")

_ATTEMPT_KEYS: Final = frozenset(
    {
        "schema_version",
        "event_type",
        "session_id",
        "game_id",
        "turn_id",
        "attempt_index",
        "attempt_kind",
        "request_sequence",
        "response_sequence",
        "raw_response_present",
        "status",
        "call_source",
    }
)
_TURN_KEYS: Final = frozenset(
    {
        "schema_version",
        "event_type",
        "session_id",
        "game_id",
        "turn_id",
        "terminal",
        "accepted_attempt_index",
        "action_attempt_index",
        "observed_through_transition",
        "accepted_update",
        "receipt_ids",
        "executed_actions",
        "finalization_sequence",
        "first_action_sequence",
        "completion_sequence",
        "lifecycle_events",
        "action_outcome_ids",
    }
)
_RECEIPT_KEYS: Final = frozenset(
    {
        "schema_version",
        "authority",
        "authority_version",
        "receipt_id",
        "session_id",
        "game_id",
        "turn_id",
        "attempt_index",
        "typed_state_revision",
        "evidence_snapshot_revision",
        "query_kind",
        "canonical_args_digest",
        "result_digest",
        "result_payload",
        "decision_binding_digest",
        "issued_sequence",
        "item_id",
        "item_identity",
        "evidence_indices",
    }
)
_REGISTRY_KEYS: Final = frozenset(
    {
        "schema_version",
        "authority",
        "authority_version",
        "query_receipts",
        "action_outcomes",
        "engine_events",
        "registry_mac",
    }
)
_IDENTITY_KEYS: Final = frozenset(
    {"item_kind", "scope", "statement", "subject_role", "relation", "condition"}
)
_OWNER_KEYS: Final = frozenset({"transition_index", "session_id", "game_id"})
_ROOT_UPDATE_KEYS: Final = frozenset(
    {
        "schema_version",
        "base_revision",
        "observed_through_transition",
        "operations",
        "used_item_ids",
        "planned_action_prefix",
        "predicted_effect",
    }
)
_ITEM_REQUIRED: Final = frozenset(
    {"item_id", "item_kind", "scope", "statement", "evidence_indices"}
)
_ITEM_OPTIONAL: Final = frozenset({"subject_role", "relation", "condition"})
_CLEAR_KEYS: Final = frozenset(
    {
        "event",
        "reason",
        "base_revision",
        "new_revision",
        "applied_sequence",
        "authority_event_id",
    }
)
_QUERY_RESULT_KEYS: Final = frozenset(
    {
        "derivation",
        "item_id",
        "item_identity",
        "evidence_indices",
        "action",
        "applicable_condition_action",
        "role",
        "relation",
        "predicted_effect_signature",
        "effect",
        "effect_signature",
    }
)
_OUTCOME_KEYS: Final = frozenset(
    {
        "schema_version",
        "authority",
        "authority_version",
        "outcome_id",
        "session_id",
        "game_id",
        "turn_id",
        "attempt_index",
        "action_index",
        "issued_sequence",
        "result_digest",
        "result_payload",
    }
)
_OUTCOME_RESULT_KEYS: Final = frozenset(
    {"action", "transition_index", "reset", "level_completed", "terminal"}
)
_EFFECT_KEYS: Final = frozenset(
    {
        "transition_index",
        "action",
        "before_frame_digest",
        "after_frame_digest",
        "changed",
    }
)
_TERMINAL_KEYS: Final = frozenset({"done", "game_over", "run_complete"})
_ENGINE_EVENT_KEYS: Final = frozenset(
    {
        "schema_version",
        "authority",
        "authority_version",
        "event_id",
        "session_id",
        "game_id",
        "issued_sequence",
        "result_digest",
        "result_payload",
    }
)
_ENGINE_EVENT_RESULT_KEYS: Final = frozenset(
    {"event", "trigger", "after_turn_id"}
)


class _InvalidEvidence(ValueError):
    pass


class RegistryVerifier(Protocol):
    """Narrow, domain-fixed, one-use registry authentication capability."""

    def verify_registry(self, registry: object) -> str | None: ...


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
    noninferiority_margin: float
    noninferior: bool
    zero_margin_noninferior: bool
    sensitivity_candidate_missing: int
    sensitivity_candidate_total: int
    sensitivity_one_sided_upper: float
    plus_one_per_100_sensitivity: bool


@dataclass(frozen=True, slots=True)
class AdoptionReport:
    valid: bool
    validation_errors: tuple[str, ...]
    attempt_count: int
    finalized_turn_count: int
    eligible_turns: int
    useful_turns: int
    overall_rate: float
    per_game_rates: Mapping[str, float]
    direct_useful_turn_ids: tuple[str, ...]
    retrospective_useful_turn_ids: tuple[str, ...]
    counters: Mapping[str, int]
    control_counters: Mapping[str, int]
    malformed_calls: int
    control_malformed_calls: int
    missing_response_comparison: MissingResponseComparison
    gates: Mapping[str, bool]
    passed: bool


@dataclass(frozen=True, slots=True)
class CandidateAdoptionReport:
    """One authenticated session/game's candidate-local integer projection."""

    valid: bool
    validation_errors: tuple[str, ...]
    session_id: str
    game_id: str
    session_seal_sha256: str
    attempt_count: int
    finalized_turn_count: int
    eligible_turns: int
    useful_turns: int
    eligible_turn_ids: tuple[str, ...]
    eligible_completion_order: tuple[tuple[int, str], ...]
    direct_useful_turn_ids: tuple[str, ...]
    retrospective_useful_turn_ids: tuple[str, ...]
    useful_turn_ids: tuple[str, ...]
    counters: Mapping[str, int]
    local_gates: Mapping[str, bool]


@dataclass(frozen=True, slots=True)
class _Attempt:
    session_id: str
    game_id: str
    turn_id: int
    attempt_index: int
    attempt_kind: str
    request_sequence: int
    response_sequence: int | None
    raw_response_present: bool
    status: str
    call_source: str


@dataclass(frozen=True, slots=True)
class _Identity:
    item_kind: str
    scope: str
    statement: str
    subject_role: str | None
    relation: str | None
    condition: str | None

    def json_value(self) -> dict[str, object]:
        return {
            "item_kind": self.item_kind,
            "scope": self.scope,
            "statement": self.statement,
            "subject_role": self.subject_role,
            "relation": self.relation,
            "condition": self.condition,
        }


@dataclass(frozen=True, slots=True)
class _ParsedItem:
    item_id: str
    identity: _Identity
    evidence_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Operation:
    verb: str
    item_id: str
    item: _ParsedItem | None
    supersedes: tuple[str, ...]
    supersedes_current: bool


@dataclass(frozen=True, slots=True)
class _Update:
    raw: dict[str, object]
    base_revision: int
    observed: int
    operations: tuple[_Operation, ...]
    used_item_ids: tuple[str, ...]
    planned_actions: tuple[tuple[object, ...], ...]
    planned_actions_json: tuple[dict[str, object], ...]
    predicted_effect: str


@dataclass(frozen=True, slots=True)
class _Lifecycle:
    reason: str
    base_revision: int
    new_revision: int
    applied_sequence: int
    authority_event_id: str | None


@dataclass(frozen=True, slots=True)
class _Turn:
    session_id: str
    game_id: str
    turn_id: int
    terminal: bool
    accepted_attempt_index: int | None
    action_attempt_index: int | None
    observed: int
    update: _Update | None
    receipt_ids: tuple[str, ...]
    actions: tuple[tuple[object, ...], ...]
    finalization_sequence: int
    first_action_sequence: int | None
    completion_sequence: int
    lifecycle: tuple[_Lifecycle, ...]
    action_outcome_ids: tuple[str, ...]

    @property
    def key(self) -> tuple[str, int]:
        return (self.session_id, self.turn_id)

    @property
    def display_id(self) -> str:
        return f"{self.session_id}:{self.turn_id}"

    @property
    def eligible(self) -> bool:
        return bool(self.actions)


@dataclass(frozen=True, slots=True)
class _Receipt:
    receipt_id: str
    session_id: str
    game_id: str
    turn_id: int
    attempt_index: int
    typed_state_revision: int
    evidence_snapshot_revision: int
    query_kind: str
    canonical_args_digest: str
    result_digest: str
    decision_binding_digest: str
    issued_sequence: int
    item_id: str
    item_identity: _Identity
    evidence_indices: tuple[int, ...]
    result_action: tuple[object, ...]
    applicable_condition_action: tuple[object, ...]
    result_role: str | None
    result_relation: str
    result_predicted_effect_signature: str
    effect_transition_index: int
    effect_action: tuple[object, ...]
    before_frame_digest: str
    after_frame_digest: str
    effect_changed: bool
    effect_signature: str


@dataclass(frozen=True, slots=True)
class _ActionOutcome:
    outcome_id: str
    session_id: str
    game_id: str
    turn_id: int
    attempt_index: int
    action_index: int
    issued_sequence: int
    action: tuple[object, ...]
    transition_index: int
    reset: bool
    level_completed: bool
    done: bool
    game_over: bool
    run_complete: bool


@dataclass(frozen=True, slots=True)
class _EngineEvent:
    event_id: str
    session_id: str
    game_id: str
    issued_sequence: int
    after_turn_id: int


@dataclass(slots=True)
class _Projection:
    ledger: TypedStateLedger
    lineage: dict[str, set[str]] = field(default_factory=dict)


def _counts_template() -> dict[str, int]:
    return {
        "raw_responses": 0,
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


def _empty_comparison() -> MissingResponseComparison:
    return MissingResponseComparison(
        candidate_missing=0,
        candidate_total=0,
        control_missing=0,
        control_total=0,
        candidate_rate=0.0,
        control_rate=0.0,
        difference=0.0,
        one_sided_upper=math.inf,
        noninferiority_margin=NONINFERIORITY_MARGIN,
        noninferior=False,
        zero_margin_noninferior=False,
        sensitivity_candidate_missing=0,
        sensitivity_candidate_total=0,
        sensitivity_one_sided_upper=math.inf,
        plus_one_per_100_sensitivity=False,
    )


def _invalid(error: object) -> AdoptionReport:
    message = str(error) if isinstance(error, (_InvalidEvidence, str)) else type(error).__name__
    return AdoptionReport(
        valid=False,
        validation_errors=(message or "invalid evidence",),
        attempt_count=0,
        finalized_turn_count=0,
        eligible_turns=0,
        useful_turns=0,
        overall_rate=0.0,
        per_game_rates=MappingProxyType({}),
        direct_useful_turn_ids=(),
        retrospective_useful_turn_ids=(),
        counters=MappingProxyType(_counts_template()),
        control_counters=MappingProxyType(_counts_template()),
        malformed_calls=0,
        control_malformed_calls=0,
        missing_response_comparison=_empty_comparison(),
        gates=MappingProxyType({}),
        passed=False,
    )


def _invalid_candidate(error: object) -> CandidateAdoptionReport:
    message = str(error) if isinstance(error, (_InvalidEvidence, str)) else type(error).__name__
    return CandidateAdoptionReport(
        valid=False,
        validation_errors=(message or "invalid evidence",),
        session_id="",
        game_id="",
        session_seal_sha256="",
        attempt_count=0,
        finalized_turn_count=0,
        eligible_turns=0,
        useful_turns=0,
        eligible_turn_ids=(),
        eligible_completion_order=(),
        direct_useful_turn_ids=(),
        retrospective_useful_turn_ids=(),
        useful_turn_ids=(),
        counters=MappingProxyType(_counts_template()),
        local_gates=MappingProxyType({}),
    )


def _bounded_tree(value: object) -> None:
    stack: list[tuple[object, int, bool]] = [(value, 0, False)]
    active: set[int] = set()
    nodes = 0
    while stack:
        node, depth, exiting = stack.pop()
        if exiting:
            active.discard(id(node))
            continue
        nodes += 1
        if nodes > MAX_TREE_NODES or depth > MAX_TREE_DEPTH:
            raise _InvalidEvidence("evidence tree exceeds its frozen bound")
        kind = type(node)
        if kind in (type(None), bool, int):
            continue
        if kind is float:
            if not math.isfinite(node):
                raise _InvalidEvidence("non-finite evidence number")
            continue
        if kind is str:
            if len(node) > MAX_STRING:
                raise _InvalidEvidence("evidence string exceeds its frozen bound")
            continue
        if kind not in (list, dict):
            raise _InvalidEvidence("non-JSON evidence value")
        if id(node) in active:
            raise _InvalidEvidence("cyclic evidence tree")
        active.add(id(node))
        stack.append((node, depth, True))
        children: list[object]
        if kind is list:
            children = list(node)
        else:
            children = []
            for key, child in node.items():
                if type(key) is not str:
                    raise _InvalidEvidence("non-string evidence object key")
                children.append(child)
        stack.extend((child, depth + 1, False) for child in children)


def _keys(value: object, expected: frozenset[str], path: str) -> dict[str, object]:
    if type(value) is not dict or frozenset(value) != expected:
        raise _InvalidEvidence(f"{path} does not match its exact schema")
    return value


def _integer(value: object, path: str) -> int:
    if type(value) is not int or value < 0:
        raise _InvalidEvidence(f"{path} must be an exact nonnegative integer")
    return value


def _boolean(value: object, path: str) -> bool:
    if type(value) is not bool:
        raise _InvalidEvidence(f"{path} must be an exact boolean")
    return value


def _text(value: object, path: str, *, empty: bool = False) -> str:
    if type(value) is not str or len(value) > MAX_STRING or (not empty and not value):
        raise _InvalidEvidence(f"{path} must be a bounded exact string")
    return value


def _identifier(value: object, path: str) -> str:
    result = _text(value, path)
    if _ID_RE.fullmatch(result) is None:
        raise _InvalidEvidence(f"{path} is not a canonical identifier")
    return result


def _digest_text(value: object, path: str) -> str:
    result = _text(value, path)
    if _DIGEST_RE.fullmatch(result) is None:
        raise _InvalidEvidence(f"{path} is not a lowercase SHA-256 digest")
    return result


def _id_list(value: object, path: str, maximum: int) -> tuple[str, ...]:
    if type(value) is not list or len(value) > maximum:
        raise _InvalidEvidence(f"{path} must be a bounded exact list")
    result = tuple(_identifier(item, f"{path}[]") for item in value)
    if len(set(result)) != len(result):
        raise _InvalidEvidence(f"{path} contains duplicates")
    return result


def _indices(value: object, path: str) -> tuple[int, ...]:
    if type(value) is not list or len(value) > 8:
        raise _InvalidEvidence(f"{path} must be a bounded exact list")
    result = tuple(_integer(item, f"{path}[]") for item in value)
    if tuple(sorted(set(result))) != result:
        raise _InvalidEvidence(f"{path} must be sorted and unique")
    return result


def _canonical_text(value: str | None) -> str | None:
    if value is None:
        return None
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _identity_from_values(values: Mapping[str, object], path: str) -> _Identity:
    kind = _text(values["item_kind"], f"{path}.item_kind")
    scope = _text(values["scope"], f"{path}.scope")
    if kind not in ITEM_KINDS or scope not in {"game", "level"}:
        raise _InvalidEvidence(f"{path} has unknown item kind or scope")
    controlled: dict[str, str | None] = {}
    for key in ("subject_role", "relation", "condition"):
        value = values[key]
        controlled[key] = None if value is None else _text(value, f"{path}.{key}")
    return _Identity(
        item_kind=kind,
        scope=scope,
        statement=_canonical_text(_text(values["statement"], f"{path}.statement")) or "",
        subject_role=_canonical_text(controlled["subject_role"]),
        relation=_canonical_text(controlled["relation"]),
        condition=_canonical_text(controlled["condition"]),
    )


def _parse_item(value: object, path: str) -> _ParsedItem:
    if type(value) is not dict:
        raise _InvalidEvidence(f"{path} must be an exact object")
    keys = frozenset(value)
    if not _ITEM_REQUIRED <= keys or not keys <= _ITEM_REQUIRED | _ITEM_OPTIONAL:
        raise _InvalidEvidence(f"{path} has missing or unknown item keys")
    normalized = dict(value)
    for key in _ITEM_OPTIONAL:
        normalized.setdefault(key, None)
    return _ParsedItem(
        item_id=_identifier(value["item_id"], f"{path}.item_id"),
        identity=_identity_from_values(normalized, path),
        evidence_indices=_indices(value["evidence_indices"], f"{path}.evidence_indices"),
    )


def _parse_action(value: object, path: str) -> tuple[object, ...]:
    if type(value) is not dict or type(value.get("action")) is not str:
        raise _InvalidEvidence(f"{path} is not a normalized action")
    name = value["action"]
    if name not in ACTION_IDS:
        raise _InvalidEvidence(f"{path} has an unknown action")
    if name == "MOUSE":
        if frozenset(value) != {"action", "row", "col"}:
            raise _InvalidEvidence(f"{path} has invalid MOUSE keys")
        row = _integer(value["row"], f"{path}.row")
        col = _integer(value["col"], f"{path}.col")
        if row > 63 or col > 63:
            raise _InvalidEvidence(f"{path} has out-of-range MOUSE coordinates")
        return (name, row, col)
    if frozenset(value) != {"action"}:
        raise _InvalidEvidence(f"{path} has unknown action keys")
    return (name,)


def _actions(value: object, path: str, maximum: int = MAX_ACTIONS) -> tuple[tuple[object, ...], ...]:
    if type(value) is not list or len(value) > maximum:
        raise _InvalidEvidence(f"{path} must be a bounded exact list")
    return tuple(_parse_action(item, f"{path}[{index}]") for index, item in enumerate(value))


def _parse_operation(value: object, path: str) -> _Operation:
    if type(value) is not dict or type(value.get("operation")) is not str:
        raise _InvalidEvidence(f"{path} is not an operation")
    verb = value["operation"]
    if verb == "retract":
        data = _keys(value, frozenset({"operation", "item_id"}), path)
        return _Operation("retract", _identifier(data["item_id"], f"{path}.item_id"), None, (), False)
    if verb not in {"add", "amend"}:
        raise _InvalidEvidence(f"{path}.operation is unknown")
    allowed = {"operation", "item", "supersedes_item_ids"}
    required = {"operation", "item"}
    if verb == "amend":
        allowed.update({"item_id", "supersedes_current"})
        required.add("item_id")
    if not required <= set(value) or not set(value) <= allowed:
        raise _InvalidEvidence(f"{path} has invalid operation keys")
    item = _parse_item(value["item"], f"{path}.item")
    target = item.item_id
    if verb == "amend":
        target = _identifier(value["item_id"], f"{path}.item_id")
        if target != item.item_id:
            raise _InvalidEvidence(f"{path} amendment IDs disagree")
    supersedes = _id_list(value.get("supersedes_item_ids", []), f"{path}.supersedes_item_ids", 6)
    marker = value.get("supersedes_current", False)
    if "supersedes_current" in value and _boolean(marker, f"{path}.supersedes_current") is not True:
        raise _InvalidEvidence(f"{path}.supersedes_current may only be true")
    return _Operation(verb, target, item, supersedes, marker is True)


def _parse_update(value: object, path: str) -> _Update:
    data = _keys(value, _ROOT_UPDATE_KEYS, path)
    if _integer(data["schema_version"], f"{path}.schema_version") != SCHEMA_VERSION:
        raise _InvalidEvidence(f"{path}.schema_version is unsupported")
    operations_raw = data["operations"]
    if type(operations_raw) is not list or len(operations_raw) > 6:
        raise _InvalidEvidence(f"{path}.operations is not a bounded exact list")
    actions_raw = data["planned_action_prefix"]
    actions = _actions(actions_raw, f"{path}.planned_action_prefix", 8)
    return _Update(
        raw=copy.deepcopy(data),
        base_revision=_integer(data["base_revision"], f"{path}.base_revision"),
        observed=_integer(data["observed_through_transition"], f"{path}.observed_through_transition"),
        operations=tuple(
            _parse_operation(operation, f"{path}.operations[{index}]")
            for index, operation in enumerate(operations_raw)
        ),
        used_item_ids=_id_list(data["used_item_ids"], f"{path}.used_item_ids", 6),
        planned_actions=actions,
        planned_actions_json=tuple(dict(action) for action in actions_raw),
        predicted_effect=_text(data["predicted_effect"], f"{path}.predicted_effect", empty=True),
    )


def _parse_attempt(value: object, path: str) -> _Attempt:
    data = _keys(value, _ATTEMPT_KEYS, path)
    if _integer(data["schema_version"], f"{path}.schema_version") != SCHEMA_VERSION or data["event_type"] != "model_attempt":
        raise _InvalidEvidence(f"{path} has an unsupported envelope")
    status = _text(data["status"], f"{path}.status")
    source = _text(data["call_source"], f"{path}.call_source")
    attempt_kind = _text(data["attempt_kind"], f"{path}.attempt_kind")
    if status not in ATTEMPT_STATUSES or source not in {"native", "markup", "none"}:
        raise _InvalidEvidence(f"{path} has an unsupported outcome")
    if attempt_kind not in {"initial", "tool_continuation", "context_retry"}:
        raise _InvalidEvidence(f"{path} has an unsupported attempt kind")
    raw = _boolean(data["raw_response_present"], f"{path}.raw_response_present")
    request = _integer(data["request_sequence"], f"{path}.request_sequence")
    response_raw = data["response_sequence"]
    response = None if response_raw is None else _integer(response_raw, f"{path}.response_sequence")
    if status == "request_error":
        if raw or response is not None or source != "none":
            raise _InvalidEvidence(f"{path} request-error evidence is inconsistent")
    else:
        if not raw or response is None or response <= request:
            raise _InvalidEvidence(f"{path} raw-completion evidence is inconsistent")
        if status == "missing_tool_call" and source != "none":
            raise _InvalidEvidence(f"{path} missing-call source is inconsistent")
        if status not in {"missing_tool_call", "request_error"} and source == "none":
            raise _InvalidEvidence(f"{path} parsed-call source is inconsistent")
    return _Attempt(
        session_id=_identifier(data["session_id"], f"{path}.session_id"),
        game_id=_identifier(data["game_id"], f"{path}.game_id"),
        turn_id=_integer(data["turn_id"], f"{path}.turn_id"),
        attempt_index=_integer(data["attempt_index"], f"{path}.attempt_index"),
        attempt_kind=attempt_kind,
        request_sequence=request,
        response_sequence=response,
        raw_response_present=raw,
        status=status,
        call_source=source,
    )


def _parse_lifecycle(value: object, path: str) -> _Lifecycle:
    data = _keys(value, _CLEAR_KEYS, path)
    if data["event"] != "clear_level" or data["reason"] not in {
        "level_transition",
        "reset",
        "engine_auto_reset",
    }:
        raise _InvalidEvidence(f"{path} has an unsupported lifecycle event")
    base = _integer(data["base_revision"], f"{path}.base_revision")
    new = _integer(data["new_revision"], f"{path}.new_revision")
    if new != base + 1:
        raise _InvalidEvidence(f"{path} lifecycle revision is not contiguous")
    authority_raw = data["authority_event_id"]
    authority_event_id = (
        None
        if authority_raw is None
        else _identifier(authority_raw, f"{path}.authority_event_id")
    )
    return _Lifecycle(
        str(data["reason"]),
        base,
        new,
        _integer(data["applied_sequence"], f"{path}.applied_sequence"),
        authority_event_id,
    )


def _parse_turn(value: object, path: str) -> _Turn:
    data = _keys(value, _TURN_KEYS, path)
    if _integer(data["schema_version"], f"{path}.schema_version") != SCHEMA_VERSION or data["event_type"] != "finalized_turn":
        raise _InvalidEvidence(f"{path} has an unsupported envelope")
    accepted_raw = data["accepted_attempt_index"]
    accepted = None if accepted_raw is None else _integer(accepted_raw, f"{path}.accepted_attempt_index")
    action_attempt_raw = data["action_attempt_index"]
    action_attempt = (
        None
        if action_attempt_raw is None
        else _integer(action_attempt_raw, f"{path}.action_attempt_index")
    )
    update = None if data["accepted_update"] is None else _parse_update(data["accepted_update"], f"{path}.accepted_update")
    actions = _actions(data["executed_actions"], f"{path}.executed_actions")
    first_raw = data["first_action_sequence"]
    first = None if first_raw is None else _integer(first_raw, f"{path}.first_action_sequence")
    finalization = _integer(data["finalization_sequence"], f"{path}.finalization_sequence")
    if bool(actions) != (first is not None) or (first is not None and first <= finalization):
        raise _InvalidEvidence(f"{path} action timing is inconsistent")
    completion = _integer(data["completion_sequence"], f"{path}.completion_sequence")
    if completion <= (first if first is not None else finalization):
        raise _InvalidEvidence(f"{path} completion timing is inconsistent")
    outcome_ids = _id_list(
        data["action_outcome_ids"], f"{path}.action_outcome_ids", MAX_ACTIONS
    )
    if len(outcome_ids) != len(actions):
        raise _InvalidEvidence(f"{path} must bind exactly one outcome per action")
    lifecycle_raw = data["lifecycle_events"]
    if type(lifecycle_raw) is not list or len(lifecycle_raw) > 1:
        raise _InvalidEvidence(f"{path}.lifecycle_events must be a bounded exact list")
    return _Turn(
        session_id=_identifier(data["session_id"], f"{path}.session_id"),
        game_id=_identifier(data["game_id"], f"{path}.game_id"),
        turn_id=_integer(data["turn_id"], f"{path}.turn_id"),
        terminal=_boolean(data["terminal"], f"{path}.terminal"),
        accepted_attempt_index=accepted,
        action_attempt_index=action_attempt,
        observed=_integer(data["observed_through_transition"], f"{path}.observed_through_transition"),
        update=update,
        receipt_ids=_id_list(data["receipt_ids"], f"{path}.receipt_ids", MAX_RECEIPTS_PER_TURN),
        actions=actions,
        finalization_sequence=finalization,
        first_action_sequence=first,
        completion_sequence=completion,
        lifecycle=tuple(
            _parse_lifecycle(event, f"{path}.lifecycle_events[{index}]")
            for index, event in enumerate(lifecycle_raw)
        ),
        action_outcome_ids=outcome_ids,
    )


def _parse_identity(value: object, path: str) -> _Identity:
    data = _keys(value, _IDENTITY_KEYS, path)
    identity = _identity_from_values(data, path)
    if identity.json_value() != data:
        raise _InvalidEvidence(f"{path} is not already in canonical typed-state form")
    return identity


def _parse_receipt(value: object, path: str) -> _Receipt:
    data = _keys(value, _RECEIPT_KEYS, path)
    if _integer(data["schema_version"], f"{path}.schema_version") != SCHEMA_VERSION:
        raise _InvalidEvidence(f"{path}.schema_version is unsupported")
    if data["authority"] != RECEIPT_AUTHORITY or _integer(data["authority_version"], f"{path}.authority_version") != RECEIPT_AUTHORITY_VERSION:
        raise _InvalidEvidence(f"{path} has untrusted receipt authority")
    kind = _text(data["query_kind"], f"{path}.query_kind")
    if kind not in {"role_action_effect", "action_precondition"}:
        raise _InvalidEvidence(f"{path}.query_kind is unsupported")
    evidence_indices = _indices(data["evidence_indices"], f"{path}.evidence_indices")
    evidence_snapshot_revision = _integer(
        data["evidence_snapshot_revision"],
        f"{path}.evidence_snapshot_revision",
    )
    if any(index >= evidence_snapshot_revision for index in evidence_indices):
        raise _InvalidEvidence(f"{path} cites evidence outside its store revision")
    identity = _parse_identity(data["item_identity"], f"{path}.item_identity")
    result = _keys(data["result_payload"], _QUERY_RESULT_KEYS, f"{path}.result_payload")
    if result["derivation"] != "host_typed_query_v1":
        raise _InvalidEvidence(f"{path} has an unsupported host derivation")
    result_identity = _parse_identity(
        result["item_identity"], f"{path}.result_payload.item_identity"
    )
    result_evidence = _indices(
        result["evidence_indices"], f"{path}.result_payload.evidence_indices"
    )
    result_role_raw = result["role"]
    result_role = (
        None
        if result_role_raw is None
        else _text(result_role_raw, f"{path}.result_payload.role")
    )
    if result_role is not None and _canonical_text(result_role) != result_role:
        raise _InvalidEvidence(f"{path}.result_payload.role is not canonical")
    result_relation = _text(result["relation"], f"{path}.result_payload.relation")
    if _canonical_text(result_relation) != result_relation:
        raise _InvalidEvidence(f"{path}.result_payload.relation is not canonical")
    receipt_id = _identifier(data["receipt_id"], f"{path}.receipt_id")
    item_id = _identifier(data["item_id"], f"{path}.item_id")
    result_item_id = _identifier(
        result["item_id"], f"{path}.result_payload.item_id"
    )
    result_digest = _digest_text(data["result_digest"], f"{path}.result_digest")
    if result_digest != _digest(result):
        raise _InvalidEvidence(f"{path}.result_digest does not bind its exact payload")
    if (
        result_item_id != item_id
        or result_identity != identity
        or result_evidence != evidence_indices
    ):
        raise _InvalidEvidence(f"{path} receipt envelope and result payload disagree")
    effect = _keys(result["effect"], _EFFECT_KEYS, f"{path}.result_payload.effect")
    effect_signature = _digest_text(
        result["effect_signature"], f"{path}.result_payload.effect_signature"
    )
    if effect_signature != _digest(effect):
        raise _InvalidEvidence(f"{path} effect signature does not bind its payload")
    return _Receipt(
        receipt_id=receipt_id,
        session_id=_identifier(data["session_id"], f"{path}.session_id"),
        game_id=_identifier(data["game_id"], f"{path}.game_id"),
        turn_id=_integer(data["turn_id"], f"{path}.turn_id"),
        attempt_index=_integer(data["attempt_index"], f"{path}.attempt_index"),
        typed_state_revision=_integer(
            data["typed_state_revision"], f"{path}.typed_state_revision"
        ),
        evidence_snapshot_revision=evidence_snapshot_revision,
        query_kind=kind,
        canonical_args_digest=_digest_text(data["canonical_args_digest"], f"{path}.canonical_args_digest"),
        result_digest=result_digest,
        decision_binding_digest=_digest_text(data["decision_binding_digest"], f"{path}.decision_binding_digest"),
        issued_sequence=_integer(data["issued_sequence"], f"{path}.issued_sequence"),
        item_id=item_id,
        item_identity=identity,
        evidence_indices=evidence_indices,
        result_action=_parse_action(result["action"], f"{path}.result_payload.action"),
        applicable_condition_action=_parse_action(
            result["applicable_condition_action"],
            f"{path}.result_payload.applicable_condition_action",
        ),
        result_role=result_role,
        result_relation=result_relation,
        result_predicted_effect_signature=_digest_text(
            result["predicted_effect_signature"],
            f"{path}.result_payload.predicted_effect_signature",
        ),
        effect_transition_index=_integer(
            effect["transition_index"],
            f"{path}.result_payload.effect.transition_index",
        ),
        effect_action=_parse_action(
            effect["action"], f"{path}.result_payload.effect.action"
        ),
        before_frame_digest=_digest_text(
            effect["before_frame_digest"],
            f"{path}.result_payload.effect.before_frame_digest",
        ),
        after_frame_digest=_digest_text(
            effect["after_frame_digest"],
            f"{path}.result_payload.effect.after_frame_digest",
        ),
        effect_changed=_boolean(
            effect["changed"], f"{path}.result_payload.effect.changed"
        ),
        effect_signature=effect_signature,
    )


def _parse_outcome(value: object, path: str) -> _ActionOutcome:
    data = _keys(value, _OUTCOME_KEYS, path)
    if _integer(data["schema_version"], f"{path}.schema_version") != SCHEMA_VERSION:
        raise _InvalidEvidence(f"{path}.schema_version is unsupported")
    if data["authority"] != RECEIPT_AUTHORITY or _integer(
        data["authority_version"], f"{path}.authority_version"
    ) != RECEIPT_AUTHORITY_VERSION:
        raise _InvalidEvidence(f"{path} has untrusted outcome authority")
    payload = _keys(data["result_payload"], _OUTCOME_RESULT_KEYS, f"{path}.result_payload")
    result_digest = _digest_text(data["result_digest"], f"{path}.result_digest")
    if result_digest != _digest(payload):
        raise _InvalidEvidence(f"{path}.result_digest does not bind its exact payload")
    action = _parse_action(payload["action"], f"{path}.result_payload.action")
    reset = _boolean(payload["reset"], f"{path}.result_payload.reset")
    level_completed = _boolean(
        payload["level_completed"], f"{path}.result_payload.level_completed"
    )
    terminal = _keys(
        payload["terminal"], _TERMINAL_KEYS, f"{path}.result_payload.terminal"
    )
    done = _boolean(terminal["done"], f"{path}.result_payload.terminal.done")
    game_over = _boolean(
        terminal["game_over"], f"{path}.result_payload.terminal.game_over"
    )
    run_complete = _boolean(
        terminal["run_complete"], f"{path}.result_payload.terminal.run_complete"
    )
    if done != run_complete:
        raise _InvalidEvidence(f"{path} done and run_complete must agree exactly")
    if game_over and (done or run_complete):
        raise _InvalidEvidence(f"{path} game_over is mutually exclusive with run completion")
    if level_completed and (done or game_over or run_complete):
        raise _InvalidEvidence(f"{path} level completion cannot also terminate the run")
    if reset and (level_completed or done or game_over or run_complete):
        raise _InvalidEvidence(f"{path} RESET must remain a nonterminal continuation")
    if reset != (action == ("RESET",)):
        raise _InvalidEvidence(f"{path} RESET outcome disagrees with its action")
    return _ActionOutcome(
        outcome_id=_identifier(data["outcome_id"], f"{path}.outcome_id"),
        session_id=_identifier(data["session_id"], f"{path}.session_id"),
        game_id=_identifier(data["game_id"], f"{path}.game_id"),
        turn_id=_integer(data["turn_id"], f"{path}.turn_id"),
        attempt_index=_integer(data["attempt_index"], f"{path}.attempt_index"),
        action_index=_integer(data["action_index"], f"{path}.action_index"),
        issued_sequence=_integer(data["issued_sequence"], f"{path}.issued_sequence"),
        action=action,
        transition_index=_integer(
            payload["transition_index"], f"{path}.result_payload.transition_index"
        ),
        reset=reset,
        level_completed=level_completed,
        done=done,
        game_over=game_over,
        run_complete=run_complete,
    )


def _parse_engine_event(value: object, path: str) -> _EngineEvent:
    data = _keys(value, _ENGINE_EVENT_KEYS, path)
    if _integer(data["schema_version"], f"{path}.schema_version") != SCHEMA_VERSION:
        raise _InvalidEvidence(f"{path}.schema_version is unsupported")
    if data["authority"] != RECEIPT_AUTHORITY or _integer(
        data["authority_version"], f"{path}.authority_version"
    ) != RECEIPT_AUTHORITY_VERSION:
        raise _InvalidEvidence(f"{path} has untrusted engine-event authority")
    payload = _keys(
        data["result_payload"],
        _ENGINE_EVENT_RESULT_KEYS,
        f"{path}.result_payload",
    )
    if (
        payload["event"] != "engine_auto_reset"
        or payload["trigger"] != "engine_deadline_cleanup_v1"
    ):
        raise _InvalidEvidence(f"{path} has an unsupported engine event")
    if _digest_text(data["result_digest"], f"{path}.result_digest") != _digest(
        payload
    ):
        raise _InvalidEvidence(f"{path}.result_digest does not bind its payload")
    return _EngineEvent(
        event_id=_identifier(data["event_id"], f"{path}.event_id"),
        session_id=_identifier(data["session_id"], f"{path}.session_id"),
        game_id=_identifier(data["game_id"], f"{path}.game_id"),
        issued_sequence=_integer(data["issued_sequence"], f"{path}.issued_sequence"),
        after_turn_id=_integer(
            payload["after_turn_id"], f"{path}.result_payload.after_turn_id"
        ),
    )


def _parse_registry(
    value: object, verifier_key: object
) -> tuple[
    tuple[_Receipt, ...], tuple[_ActionOutcome, ...], tuple[_EngineEvent, ...]
]:
    if type(verifier_key) is not bytes or len(verifier_key) != 32:
        raise _InvalidEvidence("receipt verifier authority is unavailable")
    _bounded_tree(value)
    data = _keys(value, _REGISTRY_KEYS, "issued_receipt_registry")
    if _integer(data["schema_version"], "issued_receipt_registry.schema_version") != SCHEMA_VERSION:
        raise _InvalidEvidence("issued receipt registry schema is unsupported")
    if data["authority"] != RECEIPT_AUTHORITY or _integer(
        data["authority_version"], "issued_receipt_registry.authority_version"
    ) != RECEIPT_AUTHORITY_VERSION:
        raise _InvalidEvidence("issued receipt registry authority is untrusted")
    body = {
        "schema_version": SCHEMA_VERSION,
        "authority": RECEIPT_AUTHORITY,
        "authority_version": RECEIPT_AUTHORITY_VERSION,
        "query_receipts": data["query_receipts"],
        "action_outcomes": data["action_outcomes"],
        "engine_events": data["engine_events"],
    }
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    expected_mac = hmac.new(verifier_key, encoded, hashlib.sha256).hexdigest()
    supplied_mac = _digest_text(
        data["registry_mac"], "issued_receipt_registry.registry_mac"
    )
    if not hmac.compare_digest(supplied_mac, expected_mac):
        raise _InvalidEvidence("issued receipt registry authentication failed")
    return _parse_registry_records(data)


def _parse_registry_with_verifier(
    value: object, registry_verifier: object
) -> tuple[
    tuple[_Receipt, ...],
    tuple[_ActionOutcome, ...],
    tuple[_EngineEvent, ...],
    str,
]:
    _bounded_tree(value)
    data = _keys(value, _REGISTRY_KEYS, "issued_receipt_registry")
    if _integer(data["schema_version"], "issued_receipt_registry.schema_version") != SCHEMA_VERSION:
        raise _InvalidEvidence("issued receipt registry schema is unsupported")
    if data["authority"] != RECEIPT_AUTHORITY or _integer(
        data["authority_version"], "issued_receipt_registry.authority_version"
    ) != RECEIPT_AUTHORITY_VERSION:
        raise _InvalidEvidence("issued receipt registry authority is untrusted")
    _digest_text(data["registry_mac"], "issued_receipt_registry.registry_mac")
    try:
        if type(registry_verifier) is bytes:
            raise TypeError
        verify = getattr(registry_verifier, "verify_registry", None)
        if not callable(verify):
            raise TypeError
        session_seal_sha256 = verify(value)
        if (
            type(session_seal_sha256) is not str
            or _DIGEST_RE.fullmatch(session_seal_sha256) is None
        ):
            raise TypeError
    except BaseException:
        raise _InvalidEvidence(
            "candidate registry verification unavailable"
        ) from None
    query_receipts, action_outcomes, engine_events = _parse_registry_records(data)
    return (
        query_receipts,
        action_outcomes,
        engine_events,
        session_seal_sha256,
    )


def _parse_registry_records(
    data: Mapping[str, object],
) -> tuple[
    tuple[_Receipt, ...], tuple[_ActionOutcome, ...], tuple[_EngineEvent, ...]
]:
    query_receipts = _parse_list(
        data["query_receipts"],
        "issued_receipt_registry.query_receipts",
        _parse_receipt,
        MAX_RECEIPTS,
    )
    action_outcomes = _parse_list(
        data["action_outcomes"],
        "issued_receipt_registry.action_outcomes",
        _parse_outcome,
        MAX_RECEIPTS,
    )
    engine_events = _parse_list(
        data["engine_events"],
        "issued_receipt_registry.engine_events",
        _parse_engine_event,
        MAX_RECEIPTS,
    )
    return query_receipts, action_outcomes, engine_events


def _parse_list(value: object, name: str, parser, maximum: int) -> tuple[object, ...]:
    _bounded_tree(value)
    if type(value) is not list or len(value) > maximum:
        raise _InvalidEvidence(f"{name} must be a bounded exact list")
    return tuple(parser(item, f"{name}[{index}]") for index, item in enumerate(value))


def _parse_owners(value: object) -> dict[tuple[str, int], str]:
    _bounded_tree(value)
    if type(value) is not list:
        raise _InvalidEvidence("evidence_owners must be an exact JSON list")
    result: dict[tuple[str, int], str] = {}
    canonical_order: list[tuple[str, str, int]] = []
    for position, raw_owner in enumerate(value):
        owner = _keys(raw_owner, _OWNER_KEYS, f"evidence_owners[{position}]")
        transition = _integer(
            owner["transition_index"], f"evidence_owners[{position}].transition_index"
        )
        session = _identifier(
            owner["session_id"], f"evidence_owners[{position}].session_id"
        )
        game = _identifier(owner["game_id"], f"evidence_owners[{position}].game_id")
        key = (session, transition)
        if key in result:
            raise _InvalidEvidence("evidence owner records are not unique")
        result[key] = game
        canonical_order.append((session, game, transition))
    if canonical_order != sorted(canonical_order):
        raise _InvalidEvidence("evidence owner records are not canonically sorted")
    return result


def _bind_sessions(*event_groups: tuple[object, ...], owners: Mapping[tuple[str, int], str]) -> dict[str, str]:
    bound: dict[str, str] = {}
    for group in event_groups:
        for event in group:
            session = event.session_id
            game = event.game_id
            if session in bound and bound[session] != game:
                raise _InvalidEvidence("one session is bound to multiple games")
            bound[session] = game
    for (session, _), game in owners.items():
        if session in bound and bound[session] != game:
            raise _InvalidEvidence("evidence ownership conflicts with session/game binding")
        bound.setdefault(session, game)
    return bound


def _validate_attempt_order(attempts: tuple[_Attempt, ...], name: str) -> dict[tuple[str, int], tuple[_Attempt, ...]]:
    grouped: dict[tuple[str, int], list[_Attempt]] = {}
    last_request = -1
    keys: set[tuple[str, int, int]] = set()
    for attempt in attempts:
        key = (attempt.session_id, attempt.turn_id, attempt.attempt_index)
        if key in keys or attempt.request_sequence <= last_request:
            raise _InvalidEvidence(f"{name} is duplicated or not in authoritative request order")
        keys.add(key)
        last_request = attempt.request_sequence
        grouped.setdefault((attempt.session_id, attempt.turn_id), []).append(attempt)
    result: dict[tuple[str, int], tuple[_Attempt, ...]] = {}
    for key, group in grouped.items():
        if [event.attempt_index for event in group] != list(range(len(group))):
            raise _InvalidEvidence(f"{name} attempt indices are not contiguous")
        if group[0].attempt_kind != "initial" or any(
            event.attempt_kind == "initial" for event in group[1:]
        ):
            raise _InvalidEvidence(f"{name} attempt kinds are inconsistent with their indices")
        for first, second in zip(group, group[1:]):
            if first.response_sequence is not None and first.response_sequence >= second.request_sequence:
                raise _InvalidEvidence(f"{name} attempt timing overlaps")
        result[key] = tuple(group)
    return result


def _validate_turn_attempt_binding(turns: tuple[_Turn, ...], attempts: Mapping[tuple[str, int], tuple[_Attempt, ...]]) -> None:
    seen: set[tuple[str, int]] = set()
    last_turn: dict[str, int] = {}
    last_observed: dict[str, int] = {}
    last_turn_end: dict[str, int] = {}
    for turn in turns:
        if turn.key in seen or (turn.session_id in last_turn and turn.turn_id <= last_turn[turn.session_id]):
            raise _InvalidEvidence("finalized turns are duplicated or not session-monotonic")
        seen.add(turn.key)
        last_turn[turn.session_id] = turn.turn_id
        if turn.session_id in last_observed and turn.observed < last_observed[turn.session_id]:
            raise _InvalidEvidence("finalized turn observed transition regresses")
        last_observed[turn.session_id] = turn.observed
        group = attempts.get(turn.key)
        if not group or any(event.game_id != turn.game_id for event in group):
            raise _InvalidEvidence("finalized turn lacks its exact attempt ledger")
        if turn.session_id in last_turn_end and group[0].request_sequence <= last_turn_end[turn.session_id]:
            raise _InvalidEvidence("a session starts a new turn before its prior turn ends")
        final_attempt = group[-1]
        last_sequence = final_attempt.response_sequence or final_attempt.request_sequence
        if turn.finalization_sequence <= last_sequence:
            raise _InvalidEvidence("turn finalized before its last attempt completed")
        # Task 4 rejects duplicate update-bearing responses before emitting a
        # finalization. This exact index is therefore the authority for the
        # sole retained update even when query/action continuations follow it.
        if (turn.update is None) != (turn.accepted_attempt_index is None):
            raise _InvalidEvidence(
                "accepted update and its authoritative attempt must coexist"
            )
        update_attempt: _Attempt | None = None
        if turn.accepted_attempt_index is not None:
            if turn.accepted_attempt_index >= len(group):
                raise _InvalidEvidence("accepted update attempt is out of range")
            update_attempt = group[turn.accepted_attempt_index]
            if (
                update_attempt.status != "valid_tool_call"
                or update_attempt.response_sequence is None
            ):
                raise _InvalidEvidence(
                    "accepted update attempt is not a valid completed tool call"
                )
        if bool(turn.actions) != (turn.action_attempt_index is not None):
            raise _InvalidEvidence(
                "executed actions and their authoritative attempt must coexist"
            )
        action_attempt: _Attempt | None = None
        if turn.action_attempt_index is not None:
            if turn.action_attempt_index >= len(group):
                raise _InvalidEvidence("action-bearing attempt is out of range")
            action_attempt = group[turn.action_attempt_index]
            if (
                turn.action_attempt_index != final_attempt.attempt_index
                or action_attempt.status != "valid_tool_call"
                or action_attempt.response_sequence is None
                or turn.first_action_sequence is None
                or action_attempt.response_sequence >= turn.first_action_sequence
            ):
                raise _InvalidEvidence(
                    "action-bearing attempt is not valid before execution"
                )
        if update_attempt is not None:
            update_deadline = (
                turn.first_action_sequence
                if turn.first_action_sequence is not None
                else turn.finalization_sequence
            )
            if (
                update_attempt.response_sequence >= update_deadline
                or (
                    action_attempt is not None
                    and update_attempt.request_sequence
                    > action_attempt.request_sequence
                )
            ):
                raise _InvalidEvidence(
                    "accepted update was issued after the action-bearing frontier"
                )
            if action_attempt is None and any(
                attempt.status != "valid_tool_call"
                for attempt in group[turn.accepted_attempt_index + 1 :]
            ):
                raise _InvalidEvidence(
                    "actionless provisional update was not cleanly finalized"
                )
        if turn.update is not None and turn.update.observed != turn.observed:
            raise _InvalidEvidence("turn and accepted update observed transitions disagree")
        last_turn_end[turn.session_id] = turn.completion_sequence
    if set(attempts) != seen:
        raise _InvalidEvidence("attempt ledger contains a turn with no finalization")


def _attempt_counts(attempts: tuple[_Attempt, ...], turns: tuple[_Turn, ...] = ()) -> dict[str, int]:
    result = _counts_template()
    for attempt in attempts:
        result["raw_responses"] += int(attempt.raw_response_present)
        result["missing_tool_calls"] += int(attempt.status == "missing_tool_call")
        result["malformed_args"] += int(attempt.status == "malformed_args")
        result["invalid_python"] += int(attempt.status == "invalid_python")
        result["unknown_tools"] += int(attempt.status == "unknown_tool")
        result["markup_recoveries"] += int(
            attempt.call_source == "markup" and attempt.status == "valid_tool_call"
        )
        result["invalid_markup_calls"] += int(
            attempt.call_source == "markup" and attempt.status != "valid_tool_call"
        )
        result["schema_rejections"] += int(attempt.status == "schema_rejected")
        result["request_errors"] += int(attempt.status == "request_error")
    grouped = {(attempt.session_id, attempt.turn_id) for attempt in attempts}
    result["context_retries"] = sum(
        attempt.attempt_kind == "context_retry" for attempt in attempts
    )
    result["actionless_turns"] = sum(not turn.actions for turn in turns)
    return result


def _wilson(count: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    proportion = count / total
    z2 = ONE_SIDED_Z * ONE_SIDED_Z
    denominator = 1.0 + z2 / total
    center = (proportion + z2 / (2.0 * total)) / denominator
    half = ONE_SIDED_Z / denominator * math.sqrt(
        proportion * (1.0 - proportion) / total + z2 / (4.0 * total * total)
    )
    return (max(0.0, center - half), min(1.0, center + half))


def _newcombe_upper(candidate: int, candidate_total: int, control: int, control_total: int) -> float:
    if candidate_total == 0 or control_total == 0:
        return math.inf
    candidate_rate = candidate / candidate_total
    control_rate = control / control_total
    _, candidate_upper = _wilson(candidate, candidate_total)
    control_lower, _ = _wilson(control, control_total)
    return candidate_rate - control_rate + math.sqrt(
        (candidate_upper - candidate_rate) ** 2
        + (control_rate - control_lower) ** 2
    )


def _compare(candidate: Mapping[str, int], control: Mapping[str, int]) -> MissingResponseComparison:
    c_missing = candidate["missing_tool_calls"]
    c_total = candidate["raw_responses"]
    k_missing = control["missing_tool_calls"]
    k_total = control["raw_responses"]
    c_rate = c_missing / c_total if c_total else 0.0
    k_rate = k_missing / k_total if k_total else 0.0
    upper = _newcombe_upper(c_missing, c_total, k_missing, k_total)
    perturbation = max(1, math.ceil(c_total / 100)) if c_total else 0
    sensitivity_missing = min(c_total, c_missing + perturbation)
    sensitivity_upper = _newcombe_upper(sensitivity_missing, c_total, k_missing, k_total)
    return MissingResponseComparison(
        candidate_missing=c_missing,
        candidate_total=c_total,
        control_missing=k_missing,
        control_total=k_total,
        candidate_rate=c_rate,
        control_rate=k_rate,
        difference=c_rate - k_rate,
        one_sided_upper=upper,
        noninferiority_margin=NONINFERIORITY_MARGIN,
        noninferior=upper <= NONINFERIORITY_MARGIN,
        zero_margin_noninferior=upper <= 0.0,
        sensitivity_candidate_missing=sensitivity_missing,
        sensitivity_candidate_total=c_total,
        sensitivity_one_sided_upper=sensitivity_upper,
        plus_one_per_100_sensitivity=sensitivity_upper <= NONINFERIORITY_MARGIN,
    )


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _identity_from_state(item: StateItem) -> _Identity:
    return _Identity(
        item_kind=item.item_kind,
        scope=item.scope,
        statement=_canonical_text(item.statement) or "",
        subject_role=_canonical_text(item.subject_role),
        relation=_canonical_text(item.relation),
        condition=_canonical_text(item.condition),
    )


def _active_items(ledger: TypedStateLedger) -> dict[str, StateItem]:
    return {item.item_id: item for item in ledger.items}


def _action_condition(action: tuple[object, ...]) -> str:
    if action[0] == "MOUSE":
        return f"mouse:{action[1]}:{action[2]}"
    return str(action[0]).casefold()


def _receipt_is_causal(
    receipt: _Receipt,
    turn: _Turn,
    attempts: tuple[_Attempt, ...],
    prior_items: Mapping[str, StateItem],
    active_items: Mapping[str, StateItem],
    owners: Mapping[tuple[str, int], str],
) -> bool:
    update = turn.update
    if update is None or receipt.item_id not in update.used_item_ids:
        return False
    if receipt.session_id != turn.session_id or receipt.game_id != turn.game_id or receipt.turn_id != turn.turn_id:
        return False
    if (
        turn.accepted_attempt_index is None
        or turn.action_attempt_index is None
        or receipt.attempt_index != turn.accepted_attempt_index
        or turn.action_attempt_index != receipt.attempt_index + 1
        or turn.action_attempt_index >= len(attempts)
    ):
        return False
    query_attempt = attempts[receipt.attempt_index]
    next_attempt = attempts[turn.action_attempt_index]
    if query_attempt.status != "valid_tool_call" or query_attempt.response_sequence is None:
        return False
    if next_attempt.attempt_kind != "tool_continuation":
        return False
    if not (query_attempt.response_sequence < receipt.issued_sequence < next_attempt.request_sequence):
        return False
    if turn.first_action_sequence is None or receipt.issued_sequence >= turn.first_action_sequence:
        return False
    if receipt.typed_state_revision != update.base_revision:
        return False
    prior = prior_items.get(receipt.item_id)
    active = active_items.get(receipt.item_id)
    if prior is None or active is None:
        return False
    if receipt.evidence_indices != prior.evidence_indices:
        return False
    if any(
        owners.get((turn.session_id, index)) != turn.game_id
        or index > turn.observed
        or index >= receipt.evidence_snapshot_revision
        for index in receipt.evidence_indices
    ):
        return False
    active_identity = _identity_from_state(active)
    prior_identity = _identity_from_state(prior)
    if receipt.item_identity != prior_identity or active_identity != prior_identity:
        return False
    if not update.planned_actions:
        return False
    first_action = update.planned_actions[0]
    expected_role = active_identity.subject_role
    expected_relation = active_identity.relation
    # Trust contract: the HMAC signer must independently derive this exact
    # role-specific effect from the cited transition.  It must never sign a
    # generic frame-change predicate as if it proved model-item applicability.
    relation_is_qualifying = (
        receipt.query_kind == "role_action_effect"
        and expected_relation in ROLE_EFFECT_RELATIONS
    ) or (
        receipt.query_kind == "action_precondition"
        and expected_relation in PRECONDITION_RELATIONS
    )
    predicted_signature = _digest(update.predicted_effect)
    if (
        not relation_is_qualifying
        or active_identity.item_kind not in GROUNDED_ITEM_KINDS
        or not receipt.evidence_indices
        or expected_role is None
        or active_identity.condition != _action_condition(first_action)
        or receipt.result_action != first_action
        or receipt.applicable_condition_action != first_action
        or receipt.result_role != expected_role
        or receipt.result_relation != expected_relation
        or receipt.result_predicted_effect_signature != predicted_signature
        or receipt.effect_action != first_action
        or receipt.effect_transition_index not in receipt.evidence_indices
        or owners.get((turn.session_id, receipt.effect_transition_index))
        != turn.game_id
    ):
        return False
    if receipt.query_kind == "role_action_effect" and (
        not receipt.effect_changed
        or receipt.before_frame_digest == receipt.after_frame_digest
    ):
        return False
    args = {
        "query_kind": receipt.query_kind,
        "item_id": receipt.item_id,
        "typed_state_revision": receipt.typed_state_revision,
        "evidence_snapshot_revision": receipt.evidence_snapshot_revision,
        "evidence_indices": list(receipt.evidence_indices),
        "action": dict(update.planned_actions_json[0]),
        "role": expected_role,
        "relation": expected_relation,
        "predicted_effect_signature": predicted_signature,
    }
    if receipt.canonical_args_digest != _digest(args):
        return False
    binding = {
        "item_identity": active_identity.json_value(),
        "planned_action_prefix": list(update.planned_actions_json),
        "predicted_effect": update.predicted_effect,
    }
    return receipt.decision_binding_digest == _digest(binding)


def _apply_lineage(projection: _Projection, update: _Update, turn_id: str) -> None:
    lineage = {key: set(value) for key, value in projection.lineage.items()}
    for operation in update.operations:
        if operation.verb == "retract":
            lineage.pop(operation.item_id, None)
        elif operation.verb == "amend":
            lineage.setdefault(operation.item_id, set()).add(turn_id)
        else:
            inherited: set[str] = set()
            for old_id in operation.supersedes:
                inherited.update(lineage.pop(old_id, set()))
            lineage[operation.item_id] = inherited | {turn_id}
    projection.lineage = lineage


def _malformed(counts: Mapping[str, int]) -> int:
    return sum(counts[key] for key in ("malformed_args", "invalid_python", "unknown_tools", "schema_rejections"))


def _evaluate_projection(
    attempt_events: object,
    finalized_turn_events: object,
    issued_receipt_registry: object,
    evidence_owners: object,
    control_attempt_events: object | None,
    registry_authority: object,
    *,
    candidate_only: bool,
) -> AdoptionReport | CandidateAdoptionReport:

    try:
        attempts = _parse_list(attempt_events, "attempt_events", _parse_attempt, MAX_EVENTS)
        turns = _parse_list(finalized_turn_events, "finalized_turn_events", _parse_turn, MAX_EVENTS)
        if candidate_only:
            (
                receipts,
                action_outcomes,
                engine_events,
                session_seal_sha256,
            ) = _parse_registry_with_verifier(issued_receipt_registry, registry_authority)
            control_attempts: tuple[object, ...] = ()
        else:
            receipts, action_outcomes, engine_events = _parse_registry(
                issued_receipt_registry, registry_authority
            )
            session_seal_sha256 = ""
            control_attempts = _parse_list(
                control_attempt_events,
                "control_attempt_events",
                _parse_attempt,
                MAX_EVENTS,
            )
        owners = _parse_owners(evidence_owners)
        if not attempts or not turns or (not candidate_only and not control_attempts):
            if candidate_only:
                raise _InvalidEvidence(
                    "candidate attempts and finalized turns must be nonempty"
                )
            raise _InvalidEvidence("candidate attempts, finalized turns, and control attempts must be nonempty")
        session_games = _bind_sessions(
            attempts,
            turns,
            receipts,
            action_outcomes,
            engine_events,
            owners=owners,
        )
        if candidate_only:
            if len(session_games) != 1 or len(set(session_games.values())) != 1:
                raise _InvalidEvidence(
                    "candidate projection requires exactly one session and one game"
                )
        else:
            _bind_sessions(control_attempts, owners={})
        candidate_groups = _validate_attempt_order(attempts, "attempt_events")
        if not candidate_only:
            _validate_attempt_order(control_attempts, "control_attempt_events")
        _validate_turn_attempt_binding(turns, candidate_groups)
        receipt_by_id: dict[str, _Receipt] = {}
        issued_sequences: set[int] = set()
        for receipt in receipts:
            if receipt.receipt_id in receipt_by_id:
                raise _InvalidEvidence("issued receipt registry repeats an ID")
            if receipt.issued_sequence in issued_sequences:
                raise _InvalidEvidence("issued receipt registry repeats an issuance sequence")
            if session_games.get(receipt.session_id) != receipt.game_id:
                raise _InvalidEvidence("receipt conflicts with session/game authority")
            receipt_by_id[receipt.receipt_id] = receipt
            issued_sequences.add(receipt.issued_sequence)
        outcome_by_id: dict[str, _ActionOutcome] = {}
        for outcome in action_outcomes:
            if outcome.outcome_id in outcome_by_id:
                raise _InvalidEvidence("issued action-outcome registry repeats an ID")
            if outcome.issued_sequence in issued_sequences:
                raise _InvalidEvidence("issued registry repeats an issuance sequence")
            if session_games.get(outcome.session_id) != outcome.game_id:
                raise _InvalidEvidence("action outcome conflicts with session/game authority")
            outcome_by_id[outcome.outcome_id] = outcome
            issued_sequences.add(outcome.issued_sequence)
        engine_event_by_id: dict[str, _EngineEvent] = {}
        for event in engine_events:
            if event.event_id in engine_event_by_id:
                raise _InvalidEvidence("issued engine-event registry repeats an ID")
            if event.issued_sequence in issued_sequences:
                raise _InvalidEvidence("issued registry repeats an issuance sequence")
            if session_games.get(event.session_id) != event.game_id:
                raise _InvalidEvidence("engine event conflicts with session/game authority")
            engine_event_by_id[event.event_id] = event
            issued_sequences.add(event.issued_sequence)

        candidate_counts = _attempt_counts(attempts, turns)
        control_counts = _attempt_counts(control_attempts) if not candidate_only else None
        used_receipts: set[str] = set()
        used_outcomes: set[str] = set()
        used_engine_events: set[str] = set()
        used_action_transitions: set[tuple[str, int]] = set()
        projections: dict[str, _Projection] = {}
        direct: set[str] = set()
        retrospective: set[str] = set()
        eligible_by_game: dict[str, list[str]] = {}
        terminal_frontiers: dict[str, tuple[int, int, int]] = {}
        action_transition_frontiers: dict[str, int] = {}
        for turn in turns:
            if turn.session_id in terminal_frontiers:
                raise _InvalidEvidence(
                    "a finalized turn exists after the authenticated session terminal"
                )
            prior_action_transition = action_transition_frontiers.get(
                turn.session_id, -1
            )
            # The wire schema has no negative sentinel, so observed=0 is only
            # its bootstrap representation before any action has completed.
            # It MUST NOT be interpreted as evidence transition 0 existing;
            # evidence availability below is derived from the signed frontier
            # while it remains -1. Actionless turns and engine cleanup never
            # advance that frontier.
            expected_observed = max(0, prior_action_transition)
            if turn.observed != expected_observed:
                raise _InvalidEvidence(
                    "turn observed transition disagrees with the prior action frontier"
                )
            available_owners = {
                (session, index): game
                for (session, index), game in owners.items()
                if session == turn.session_id and index <= prior_action_transition
            }
            projection = projections.setdefault(
                turn.session_id, _Projection(TypedStateLedger(turn.session_id))
            )
            prior_items = _active_items(projection.ledger)
            if turn.update is not None:
                cited_evidence = {
                    index
                    for operation in turn.update.operations
                    if operation.item is not None
                    for index in operation.item.evidence_indices
                }
                if prior_action_transition < 0 and cited_evidence:
                    raise _InvalidEvidence(
                        "bootstrap update cites evidence before any action completed"
                    )
                # Never coerce the semantic -1 frontier to transition 0 when
                # projecting evidence. The nonnegative observed field passed
                # to Task 1 below is wire compatibility only; the empty/closed
                # owner projection is the authority for admissible evidence.
                owner_projection = {
                    index: session
                    for (session, index), game in available_owners.items()
                    if game == turn.game_id
                }
                result = projection.ledger.apply_update(
                    turn.update.raw,
                    current_transition=turn.observed,
                    evidence_owners=owner_projection,
                )
                if not result.accepted:
                    raise _InvalidEvidence(f"accepted update failed typed ledger replay: {result.errors}")
                _apply_lineage(projection, turn.update, turn.display_id)
            active_items = _active_items(projection.ledger)

            turn_receipts: list[_Receipt] = []
            for receipt_id in turn.receipt_ids:
                if receipt_id in used_receipts or receipt_id not in receipt_by_id:
                    raise _InvalidEvidence("receipt is unissued or reused")
                used_receipts.add(receipt_id)
                turn_receipts.append(receipt_by_id[receipt_id])

            if turn.action_attempt_index is not None:
                action_authority = candidate_groups[turn.key][
                    turn.action_attempt_index
                ]
                if any(
                    receipt.attempt_index >= turn.action_attempt_index
                    or receipt.issued_sequence >= action_authority.request_sequence
                    for receipt in turn_receipts
                ):
                    raise _InvalidEvidence(
                        "a query receipt exists at or after the action frontier"
                    )

            if turn.eligible:
                eligible_by_game.setdefault(turn.game_id, []).append(turn.display_id)
            update = turn.update
            prefix_matches = (
                update is not None
                and bool(update.planned_actions)
                and len(update.planned_actions) <= len(turn.actions)
                and turn.actions[: len(update.planned_actions)] == update.planned_actions
            )
            if turn.eligible and prefix_matches:
                causal_items = {
                    receipt.item_id
                    for receipt in turn_receipts
                    if _receipt_is_causal(
                        receipt,
                        turn,
                        candidate_groups[turn.key],
                        prior_items,
                        active_items,
                        available_owners,
                    )
                }
                if causal_items:
                    direct.add(turn.display_id)
                    for item_id in causal_items:
                        retrospective.update(projection.lineage.get(item_id, set()))
                    retrospective.discard(turn.display_id)

            bound_outcomes: list[_ActionOutcome] = []
            for expected_index, outcome_id in enumerate(turn.action_outcome_ids):
                if outcome_id in used_outcomes or outcome_id not in outcome_by_id:
                    raise _InvalidEvidence("action outcome is unauthenticated or reused")
                used_outcomes.add(outcome_id)
                outcome = outcome_by_id[outcome_id]
                if (
                    outcome.session_id != turn.session_id
                    or outcome.game_id != turn.game_id
                    or outcome.turn_id != turn.turn_id
                    or outcome.attempt_index != turn.action_attempt_index
                    or outcome.action_index != expected_index
                    or outcome.action != turn.actions[expected_index]
                    or turn.first_action_sequence is None
                    or not turn.first_action_sequence
                    < outcome.issued_sequence
                    < turn.completion_sequence
                    or owners.get((turn.session_id, outcome.transition_index))
                    != turn.game_id
                ):
                    raise _InvalidEvidence("action outcome disagrees with its finalized turn")
                transition_key = (turn.session_id, outcome.transition_index)
                if transition_key in used_action_transitions:
                    raise _InvalidEvidence(
                        "one transition is bound to multiple executed actions"
                    )
                used_action_transitions.add(transition_key)
                expected_transition = prior_action_transition + 1
                if outcome.transition_index != expected_transition:
                    raise _InvalidEvidence(
                        "action transition frontier has a gap, regression, or reorder"
                    )
                prior_action_transition = outcome.transition_index
                bound_outcomes.append(outcome)
            action_transition_frontiers[turn.session_id] = prior_action_transition
            if any(
                first.issued_sequence >= second.issued_sequence
                or first.transition_index >= second.transition_index
                for first, second in zip(bound_outcomes, bound_outcomes[1:])
            ):
                raise _InvalidEvidence(
                    "action outcomes are not in authoritative execution order"
                )

            reset_observed = any(outcome.reset for outcome in bound_outcomes)
            level_completed = any(
                outcome.level_completed for outcome in bound_outcomes
            )
            terminal_flags = [
                outcome.done or outcome.game_over or outcome.run_complete
                for outcome in bound_outcomes
            ]
            derived_terminal = terminal_flags[-1] if terminal_flags else False
            if any(terminal_flags[:-1]) or turn.terminal != derived_terminal:
                raise _InvalidEvidence(
                    "turn terminal status disagrees with final authoritative outcome"
                )
            session_terminal = bool(
                bound_outcomes
                and (bound_outcomes[-1].done or bound_outcomes[-1].run_complete)
            )
            game_over_observed = bool(
                bound_outcomes and bound_outcomes[-1].game_over
            )
            if session_terminal:
                final_outcome = bound_outcomes[-1]
                terminal_frontiers[turn.session_id] = (
                    turn.turn_id,
                    final_outcome.issued_sequence,
                    final_outcome.transition_index,
                )
            if any(
                outcome.reset or outcome.level_completed
                for outcome in bound_outcomes[:-1]
            ):
                raise _InvalidEvidence(
                    "RESET or level completion is followed by another action"
                )
            must_clear = reset_observed or level_completed
            auto_reset = bool(
                turn.lifecycle
                and turn.lifecycle[0].reason == "engine_auto_reset"
            )
            if must_clear:
                if len(turn.lifecycle) != 1 or auto_reset:
                    raise _InvalidEvidence(
                        "RESET/level-completion cleanup is missing or spurious"
                    )
                expected_reason = "reset" if reset_observed else "level_transition"
                if turn.lifecycle[0].reason != expected_reason:
                    raise _InvalidEvidence("clear-level reason disagrees with action outcome")
                if turn.lifecycle[0].authority_event_id is not None:
                    raise _InvalidEvidence(
                        "model-action cleanup cannot claim engine-event authority"
                    )
                if (
                    not bound_outcomes
                    or turn.lifecycle[0].applied_sequence
                    != bound_outcomes[-1].issued_sequence + 1
                    or turn.lifecycle[0].applied_sequence >= turn.completion_sequence
                ):
                    raise _InvalidEvidence(
                        "clear-level cleanup is not immediately after the final outcome"
                    )
            elif game_over_observed and not auto_reset:
                raise _InvalidEvidence(
                    "game_over lacks its immediate authenticated engine reset"
                )
            elif auto_reset:
                lifecycle = turn.lifecycle[0]
                event_id = lifecycle.authority_event_id
                if (
                    session_terminal
                    or event_id is None
                    or event_id in used_engine_events
                    or event_id not in engine_event_by_id
                ):
                    raise _InvalidEvidence(
                        "engine auto-reset cleanup lacks one-use authenticated authority"
                    )
                event = engine_event_by_id[event_id]
                lower_sequence = (
                    bound_outcomes[-1].issued_sequence
                    if bound_outcomes
                    else turn.finalization_sequence
                )
                if (
                    event.session_id != turn.session_id
                    or event.game_id != turn.game_id
                    or event.after_turn_id != turn.turn_id
                    or event.issued_sequence != lifecycle.applied_sequence
                    or event.issued_sequence >= turn.completion_sequence
                    or (
                        game_over_observed
                        and event.issued_sequence != lower_sequence + 1
                    )
                    or (
                        not game_over_observed
                        and event.issued_sequence <= lower_sequence
                    )
                ):
                    raise _InvalidEvidence(
                        "engine auto-reset event disagrees with cleanup placement"
                    )
                used_engine_events.add(event_id)
            elif turn.lifecycle:
                raise _InvalidEvidence("clear-level cleanup lacks an authenticated trigger")

            for lifecycle in turn.lifecycle:
                if lifecycle.base_revision != projection.ledger.revision:
                    raise _InvalidEvidence("clear-level base revision disagrees with typed ledger")
                result = projection.ledger.clear_level_local()
                if result.revision != lifecycle.new_revision:
                    raise _InvalidEvidence("clear-level revision disagrees with typed ledger")
                active_after_clear = _active_items(projection.ledger)
                projection.lineage = {
                    item_id: ancestry
                    for item_id, ancestry in projection.lineage.items()
                    if item_id in active_after_clear
                }

        if used_receipts != set(receipt_by_id):
            raise _InvalidEvidence("issued receipt registry is not consumed exactly once")
        if used_outcomes != set(outcome_by_id):
            raise _InvalidEvidence(
                "issued action-outcome registry is not consumed exactly once"
            )
        if used_engine_events != set(engine_event_by_id):
            raise _InvalidEvidence(
                "issued engine-event registry is not consumed exactly once"
            )
        for session_id, (terminal_turn, terminal_sequence, terminal_transition) in terminal_frontiers.items():
            if any(
                attempt.session_id == session_id
                and (
                    attempt.turn_id > terminal_turn
                    or (
                        attempt.turn_id != terminal_turn
                        and attempt.request_sequence > terminal_sequence
                    )
                )
                for attempt in attempts
            ):
                raise _InvalidEvidence(
                    "a model attempt exists after the authenticated session terminal"
                )
            if any(
                receipt.session_id == session_id
                and receipt.issued_sequence > terminal_sequence
                for receipt in receipts
            ):
                raise _InvalidEvidence(
                    "a query receipt exists after the authenticated session terminal"
                )
            if any(
                outcome.session_id == session_id
                and outcome.issued_sequence > terminal_sequence
                for outcome in action_outcomes
            ):
                raise _InvalidEvidence(
                    "an action outcome exists after the authenticated session terminal"
                )
            if any(
                event.session_id == session_id
                and event.issued_sequence > terminal_sequence
                for event in engine_events
            ):
                raise _InvalidEvidence(
                    "an engine event exists after the authenticated session terminal"
                )
            if any(
                owner_session == session_id and transition > terminal_transition
                for owner_session, transition in owners
            ):
                raise _InvalidEvidence(
                    "an evidence-owner transition exists after the authenticated session terminal"
                )

        eligible_ids = {item for values in eligible_by_game.values() for item in values}
        useful_ids = (direct | retrospective) & eligible_ids
        eligible_count = len(eligible_ids)
        useful_count = len(useful_ids)
        malformed_candidate = _malformed(candidate_counts)
        if candidate_only:
            session_id, game_id = next(iter(session_games.items()))
            local_gates = {
                "overall_usefulness": eligible_count > 0
                and 5 * useful_count >= 4 * eligible_count,
                "per_game_usefulness": all(
                    len(turn_ids) < 10
                    or 10 * sum(turn_id in useful_ids for turn_id in turn_ids)
                    >= 7 * len(turn_ids)
                    for turn_ids in eligible_by_game.values()
                ),
                "early_usefulness": all(
                    len(turn_ids) < 3
                    or any(turn_id in useful_ids for turn_id in turn_ids[:3])
                    for turn_ids in eligible_by_game.values()
                ),
            }
            eligible_completion_order = tuple(
                sorted(
                    (turn.completion_sequence, turn.display_id)
                    for turn in turns
                    if turn.eligible
                )
            )
            return CandidateAdoptionReport(
                valid=True,
                validation_errors=(),
                session_id=session_id,
                game_id=game_id,
                session_seal_sha256=session_seal_sha256,
                attempt_count=len(attempts),
                finalized_turn_count=len(turns),
                eligible_turns=eligible_count,
                useful_turns=useful_count,
                eligible_turn_ids=tuple(sorted(eligible_ids)),
                eligible_completion_order=eligible_completion_order,
                direct_useful_turn_ids=tuple(sorted(direct & eligible_ids)),
                retrospective_useful_turn_ids=tuple(
                    sorted(retrospective & eligible_ids)
                ),
                useful_turn_ids=tuple(sorted(useful_ids)),
                counters=MappingProxyType(candidate_counts),
                local_gates=MappingProxyType(local_gates),
            )
        overall = useful_count / eligible_count if eligible_count else 0.0
        per_game = {
            game: sum(turn_id in useful_ids for turn_id in turn_ids) / len(turn_ids)
            for game, turn_ids in sorted(eligible_by_game.items())
        }
        assert control_counts is not None
        malformed_control = _malformed(control_counts)
        comparison = _compare(candidate_counts, control_counts)
        gates = {
            "overall_usefulness": eligible_count > 0 and overall >= 0.80,
            "per_game_usefulness": bool(eligible_by_game) and all(
                len(turn_ids) < 10
                or sum(turn_id in useful_ids for turn_id in turn_ids) / len(turn_ids) >= 0.70
                for turn_ids in eligible_by_game.values()
            ),
            "early_usefulness": bool(eligible_by_game) and all(
                len(turn_ids) < 3 or any(turn_id in useful_ids for turn_id in turn_ids[:3])
                for turn_ids in eligible_by_game.values()
            ),
            "candidate_malformed": malformed_control != 0 or malformed_candidate == 0,
            "missing_response_noninferiority": comparison.noninferior,
        }
        return AdoptionReport(
            valid=True,
            validation_errors=(),
            attempt_count=len(attempts),
            finalized_turn_count=len(turns),
            eligible_turns=eligible_count,
            useful_turns=useful_count,
            overall_rate=overall,
            per_game_rates=MappingProxyType(per_game),
            direct_useful_turn_ids=tuple(sorted(direct & eligible_ids)),
            retrospective_useful_turn_ids=tuple(sorted(retrospective & eligible_ids)),
            counters=MappingProxyType(candidate_counts),
            control_counters=MappingProxyType(control_counts),
            malformed_calls=malformed_candidate,
            control_malformed_calls=malformed_control,
            missing_response_comparison=comparison,
            gates=MappingProxyType(gates),
            passed=all(gates.values()),
        )
    except Exception as error:  # all supported evidence values are a total boundary
        return _invalid_candidate(error) if candidate_only else _invalid(error)


def evaluate_candidate_adoption(
    attempt_events: object,
    finalized_turn_events: object,
    issued_receipt_registry: object,
    evidence_owners: object,
    registry_verifier: object,
) -> CandidateAdoptionReport:
    """Project one authenticated candidate session/game without comparison."""

    return cast(
        CandidateAdoptionReport,
        _evaluate_projection(
            attempt_events,
            finalized_turn_events,
            issued_receipt_registry,
            evidence_owners,
            None,
            registry_verifier,
            candidate_only=True,
        ),
    )


def evaluate_adoption(
    attempt_events: object,
    finalized_turn_events: object,
    issued_receipt_registry: object,
    evidence_owners: object,
    control_attempt_events: object,
    receipt_verifier_key: object,
) -> AdoptionReport:
    """Validate all authorities and project causal adoption without raising.

    ``receipt_verifier_key`` is an exact 32-byte in-memory authority.  It is
    used only for HMAC verification during this call and is never copied into
    an event, report, error, artifact, or module-level value.
    """

    return cast(
        AdoptionReport,
        _evaluate_projection(
            attempt_events,
            finalized_turn_events,
            issued_receipt_registry,
            evidence_owners,
            control_attempt_events,
            receipt_verifier_key,
            candidate_only=False,
        ),
    )


_CANDIDATE_GATE_KEYS: Final = frozenset(
    {
        "overall_usefulness",
        "per_game_usefulness",
        "early_usefulness",
    }
)


def _validated_candidate_report(report: object) -> CandidateAdoptionReport:
    if type(report) is not CandidateAdoptionReport or not report.valid:
        raise ValueError("candidate report is unavailable")
    if report.validation_errors:
        raise ValueError("candidate report is inconsistent")
    if (
        type(report.session_id) is not str
        or type(report.game_id) is not str
        or _ID_RE.fullmatch(report.session_id) is None
        or _ID_RE.fullmatch(report.game_id) is None
    ):
        raise ValueError("candidate report identity is invalid")
    if (
        type(report.session_seal_sha256) is not str
        or _DIGEST_RE.fullmatch(report.session_seal_sha256) is None
    ):
        raise ValueError("candidate report seal digest is invalid")
    counts = (
        report.attempt_count,
        report.finalized_turn_count,
        report.eligible_turns,
        report.useful_turns,
    )
    if any(
        type(value) is not int or value < 0 or value > MAX_EVENTS
        for value in counts
    ):
        raise ValueError("candidate report counts are invalid")
    if not (
        report.useful_turns
        <= report.eligible_turns
        <= report.finalized_turn_count
        <= report.attempt_count
    ):
        raise ValueError("candidate report counts are inconsistent")
    if (
        type(report.counters) not in (dict, _MAPPING_PROXY_TYPE)
        or set(report.counters) != set(_counts_template())
        or any(type(key) is not str for key in report.counters)
        or any(
            type(value) is not int or value < 0
            for value in report.counters.values()
        )
    ):
        raise ValueError("candidate report counters are invalid")
    if report.attempt_count != (
        report.counters["raw_responses"] + report.counters["request_errors"]
    ):
        raise ValueError("candidate report attempt accounting is inconsistent")
    if report.eligible_turns != (
        report.finalized_turn_count - report.counters["actionless_turns"]
    ):
        raise ValueError("candidate report eligibility accounting is inconsistent")
    if sum(
        report.counters[key]
        for key in (
            "missing_tool_calls",
            "malformed_args",
            "invalid_python",
            "unknown_tools",
            "schema_rejections",
        )
    ) > report.counters["raw_responses"]:
        raise ValueError("candidate report outcome counters are inconsistent")
    if (
        report.counters["markup_recoveries"]
        + report.counters["invalid_markup_calls"]
        > report.counters["raw_responses"]
    ):
        raise ValueError("candidate report markup counters are inconsistent")
    if report.counters["context_retries"] > report.attempt_count:
        raise ValueError("candidate report retry counter is inconsistent")
    if (
        set(report.local_gates) != _CANDIDATE_GATE_KEYS
        or any(type(key) is not str for key in report.local_gates)
        or any(type(value) is not bool for value in report.local_gates.values())
    ):
        raise ValueError("candidate report gates are invalid")
    if type(report.local_gates) not in (dict, _MAPPING_PROXY_TYPE):
        raise ValueError("candidate report gates are invalid")
    id_groups = (
        report.eligible_turn_ids,
        report.direct_useful_turn_ids,
        report.retrospective_useful_turn_ids,
        report.useful_turn_ids,
    )
    prefix = f"{report.session_id}:"

    def exact_turn_id(item: object) -> bool:
        if type(item) is not str or not item.startswith(prefix):
            return False
        suffix = item[len(prefix) :]
        return (
            bool(suffix)
            and suffix.isascii()
            and suffix.isdigit()
            and str(int(suffix)) == suffix
        )

    if any(
        type(group) is not tuple
        or tuple(sorted(set(group))) != group
        or any(not exact_turn_id(item) for item in group)
        for group in id_groups
    ):
        raise ValueError("candidate report turn IDs are invalid")
    eligible = set(report.eligible_turn_ids)
    direct = set(report.direct_useful_turn_ids)
    retrospective = set(report.retrospective_useful_turn_ids)
    useful = set(report.useful_turn_ids)
    if (
        len(eligible) != report.eligible_turns
        or len(useful) != report.useful_turns
        or useful != (direct | retrospective)
        or not useful <= eligible
    ):
        raise ValueError("candidate report usefulness is inconsistent")
    completion_order = report.eligible_completion_order
    if (
        type(completion_order) is not tuple
        or len(completion_order) != report.eligible_turns
        or any(
            type(pair) is not tuple
            or len(pair) != 2
            or type(pair[0]) is not int
            or pair[0] < 0
            or not exact_turn_id(pair[1])
            for pair in completion_order
        )
        or completion_order != tuple(sorted(completion_order))
        or len({pair[0] for pair in completion_order}) != len(completion_order)
        or {pair[1] for pair in completion_order} != eligible
    ):
        raise ValueError("candidate report completion order is invalid")
    expected_gates = {
        "overall_usefulness": report.eligible_turns > 0
        and 5 * report.useful_turns >= 4 * report.eligible_turns,
        "per_game_usefulness": report.eligible_turns < 10
        or 10 * report.useful_turns >= 7 * report.eligible_turns,
        "early_usefulness": report.eligible_turns < 3
        or bool({pair[1] for pair in completion_order[:3]} & useful),
    }
    if dict(report.local_gates) != expected_gates:
        raise ValueError("candidate report gates are inconsistent")
    return report


def aggregate_candidate_reports(reports: object) -> dict[str, object]:
    """Create the deterministic, integer-authoritative signing projection."""

    try:
        values: list[CandidateAdoptionReport] = []
        for report in reports:  # type: ignore[union-attr]
            if len(values) >= MAX_EVENTS:
                raise ValueError("candidate reports exceed their frozen bound")
            values.append(_validated_candidate_report(report))
    except TypeError as error:
        raise ValueError("candidate reports must be iterable") from error
    if not values:
        raise ValueError("candidate reports must be nonempty")
    session_ids = {report.session_id for report in values}
    if len(session_ids) != len(values):
        raise ValueError("candidate reports repeat a session")
    seal_digests = {report.session_seal_sha256 for report in values}
    if len(seal_digests) != len(values):
        raise ValueError("candidate reports repeat a session seal digest")
    all_completion_sequences = [
        sequence
        for report in values
        for sequence, _ in report.eligible_completion_order
    ]
    if len(set(all_completion_sequences)) != len(all_completion_sequences):
        raise ValueError("candidate reports repeat global completion sequences")
    values.sort(key=lambda report: (report.game_id, report.session_id))
    session_values = [
        {
            "session_id": report.session_id,
            "game_id": report.game_id,
            "session_seal_sha256": report.session_seal_sha256,
        }
        for report in values
    ]
    by_game: dict[str, list[CandidateAdoptionReport]] = {}
    for report in values:
        by_game.setdefault(report.game_id, []).append(report)
    game_values: list[dict[str, object]] = []
    for game_id in sorted(by_game):
        game_reports = by_game[game_id]
        eligible_turns = sum(report.eligible_turns for report in game_reports)
        useful_turns = sum(report.useful_turns for report in game_reports)
        useful_ids = {
            item for report in game_reports for item in report.useful_turn_ids
        }
        completion_order = sorted(
            pair
            for report in game_reports
            for pair in report.eligible_completion_order
        )
        game_values.append(
            {
                "game_id": game_id,
                "eligible_turns": eligible_turns,
                "useful_turns": useful_turns,
                "local_gates": {
                    "per_game_usefulness": eligible_turns < 10
                    or 10 * useful_turns >= 7 * eligible_turns,
                    "early_usefulness": eligible_turns < 3
                    or bool(
                        {turn_id for _, turn_id in completion_order[:3]}
                        & useful_ids
                    ),
                },
            }
        )
    totals = {
        "attempts": sum(report.attempt_count for report in values),
        "finalized_turns": sum(report.finalized_turn_count for report in values),
        "eligible_turns": sum(report.eligible_turns for report in values),
        "useful_turns": sum(report.useful_turns for report in values),
        "counters": {
            key: sum(report.counters[key] for report in values)
            for key in _counts_template()
        },
    }
    direct = sorted(
        {item for report in values for item in report.direct_useful_turn_ids}
    )
    retrospective = sorted(
        {
            item
            for report in values
            for item in report.retrospective_useful_turn_ids
        }
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "projection_type": "candidate_local",
        "sessions": session_values,
        "games": game_values,
        "totals": totals,
        "useful_turn_ids": {
            "direct": direct,
            "retrospective": retrospective,
            "union": sorted(set(direct) | set(retrospective)),
        },
        "local_gates": {
            "overall_usefulness": totals["eligible_turns"] > 0
            and 5 * totals["useful_turns"] >= 4 * totals["eligible_turns"],
            "per_game_usefulness": all(
                game["local_gates"]["per_game_usefulness"]  # type: ignore[index]
                for game in game_values
            ),
            "early_usefulness": all(
                game["local_gates"]["early_usefulness"]  # type: ignore[index]
                for game in game_values
            ),
        },
    }


class CandidateAdoptionEvaluator:
    """Callable-friendly adapter for runtime dependency injection."""

    evaluate_candidate_adoption = staticmethod(evaluate_candidate_adoption)
    aggregate_candidate_reports = staticmethod(aggregate_candidate_reports)


__all__ = [
    "AdoptionReport",
    "CandidateAdoptionEvaluator",
    "CandidateAdoptionReport",
    "MissingResponseComparison",
    "RegistryVerifier",
    "aggregate_candidate_reports",
    "evaluate_adoption",
    "evaluate_candidate_adoption",
]
