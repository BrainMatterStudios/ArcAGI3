"""Pure, bounded typed state for the opt-in Qwen3.8 Stage 1 harness.

The model controls every value passed to :meth:`TypedStateLedger.apply_update`.
Consequently that boundary is deliberately total: malformed values produce an
immutable rejection result and never partially mutate the ledger.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import unicodedata
from typing import Final


SCHEMA_VERSION: Final = 1
MAX_OPERATIONS: Final = 6
MAX_ITEMS: Final = 32
MAX_USED_ITEMS: Final = 6
MAX_ACTION_PREFIX: Final = 8
MAX_EVIDENCE_INDICES: Final = 8
MAX_ITEM_ID_LENGTH: Final = 64
MAX_STATEMENT_LENGTH: Final = 240
MAX_PREDICTED_EFFECT_LENGTH: Final = 240
MAX_CONTROLLED_FIELD_LENGTH: Final = 128
MAX_TREE_DEPTH: Final = 6
MAX_TREE_NODES: Final = 1_024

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
SCOPES: Final = frozenset({"game", "level"})
ACTION_IDS: Final = frozenset(
    {"UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE", "RESET", "ACTION7"}
)
GROUNDED_ITEM_KINDS: Final = frozenset(
    {"confirmed_rule", "recent_effect", "contradiction", "failed_plan", "level_geometry"}
)
KIND_LIMITS: Final = {
    "confirmed_rule": 16,
    "hypothesis": 3,
    "goal": 1,
    "subgoal": 1,
    "recent_effect": 8,
    "contradiction": 8,
    "failed_plan": 8,
    "level_geometry": 8,
}

_ROOT_KEYS: Final = frozenset(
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
_ITEM_REQUIRED_KEYS: Final = frozenset(
    {"item_id", "item_kind", "scope", "statement", "evidence_indices"}
)
_ITEM_OPTIONAL_KEYS: Final = frozenset({"subject_role", "relation", "condition"})
_ID_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


@dataclass(frozen=True, slots=True)
class StateItem:
    """One immutable active ledger fact."""

    item_id: str
    item_kind: str
    scope: str
    statement: str
    evidence_indices: tuple[int, ...]
    subject_role: str | None = None
    relation: str | None = None
    condition: str | None = None

    @property
    def evidence_count(self) -> int:
        """Return the host-derived count of unique settled transitions."""

        return len(self.evidence_indices)


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """Total result returned for both accepted and rejected operations."""

    accepted: bool
    revision: int
    errors: tuple[str, ...] = ()


class _InvalidUpdate(ValueError):
    pass


def _require_exact_int(value: object, path: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise _InvalidUpdate(f"{path} must be a built-in integer >= {minimum}")
    return value


def _require_string(
    value: object,
    path: str,
    *,
    maximum: int,
    allow_empty: bool = False,
) -> str:
    if type(value) is not str:
        raise _InvalidUpdate(f"{path} must be a built-in string")
    if (not allow_empty and not value.strip()) or len(value) > maximum:
        raise _InvalidUpdate(f"{path} has an invalid length")
    return value


def _check_bounded_tree(value: object) -> None:
    """Reject non-JSON types, non-finite numbers, and oversized/deep trees."""

    nodes = 0
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if nodes > MAX_TREE_NODES or depth > MAX_TREE_DEPTH:
            raise _InvalidUpdate("update exceeds the bounded tree contract")
        node_type = type(node)
        if node_type is str:
            if len(node) > MAX_STATEMENT_LENGTH:
                raise _InvalidUpdate("string exceeds the bounded tree contract")
            continue
        if node_type in (int, type(None)):
            continue
        if node_type is bool:
            continue
        if node_type is float:
            if not math.isfinite(node):
                raise _InvalidUpdate("non-finite numbers are forbidden")
            continue
        if node_type is list:
            stack.extend((child, depth + 1) for child in node)
            continue
        if node_type is dict:
            for key, child in node.items():
                if type(key) is not str:
                    raise _InvalidUpdate("object keys must be built-in strings")
                stack.append((child, depth + 1))
            continue
        raise _InvalidUpdate("only exact built-in JSON value types are accepted")


def _canonical_text(value: str | None) -> str:
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _canonical_identity(item: StateItem) -> tuple[str, ...]:
    return (
        item.item_kind,
        item.scope,
        _canonical_text(item.statement),
        _canonical_text(item.subject_role),
        _canonical_text(item.relation),
        _canonical_text(item.condition),
    )


def _fact_slot(item: StateItem) -> tuple[str, ...] | None:
    controlled = (
        _canonical_text(item.subject_role),
        _canonical_text(item.relation),
        _canonical_text(item.condition),
    )
    if not any(controlled):
        return None
    return (item.scope, *controlled)


def _parse_id(value: object, path: str) -> str:
    item_id = _require_string(value, path, maximum=MAX_ITEM_ID_LENGTH)
    if _ID_RE.fullmatch(item_id) is None:
        raise _InvalidUpdate(f"{path} has invalid characters")
    return item_id


def _parse_id_list(value: object, path: str, maximum: int) -> tuple[str, ...]:
    if type(value) is not list or len(value) > maximum:
        raise _InvalidUpdate(f"{path} must be a bounded built-in list")
    parsed = tuple(_parse_id(item, f"{path}[]") for item in value)
    if len(set(parsed)) != len(parsed):
        raise _InvalidUpdate(f"{path} contains duplicates")
    return parsed


def _validate_action_prefix(value: object) -> None:
    if type(value) is not list or len(value) > MAX_ACTION_PREFIX:
        raise _InvalidUpdate("planned_action_prefix must be a bounded list")
    for position, action in enumerate(value):
        path = f"planned_action_prefix[{position}]"
        if type(action) is not dict or "action" not in action:
            raise _InvalidUpdate(f"{path} must have the exact model action schema")
        action_id = action["action"]
        if type(action_id) is not str or action_id not in ACTION_IDS:
            raise _InvalidUpdate(f"{path} is not a supported normalized action")
        if action_id == "MOUSE":
            if frozenset(action) != {"action", "row", "col"} or any(
                type(action[axis]) is not int or not 0 <= action[axis] <= 63
                for axis in ("row", "col")
            ):
                raise _InvalidUpdate(f"{path} has invalid MOUSE coordinates")
        elif frozenset(action) != {"action"}:
            raise _InvalidUpdate(f"{path} has unexpected fields")


def _parse_item(
    value: object,
    *,
    path: str,
    observed_through: int,
    evidence_owners: dict[object, object],
    session_id: str,
) -> StateItem:
    if type(value) is not dict:
        raise _InvalidUpdate(f"{path} must be an object")
    keys = frozenset(value)
    allowed = _ITEM_REQUIRED_KEYS | _ITEM_OPTIONAL_KEYS
    if not _ITEM_REQUIRED_KEYS <= keys or not keys <= allowed:
        raise _InvalidUpdate(f"{path} has missing or unknown keys")

    item_id = _parse_id(value["item_id"], f"{path}.item_id")
    item_kind = _require_string(value["item_kind"], f"{path}.item_kind", maximum=32)
    if item_kind not in ITEM_KINDS:
        raise _InvalidUpdate(f"{path}.item_kind is unknown")
    scope = _require_string(value["scope"], f"{path}.scope", maximum=8)
    if scope not in SCOPES:
        raise _InvalidUpdate(f"{path}.scope is unknown")
    statement = _require_string(
        value["statement"], f"{path}.statement", maximum=MAX_STATEMENT_LENGTH
    )
    raw_evidence = value["evidence_indices"]
    if type(raw_evidence) is not list or len(raw_evidence) > MAX_EVIDENCE_INDICES:
        raise _InvalidUpdate(f"{path}.evidence_indices must be a bounded list")
    evidence = tuple(
        _require_exact_int(index, f"{path}.evidence_indices[]") for index in raw_evidence
    )
    if len(set(evidence)) != len(evidence):
        raise _InvalidUpdate(f"{path}.evidence_indices contains duplicates")
    if item_kind in GROUNDED_ITEM_KINDS and not evidence:
        raise _InvalidUpdate(f"{path}.evidence_indices must ground this item kind")
    for index in evidence:
        if index > observed_through:
            raise _InvalidUpdate(f"{path} cites forward evidence")
        if index not in evidence_owners or evidence_owners[index] != session_id:
            raise _InvalidUpdate(f"{path} cites foreign or unavailable evidence")

    controlled: dict[str, str | None] = {}
    for key in _ITEM_OPTIONAL_KEYS:
        controlled[key] = (
            _require_string(
                value[key], f"{path}.{key}", maximum=MAX_CONTROLLED_FIELD_LENGTH
            )
            if key in value
            else None
        )
    return StateItem(
        item_id=item_id,
        item_kind=item_kind,
        scope=scope,
        statement=statement,
        evidence_indices=tuple(sorted(evidence)),
        subject_role=controlled["subject_role"],
        relation=controlled["relation"],
        condition=controlled["condition"],
    )


def _validate_counts(items: dict[str, StateItem]) -> None:
    if len(items) > MAX_ITEMS:
        raise _InvalidUpdate("active item limit exceeded")
    counts = {kind: 0 for kind in ITEM_KINDS}
    for item in items.values():
        counts[item.item_kind] += 1
    for kind, count in counts.items():
        if count > KIND_LIMITS[kind]:
            raise _InvalidUpdate(f"active {kind} limit exceeded")


class TypedStateLedger:
    """Session-local, revisioned ledger with atomic model delta application."""

    __slots__ = (
        "_identity_owners",
        "_items",
        "_last_observed_transition",
        "_retired_ids",
        "_revision",
        "_session_id",
    )

    def __setattr__(self, name: str, value: object) -> None:
        if name == "_session_id" and hasattr(self, "_session_id"):
            raise AttributeError("session identity is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name == "_session_id":
            raise AttributeError("session identity is immutable")
        object.__delattr__(self, name)

    def __init__(self, session_id: str):
        self._session_id = _require_string(session_id, "session_id", maximum=128)
        self._revision = 0
        self._last_observed_transition = -1
        self._items: dict[str, StateItem] = {}
        self._identity_owners: dict[tuple[str, ...], str] = {}
        self._retired_ids: frozenset[str] = frozenset()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def items(self) -> tuple[StateItem, ...]:
        return tuple(self._items.values())

    @property
    def last_observed_transition(self) -> int:
        return self._last_observed_transition

    def _rejected(self, message: str) -> ApplyResult:
        return ApplyResult(False, self._revision, (message,))

    def apply_update(
        self,
        update: object,
        *,
        current_transition: object,
        evidence_owners: object,
    ) -> ApplyResult:
        """Validate and atomically apply one shallow model delta.

        All model-controlled and boundary arguments are treated as hostile.
        Rejection leaves both active items and the revision unchanged.
        """

        try:
            _check_bounded_tree(update)
            if type(update) is not dict or frozenset(update) != _ROOT_KEYS:
                raise _InvalidUpdate("state_update must have the exact root schema")
            if type(evidence_owners) is not dict:
                raise _InvalidUpdate("evidence_owners must be an exact built-in object")
            for index, owner in evidence_owners.items():
                _require_exact_int(index, "evidence_owners key")
                _require_string(owner, "evidence_owners value", maximum=128)
            authoritative_transition = _require_exact_int(
                current_transition, "current_transition"
            )
            if type(update["schema_version"]) is not int or update["schema_version"] != SCHEMA_VERSION:
                raise _InvalidUpdate("schema_version is unsupported")
            base_revision = _require_exact_int(update["base_revision"], "base_revision")
            if base_revision != self._revision:
                raise _InvalidUpdate("base_revision is stale")
            observed = _require_exact_int(
                update["observed_through_transition"], "observed_through_transition"
            )
            if observed > authoritative_transition:
                raise _InvalidUpdate("observed transition is in the future")
            if observed < self._last_observed_transition:
                raise _InvalidUpdate("observed transition regresses")
            used_ids = _parse_id_list(
                update["used_item_ids"], "used_item_ids", MAX_USED_ITEMS
            )
            if any(item_id not in self._items for item_id in used_ids):
                raise _InvalidUpdate("used_item_ids contains an inactive item")
            _validate_action_prefix(update["planned_action_prefix"])
            _require_string(
                update["predicted_effect"],
                "predicted_effect",
                maximum=MAX_PREDICTED_EFFECT_LENGTH,
                allow_empty=True,
            )
            operations = update["operations"]
            if type(operations) is not list or len(operations) > MAX_OPERATIONS:
                raise _InvalidUpdate("operations must be a bounded list")

            candidate = dict(self._items)
            candidate_identity_owners = dict(self._identity_owners)
            candidate_retired_ids = set(self._retired_ids)
            for position, operation in enumerate(operations):
                self._apply_operation(
                    candidate,
                    candidate_identity_owners,
                    candidate_retired_ids,
                    operation,
                    position=position,
                    observed=observed,
                    evidence_owners=evidence_owners,
                )
            _validate_counts(candidate)
        except Exception as error:
            message = str(error) if isinstance(error, _InvalidUpdate) else "malformed update"
            return self._rejected(message)

        self._items = candidate
        self._identity_owners = candidate_identity_owners
        self._retired_ids = frozenset(candidate_retired_ids)
        self._last_observed_transition = observed
        self._revision += 1
        return ApplyResult(True, self._revision)

    def _apply_operation(
        self,
        candidate: dict[str, StateItem],
        identity_owners: dict[tuple[str, ...], str],
        retired_ids: set[str],
        operation: object,
        *,
        position: int,
        observed: int,
        evidence_owners: dict[object, object],
    ) -> None:
        path = f"operations[{position}]"
        if type(operation) is not dict or type(operation.get("operation")) is not str:
            raise _InvalidUpdate(f"{path} must be an operation object")
        verb = operation["operation"]
        if verb == "retract":
            if frozenset(operation) != {"operation", "item_id"}:
                raise _InvalidUpdate(f"{path} has an invalid retract schema")
            item_id = _parse_id(operation["item_id"], f"{path}.item_id")
            if item_id not in candidate:
                raise _InvalidUpdate(f"{path} retracts an inactive item")
            del candidate[item_id]
            retired_ids.add(item_id)
            return
        if verb not in {"add", "amend"}:
            raise _InvalidUpdate(f"{path}.operation is unknown")
        allowed = {"operation", "item", "supersedes_item_ids"}
        required = {"operation", "item"}
        if verb == "amend":
            allowed.add("item_id")
            allowed.add("supersedes_current")
            required.add("item_id")
        if not required <= frozenset(operation) or not frozenset(operation) <= allowed:
            raise _InvalidUpdate(f"{path} has missing or unknown keys")
        item = _parse_item(
            operation["item"],
            path=f"{path}.item",
            observed_through=observed,
            evidence_owners=evidence_owners,
            session_id=self.session_id,
        )
        supersedes = _parse_id_list(
            operation.get("supersedes_item_ids", []),
            f"{path}.supersedes_item_ids",
            MAX_OPERATIONS,
        )
        if any(item_id not in candidate for item_id in supersedes):
            raise _InvalidUpdate(f"{path} supersedes an inactive item")
        if item.item_id in supersedes:
            raise _InvalidUpdate(f"{path} cannot supersede its own item ID")

        if verb == "add":
            if item.item_id in candidate:
                raise _InvalidUpdate(f"{path} reuses an active item ID")
            if item.item_id in retired_ids:
                raise _InvalidUpdate(f"{path} resurrects a retracted item ID")
        else:
            target_id = _parse_id(operation["item_id"], f"{path}.item_id")
            if target_id not in candidate or item.item_id != target_id:
                raise _InvalidUpdate(f"{path} amendment target does not match")
            current_identity = _canonical_identity(candidate[target_id])
            identity_changed = current_identity != _canonical_identity(item)
            marker_present = "supersedes_current" in operation
            if marker_present and type(operation["supersedes_current"]) is not bool:
                raise _InvalidUpdate(f"{path}.supersedes_current must be a built-in boolean")
            if marker_present and operation["supersedes_current"] is not True:
                raise _InvalidUpdate(f"{path}.supersedes_current may only be true")
            if identity_changed != marker_present:
                raise _InvalidUpdate(f"{path} must explicitly supersede an identity change")

        duplicate_comparison = {
            key: value
            for key, value in candidate.items()
            if not (verb == "amend" and key == item.item_id)
        }
        identity = _canonical_identity(item)
        prior_identity_owner = identity_owners.get(identity)
        if prior_identity_owner is not None and prior_identity_owner != item.item_id:
            raise _InvalidUpdate(f"{path} re-IDs a previously seen item")
        if any(
            _canonical_identity(existing) == identity
            for existing in duplicate_comparison.values()
        ):
            raise _InvalidUpdate(f"{path} duplicates an active item")
        comparison = {
            key: value
            for key, value in candidate.items()
            if key not in supersedes and not (verb == "amend" and key == item.item_id)
        }
        slot = _fact_slot(item)
        conflicts = {
            key for key, existing in comparison.items() if slot is not None and _fact_slot(existing) == slot
        }
        if conflicts:
            raise _InvalidUpdate(f"{path} conflict lacks explicit supersession")
        if supersedes and (
            slot is None
            or any(_fact_slot(candidate[item_id]) != slot for item_id in supersedes)
        ):
            raise _InvalidUpdate(f"{path} supersession is unrelated")
        for item_id in supersedes:
            del candidate[item_id]
        candidate[item.item_id] = item
        identity_owners[identity] = item.item_id

    def clear_level_local(self) -> ApplyResult:
        """Atomically clear level-scoped state after a transition."""

        retained = {key: item for key, item in self._items.items() if item.scope == "game"}
        self._items = retained
        self._revision += 1
        return ApplyResult(True, self._revision)

    def reset_level(self) -> ApplyResult:
        """Apply the same level-local cleanup after RESET."""

        return self.clear_level_local()


__all__ = ["ApplyResult", "StateItem", "TypedStateLedger"]
