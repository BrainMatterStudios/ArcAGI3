"""Frozen, authorized game-level decisions and evidence-based transfer."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from random import Random
from statistics import NormalDist, mean
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_json(payload: Any) -> str:
    return _canonical_bytes(payload).decode("ascii")


def _parse_canonical_json(value: str) -> Mapping[str, Any]:
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > 1_000_000:
        raise ValueError("aggregate report JSON is invalid")
    try:
        parsed = json.loads(
            value,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"invalid JSON constant: {token}")
            ),
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("aggregate report JSON is invalid") from exc
    if not isinstance(parsed, Mapping) or _canonical_json(parsed) != value:
        raise ValueError("aggregate report JSON is not canonical")
    return parsed


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _deep_freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_deep_freeze(item) for item in value)
    return value


def _clean(value: float) -> float:
    result = round(float(value), 12)
    return 0.0 if result == -0.0 else result


@dataclass(frozen=True)
class DecisionSpec:
    tie_tolerance: float
    loo_threshold: float
    minimum_effect: float
    resampling_seed: int
    resamples: int
    interval_level: float
    maximum_single_game_share: float
    official_noninferiority_margin: float
    arc_noninferiority_margin: float
    reliability_noninferiority_margins: tuple[tuple[str, float], ...]
    candidate_budget: int
    familywise_alpha: float
    alpha_spending_policy: str
    replication_requirement: str
    allowed_block_orders: tuple[str, ...]

    def __post_init__(self) -> None:
        numeric = (
            self.tie_tolerance, self.loo_threshold, self.minimum_effect,
            self.interval_level, self.maximum_single_game_share,
            self.official_noninferiority_margin, self.arc_noninferiority_margin,
            self.familywise_alpha,
        )
        if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in numeric):
            raise ValueError("decision thresholds must be finite")
        if self.tie_tolerance < 0 or self.minimum_effect < 0:
            raise ValueError("tie tolerance and minimum effect must be nonnegative")
        if self.loo_threshold < 0:
            raise ValueError("LOO threshold must be nonnegative")
        if self.official_noninferiority_margin < 0 or self.arc_noninferiority_margin < 0:
            raise ValueError("panel noninferiority margins must be nonnegative")
        if not 0 < self.interval_level < 1 or not 0 < self.maximum_single_game_share <= 1:
            raise ValueError("interval level or concentration limit is invalid")
        if (
            isinstance(self.resampling_seed, bool)
            or not isinstance(self.resampling_seed, int)
            or isinstance(self.resamples, bool)
            or not isinstance(self.resamples, int)
            or self.resamples < 2_000
            or self.resamples * (1 - self.interval_level) / 2 < 10
        ):
            raise ValueError(
                "resampling requires an explicit seed and adequate tail resolution"
            )
        if not self.reliability_noninferiority_margins:
            raise ValueError("mandatory reliability metrics and margins are required")
        names = [name for name, _ in self.reliability_noninferiority_margins]
        if (
            any(not name or margin < 0 or not math.isfinite(margin)
                for name, margin in self.reliability_noninferiority_margins)
            or len(set(names)) != len(names)
        ):
            raise ValueError("mandatory reliability metrics must be unique with valid margins")
        if (
            isinstance(self.candidate_budget, bool)
            or not isinstance(self.candidate_budget, int)
            or self.candidate_budget < 1
            or not 0 < self.familywise_alpha <= 0.05
            or self.alpha_spending_policy != "bonferroni"
        ):
            raise ValueError("candidate budget and alpha policy are invalid")
        if self.replication_requirement not in {"paired", "blocked", "either"}:
            raise ValueError("replication requirement is invalid")
        if not self.allowed_block_orders or any(
            item not in {"ABBA", "randomized"} for item in self.allowed_block_orders
        ) or len(set(self.allowed_block_orders)) != len(self.allowed_block_orders):
            raise ValueError("allowed block orders must be frozen")

    @property
    def sha256(self) -> str:
        return canonical_spec_sha256(self.to_canonical_payload())

    def to_canonical_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["reliability_noninferiority_margins"] = [
            [name, margin] for name, margin in self.reliability_noninferiority_margins
        ]
        payload["allowed_block_orders"] = list(self.allowed_block_orders)
        return payload

    @classmethod
    def from_canonical_payload(cls, payload: Mapping[str, Any]) -> "DecisionSpec":
        required = {
            "tie_tolerance", "loo_threshold", "minimum_effect", "resampling_seed",
            "resamples", "interval_level", "maximum_single_game_share",
            "official_noninferiority_margin", "arc_noninferiority_margin",
            "reliability_noninferiority_margins", "candidate_budget",
            "familywise_alpha", "alpha_spending_policy", "replication_requirement",
            "allowed_block_orders",
        }
        if not isinstance(payload, Mapping) or set(payload) != required:
            raise ValueError("canonical decision spec schema is not exact")
        margins = payload["reliability_noninferiority_margins"]
        orders = payload["allowed_block_orders"]
        if (
            not isinstance(margins, list)
            or any(not isinstance(item, list) or len(item) != 2 for item in margins)
            or not isinstance(orders, list)
        ):
            raise ValueError("canonical decision spec schema is not exact")
        values = dict(payload)
        values["reliability_noninferiority_margins"] = tuple(
            (item[0], item[1]) for item in margins
        )
        values["allowed_block_orders"] = tuple(orders)
        return cls(**values)


def canonical_spec_sha256(payload: Mapping[str, Any]) -> str:
    spec = DecisionSpec.from_canonical_payload(payload)
    return hashlib.sha256(_canonical_bytes(spec.to_canonical_payload())).hexdigest()


def validate_protected_decision_spec(
    payload: Mapping[str, Any], *, panel_role: str
) -> DecisionSpec:
    if panel_role not in {"official_validation", "arc_interactive"}:
        raise ValueError("protected panel role is invalid")
    spec = DecisionSpec.from_canonical_payload(payload)
    if spec.candidate_budget != 1:
        raise ValueError("protected candidate budget must be exactly one")
    return spec


@dataclass(frozen=True)
class ReliabilityCount:
    events: int
    opportunities: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.events, bool) or not isinstance(self.events, int)
            or isinstance(self.opportunities, bool) or not isinstance(self.opportunities, int)
            or self.events < 0 or self.opportunities < 0 or self.events > self.opportunities
        ):
            raise ValueError("reliability counts require 0 <= events <= opportunities")


@dataclass(frozen=True)
class GamePair:
    game_id: str
    seed: int
    control_score: float
    candidate_score: float
    control_levels: float = 0.0
    candidate_levels: float = 0.0
    control_reliability: Mapping[str, ReliabilityCount] = field(default_factory=dict)
    candidate_reliability: Mapping[str, ReliabilityCount] = field(default_factory=dict)


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    game_token: str
    seed: int
    arm: str
    endpoint_id: str
    restart_id: str
    schedule_id: str
    order_position: int
    order_scheme: str
    requested_seed: int | None
    server_seed_echo: int | None
    request_payload_sha256: str
    randomization_receipt: str | None
    attestation: str


def _run_body(values: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if key != "attestation"}


@dataclass(frozen=True, slots=True)
class RandomizationReceipt:
    opaque_reference: str
    authorization_tag: str


@dataclass(frozen=True, slots=True)
class ReplicationReceipt:
    opaque_reference: str
    authorization_tag: str


@dataclass(frozen=True, slots=True)
class EvaluationPermit:
    opaque_reference: str
    authorization_tag: str


@dataclass(frozen=True, slots=True)
class ObservationReceipt:
    opaque_reference: str
    authorization_tag: str


@dataclass(frozen=True, slots=True)
class ProtectedEvaluationRequest:
    panel_reference: str
    panel_commitment: str
    panel_role: str
    expected_game_count: int
    candidate_id: str
    control_id: str
    attempt: int
    decision_spec_sha256: str
    authorized_alpha: float
    reliability_metric_names: tuple[str, ...]

    def __post_init__(self) -> None:
        strings = (
            self.panel_reference, self.panel_commitment, self.candidate_id,
            self.control_id,
        )
        if any(not isinstance(value, str) or not value or len(value) > 512 for value in strings):
            raise ValueError("protected request identifiers are invalid")
        if self.panel_role not in {"official_validation", "arc_interactive"}:
            raise ValueError("protected request panel role is invalid")
        if (
            isinstance(self.expected_game_count, bool)
            or not isinstance(self.expected_game_count, int)
            or self.expected_game_count < 2
            or self.expected_game_count > 10_000
            or isinstance(self.attempt, bool)
            or not isinstance(self.attempt, int)
            or self.attempt < 1
        ):
            raise ValueError("protected request count or attempt is invalid")
        if (
            not isinstance(self.decision_spec_sha256, str)
            or len(self.decision_spec_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.decision_spec_sha256)
            or isinstance(self.authorized_alpha, bool)
            or not isinstance(self.authorized_alpha, (int, float))
            or not math.isfinite(float(self.authorized_alpha))
            or not 0 < float(self.authorized_alpha) <= 0.05
        ):
            raise ValueError("protected request decision binding is invalid")
        if (
            not isinstance(self.reliability_metric_names, tuple)
            or not self.reliability_metric_names
            or len(self.reliability_metric_names) > 64
            or len(set(self.reliability_metric_names)) != len(self.reliability_metric_names)
            or any(
                not isinstance(name, str) or not name or len(name) > 128
                for name in self.reliability_metric_names
            )
        ):
            raise ValueError("protected request reliability metrics are invalid")


@dataclass(frozen=True, slots=True)
class AggregateDecisionReceipt:
    completion_reference: str
    authorization_tag: str
    canonical_report_json: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.completion_reference, str)
            or not self.completion_reference
            or len(self.completion_reference) > 512
            or not isinstance(self.authorization_tag, str)
            or not self.authorization_tag
            or len(self.authorization_tag) > 512
        ):
            raise ValueError("aggregate completion receipt is invalid")
        _parse_canonical_json(self.canonical_report_json)


class ExternalPreregistrationService(Protocol):
    """External durable authority; implementations are outside this process."""

    def preregister(
        self, *, panel_reference: str, panel_commitment: str, panel_role: str,
        expected_game_count: int, candidate_id: str, control_id: str,
        attempt: int, canonical_decision_spec: Mapping[str, Any],
    ) -> tuple[ProtectedEvaluationRequest, EvaluationPermit]: ...


class ExternalProtectedEvaluationService(Protocol):
    """Opaque RPC surface returning only a signed aggregate completion."""

    def evaluate(
        self, request: ProtectedEvaluationRequest, permit: EvaluationPermit,
        observation: ObservationReceipt, replication: ReplicationReceipt,
    ) -> AggregateDecisionReceipt: ...


class AggregateDecisionValidator(Protocol):
    """External verifier for completion state and exact report digest."""

    def verify(
        self, request: ProtectedEvaluationRequest, receipt: AggregateDecisionReceipt,
    ) -> str: ...


class ProtectedEvaluationUnavailable(RuntimeError):
    """No external durable protected-evaluation service is configured."""


class DefaultDenyProtectedEvaluationService:
    __slots__ = ()

    def evaluate(
        self, request: ProtectedEvaluationRequest, permit: EvaluationPermit,
        observation: ObservationReceipt, replication: ReplicationReceipt,
    ) -> AggregateDecisionReceipt:
        raise ProtectedEvaluationUnavailable(
            "protected evaluation requires an external durable service"
        )


class DefaultDenyAggregateDecisionValidator:
    __slots__ = ()

    def verify(
        self, request: ProtectedEvaluationRequest, receipt: AggregateDecisionReceipt,
    ) -> str:
        raise ProtectedEvaluationUnavailable(
            "aggregate completion requires external authority verification"
        )


_AGGREGATE_REPORT_KEYS = {
    "decision_spec_sha256", "inference_unit", "game_count", "exact_score_delta",
    "tie_tolerance", "minimum_effect", "effect_floor_met", "wins", "losses",
    "ties", "seed_robustness", "interval", "interval_positive", "resampling",
    "leave_one_game_out", "maximum_single_game_share",
    "maximum_single_game_share_limit", "concentration_ok", "breadth_depth",
    "reliability", "replication", "candidate_budget_alpha", "panel_role",
    "panel_noninferiority", "decision",
}


def _exact_object(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != keys:
        raise ValueError(f"aggregate {label} schema is not exact")
    if any(not isinstance(key, str) or len(key) > 128 for key in value):
        raise ValueError(f"aggregate {label} keys are invalid")
    return value


def _bounded_text(value: Any, label: str, *, maximum: int = 128) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f"aggregate {label} is invalid")
    return value


def _report_number(
    value: Any, label: str, *, minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or minimum is not None and float(value) < minimum
        or maximum is not None and float(value) > maximum
    ):
        raise ValueError(f"aggregate {label} is invalid")
    return float(value)


def _report_integer(
    value: Any, label: str, *, minimum: int = 0, maximum: int = 10_000_000,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or value > maximum
    ):
        raise ValueError(f"aggregate {label} is invalid")
    return value


def _report_boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"aggregate {label} is invalid")
    return value


def _report_interval(
    value: Any, label: str, *, minimum: float | None = None,
    maximum: float | None = None,
) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"aggregate {label} is invalid")
    lower = _report_number(value[0], f"{label} lower", minimum=minimum, maximum=maximum)
    upper = _report_number(value[1], f"{label} upper", minimum=minimum, maximum=maximum)
    if lower > upper:
        raise ValueError(f"aggregate {label} is invalid")
    return lower, upper


def _approximately_equal(first: float, second: float) -> bool:
    return math.isclose(first, second, rel_tol=1e-9, abs_tol=1e-9)


def _validate_aggregate_only_report(
    request: ProtectedEvaluationRequest, report: Mapping[str, Any]
) -> None:
    root = _exact_object(report, _AGGREGATE_REPORT_KEYS, "report")
    spec_hash = _bounded_text(root["decision_spec_sha256"], "decision spec hash", maximum=64)
    if (
        len(spec_hash) != 64
        or any(character not in "0123456789abcdef" for character in spec_hash)
        or spec_hash != request.decision_spec_sha256
    ):
        raise ValueError("aggregate report does not match the protected request")
    if root["inference_unit"] != "game" or root["panel_role"] != request.panel_role:
        raise ValueError("aggregate report does not match the protected request")
    game_count = _report_integer(root["game_count"], "game count", minimum=2)
    if game_count != request.expected_game_count:
        raise ValueError("aggregate report does not match the protected request")
    exact_delta = _report_number(root["exact_score_delta"], "exact score delta")
    tie_tolerance = _report_number(root["tie_tolerance"], "tie tolerance", minimum=0)
    minimum_effect = _report_number(root["minimum_effect"], "minimum effect", minimum=0)
    effect_floor_met = _report_boolean(root["effect_floor_met"], "effect floor verdict")
    if effect_floor_met != (exact_delta >= minimum_effect):
        raise ValueError("aggregate effect floor verdict is inconsistent")
    wins = _report_integer(root["wins"], "win count", maximum=game_count)
    losses = _report_integer(root["losses"], "loss count", maximum=game_count)
    ties = _report_integer(root["ties"], "tie count", maximum=game_count)
    if wins + losses + ties != game_count:
        raise ValueError("aggregate game classification counts are inconsistent")

    seed = _exact_object(
        root["seed_robustness"],
        {"distinct_seed_count", "aggregate_sign_consistent"},
        "seed robustness",
    )
    _report_integer(seed["distinct_seed_count"], "distinct seed count", minimum=1)
    _report_boolean(seed["aggregate_sign_consistent"], "seed sign verdict")

    interval = _exact_object(root["interval"], {"level", "lower", "upper"}, "interval")
    level = _report_number(interval["level"], "interval level", minimum=0, maximum=1)
    if level <= 0 or level >= 1:
        raise ValueError("aggregate interval level is invalid")
    lower = _report_number(interval["lower"], "interval lower")
    upper = _report_number(interval["upper"], "interval upper")
    if lower > upper:
        raise ValueError("aggregate interval is invalid")
    interval_positive = _report_boolean(root["interval_positive"], "interval verdict")
    if interval_positive != (lower > 0):
        raise ValueError("aggregate interval verdict is inconsistent")

    resampling = _exact_object(root["resampling"], {"method", "resamples"}, "resampling")
    if resampling["method"] != "game_cluster_bootstrap":
        raise ValueError("aggregate resampling method is invalid")
    _report_integer(resampling["resamples"], "resample count", minimum=2_000)

    loo = _exact_object(
        root["leave_one_game_out"], {"evaluated_games", "threshold", "sign_stable"},
        "leave-one-game-out",
    )
    if _report_integer(loo["evaluated_games"], "LOO game count", minimum=2) != game_count:
        raise ValueError("aggregate LOO game count is inconsistent")
    _report_number(loo["threshold"], "LOO threshold", minimum=0)
    _report_boolean(loo["sign_stable"], "LOO verdict")

    concentration = _report_number(
        root["maximum_single_game_share"], "single-game share", minimum=0, maximum=1
    )
    concentration_limit = _report_number(
        root["maximum_single_game_share_limit"], "single-game share limit",
        minimum=0, maximum=1,
    )
    if concentration_limit <= 0:
        raise ValueError("aggregate single-game share limit is invalid")
    concentration_ok = _report_boolean(root["concentration_ok"], "concentration verdict")
    if concentration_ok != (concentration <= concentration_limit):
        raise ValueError("aggregate concentration verdict is inconsistent")

    breadth = _exact_object(
        root["breadth_depth"],
        {"newly_progressed_games", "games_with_positive_score_delta", "completed_levels_delta"},
        "breadth/depth",
    )
    _report_integer(
        breadth["newly_progressed_games"], "newly progressed game count", maximum=game_count
    )
    positive_games = _report_integer(
        breadth["games_with_positive_score_delta"], "positive game count", maximum=game_count
    )
    if positive_games != wins:
        raise ValueError("aggregate positive game count is inconsistent")
    _report_number(breadth["completed_levels_delta"], "completed levels delta")

    reliability = _exact_object(
        root["reliability"], set(request.reliability_metric_names), "reliability"
    )
    reliability_verdicts: list[bool] = []
    for metric_name in request.reliability_metric_names:
        metric = _exact_object(
            reliability[metric_name],
            {
                "unit", "control", "candidate", "delta", "delta_interval",
                "noninferiority_margin", "noninferiority_met",
            },
            f"reliability metric {metric_name}",
        )
        if metric["unit"] != "events_per_100_opportunities":
            raise ValueError("aggregate reliability unit is invalid")
        arms: dict[str, tuple[int, int, float, tuple[float, float]]] = {}
        for arm_name in ("control", "candidate"):
            arm = _exact_object(
                metric[arm_name], {"events", "opportunities", "rate", "interval"},
                f"reliability {metric_name} {arm_name}",
            )
            opportunities = _report_integer(
                arm["opportunities"], f"{metric_name} {arm_name} opportunities", minimum=1
            )
            events = _report_integer(
                arm["events"], f"{metric_name} {arm_name} events", maximum=opportunities
            )
            rate = _report_number(
                arm["rate"], f"{metric_name} {arm_name} rate", minimum=0, maximum=100
            )
            if not _approximately_equal(rate, 100 * events / opportunities):
                raise ValueError("aggregate reliability rate is inconsistent")
            arm_interval = _report_interval(
                arm["interval"], f"{metric_name} {arm_name} interval", minimum=0, maximum=100
            )
            arms[arm_name] = events, opportunities, rate, arm_interval
        delta = _report_number(metric["delta"], f"{metric_name} delta", minimum=-100, maximum=100)
        if not _approximately_equal(delta, arms["candidate"][2] - arms["control"][2]):
            raise ValueError("aggregate reliability delta is inconsistent")
        delta_interval = _report_interval(
            metric["delta_interval"], f"{metric_name} delta interval", minimum=-100, maximum=100
        )
        expected_delta_interval = (
            arms["candidate"][3][0] - arms["control"][3][1],
            arms["candidate"][3][1] - arms["control"][3][0],
        )
        if not all(
            _approximately_equal(observed, expected)
            for observed, expected in zip(delta_interval, expected_delta_interval, strict=True)
        ):
            raise ValueError("aggregate reliability delta interval is inconsistent")
        margin = _report_number(
            metric["noninferiority_margin"], f"{metric_name} noninferiority margin", minimum=0
        )
        metric_met = _report_boolean(
            metric["noninferiority_met"], f"{metric_name} noninferiority verdict"
        )
        if metric_met != (delta_interval[1] <= margin):
            raise ValueError("aggregate reliability verdict is inconsistent")
        reliability_verdicts.append(metric_met)

    replication = _exact_object(root["replication"], {"mode", "verified"}, "replication")
    if replication["mode"] not in {"paired", "blocked"} or replication["verified"] is not True:
        raise ValueError("aggregate replication evidence is invalid")

    alpha = _exact_object(
        root["candidate_budget_alpha"],
        {"candidate_budget", "familywise_alpha", "alpha_spending_policy"},
        "candidate budget/alpha",
    )
    if (
        _report_integer(alpha["candidate_budget"], "candidate budget", minimum=1) != 1
        or not _approximately_equal(
            _report_number(alpha["familywise_alpha"], "familywise alpha", minimum=0),
            float(request.authorized_alpha),
        )
        or alpha["alpha_spending_policy"] != "bonferroni"
    ):
        raise ValueError("aggregate report does not match the protected request")

    panel = _exact_object(root["panel_noninferiority"], {"margin", "met"}, "panel gate")
    panel_margin = _report_number(panel["margin"], "panel margin", minimum=0)
    panel_met = _report_boolean(panel["met"], "panel verdict")
    if panel_met != (lower >= -panel_margin):
        raise ValueError("aggregate panel verdict is inconsistent")
    decision_value = _bounded_text(root["decision"], "decision", maximum=32)
    allowed_decisions = (
        {"pass", "fail"}
        if request.panel_role == "official_validation"
        else {"pass_noninferiority", "fail_noninferiority"}
    )
    if decision_value not in allowed_decisions:
        raise ValueError("aggregate decision is invalid")
    if request.panel_role == "official_validation":
        expected_pass = (
            effect_floor_met
            and interval_positive
            and loo["sign_stable"]
            and concentration_ok
            and all(reliability_verdicts)
        )
        expected_decision = "pass" if expected_pass else "fail"
    else:
        expected_pass = panel_met and all(reliability_verdicts)
        expected_decision = (
            "pass_noninferiority" if expected_pass else "fail_noninferiority"
        )
    if decision_value != expected_decision:
        raise ValueError("aggregate decision verdict is inconsistent")
    try:
        encoded = _canonical_bytes(report)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("aggregate report is not finite canonical JSON") from exc
    if len(encoded) > 1_000_000:
        raise ValueError("aggregate report is too large")


def _validate_replication_records(
    records: Sequence[RunRecord], *, required_mode: str,
    allowed_block_orders: Sequence[str],
    verify_attestation: Callable[[RunRecord], bool],
    randomization_receipts: Mapping[str, RandomizationReceipt] | None = None,
    verify_randomization: Callable[[RandomizationReceipt, str, tuple[str, ...]], bool]
    | None = None,
) -> tuple[str, tuple[tuple[str, int], ...]]:
    if not records:
        raise ValueError("attested run provenance is required")
    if required_mode not in {"paired", "blocked", "either"}:
        raise ValueError("frozen replication requirement is invalid")
    frozen_orders = tuple(allowed_block_orders)
    if (
        not frozen_orders
        or any(order not in {"ABBA", "randomized"} for order in frozen_orders)
        or len(set(frozen_orders)) != len(frozen_orders)
    ):
        raise ValueError("frozen block orders are invalid")
    grouped: dict[tuple[str, int], list[RunRecord]] = {}
    for record in records:
        if not verify_attestation(record):
            raise ValueError("run attestation is invalid")
        if record.arm not in {"control", "candidate"}:
            raise ValueError("run arm is invalid")
        if record.order_scheme != "randomized" and record.randomization_receipt is not None:
            raise ValueError(
                "nonrandomized runs must not carry a randomization receipt"
            )
        if (
            any(not value for value in (
                record.run_id, record.game_token, record.endpoint_id,
                record.restart_id, record.schedule_id,
            ))
            or len(record.request_payload_sha256) != 64
        ):
            raise ValueError("run provenance is incomplete")
        grouped.setdefault((record.game_token, record.seed), []).append(record)
    schedule_owners: dict[str, tuple[str, int]] = {}
    for game_seed, group in grouped.items():
        schedules = {record.schedule_id for record in group}
        if len(schedules) != 1:
            raise ValueError("game/seed schedule is inconsistent")
        schedule = next(iter(schedules))
        owner = schedule_owners.setdefault(schedule, game_seed)
        if owner != game_seed:
            raise ValueError(
                "replication schedule (including randomized schedule) must have "
                "exactly one game/seed owner"
            )
    receipts = dict(randomization_receipts or {})
    used_randomized_schedules = {
        record.schedule_id for record in records
        if record.order_scheme == "randomized"
    }
    if set(receipts) != used_randomized_schedules:
        raise ValueError("randomization receipts must exactly match used schedules")
    if any(type(receipt) is not RandomizationReceipt for receipt in receipts.values()):
        raise ValueError("randomization receipts are invalid")
    receipt_references = [receipt.opaque_reference for receipt in receipts.values()]
    if (
        any(not isinstance(reference, str) or not reference for reference in receipt_references)
        or len(set(receipt_references)) != len(receipt_references)
    ):
        raise ValueError("randomization receipts must have globally unique references")
    randomized_schedules: set[str] = set()
    deterministic = all(record.requested_seed is not None for record in records)
    if deterministic:
        for group in grouped.values():
            if any(
                item.requested_seed != item.seed or item.server_seed_echo != item.seed
                for item in group
            ):
                raise ValueError("paired seed provenance does not match")
            if (
                len(group) != 2
                or {item.arm for item in group} != {"control", "candidate"}
                or len({item.schedule_id for item in group}) != 1
                or {item.order_position for item in group} != {0, 1}
                or any(item.order_scheme != "matched" for item in group)
            ):
                raise ValueError("paired runs require both arms on a matched schedule")
        mode = "paired"
    else:
        if any(item.requested_seed is not None or item.server_seed_echo is not None
               for item in records):
            raise ValueError("blocked seed provenance is inconsistent")
        if (
            len({item.endpoint_id for item in records}) != len(records)
            or len({item.restart_id for item in records}) != len(records)
        ):
            raise ValueError("blocked runs require fresh distinct endpoint/restart provenance")
        for group in grouped.values():
            if len(group) != 4 or {item.arm for item in group} != {"control", "candidate"}:
                raise ValueError("blocked runs require both arms for every game/seed")
            if len({item.schedule_id for item in group}) != 1:
                raise ValueError("blocked game/seed schedule is inconsistent")
            ordered = sorted(group, key=lambda item: item.order_position)
            if [item.order_position for item in ordered] != [0, 1, 2, 3]:
                raise ValueError("blocked order positions are incomplete")
            arms = tuple(item.arm for item in ordered)
            scheme = {item.order_scheme for item in ordered}
            if scheme == {"ABBA"}:
                if "ABBA" not in frozen_orders:
                    raise ValueError("realized order violates the frozen block order")
                if not (arms[0] == arms[3] and arms[1] == arms[2] and arms[0] != arms[1]):
                    raise ValueError("realized ABBA order is invalid")
            elif scheme == {"randomized"}:
                if "randomized" not in frozen_orders:
                    raise ValueError("realized order violates the frozen block order")
                schedule = ordered[0].schedule_id
                if schedule in randomized_schedules:
                    raise ValueError(
                        "randomized schedules must be globally unique per game/seed group"
                    )
                randomized_schedules.add(schedule)
                receipt = receipts.get(schedule)
                if (
                    receipt is None
                    or verify_randomization is None
                    or any(
                        item.randomization_receipt != receipt.opaque_reference
                        for item in ordered
                    )
                    or not verify_randomization(receipt, schedule, arms)
                ):
                    raise ValueError(
                        "independent randomized order attestation or run "
                        "randomization receipt is missing"
                    )
                if arms.count("control") != 2 or arms.count("candidate") != 2:
                    raise ValueError("realized randomized order is unbalanced")
            else:
                raise ValueError("blocked order must be ABBA or independently randomized")
        mode = "blocked"
    if required_mode != "either" and mode != required_mode:
        raise ValueError("replication mode does not meet the frozen requirement")
    return mode, tuple(sorted(grouped))


def _finite_number(value: Any, label: str, *, nonnegative: bool = True) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or (nonnegative and float(value) < 0)
    ):
        raise ValueError(f"{label} must be a finite valid number")
    return float(value)


def _reliability_payload(value: Any) -> dict[str, ReliabilityCount]:
    if not isinstance(value, Mapping):
        raise ValueError("sealed reliability observations are invalid")
    result: dict[str, ReliabilityCount] = {}
    for name, counts in value.items():
        if not isinstance(name, str) or not name or not isinstance(counts, Mapping):
            raise ValueError("sealed reliability observations are invalid")
        try:
            result[name] = ReliabilityCount(
                events=counts["events"], opportunities=counts["opportunities"]
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("sealed reliability observations are invalid") from exc
    return result


def _pairs_from_payload(payload: Sequence[Mapping[str, Any]]) -> tuple[GamePair, ...]:
    pairs: list[GamePair] = []
    for item in payload:
        if not isinstance(item, Mapping):
            raise ValueError("sealed score observations are invalid")
        try:
            game_id = item["game_id"]
            seed = item["seed"]
            if not isinstance(game_id, str) or not game_id:
                raise ValueError("sealed game identity is invalid")
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("sealed seed is invalid")
            pairs.append(GamePair(
                game_id=game_id,
                seed=seed,
                control_score=_finite_number(item["control_score"], "control score"),
                candidate_score=_finite_number(item["candidate_score"], "candidate score"),
                control_levels=_finite_number(item.get("control_levels", 0.0), "control levels"),
                candidate_levels=_finite_number(
                    item.get("candidate_levels", 0.0), "candidate levels"
                ),
                control_reliability=_reliability_payload(
                    item.get("control_reliability", {})
                ),
                candidate_reliability=_reliability_payload(
                    item.get("candidate_reliability", {})
                ),
            ))
        except KeyError as exc:
            raise ValueError("sealed score observations are incomplete") from exc
    return tuple(pairs)


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _bootstrap_interval(
    deltas: Sequence[float], *, seed: int, resamples: int, level: float
) -> tuple[float, float]:
    generator = Random(seed)
    size = len(deltas)
    samples = [
        mean(deltas[generator.randrange(size)] for _ in range(size))
        for _ in range(resamples)
    ]
    tail = (1 - level) / 2
    return _clean(_quantile(samples, tail)), _clean(_quantile(samples, 1 - tail))


def _wilson(events: int, opportunities: int, level: float) -> tuple[float, float]:
    z = NormalDist().inv_cdf((1 + level) / 2)
    p = events / opportunities
    denominator = 1 + z * z / opportunities
    center = (p + z * z / (2 * opportunities)) / denominator
    radius = z * math.sqrt(
        p * (1 - p) / opportunities + z * z / (4 * opportunities * opportunities)
    ) / denominator
    return 100 * max(0, center - radius), 100 * min(1, center + radius)


def _game_aggregates(pairs: Sequence[GamePair]) -> list[dict[str, float]]:
    grouped: dict[str, list[GamePair]] = {}
    seen: set[tuple[str, int]] = set()
    for pair in pairs:
        key = (pair.game_id, pair.seed)
        if not pair.game_id or key in seen:
            raise ValueError("game/seed observations must be nonempty and unique")
        seen.add(key)
        grouped.setdefault(pair.game_id, []).append(pair)
    result = []
    for observations in grouped.values():
        control = mean(float(item.control_score) for item in observations)
        candidate = mean(float(item.candidate_score) for item in observations)
        if not all(math.isfinite(value) for value in (control, candidate)):
            raise ValueError("exact scores must be finite")
        result.append({
            "control": control,
            "candidate": candidate,
            "delta": candidate - control,
            "depth_delta": mean(
                float(item.candidate_levels) - float(item.control_levels)
                for item in observations
            ),
        })
    return result


def _reliability(
    pairs: Sequence[GamePair], spec: DecisionSpec
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, margin in spec.reliability_noninferiority_margins:
        if any(
            name not in pair.control_reliability or name not in pair.candidate_reliability
            for pair in pairs
        ):
            raise ValueError("mandatory reliability gate is missing")
        control_events = sum(pair.control_reliability[name].events for pair in pairs)
        control_opportunities = sum(
            pair.control_reliability[name].opportunities for pair in pairs
        )
        candidate_events = sum(pair.candidate_reliability[name].events for pair in pairs)
        candidate_opportunities = sum(
            pair.candidate_reliability[name].opportunities for pair in pairs
        )
        if min(control_opportunities, candidate_opportunities) <= 0:
            raise ValueError("mandatory reliability gate has no opportunities")
        control_rate = 100 * control_events / control_opportunities
        candidate_rate = 100 * candidate_events / candidate_opportunities
        control_interval = _wilson(control_events, control_opportunities, spec.interval_level)
        candidate_interval = _wilson(candidate_events, candidate_opportunities, spec.interval_level)
        delta_interval = (
            candidate_interval[0] - control_interval[1],
            candidate_interval[1] - control_interval[0],
        )
        result[name] = {
            "unit": "events_per_100_opportunities",
            "control": {
                "events": control_events,
                "opportunities": control_opportunities,
                "rate": _clean(control_rate),
                "interval": [_clean(item) for item in control_interval],
            },
            "candidate": {
                "events": candidate_events,
                "opportunities": candidate_opportunities,
                "rate": _clean(candidate_rate),
                "interval": [_clean(item) for item in candidate_interval],
            },
            "delta": _clean(candidate_rate - control_rate),
            "delta_interval": [_clean(item) for item in delta_interval],
            "noninferiority_margin": margin,
            "noninferiority_met": delta_interval[1] <= margin,
        }
    return result


def _evaluate_open_pairs(
    pairs: Sequence[GamePair],
    *,
    decision_spec: DecisionSpec,
    panel_role: str,
    replication_mode: str,
) -> dict[str, Any]:
    if not pairs:
        raise ValueError("at least two distinct games are required")
    games = _game_aggregates(pairs)
    if len(games) < 2:
        raise ValueError("at least two distinct games are required before leave-one-out")
    deltas = sorted(game["delta"] for game in games)
    exact_delta = mean(deltas)
    lower, upper = _bootstrap_interval(
        deltas,
        seed=decision_spec.resampling_seed,
        resamples=decision_spec.resamples,
        level=decision_spec.interval_level,
    )
    wins = sum(delta > decision_spec.tie_tolerance for delta in deltas)
    losses = sum(delta < -decision_spec.tie_tolerance for delta in deltas)
    ties = len(deltas) - wins - losses
    loo = [mean(deltas[:index] + deltas[index + 1:]) for index in range(len(deltas))]
    if exact_delta > decision_spec.loo_threshold:
        loo_stable = all(value > decision_spec.loo_threshold for value in loo)
    elif exact_delta < -decision_spec.loo_threshold:
        loo_stable = all(value < -decision_spec.loo_threshold for value in loo)
    else:
        loo_stable = all(abs(value) <= decision_spec.loo_threshold for value in loo)
    positive = [delta for delta in deltas if delta > decision_spec.tie_tolerance]
    concentration = max(positive) / sum(positive) if positive else 0.0
    reliability = _reliability(pairs, decision_spec)
    reliability_ok = all(item["noninferiority_met"] for item in reliability.values())
    seed_groups: dict[int, list[float]] = {}
    for pair in pairs:
        seed_groups.setdefault(pair.seed, []).append(pair.candidate_score - pair.control_score)
    seed_means = [mean(values) for values in seed_groups.values()]
    if exact_delta > 0:
        seed_consistent = all(value > 0 for value in seed_means)
    elif exact_delta < 0:
        seed_consistent = all(value < 0 for value in seed_means)
    else:
        seed_consistent = all(value == 0 for value in seed_means)
    interval_positive = lower > 0.0
    effect_floor_met = exact_delta >= decision_spec.minimum_effect
    concentration_ok = concentration <= decision_spec.maximum_single_game_share
    panel_margin = (
        decision_spec.official_noninferiority_margin
        if panel_role == "official_validation"
        else decision_spec.arc_noninferiority_margin
    )
    panel_noninferiority_met = lower >= -panel_margin
    if panel_role == "official_validation":
        passed = effect_floor_met and interval_positive and loo_stable and concentration_ok
        passed = passed and reliability_ok
        verdict = "pass" if passed else "fail"
    else:
        passed = panel_noninferiority_met and reliability_ok
        verdict = "pass_noninferiority" if passed else "fail_noninferiority"
    return {
        "decision_spec_sha256": decision_spec.sha256,
        "inference_unit": "game",
        "game_count": len(games),
        "exact_score_delta": _clean(exact_delta),
        "tie_tolerance": decision_spec.tie_tolerance,
        "minimum_effect": decision_spec.minimum_effect,
        "effect_floor_met": effect_floor_met,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        # Coarse robustness only: per-seed deltas can expose protected scores.
        "seed_robustness": {
            "distinct_seed_count": len(seed_groups),
            "aggregate_sign_consistent": seed_consistent,
        },
        "interval": {
            "level": decision_spec.interval_level, "lower": lower, "upper": upper,
        },
        "interval_positive": interval_positive,
        "resampling": {
            "method": "game_cluster_bootstrap",
            "resamples": decision_spec.resamples,
        },
        # No LOO values: their vector algebraically reveals every game delta.
        "leave_one_game_out": {
            "evaluated_games": len(games),
            "threshold": decision_spec.loo_threshold,
            "sign_stable": loo_stable,
        },
        "maximum_single_game_share": _clean(concentration),
        "maximum_single_game_share_limit": decision_spec.maximum_single_game_share,
        "concentration_ok": concentration_ok,
        "breadth_depth": {
            "newly_progressed_games": sum(
                game["control"] <= 0 and game["candidate"] > 0 for game in games
            ),
            "games_with_positive_score_delta": wins,
            "completed_levels_delta": _clean(sum(game["depth_delta"] for game in games)),
        },
        "reliability": reliability,
        "replication": {
            "mode": replication_mode,
            "verified": True,
        },
        "candidate_budget_alpha": {
            "candidate_budget": decision_spec.candidate_budget,
            "familywise_alpha": decision_spec.familywise_alpha,
            "alpha_spending_policy": decision_spec.alpha_spending_policy,
        },
        "panel_role": panel_role,
        "panel_noninferiority": {
            "margin": panel_margin,
            "met": panel_noninferiority_met,
        },
        "decision": verdict,
    }


def evaluate_blocked_delta(
    request: ProtectedEvaluationRequest,
    permit: EvaluationPermit,
    observation: ObservationReceipt,
    replication: ReplicationReceipt,
    *,
    service: ExternalProtectedEvaluationService | None = None,
) -> AggregateDecisionReceipt:
    """Submit opaque values to an external aggregate-only evaluation service."""
    external = service or DefaultDenyProtectedEvaluationService()
    receipt = external.evaluate(request, permit, observation, replication)
    if not isinstance(receipt, AggregateDecisionReceipt):
        raise TypeError("external evaluation returned an invalid receipt schema")
    report = _parse_canonical_json(receipt.canonical_report_json)
    _validate_aggregate_only_report(request, report)
    return receipt


def validate_aggregate_decision(
    request: ProtectedEvaluationRequest,
    receipt: AggregateDecisionReceipt,
    *,
    validator: AggregateDecisionValidator | None = None,
) -> Mapping[str, Any]:
    """Return an aggregate report only after external completion verification."""
    if not isinstance(receipt, AggregateDecisionReceipt):
        raise TypeError("aggregate completion receipt is invalid")
    external = validator or DefaultDenyAggregateDecisionValidator()
    verified = external.verify(request, receipt)
    if not isinstance(verified, str) or verified != receipt.canonical_report_json:
        raise ValueError("verified aggregate report does not match the receipt")
    report = _parse_canonical_json(verified)
    _validate_aggregate_only_report(request, report)
    return _deep_freeze(report)


@dataclass(frozen=True)
class SubmittedVariant:
    variant_id: str
    local_control_metric: float
    local_candidate_metric: float
    live_control_score: float
    live_candidate_score: float
    coverage: int


def _fit(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float] | None:
    x_mean, y_mean = mean(xs), mean(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator <= 1e-12:
        return None
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    slope /= denominator
    return y_mean - slope * x_mean, slope


def _transfer_base(
    *, local_delta: float, local_ratio: float | None, coverage: int,
    diagnostics: Mapping[str, Any], quality: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": "insufficient_calibration",
        "local_control_delta": _clean(local_delta),
        "local_control_ratio": None if local_ratio is None else _clean(local_ratio),
        "coverage": coverage,
        **diagnostics,
        "calibration_quality": dict(quality),
        "parameter_uncertainty": None,
        "predicted_live_uplift": None,
        "leader_plus_margin_probability": None,
    }


def _invalid_transfer_base(history: Sequence[SubmittedVariant]) -> dict[str, Any]:
    """JSON-safe fail-closed result that never echoes invalid numeric inputs."""
    return {
        "status": "insufficient_calibration",
        "local_control_delta": None,
        "local_control_ratio": None,
        "coverage": None,
        "breadth_depth": {
            "newly_progressed_games": None,
            "completed_levels_delta": None,
        },
        "maximum_single_game_share": None,
        "cross_panel_signs": {
            "official_validation": None,
            "arc_interactive": None,
        },
        "calibration_quality": {
            "minimum_history": 8,
            "historical_variant_count": len(history),
            "unique_variant_ids": len({
                item.variant_id for item in history if isinstance(item.variant_id, str)
            }),
            "loo_adequate": False,
        },
        "parameter_uncertainty": None,
        "predicted_live_uplift": None,
        "leader_plus_margin_probability": None,
    }


def _valid_transfer_inputs(
    history: Sequence[SubmittedVariant],
    *,
    current_control_metric: Any,
    current_candidate_metric: Any,
    current_live_control_score: Any,
    coverage: Any,
    current_leader_score: Any,
    safety_margin: Any,
    newly_progressed_games: Any,
    completed_levels_delta: Any,
    maximum_single_game_share: Any,
    official_panel_sign: Any,
    arc_interactive_sign: Any,
) -> bool:
    nonnegative_numbers = (
        current_control_metric, current_candidate_metric, current_live_control_score,
        current_leader_score, safety_margin,
    )
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0
        for value in nonnegative_numbers
    ):
        return False
    if (
        isinstance(completed_levels_delta, bool)
        or not isinstance(completed_levels_delta, (int, float))
        or not math.isfinite(float(completed_levels_delta))
        or isinstance(maximum_single_game_share, bool)
        or not isinstance(maximum_single_game_share, (int, float))
        or not math.isfinite(float(maximum_single_game_share))
        or not 0 <= float(maximum_single_game_share) <= 1
        or isinstance(coverage, bool)
        or not isinstance(coverage, int)
        or coverage < 0
        or isinstance(newly_progressed_games, bool)
        or not isinstance(newly_progressed_games, int)
        or newly_progressed_games < 0
        or official_panel_sign not in {"positive", "neutral", "negative"}
        or arc_interactive_sign not in {"positive", "neutral", "negative", "noninferior"}
    ):
        return False
    for item in history:
        if not isinstance(item.variant_id, str) or not item.variant_id:
            return False
        metrics = (
            item.local_control_metric, item.local_candidate_metric,
            item.live_control_score, item.live_candidate_score,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0
            for value in metrics
        ):
            return False
        if (
            isinstance(item.coverage, bool)
            or not isinstance(item.coverage, int)
            or item.coverage < 0
        ):
            return False
    return True


def leaderboard_transfer_report(
    history: Sequence[SubmittedVariant],
    *,
    current_control_metric: float,
    current_candidate_metric: float,
    current_live_control_score: float,
    coverage: int,
    current_leader_score: float,
    safety_margin: float,
    resampling_seed: int,
    samples: int,
    newly_progressed_games: int,
    completed_levels_delta: float,
    maximum_single_game_share: float,
    official_panel_sign: str,
    arc_interactive_sign: str,
) -> dict[str, Any]:
    """Return transfer probability only after adequate out-of-sample calibration."""
    valid_config = (
        isinstance(resampling_seed, int)
        and not isinstance(resampling_seed, bool)
        and isinstance(samples, int)
        and not isinstance(samples, bool)
        and 200 <= samples <= 1_000_000
    )
    if not valid_config or not _valid_transfer_inputs(
        history,
        current_control_metric=current_control_metric,
        current_candidate_metric=current_candidate_metric,
        current_live_control_score=current_live_control_score,
        coverage=coverage,
        current_leader_score=current_leader_score,
        safety_margin=safety_margin,
        newly_progressed_games=newly_progressed_games,
        completed_levels_delta=completed_levels_delta,
        maximum_single_game_share=maximum_single_game_share,
        official_panel_sign=official_panel_sign,
        arc_interactive_sign=arc_interactive_sign,
    ):
        return _invalid_transfer_base(history)
    local_delta = current_candidate_metric - current_control_metric
    local_ratio = current_candidate_metric / current_control_metric if current_control_metric else None
    diagnostics = {
        "breadth_depth": {
            "newly_progressed_games": newly_progressed_games,
            "completed_levels_delta": _clean(completed_levels_delta),
        },
        "maximum_single_game_share": _clean(maximum_single_game_share),
        "cross_panel_signs": {
            "official_validation": official_panel_sign,
            "arc_interactive": arc_interactive_sign,
        },
    }
    initial_quality = {
        "minimum_history": 8,
        "historical_variant_count": len(history),
        "unique_variant_ids": len({item.variant_id for item in history}),
        "loo_adequate": False,
    }
    if (
        len(history) < 8
        or len({item.variant_id for item in history}) != len(history)
        or coverage != 110
        or any(item.coverage != 110 for item in history)
    ):
        return _transfer_base(
            local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
            diagnostics=diagnostics, quality=initial_quality,
        )
    xs = [item.local_candidate_metric - item.local_control_metric for item in history]
    ys = [item.live_candidate_score - item.live_control_score for item in history]
    fit = _fit(xs, ys)
    if fit is None or max(ys) - min(ys) <= 1e-9:
        return _transfer_base(
            local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
            diagnostics=diagnostics, quality=initial_quality,
        )
    intercept, slope = fit
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys, strict=True)]
    residual_sd = math.sqrt(sum(value * value for value in residuals) / (len(residuals) - 2))
    if residual_sd <= 1e-9:
        return _transfer_base(
            local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
            diagnostics=diagnostics, quality=initial_quality,
        )
    loo_errors: list[float] = []
    baseline_errors: list[float] = []
    for held_out in range(len(history)):
        train_x = xs[:held_out] + xs[held_out + 1:]
        train_y = ys[:held_out] + ys[held_out + 1:]
        loo_fit = _fit(train_x, train_y)
        if loo_fit is None:
            return _transfer_base(
                local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
                diagnostics=diagnostics, quality=initial_quality,
            )
        loo_intercept, loo_slope = loo_fit
        loo_errors.append(ys[held_out] - (loo_intercept + loo_slope * xs[held_out]))
        baseline_errors.append(ys[held_out] - mean(train_y))
    loo_rmse = math.sqrt(mean(error * error for error in loo_errors))
    baseline_rmse = math.sqrt(mean(error * error for error in baseline_errors))
    loo_adequate = loo_rmse < 0.9 * baseline_rmse
    quality = {
        **initial_quality,
        "loo_rmse": _clean(loo_rmse),
        "baseline_rmse": _clean(baseline_rmse),
        "loo_adequate": loo_adequate,
    }
    if not loo_adequate:
        return _transfer_base(
            local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
            diagnostics=diagnostics, quality=quality,
        )
    generator = Random(resampling_seed)
    slopes: list[float] = []
    predictions: list[float] = []
    attempts = 0
    while len(predictions) < samples and attempts < samples * 5:
        attempts += 1
        indices = [generator.randrange(len(history)) for _ in history]
        sample_x = [xs[index] for index in indices]
        sample_y = [ys[index] for index in indices]
        sample_fit = _fit(sample_x, sample_y)
        if sample_fit is None:
            continue
        sample_intercept, sample_slope = sample_fit
        sample_residuals = [
            y - (sample_intercept + sample_slope * x)
            for x, y in zip(sample_x, sample_y, strict=True)
        ]
        slopes.append(sample_slope)
        predictions.append(
            sample_intercept + sample_slope * local_delta
            + sample_residuals[generator.randrange(len(sample_residuals))]
        )
    if len(predictions) < samples:
        return _transfer_base(
            local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
            diagnostics=diagnostics, quality=quality,
        )
    threshold = current_leader_score + safety_margin
    successes = sum(current_live_control_score + value >= threshold for value in predictions)
    # Jeffreys-style smoothing prevents finite resampling from asserting 0 or 1.
    probability = (successes + 0.5) / (len(predictions) + 1)
    return {
        "status": "calibrated",
        "local_control_delta": _clean(local_delta),
        "local_control_ratio": None if local_ratio is None else _clean(local_ratio),
        "coverage": coverage,
        **diagnostics,
        "calibration_quality": quality,
        "calibration": {
            "model": "leave_one_variant_out_qualified_pairs_bootstrap",
            "slope": _clean(slope),
            "intercept": _clean(intercept),
            "residual_sd": _clean(residual_sd),
            "seed": resampling_seed,
            "samples": samples,
        },
        "parameter_uncertainty": {
            "slope_interval": [
                _clean(_quantile(slopes, 0.025)), _clean(_quantile(slopes, 0.975))
            ],
        },
        "predicted_live_uplift": {
            "median": _clean(_quantile(predictions, 0.5)),
            "lower": _clean(_quantile(predictions, 0.025)),
            "upper": _clean(_quantile(predictions, 0.975)),
        },
        "current_leader_score": current_leader_score,
        "safety_margin": safety_margin,
        "leader_plus_margin_probability": _clean(probability),
    }
