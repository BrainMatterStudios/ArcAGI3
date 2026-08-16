"""Pure, descriptive runtime geometry for local evaluation planning.

This module models harness-slot admission only. It makes no claim about an
endpoint's queue or service time.

Threat boundary: validators cover ordinary in-process values and serialized
inputs reconstructed through these constructors and builders. They do not
authenticate hostile code already executing in the same Python process. In
particular, comprehensive defense against ``object.__new__``, ``__class__``
reassignment, ``object.__setattr__``, monkeypatching, or memory mutation is
outside this tool's security model. Telemetry semantics enforce structural
consistency; they are not cryptographic proof of identity or provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Iterable, Literal


def _finite_nonnegative(value: object, field: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{field} must be an exact built-in int or float")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return number


def _raw_attribute(value: object, field: str, owner: str) -> object:
    try:
        return object.__getattribute__(value, field)
    except AttributeError as exc:
        raise ValueError(f"{owner} is missing required field {field!r}") from exc


@dataclass(frozen=True)
class JobDuration:
    name: str
    seconds: float
    arm: str | None = None

    def __post_init__(self) -> None:
        _, seconds, _ = _validate_job_duration_raw(self)
        object.__setattr__(self, "seconds", seconds)


def _validate_job_duration_raw(
    value: object,
) -> tuple[str, float, str | None]:
    if type(value) is not JobDuration:
        raise TypeError("job must be an exact JobDuration value")
    name = _nonblank_string(
        _raw_attribute(value, "name", "JobDuration"),
        "name",
    )
    seconds = _finite_nonnegative(
        _raw_attribute(value, "seconds", "JobDuration"),
        "seconds",
    )
    arm_raw = _raw_attribute(value, "arm", "JobDuration")
    arm = None if arm_raw is None else _nonblank_string(arm_raw, "arm")
    return name, seconds, arm


@dataclass(frozen=True)
class ScheduledJob:
    input_index: int
    name: str
    arm: str | None
    seconds: float
    slot_index: int
    harness_slot_launch_s: float
    completion_s: float
    wave: int
    available_by_effective_deadline: bool
    overshoot_s: float


@dataclass(frozen=True)
class ScheduleReport:
    jobs: tuple[ScheduledJob, ...]
    concurrency: int
    deadline_s: float
    reserve_s: float
    reserve_label: str
    reserve_provenance: str
    effective_deadline_s: float
    makespan_s: float
    wave_count: int
    wave_sizes: tuple[int, ...]
    raw_slack_s: float
    effective_slack_s: float
    at_risk_names: tuple[str, ...]
    at_risk_count: int
    deadline_risk: bool


@dataclass(frozen=True)
class DurationSensitivity:
    n: int
    min_s: float
    median_s: float
    p90_s: float
    p95_s: float
    low_n_warning: bool
    warning: str | None
    nominal_s: float | None
    p90_margin_s: float | None
    p95_margin_s: float | None
    p90_factor: float | None
    p95_factor: float | None


TelemetryStatus = Literal[
    "observed", "derived_same_clock", "unknown_missing_timestamp"
]
TelemetrySemantic = Literal[
    "harness.slot_launch",
    "harness.slot_completion",
    "harness.slot_delay",
    "harness.slot_active",
    "client.request_start",
    "client.response",
    "client.round_trip",
    "endpoint.queue",
    "endpoint.model_service",
    "endpoint.generation",
    "game.lifecycle_start",
    "game.lifecycle_end",
    "game.end_to_end",
]
_TELEMETRY_STATUSES = {
    "observed",
    "derived_same_clock",
    "unknown_missing_timestamp",
}
def _nonblank_string(value: object, field: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be an exact built-in str")
    if not str.strip(value):
        raise ValueError(f"{field} must be nonblank")
    return value


@dataclass(frozen=True, init=False)
class TelemetryComponent:
    value_s: float | None
    status: TelemetryStatus
    provenance: str

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("TelemetryComponent values must come from validated builders")

    @property
    def semantic(self) -> TelemetrySemantic:
        semantic = _SEMANTIC_BY_COMPONENT_TYPE.get(type(self))
        if semantic is None:
            raise TypeError("unregistered telemetry component type")
        return semantic

    def as_dict(self) -> dict[str, float | str | None]:
        semantic = self.semantic
        value_s, status, provenance = _validate_component_raw(
            self,
            semantic,
            semantic,
        )
        return {
            "value_s": value_s,
            "status": status,
            "provenance": provenance,
            "semantic": semantic,
        }


class _HarnessSlotLaunchComponent(TelemetryComponent):
    pass


class _HarnessSlotCompletionComponent(TelemetryComponent):
    pass


class _HarnessSlotDelayComponent(TelemetryComponent):
    pass


class _HarnessSlotActiveComponent(TelemetryComponent):
    pass


class _ClientRequestStartComponent(TelemetryComponent):
    pass


class _ClientResponseComponent(TelemetryComponent):
    pass


class _ClientRoundTripComponent(TelemetryComponent):
    pass


class _EndpointQueueComponent(TelemetryComponent):
    pass


class _EndpointModelServiceComponent(TelemetryComponent):
    pass


class _EndpointGenerationComponent(TelemetryComponent):
    pass


class _GameLifecycleStartComponent(TelemetryComponent):
    pass


class _GameLifecycleEndComponent(TelemetryComponent):
    pass


class _GameEndToEndComponent(TelemetryComponent):
    pass


_COMPONENT_TYPE_BY_SEMANTIC: dict[
    TelemetrySemantic, type[TelemetryComponent]
] = {
    "harness.slot_launch": _HarnessSlotLaunchComponent,
    "harness.slot_completion": _HarnessSlotCompletionComponent,
    "harness.slot_delay": _HarnessSlotDelayComponent,
    "harness.slot_active": _HarnessSlotActiveComponent,
    "client.request_start": _ClientRequestStartComponent,
    "client.response": _ClientResponseComponent,
    "client.round_trip": _ClientRoundTripComponent,
    "endpoint.queue": _EndpointQueueComponent,
    "endpoint.model_service": _EndpointModelServiceComponent,
    "endpoint.generation": _EndpointGenerationComponent,
    "game.lifecycle_start": _GameLifecycleStartComponent,
    "game.lifecycle_end": _GameLifecycleEndComponent,
    "game.end_to_end": _GameEndToEndComponent,
}
_SEMANTIC_BY_COMPONENT_TYPE = {
    component_type: semantic
    for semantic, component_type in _COMPONENT_TYPE_BY_SEMANTIC.items()
}
_TELEMETRY_CONSTRUCTION_TOKEN = object()


def _validate_component_raw(
    value: object,
    expected_semantic: TelemetrySemantic,
    field_name: str,
) -> tuple[float | None, TelemetryStatus, str]:
    expected_type = _COMPONENT_TYPE_BY_SEMANTIC[expected_semantic]
    if type(value) is not expected_type:
        actual_semantic = _SEMANTIC_BY_COMPONENT_TYPE.get(type(value))
        if actual_semantic is None:
            raise TypeError(
                f"{field_name} must be the exact registered component type for "
                f"{expected_semantic!r}"
            )
        raise ValueError(
            f"{field_name} requires exact component type for semantic "
            f"{expected_semantic!r}, got {actual_semantic!r}"
        )

    status_raw = _raw_attribute(value, "status", field_name)
    if type(status_raw) is not str:
        raise TypeError(f"{field_name} status must be an exact built-in str")
    if status_raw not in _TELEMETRY_STATUSES:
        raise ValueError(f"{field_name} has unsupported status {status_raw!r}")
    provenance = _nonblank_string(
        _raw_attribute(value, "provenance", field_name),
        f"{field_name} provenance",
    )
    value_raw = _raw_attribute(value, "value_s", field_name)
    if status_raw == "unknown_missing_timestamp":
        if value_raw is not None:
            raise ValueError(f"{field_name} unknown status must not carry value_s")
        value_s: float | None = None
    else:
        if value_raw is None:
            raise ValueError(f"{field_name} known status requires value_s")
        value_s = _finite_nonnegative(value_raw, f"{field_name} value_s")
    return value_s, status_raw, provenance


def _make_component(
    semantic: TelemetrySemantic,
    value_s: float | None,
    status: TelemetryStatus,
    provenance: str,
    *,
    _token: object,
) -> TelemetryComponent:
    if _token is not _TELEMETRY_CONSTRUCTION_TOKEN:
        raise TypeError("invalid telemetry construction authority")
    component_type = _COMPONENT_TYPE_BY_SEMANTIC.get(semantic)
    if component_type is None:
        raise ValueError(f"unsupported telemetry semantic: {semantic!r}")
    source = _nonblank_string(provenance, "provenance")
    if status not in _TELEMETRY_STATUSES:
        raise ValueError(f"unsupported telemetry status: {status!r}")
    if status == "unknown_missing_timestamp":
        if value_s is not None:
            raise ValueError("unknown telemetry must not carry a value")
        value: float | None = None
    else:
        if value_s is None:
            raise ValueError("known telemetry must carry a value")
        value = _finite_nonnegative(value_s, "value_s")

    instance = object.__new__(component_type)
    object.__setattr__(instance, "value_s", value)
    object.__setattr__(instance, "status", status)
    object.__setattr__(instance, "provenance", source)
    _validate_component_raw(instance, semantic, semantic)
    return instance


@dataclass(frozen=True)
class Timestamp:
    value_s: float
    clock_id: str
    domain: "TimestampDomain"
    kind: "TimestampKind"
    provenance: str

    def __post_init__(self) -> None:
        value, _, _, _, _ = _validate_timestamp_raw(self)
        object.__setattr__(self, "value_s", value)


TimestampDomain = Literal["harness", "client", "endpoint", "game"]
TimestampKind = Literal[
    "harness_wait_start",
    "harness_slot_launch",
    "harness_slot_completion",
    "client_request_start",
    "client_response",
    "endpoint_request_received",
    "endpoint_service_start",
    "endpoint_service_end",
    "endpoint_generation_start",
    "endpoint_generation_end",
    "game_lifecycle_start",
    "game_lifecycle_end",
]
_TIMESTAMP_KINDS_BY_DOMAIN: dict[str, frozenset[str]] = {
    "harness": frozenset(
        {"harness_wait_start", "harness_slot_launch", "harness_slot_completion"}
    ),
    "client": frozenset({"client_request_start", "client_response"}),
    "endpoint": frozenset(
        {
            "endpoint_request_received",
            "endpoint_service_start",
            "endpoint_service_end",
            "endpoint_generation_start",
            "endpoint_generation_end",
        }
    ),
    "game": frozenset({"game_lifecycle_start", "game_lifecycle_end"}),
}


def _validate_timestamp_raw(
    value: object,
) -> tuple[float, str, str, str, str]:
    if type(value) is not Timestamp:
        raise TypeError("timestamp must be an exact Timestamp value")
    value_s = _finite_nonnegative(
        _raw_attribute(value, "value_s", "Timestamp"),
        "timestamp value_s",
    )
    clock_id = _nonblank_string(
        _raw_attribute(value, "clock_id", "Timestamp"),
        "clock_id",
    )
    domain = _nonblank_string(
        _raw_attribute(value, "domain", "Timestamp"),
        "domain",
    )
    kind = _nonblank_string(
        _raw_attribute(value, "kind", "Timestamp"),
        "kind",
    )
    provenance = _nonblank_string(
        _raw_attribute(value, "provenance", "Timestamp"),
        "provenance",
    )
    if domain not in _TIMESTAMP_KINDS_BY_DOMAIN:
        raise ValueError(f"unsupported timestamp domain: {domain!r}")
    if kind not in _TIMESTAMP_KINDS_BY_DOMAIN[domain]:
        raise ValueError(
            f"timestamp kind {kind!r} does not belong to domain {domain!r}"
        )
    return value_s, clock_id, domain, kind, provenance
_AUTHORIZED_DURATION_PAIRS: dict[tuple[str, str, str], TelemetrySemantic] = {
    ("harness", "harness_wait_start", "harness_slot_launch"): "harness.slot_delay",
    (
        "harness",
        "harness_slot_launch",
        "harness_slot_completion",
    ): "harness.slot_active",
    ("client", "client_request_start", "client_response"): "client.round_trip",
    (
        "endpoint",
        "endpoint_request_received",
        "endpoint_service_start",
    ): "endpoint.queue",
    (
        "endpoint",
        "endpoint_service_start",
        "endpoint_service_end",
    ): "endpoint.model_service",
    (
        "endpoint",
        "endpoint_generation_start",
        "endpoint_generation_end",
    ): "endpoint.generation",
    ("game", "game_lifecycle_start", "game_lifecycle_end"): "game.end_to_end",
}


def _require_component(
    value: object,
    expected_semantic: TelemetrySemantic,
    field_name: str,
) -> None:
    _validate_component_raw(value, expected_semantic, field_name)


def _validate_container_components(
    value: object,
    owner: str,
    fields: tuple[tuple[str, TelemetrySemantic], ...],
) -> None:
    for field_name, semantic in fields:
        _require_component(
            _raw_attribute(value, field_name, owner),
            semantic,
            semantic,
        )


@dataclass(frozen=True)
class HarnessTelemetry:
    slot_launch: TelemetryComponent
    slot_completion: TelemetryComponent
    slot_delay: TelemetryComponent
    slot_active: TelemetryComponent

    def __post_init__(self) -> None:
        _validate_container_components(
            self,
            "HarnessTelemetry",
            (
                ("slot_launch", "harness.slot_launch"),
                ("slot_completion", "harness.slot_completion"),
                ("slot_delay", "harness.slot_delay"),
                ("slot_active", "harness.slot_active"),
            ),
        )


@dataclass(frozen=True)
class ClientTelemetry:
    request_start: TelemetryComponent
    response: TelemetryComponent
    round_trip: TelemetryComponent

    def __post_init__(self) -> None:
        _validate_container_components(
            self,
            "ClientTelemetry",
            (
                ("request_start", "client.request_start"),
                ("response", "client.response"),
                ("round_trip", "client.round_trip"),
            ),
        )


@dataclass(frozen=True)
class EndpointTelemetry:
    queue: TelemetryComponent
    model_service: TelemetryComponent
    generation: TelemetryComponent

    def __post_init__(self) -> None:
        _validate_container_components(
            self,
            "EndpointTelemetry",
            (
                ("queue", "endpoint.queue"),
                ("model_service", "endpoint.model_service"),
                ("generation", "endpoint.generation"),
            ),
        )


@dataclass(frozen=True)
class GameTelemetry:
    lifecycle_start: TelemetryComponent
    lifecycle_end: TelemetryComponent
    end_to_end: TelemetryComponent

    def __post_init__(self) -> None:
        _validate_container_components(
            self,
            "GameTelemetry",
            (
                ("lifecycle_start", "game.lifecycle_start"),
                ("lifecycle_end", "game.lifecycle_end"),
                ("end_to_end", "game.end_to_end"),
            ),
        )


@dataclass(frozen=True)
class RuntimeTelemetryReport:
    harness: HarnessTelemetry
    client: ClientTelemetry
    endpoint: EndpointTelemetry
    game: GameTelemetry

    def __post_init__(self) -> None:
        nested: list[object] = []
        for field_name, expected_type in (
            ("harness", HarnessTelemetry),
            ("client", ClientTelemetry),
            ("endpoint", EndpointTelemetry),
            ("game", GameTelemetry),
        ):
            value = _raw_attribute(self, field_name, "RuntimeTelemetryReport")
            if type(value) is not expected_type:
                raise TypeError(
                    f"{field_name} must be a {expected_type.__name__} container"
                )
            nested.append(value)
        _validate_container_components(
            nested[0],
            "HarnessTelemetry",
            (
                ("slot_launch", "harness.slot_launch"),
                ("slot_completion", "harness.slot_completion"),
                ("slot_delay", "harness.slot_delay"),
                ("slot_active", "harness.slot_active"),
            ),
        )
        _validate_container_components(
            nested[1],
            "ClientTelemetry",
            (
                ("request_start", "client.request_start"),
                ("response", "client.response"),
                ("round_trip", "client.round_trip"),
            ),
        )
        _validate_container_components(
            nested[2],
            "EndpointTelemetry",
            (
                ("queue", "endpoint.queue"),
                ("model_service", "endpoint.model_service"),
                ("generation", "endpoint.generation"),
            ),
        )
        _validate_container_components(
            nested[3],
            "GameTelemetry",
            (
                ("lifecycle_start", "game.lifecycle_start"),
                ("lifecycle_end", "game.lifecycle_end"),
                ("end_to_end", "game.end_to_end"),
            ),
        )


def nearest_rank(observations: Iterable[float], percentile: float) -> float:
    """Return the conservative nearest-rank quantile for supplied observations."""

    values = tuple(_finite_nonnegative(value, "observation") for value in observations)
    if not values:
        raise ValueError("at least one observation is required")
    if type(percentile) not in (int, float):
        raise TypeError("percentile must be an exact built-in int or float")
    percentile_value = float(percentile)
    if not math.isfinite(percentile_value) or not 0 < percentile_value <= 1:
        raise ValueError("percentile must be finite and in (0, 1]")
    ordered = sorted(values)
    rank = math.ceil(percentile_value * len(ordered))
    return ordered[rank - 1]


def summarize_durations(
    observations: Iterable[float], nominal_s: float | None = None
) -> DurationSensitivity:
    """Summarize observed durations without inventing an unstated baseline."""

    values = tuple(_finite_nonnegative(value, "observation") for value in observations)
    if not values:
        raise ValueError("at least one observation is required")
    ordered = sorted(values)
    p90 = nearest_rank(ordered, 0.90)
    p95 = nearest_rank(ordered, 0.95)
    maximum = ordered[-1]
    collapsed = p90 == maximum and p95 == maximum

    nominal: float | None = None
    p90_margin: float | None = None
    p95_margin: float | None = None
    p90_factor: float | None = None
    p95_factor: float | None = None
    if nominal_s is not None:
        nominal = _finite_nonnegative(nominal_s, "nominal_s")
        p90_margin = p90 - nominal
        p95_margin = p95 - nominal
        if not math.isfinite(p90_margin) or not math.isfinite(p95_margin):
            raise ValueError("derived duration margin must remain finite")
        if nominal > 0:
            p90_factor = p90 / nominal
            p95_factor = p95 / nominal
            if not math.isfinite(p90_factor) or not math.isfinite(p95_factor):
                raise ValueError("derived duration factor must remain finite")

    middle = len(ordered) // 2
    if len(ordered) % 2:
        median = ordered[middle]
    else:
        lower = ordered[middle - 1]
        upper = ordered[middle]
        median = lower + (upper - lower) / 2
    if not math.isfinite(median):
        raise ValueError("derived median must remain finite")

    return DurationSensitivity(
        n=len(ordered),
        min_s=ordered[0],
        median_s=median,
        p90_s=p90,
        p95_s=p95,
        low_n_warning=collapsed,
        warning=(
            "P90 and P95 both equal the sample maximum; interpret this low-resolution "
            "tail estimate cautiously."
            if collapsed
            else None
        ),
        nominal_s=nominal,
        p90_margin_s=p90_margin,
        p95_margin_s=p95_margin,
        p90_factor=p90_factor,
        p95_factor=p95_factor,
    )


def derive_same_clock_duration(
    start: Timestamp,
    end: Timestamp,
    *,
    provenance: str,
) -> TelemetryComponent:
    """Derive a duration from one explicitly authorized semantic pair."""

    start_value, start_clock, start_domain, start_kind, _ = _validate_timestamp_raw(
        start
    )
    end_value, end_clock, end_domain, end_kind, _ = _validate_timestamp_raw(end)
    _nonblank_string(provenance, "provenance")
    pair = (start_domain, start_kind, end_kind)
    if start_domain != end_domain or pair not in _AUTHORIZED_DURATION_PAIRS:
        raise ValueError(
            "duration endpoints do not form an authorized semantic pair"
        )
    if start_clock != end_clock:
        raise ValueError("duration endpoints must use the same clock")
    if end_value < start_value:
        raise ValueError("end timestamp cannot precede start timestamp")
    return _make_component(
        _AUTHORIZED_DURATION_PAIRS[pair],
        end_value - start_value,
        "derived_same_clock",
        provenance,
        _token=_TELEMETRY_CONSTRUCTION_TOKEN,
    )


def _unknown_component(name: TelemetrySemantic) -> TelemetryComponent:
    return _make_component(
        name,
        None,
        "unknown_missing_timestamp",
        f"missing typed timestamp for {name}",
        _token=_TELEMETRY_CONSTRUCTION_TOKEN,
    )


def _validate_typed_timestamp(
    timestamp: Timestamp | None,
    *,
    expected_domain: TimestampDomain,
    expected_kind: TimestampKind,
    name: str,
) -> tuple[float, str, str, str, str] | None:
    if timestamp is None:
        return None
    raw = _validate_timestamp_raw(timestamp)
    _, _, domain, kind, _ = raw
    if domain != expected_domain:
        raise ValueError(
            f"{name} must belong to domain {expected_domain!r}, got "
            f"{domain!r}"
        )
    if kind != expected_kind:
        raise ValueError(
            f"{name} must have timestamp kind {expected_kind!r}, got "
            f"{kind!r}"
        )
    return raw


def _timestamp_component(
    timestamp: Timestamp | None,
    *,
    expected_domain: TimestampDomain,
    expected_kind: TimestampKind,
    name: TelemetrySemantic,
) -> TelemetryComponent:
    raw = _validate_typed_timestamp(
        timestamp,
        expected_domain=expected_domain,
        expected_kind=expected_kind,
        name=name,
    )
    if raw is None:
        return _unknown_component(name)
    value_s, _, _, _, provenance = raw
    return _make_component(
        name,
        value_s,
        "observed",
        provenance,
        _token=_TELEMETRY_CONSTRUCTION_TOKEN,
    )


def _paired_duration(
    start: Timestamp | None,
    end: Timestamp | None,
    *,
    expected_domain: TimestampDomain,
    expected_start_kind: TimestampKind,
    expected_end_kind: TimestampKind,
    name: TelemetrySemantic,
    provenance: str,
) -> TelemetryComponent:
    _validate_typed_timestamp(
        start,
        expected_domain=expected_domain,
        expected_kind=expected_start_kind,
        name=f"{name}.start",
    )
    _validate_typed_timestamp(
        end,
        expected_domain=expected_domain,
        expected_kind=expected_end_kind,
        name=f"{name}.end",
    )
    if start is None or end is None:
        return _unknown_component(name)
    return derive_same_clock_duration(
        start,
        end,
        provenance=provenance,
    )


def build_runtime_telemetry(
    *,
    harness_wait_start: Timestamp | None = None,
    harness_slot_launch: Timestamp | None = None,
    harness_slot_completion: Timestamp | None = None,
    client_request_start: Timestamp | None = None,
    client_response: Timestamp | None = None,
    endpoint_request_received: Timestamp | None = None,
    endpoint_service_start: Timestamp | None = None,
    endpoint_service_end: Timestamp | None = None,
    endpoint_generation_start: Timestamp | None = None,
    endpoint_generation_end: Timestamp | None = None,
    game_lifecycle_start: Timestamp | None = None,
    game_lifecycle_end: Timestamp | None = None,
    observed_game_end_to_end_s: float | None = None,
    observed_game_end_to_end_provenance: str | None = None,
) -> RuntimeTelemetryReport:
    """Build a fixed report without crossing semantic or clock domains.

    Harness admission delay and endpoint queue latency have different typed
    sources. Supplying a harness timestamp in an endpoint field fails closed.
    """

    slot_launch = _timestamp_component(
        harness_slot_launch,
        expected_domain="harness",
        expected_kind="harness_slot_launch",
        name="harness.slot_launch",
    )
    slot_completion = _timestamp_component(
        harness_slot_completion,
        expected_domain="harness",
        expected_kind="harness_slot_completion",
        name="harness.slot_completion",
    )
    request_start = _timestamp_component(
        client_request_start,
        expected_domain="client",
        expected_kind="client_request_start",
        name="client.request_start",
    )
    response = _timestamp_component(
        client_response,
        expected_domain="client",
        expected_kind="client_response",
        name="client.response",
    )
    lifecycle_start = _timestamp_component(
        game_lifecycle_start,
        expected_domain="game",
        expected_kind="game_lifecycle_start",
        name="game.lifecycle_start",
    )
    lifecycle_end = _timestamp_component(
        game_lifecycle_end,
        expected_domain="game",
        expected_kind="game_lifecycle_end",
        name="game.lifecycle_end",
    )

    if observed_game_end_to_end_s is not None:
        if observed_game_end_to_end_provenance is None:
            raise ValueError(
                "observed_game_end_to_end_provenance is required with an observed value"
            )
        game_end_to_end = _make_component(
            "game.end_to_end",
            observed_game_end_to_end_s,
            "observed",
            observed_game_end_to_end_provenance,
            _token=_TELEMETRY_CONSTRUCTION_TOKEN,
        )
    else:
        if observed_game_end_to_end_provenance is not None:
            raise ValueError(
                "observed game provenance cannot be supplied without an observed value"
            )
        game_end_to_end = _paired_duration(
            game_lifecycle_start,
            game_lifecycle_end,
            expected_domain="game",
            expected_start_kind="game_lifecycle_start",
            expected_end_kind="game_lifecycle_end",
            name="game.end_to_end",
            provenance="game lifecycle start/end timestamps",
        )

    return RuntimeTelemetryReport(
        harness=HarnessTelemetry(
            slot_launch=slot_launch,
            slot_completion=slot_completion,
            slot_delay=_paired_duration(
                harness_wait_start,
                harness_slot_launch,
                expected_domain="harness",
                expected_start_kind="harness_wait_start",
                expected_end_kind="harness_slot_launch",
                name="harness.slot_delay",
                provenance="harness wait-start to slot-launch timestamps",
            ),
            slot_active=_paired_duration(
                harness_slot_launch,
                harness_slot_completion,
                expected_domain="harness",
                expected_start_kind="harness_slot_launch",
                expected_end_kind="harness_slot_completion",
                name="harness.slot_active",
                provenance="harness slot-launch to completion timestamps",
            ),
        ),
        client=ClientTelemetry(
            request_start=request_start,
            response=response,
            round_trip=_paired_duration(
                client_request_start,
                client_response,
                expected_domain="client",
                expected_start_kind="client_request_start",
                expected_end_kind="client_response",
                name="client.round_trip",
                provenance="client request/response timestamps",
            ),
        ),
        endpoint=EndpointTelemetry(
            queue=_paired_duration(
                endpoint_request_received,
                endpoint_service_start,
                expected_domain="endpoint",
                expected_start_kind="endpoint_request_received",
                expected_end_kind="endpoint_service_start",
                name="endpoint.queue",
                provenance="endpoint receive/service-start timestamps",
            ),
            model_service=_paired_duration(
                endpoint_service_start,
                endpoint_service_end,
                expected_domain="endpoint",
                expected_start_kind="endpoint_service_start",
                expected_end_kind="endpoint_service_end",
                name="endpoint.model_service",
                provenance="endpoint service start/end timestamps",
            ),
            generation=_paired_duration(
                endpoint_generation_start,
                endpoint_generation_end,
                expected_domain="endpoint",
                expected_start_kind="endpoint_generation_start",
                expected_end_kind="endpoint_generation_end",
                name="endpoint.generation",
                provenance="endpoint generation start/end timestamps",
            ),
        ),
        game=GameTelemetry(
            lifecycle_start=lifecycle_start,
            lifecycle_end=lifecycle_end,
            end_to_end=game_end_to_end,
        ),
    )


def historical_end_to_end_telemetry(
    end_to_end_s: float,
    provenance: str,
) -> RuntimeTelemetryReport:
    """Label the sole timing fact supported by historical GameRun records.

    Historical lifecycle duration includes time before harness-slot admission.
    Therefore it cannot attest slot launch, client RTT, or any endpoint timing.
    """

    return build_runtime_telemetry(
        observed_game_end_to_end_s=end_to_end_s,
        observed_game_end_to_end_provenance=_nonblank_string(
            provenance, "provenance"
        ),
    )


def schedule_fifo(
    jobs: Iterable[JobDuration],
    concurrency: int,
    deadline_s: float,
    reserve_s: float = 0,
    *,
    reserve_label: str | None = None,
    reserve_provenance: str | None = None,
) -> ScheduleReport:
    """Schedule jobs in strict input order on the earliest available slot.

    ``wave`` is an input tranche label (``index // concurrency + 1``), not a
    barrier: a later tranche can launch while an earlier long job is running.
    """

    if type(concurrency) is not int:
        raise TypeError("concurrency must be an exact built-in int")
    if concurrency <= 0:
        raise ValueError("concurrency must be a positive integer")
    deadline = _finite_nonnegative(deadline_s, "deadline_s")
    reserve = _finite_nonnegative(reserve_s, "reserve_s")
    if reserve > deadline:
        raise ValueError("reserve_s cannot exceed deadline_s")
    effective_deadline = deadline - reserve
    if not math.isfinite(effective_deadline):
        raise ValueError("derived effective deadline must remain finite")
    if reserve > 0 and effective_deadline >= deadline:
        raise ValueError(
            "positive reserve must reduce the derived effective deadline"
        )
    if reserve > 0:
        if reserve_label is None:
            raise ValueError("reserve_label is required when reserve_s is positive")
        if reserve_provenance is None:
            raise ValueError(
                "reserve_provenance is required when reserve_s is positive"
            )
    if reserve_label is None and reserve_provenance is None:
        resolved_reserve_label = "no-reserve"
        resolved_reserve_provenance = "schedule_fifo default zero-reserve scenario"
    elif reserve_label is None:
        raise ValueError("reserve_label is required with reserve_provenance")
    elif reserve_provenance is None:
        raise ValueError("reserve_provenance is required with reserve_label")
    else:
        resolved_reserve_label = _nonblank_string(reserve_label, "reserve_label")
        resolved_reserve_provenance = _nonblank_string(
            reserve_provenance, "reserve_provenance"
        )

    materialized = tuple(jobs)
    validated_jobs = tuple(_validate_job_duration_raw(job) for job in materialized)
    names = [name for name, _, _ in validated_jobs]
    if len(names) != len(set(names)):
        raise ValueError("job names must be unique within a schedule")

    slots = [(0.0, slot_index) for slot_index in range(concurrency)]
    heapq.heapify(slots)
    scheduled: list[ScheduledJob] = []
    for index, (name, seconds, arm) in enumerate(validated_jobs):
        launch_s, slot_index = heapq.heappop(slots)
        completion_s = launch_s + seconds
        if not math.isfinite(completion_s):
            raise ValueError(
                f"derived completion for job {name!r} must remain finite"
            )
        if seconds > 0 and completion_s <= launch_s:
            raise ValueError(
                f"positive duration for job {name!r} must advance completion"
            )
        heapq.heappush(slots, (completion_s, slot_index))
        overshoot_s = max(0.0, completion_s - effective_deadline)
        scheduled.append(
            ScheduledJob(
                input_index=index,
                name=name,
                arm=arm,
                seconds=seconds,
                slot_index=slot_index,
                harness_slot_launch_s=launch_s,
                completion_s=completion_s,
                wave=index // concurrency + 1,
                available_by_effective_deadline=completion_s <= effective_deadline,
                overshoot_s=overshoot_s,
            )
        )

    makespan = max((job.completion_s for job in scheduled), default=0.0)
    wave_count = math.ceil(len(scheduled) / concurrency)
    wave_sizes = tuple(
        min(concurrency, len(scheduled) - wave_index * concurrency)
        for wave_index in range(wave_count)
    )
    at_risk = tuple(
        job.name for job in scheduled if not job.available_by_effective_deadline
    )
    return ScheduleReport(
        jobs=tuple(scheduled),
        concurrency=concurrency,
        deadline_s=deadline,
        reserve_s=reserve,
        reserve_label=resolved_reserve_label,
        reserve_provenance=resolved_reserve_provenance,
        effective_deadline_s=effective_deadline,
        makespan_s=makespan,
        wave_count=wave_count,
        wave_sizes=wave_sizes,
        raw_slack_s=deadline - makespan,
        effective_slack_s=effective_deadline - makespan,
        at_risk_names=at_risk,
        at_risk_count=len(at_risk),
        deadline_risk=bool(at_risk),
    )
