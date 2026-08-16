"""Pure, descriptive runtime geometry for local evaluation planning.

This module models harness-slot admission only.  It makes no claim about an
endpoint's queue or service time.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import statistics
from types import MappingProxyType
from typing import Iterable, Literal, Mapping


def _finite_nonnegative(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a real number, not a boolean")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return number


@dataclass(frozen=True)
class JobDuration:
    name: str
    seconds: float
    arm: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("name must be a string")
        if not self.name.strip():
            raise ValueError("name must be nonblank")
        seconds = _finite_nonnegative(self.seconds, "seconds")
        object.__setattr__(self, "seconds", seconds)
        if self.arm is not None:
            if not isinstance(self.arm, str):
                raise TypeError("arm must be a string or None")
            if not self.arm.strip():
                raise ValueError("arm must be nonblank when provided")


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
_TELEMETRY_STATUSES = {
    "observed",
    "derived_same_clock",
    "unknown_missing_timestamp",
}


def _nonblank_string(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value.strip():
        raise ValueError(f"{field} must be nonblank")
    return value


@dataclass(frozen=True)
class TelemetryComponent:
    value_s: float | None
    status: TelemetryStatus
    provenance: str

    def __post_init__(self) -> None:
        _nonblank_string(self.provenance, "provenance")
        if self.status not in _TELEMETRY_STATUSES:
            raise ValueError(f"unsupported telemetry status: {self.status!r}")
        if self.status == "unknown_missing_timestamp":
            if self.value_s is not None:
                raise ValueError("unknown telemetry must not carry a value")
            return
        if self.value_s is None:
            raise ValueError("known telemetry must carry a value")
        value = _finite_nonnegative(self.value_s, "value_s")
        object.__setattr__(self, "value_s", value)

    def as_dict(self) -> dict[str, float | str | None]:
        return {
            "value_s": self.value_s,
            "status": self.status,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class Timestamp:
    value_s: float
    clock_id: str
    provenance: str

    def __post_init__(self) -> None:
        if isinstance(self.value_s, bool) or not isinstance(self.value_s, (int, float)):
            raise TypeError("timestamp value_s must be a real number")
        value = float(self.value_s)
        if not math.isfinite(value):
            raise ValueError("timestamp value_s must be finite")
        object.__setattr__(self, "value_s", value)
        _nonblank_string(self.clock_id, "clock_id")
        _nonblank_string(self.provenance, "provenance")


def nearest_rank(observations: Iterable[float], percentile: float) -> float:
    """Return the conservative nearest-rank quantile for supplied observations."""

    values = tuple(_finite_nonnegative(value, "observation") for value in observations)
    if not values:
        raise ValueError("at least one observation is required")
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise TypeError("percentile must be a real number")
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
        if nominal > 0:
            p90_factor = p90 / nominal
            p95_factor = p95 / nominal

    return DurationSensitivity(
        n=len(ordered),
        min_s=ordered[0],
        median_s=float(statistics.median(ordered)),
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
    """Derive a duration only when both timestamp coordinates share a clock."""

    if not isinstance(start, Timestamp) or not isinstance(end, Timestamp):
        raise TypeError("start and end must be Timestamp values")
    _nonblank_string(provenance, "provenance")
    if start.clock_id != end.clock_id:
        raise ValueError("duration endpoints must use the same clock")
    if end.value_s < start.value_s:
        raise ValueError("end timestamp cannot precede start timestamp")
    return TelemetryComponent(
        end.value_s - start.value_s,
        "derived_same_clock",
        provenance,
    )


_HISTORICAL_UNKNOWN_COMPONENTS = (
    "harness_slot_launch",
    "harness_slot_completion",
    "harness_slot_active",
    "client_request_start",
    "client_response",
    "client_round_trip",
    "endpoint_queue",
    "endpoint_model_service",
    "endpoint_generation",
    "game_lifecycle_start",
    "game_lifecycle_end",
)


def historical_end_to_end_telemetry(
    end_to_end_s: float,
    provenance: str,
) -> Mapping[str, TelemetryComponent]:
    """Label the sole timing fact supported by historical GameRun records.

    Historical lifecycle duration includes time before harness-slot admission.
    Therefore it cannot attest slot launch, client RTT, or any endpoint timing.
    """

    source = _nonblank_string(provenance, "provenance")
    report = {
        name: TelemetryComponent(
            None,
            "unknown_missing_timestamp",
            f"missing timestamp in {source}",
        )
        for name in _HISTORICAL_UNKNOWN_COMPONENTS
    }
    report["game_end_to_end"] = TelemetryComponent(
        end_to_end_s,
        "observed",
        source,
    )
    return MappingProxyType(report)


def schedule_fifo(
    jobs: Iterable[JobDuration],
    concurrency: int,
    deadline_s: float,
    reserve_s: float = 0,
) -> ScheduleReport:
    """Schedule jobs in strict input order on the earliest available slot.

    ``wave`` is an input tranche label (``index // concurrency + 1``), not a
    barrier: a later tranche can launch while an earlier long job is running.
    """

    if isinstance(concurrency, bool) or not isinstance(concurrency, int):
        raise TypeError("concurrency must be a positive integer")
    if concurrency <= 0:
        raise ValueError("concurrency must be a positive integer")
    deadline = _finite_nonnegative(deadline_s, "deadline_s")
    reserve = _finite_nonnegative(reserve_s, "reserve_s")
    if reserve > deadline:
        raise ValueError("reserve_s cannot exceed deadline_s")

    materialized = tuple(jobs)
    if not all(isinstance(job, JobDuration) for job in materialized):
        raise TypeError("jobs must contain only JobDuration values")
    names = [job.name for job in materialized]
    if len(names) != len(set(names)):
        raise ValueError("job names must be unique within a schedule")

    effective_deadline = deadline - reserve
    slots = [(0.0, slot_index) for slot_index in range(concurrency)]
    heapq.heapify(slots)
    scheduled: list[ScheduledJob] = []
    for index, job in enumerate(materialized):
        launch_s, slot_index = heapq.heappop(slots)
        completion_s = launch_s + job.seconds
        if not math.isfinite(completion_s):
            raise ValueError(
                f"derived completion for job {job.name!r} must remain finite"
            )
        heapq.heappush(slots, (completion_s, slot_index))
        overshoot_s = max(0.0, completion_s - effective_deadline)
        scheduled.append(
            ScheduledJob(
                input_index=index,
                name=job.name,
                arm=job.arm,
                seconds=job.seconds,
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
