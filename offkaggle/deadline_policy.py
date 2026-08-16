"""Pure, monotonic deadline accounting for local ARC-AGI wave studies.

The policy is deliberately separate from the scored harness.  It can measure a
run and evaluate candidate admission/timeout decisions without changing the
notebook's current ``benchmark_no_soft_end_time`` behavior.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable


def _finite_nonnegative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite non-negative number")
    converted = float(value)
    if not math.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return converted


def _nonempty(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True, slots=True)
class DeadlineJob:
    """A preregistered job and the source used for fair admission."""

    job_id: str
    source_id: str

    def __post_init__(self) -> None:
        _nonempty("job_id", self.job_id)
        _nonempty("source_id", self.source_id)


def fair_round_robin(jobs: Iterable[DeadlineJob]) -> tuple[DeadlineJob, ...]:
    """Return a stable source-round-robin order.

    Source order is first-seen order and order within each source is unchanged.
    Thus an input grouped by source cannot consume a third slot for one source
    before every source with at least one job has consumed its first slot.
    """

    source_order: list[str] = []
    queues: dict[str, deque[DeadlineJob]] = {}
    for job in jobs:
        if not isinstance(job, DeadlineJob):
            raise TypeError("jobs must contain DeadlineJob instances")
        if job.source_id not in queues:
            source_order.append(job.source_id)
            queues[job.source_id] = deque()
        queues[job.source_id].append(job)

    result: list[DeadlineJob] = []
    while queues:
        for source_id in tuple(source_order):
            queue = queues.get(source_id)
            if queue is None:
                continue
            result.append(queue.popleft())
            if not queue:
                del queues[source_id]
    return tuple(result)


class DeadlineBudget:
    """Thread-safe monotonic budget and atomic job-lifecycle recorder."""

    def __init__(
        self,
        *,
        jobs: Iterable[DeadlineJob],
        total_s: float,
        setup_reserve_s: float,
        finalization_reserve_s: float,
        request_reserve_s: float,
        tool_reserve_s: float,
        cancellation_grace_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._clock = clock
        self._total_s = _finite_nonnegative("total_s", total_s)
        self._setup_reserve_s = _finite_nonnegative(
            "setup_reserve_s", setup_reserve_s)
        self._finalization_reserve_s = _finite_nonnegative(
            "finalization_reserve_s", finalization_reserve_s)
        self._request_reserve_s = _finite_nonnegative(
            "request_reserve_s", request_reserve_s)
        self._tool_reserve_s = _finite_nonnegative(
            "tool_reserve_s", tool_reserve_s)
        self._cancellation_grace_s = _finite_nonnegative(
            "cancellation_grace_s", cancellation_grace_s)

        registered = tuple(jobs)
        if any(not isinstance(job, DeadlineJob) for job in registered):
            raise TypeError("jobs must contain DeadlineJob instances")
        identifiers = [job.job_id for job in registered]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("jobs contain duplicate job_id values")

        self._jobs = registered
        self._by_id = {job.job_id: job for job in registered}
        self._states = {job.job_id: "registered" for job in registered}
        self._terminal_states: dict[str, str] = {}
        self._cancellation_reasons: dict[str, str] = {}
        self._events: list[dict[str, object]] = []
        self._setup_complete = False
        self._lock = threading.RLock()
        self._failed_closed = False
        self._clock_failure: str | None = None

        started = self._read_raw_clock()
        self._started_at = started
        self._last_now = started
        self._deadline_at = started + self._total_s

    def _read_raw_clock(self) -> float:
        value = self._clock()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("clock must return a finite number")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError("clock must return a finite number")
        return converted

    def _now_locked(self) -> float:
        if self._failed_closed:
            return self._last_now
        try:
            now = self._read_raw_clock()
        except (TypeError, ValueError):
            self._failed_closed = True
            self._clock_failure = "invalid_monotonic_clock"
            return self._last_now
        if now < self._last_now:
            self._failed_closed = True
            self._clock_failure = "monotonic_clock_rollback"
            return self._last_now
        self._last_now = now
        return now

    def _remaining_locked(self) -> float:
        now = self._now_locked()
        if self._failed_closed:
            return 0.0
        return max(0.0, self._deadline_at - now)

    def remaining_s(self) -> float:
        with self._lock:
            return self._remaining_locked()

    def setup_admissible(self) -> bool:
        with self._lock:
            required = (
                self._setup_reserve_s
                + self._finalization_reserve_s
                + self._cancellation_grace_s
            )
            return not self._failed_closed and self._remaining_locked() >= required

    def mark_setup_complete(self) -> None:
        with self._lock:
            if self._setup_complete:
                raise RuntimeError("setup is already complete")
            now = self._now_locked()
            required = (
                self._setup_reserve_s
                + self._finalization_reserve_s
                + self._cancellation_grace_s
            )
            if (self._failed_closed
                    or max(0.0, self._deadline_at - now) < required):
                raise RuntimeError("deadline budget cannot admit setup")
            self._setup_complete = True
            self._events.append({
                "event": "setup_complete",
                "elapsed_s": max(0.0, now - self._started_at),
            })

    def cycle_admissible(self) -> bool:
        with self._lock:
            if not self._setup_complete or self._failed_closed:
                return False
            required = (
                self._request_reserve_s
                + self._tool_reserve_s
                + self._finalization_reserve_s
                + self._cancellation_grace_s
            )
            return self._remaining_locked() >= required

    def request_timeout_s(self, requested_s: float) -> float:
        requested = _finite_nonnegative("requested_s", requested_s)
        with self._lock:
            if not self._setup_complete or self._failed_closed:
                return 0.0
            available = self._remaining_locked() - (
                self._tool_reserve_s
                + self._finalization_reserve_s
                + self._cancellation_grace_s
            )
            return min(requested, max(0.0, available))

    def tool_timeout_s(self, requested_s: float) -> float:
        requested = _finite_nonnegative("requested_s", requested_s)
        with self._lock:
            if not self._setup_complete or self._failed_closed:
                return 0.0
            available = self._remaining_locked() - (
                self._finalization_reserve_s + self._cancellation_grace_s
            )
            return min(requested, max(0.0, available))

    def _transition_elapsed_locked(self) -> float:
        now = self._now_locked()
        if self._failed_closed:
            raise RuntimeError("deadline budget failed closed")
        return max(0.0, now - self._started_at)

    def record_launch(self, job_id: str) -> None:
        with self._lock:
            elapsed = self._transition_elapsed_locked()
            if job_id not in self._states:
                raise KeyError(f"unknown job_id: {job_id}")
            if self._states[job_id] != "registered":
                raise RuntimeError(f"job {job_id} was already launched")
            self._states[job_id] = "launched"
            self._events.append({
                "event": "launched", "job_id": job_id,
                "elapsed_s": elapsed,
            })

    def record_completion(self, job_id: str, state: str = "completed") -> None:
        terminal = _nonempty("state", state)
        with self._lock:
            elapsed = self._transition_elapsed_locked()
            current = self._states.get(job_id)
            if current is None:
                raise KeyError(f"unknown job_id: {job_id}")
            if current == "registered":
                raise RuntimeError(f"job {job_id} was not launched")
            if current != "launched":
                raise RuntimeError(f"job {job_id} is already terminal")
            self._states[job_id] = "completed"
            self._terminal_states[job_id] = terminal
            self._events.append({
                "event": "completed", "job_id": job_id, "state": terminal,
                "elapsed_s": elapsed,
            })

    def record_cancellation(self, job_id: str, reason: str) -> None:
        cancellation_reason = _nonempty("reason", reason)
        with self._lock:
            elapsed = self._transition_elapsed_locked()
            current = self._states.get(job_id)
            if current is None:
                raise KeyError(f"unknown job_id: {job_id}")
            if current == "registered":
                raise RuntimeError(f"job {job_id} was not launched")
            if current != "launched":
                raise RuntimeError(f"job {job_id} is already terminal")
            self._states[job_id] = "cancelled"
            self._cancellation_reasons[job_id] = cancellation_reason
            self._events.append({
                "event": "cancelled", "job_id": job_id,
                "reason": cancellation_reason,
                "elapsed_s": elapsed,
            })

    def coverage_report(self) -> dict[str, object]:
        with self._lock:
            remaining = self._remaining_locked()
            starved = [
                job.job_id for job in self._jobs
                if self._states[job.job_id] == "registered"
            ]
            # Coverage lists always use immutable preregistration order.  The
            # event stream separately preserves observed thread arrival order.
            launched = [
                job.job_id for job in self._jobs
                if self._states[job.job_id] != "registered"
            ]
            completed = [
                job.job_id for job in self._jobs
                if self._states[job.job_id] == "completed"
            ]
            cancelled = [
                job.job_id for job in self._jobs
                if self._states[job.job_id] == "cancelled"
            ]
            launched_incomplete = [
                job.job_id for job in self._jobs
                if self._states[job.job_id] == "launched"
            ]
            return {
                "schema_version": 1,
                "policy_mode": "local_observation_only",
                "clock": {
                    "failed_closed": self._failed_closed,
                    "failure": self._clock_failure,
                },
                "budget": {
                    "total_s": self._total_s,
                    "setup_reserve_s": self._setup_reserve_s,
                    "finalization_reserve_s": self._finalization_reserve_s,
                    "request_reserve_s": self._request_reserve_s,
                    "tool_reserve_s": self._tool_reserve_s,
                    "cancellation_grace_s": self._cancellation_grace_s,
                    "remaining_s": remaining,
                    "setup_complete": self._setup_complete,
                },
                "jobs": [
                    {"job_id": job.job_id, "source_id": job.source_id}
                    for job in self._jobs
                ],
                "counts": {
                    "registered": len(self._jobs),
                    "launched": len(launched),
                    "completed": len(completed),
                    "launched_cancelled": len(cancelled),
                    "launched_incomplete": len(launched_incomplete),
                    "starved": len(starved),
                },
                "fair_admission_order": [
                    job.job_id for job in fair_round_robin(self._jobs)
                ],
                "launched": launched,
                "completed": completed,
                "launched_cancelled": cancelled,
                "launched_incomplete": launched_incomplete,
                "starved": starved,
                "terminal_states": {
                    job.job_id: self._terminal_states[job.job_id]
                    for job in self._jobs if job.job_id in self._terminal_states
                },
                "cancellation_reasons": {
                    job.job_id: self._cancellation_reasons[job.job_id]
                    for job in self._jobs if job.job_id in self._cancellation_reasons
                },
                "events": [dict(event) for event in self._events],
            }
