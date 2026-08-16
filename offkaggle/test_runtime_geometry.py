from __future__ import annotations

import math

import pytest

from offkaggle.runtime_geometry import (
    JobDuration,
    TelemetryComponent,
    Timestamp,
    derive_same_clock_duration,
    historical_end_to_end_telemetry,
    schedule_fifo,
    summarize_durations,
)


def _jobs(count: int, seconds: float) -> list[JobDuration]:
    return [JobDuration(f"job-{index:03d}", seconds) for index in range(count)]


def test_seven_equal_jobs_form_one_tranche() -> None:
    report = schedule_fifo(_jobs(7, 3_600), concurrency=7, deadline_s=32_400)

    assert report.makespan_s == 3_600
    assert report.wave_count == 1
    assert report.wave_sizes == (7,)
    assert [job.harness_slot_launch_s for job in report.jobs] == [0] * 7
    assert [job.completion_s for job in report.jobs] == [3_600] * 7
    assert not report.deadline_risk


def test_110_equal_jobs_form_four_fifo_tranches() -> None:
    report = schedule_fifo(_jobs(110, 7_920), concurrency=28, deadline_s=32_400)

    assert report.wave_sizes == (28, 28, 28, 26)
    assert report.wave_count == 4
    assert report.makespan_s == 31_680
    assert [job.completion_s for job in report.jobs[84:]] == [31_680] * 26
    assert report.raw_slack_s == 720
    assert not report.deadline_risk


def test_four_seven_job_arms_can_be_described_as_one_28_slot_tranche() -> None:
    jobs = [
        JobDuration(f"{arm}-{index}", 3_600, arm=arm)
        for arm in ("control", "temp1", "vision8", "temp1_vision8")
        for index in range(7)
    ]

    report = schedule_fifo(jobs, concurrency=28, deadline_s=32_400)

    assert report.wave_sizes == (28,)
    assert report.makespan_s == 3_600
    assert {job.arm for job in report.jobs} == {
        "control",
        "temp1",
        "vision8",
        "temp1_vision8",
    }


def test_heterogeneous_jobs_refill_the_next_available_slot() -> None:
    jobs = [
        JobDuration(f"job-{i}", seconds)
        for i, seconds in enumerate([10, 1, 1, 1])
    ]

    report = schedule_fifo(jobs, concurrency=2, deadline_s=20)

    assert [job.harness_slot_launch_s for job in report.jobs] == [0, 0, 1, 2]
    assert [job.slot_index for job in report.jobs] == [0, 1, 1, 1]
    assert [job.completion_s for job in report.jobs] == [10, 1, 2, 3]
    # A wave is an input tranche, not a synchronization barrier.
    assert [job.wave for job in report.jobs] == [1, 1, 2, 2]


def test_slot_ties_choose_the_lowest_slot_index() -> None:
    report = schedule_fifo(_jobs(4, 2), concurrency=2, deadline_s=10)

    assert [job.slot_index for job in report.jobs] == [0, 1, 0, 1]


@pytest.mark.parametrize(
    "args",
    [
        ("", 1, None),
        ("  ", 1, None),
        ("job", -1, None),
        ("job", math.nan, None),
        ("job", math.inf, None),
        ("job", True, None),
        ("job", 1, ""),
        ("job", 1, "  "),
    ],
)
def test_job_duration_rejects_invalid_fields(
    args: tuple[object, object, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        JobDuration(*args)


def test_schedule_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="unique"):
        schedule_fifo(
            [JobDuration("same", 1), JobDuration("same", 2)],
            concurrency=1,
            deadline_s=10,
        )


def test_schedule_rejects_nonfinite_derived_completion() -> None:
    with pytest.raises(ValueError, match="completion"):
        schedule_fifo(
            [JobDuration("first", 1e308), JobDuration("second", 1e308)],
            concurrency=1,
            deadline_s=1e308,
        )


@pytest.mark.parametrize("concurrency", [True, False, 0, -1, 1.5])
def test_schedule_rejects_invalid_concurrency(concurrency: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        schedule_fifo(
            [], concurrency=concurrency, deadline_s=10  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("deadline_s", "reserve_s"),
    [
        (-1, 0),
        (math.nan, 0),
        (math.inf, 0),
        (True, 0),
        (10, -1),
        (10, math.nan),
        (10, math.inf),
        (10, True),
        (10, 11),
    ],
)
def test_schedule_rejects_invalid_deadline_inputs(
    deadline_s: object, reserve_s: object
) -> None:
    with pytest.raises((TypeError, ValueError)):
        schedule_fifo(
            [],
            concurrency=1,
            deadline_s=deadline_s,  # type: ignore[arg-type]
            reserve_s=reserve_s,  # type: ignore[arg-type]
        )


def test_empty_schedule_has_zero_makespan() -> None:
    report = schedule_fifo([], concurrency=3, deadline_s=10, reserve_s=2)

    assert report.jobs == ()
    assert report.makespan_s == 0
    assert report.wave_count == 0
    assert report.wave_sizes == ()
    assert report.raw_slack_s == 10
    assert report.effective_slack_s == 8
    assert not report.deadline_risk


def test_completion_exactly_at_effective_deadline_is_available() -> None:
    report = schedule_fifo(
        [JobDuration("boundary", 8)], concurrency=1, deadline_s=10, reserve_s=2
    )

    assert report.jobs[0].available_by_effective_deadline
    assert report.jobs[0].overshoot_s == 0
    assert not report.deadline_risk


def test_reserve_marks_only_the_final_26_jobs_at_risk() -> None:
    report = schedule_fifo(
        _jobs(110, 7_920), concurrency=28, deadline_s=32_400, reserve_s=900
    )

    assert report.effective_deadline_s == 31_500
    assert report.effective_slack_s == -180
    assert report.at_risk_names == tuple(
        f"job-{index:03d}" for index in range(84, 110)
    )
    assert report.at_risk_count == 26
    assert report.deadline_risk
    assert [job.overshoot_s for job in report.jobs[84:]] == [180] * 26


def test_sensitivity_uses_conservative_nearest_rank_quantiles() -> None:
    summary = summarize_durations([1, 2, 3, 4, 5, 6, 7])

    assert summary.n == 7
    assert summary.min_s == 1
    assert summary.median_s == 4
    assert summary.p90_s == 7
    assert summary.p95_s == 7
    assert summary.low_n_warning
    assert summary.warning is not None
    assert summary.nominal_s is None
    assert summary.p90_margin_s is None
    assert summary.p95_margin_s is None
    assert summary.p90_factor is None
    assert summary.p95_factor is None


def test_sensitivity_nearest_rank_does_not_interpolate() -> None:
    summary = summarize_durations(range(1, 21))

    assert summary.p90_s == 18
    assert summary.p95_s == 19
    assert not summary.low_n_warning


def test_sensitivity_reports_margin_only_against_explicit_nominal() -> None:
    summary = summarize_durations([90, 100, 105, 110], nominal_s=100)

    assert summary.p90_s == 110
    assert summary.p95_s == 110
    assert summary.p90_margin_s == 10
    assert summary.p95_margin_s == 10
    assert summary.p90_factor == 1.1
    assert summary.p95_factor == 1.1


@pytest.mark.parametrize("observations", [[], [True], [-1], [math.nan], [math.inf]])
def test_sensitivity_rejects_invalid_observations(observations: list[object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        summarize_durations(observations)  # type: ignore[arg-type]


def test_historical_trace_keeps_unattested_components_unknown() -> None:
    report = historical_end_to_end_telemetry(3_600.5, "b1 result.json GameRun")

    assert report["game_end_to_end"].as_dict() == {
        "value_s": 3_600.5,
        "status": "observed",
        "provenance": "b1 result.json GameRun",
    }
    for name in (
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
    ):
        assert report[name].value_s is None
        assert report[name].status == "unknown_missing_timestamp"
    # In particular, pre-slot lifecycle delay must not be relabeled endpoint queue.
    assert report["endpoint_queue"].value_s is None


def test_known_zero_is_observed_not_unknown() -> None:
    component = TelemetryComponent(0, "observed", "server duration field")

    assert component.value_s == 0
    assert component.status == "observed"


def test_same_clock_timestamps_can_derive_a_duration() -> None:
    component = derive_same_clock_duration(
        Timestamp(10, "client-monotonic", "request log"),
        Timestamp(12.5, "client-monotonic", "response log"),
        provenance="request/response timestamps",
    )

    assert component == TelemetryComponent(
        2.5, "derived_same_clock", "request/response timestamps"
    )


def test_different_clock_timestamps_cannot_be_subtracted() -> None:
    with pytest.raises(ValueError, match="same clock"):
        derive_same_clock_duration(
            Timestamp(10, "client-monotonic", "request log"),
            Timestamp(12.5, "server-wall", "server log"),
            provenance="invalid cross-clock duration",
        )


@pytest.mark.parametrize(
    "component",
    [
        (None, "observed", "source"),
        (1, "unknown_missing_timestamp", "source"),
        (-1, "observed", "source"),
        (math.nan, "observed", "source"),
        (True, "observed", "source"),
        (1, "invented", "source"),
        (1, "observed", ""),
    ],
)
def test_telemetry_component_rejects_inconsistent_fields(
    component: tuple[object, object, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        TelemetryComponent(*component)  # type: ignore[arg-type]
