from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, replace

import pytest

from offkaggle.runtime_geometry import (
    ClientTelemetry,
    EndpointTelemetry,
    JobDuration,
    RuntimeTelemetryReport,
    TelemetryComponent,
    Timestamp,
    build_runtime_telemetry,
    derive_same_clock_duration,
    historical_end_to_end_telemetry,
    nearest_rank,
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


def test_schedule_rejects_job_duration_subclass_that_suppresses_validation() -> None:
    class BypassJobDuration(JobDuration):
        def __post_init__(self) -> None:
            pass

    bypass = BypassJobDuration("invalid-negative-job", -5)

    with pytest.raises(TypeError, match="exact JobDuration"):
        schedule_fifo([bypass], concurrency=1, deadline_s=10)


def test_schedule_rejects_exact_job_duration_forged_without_initialization() -> None:
    forged = object.__new__(JobDuration)
    object.__setattr__(forged, "name", "forged-negative")
    object.__setattr__(forged, "seconds", -5)
    object.__setattr__(forged, "arm", None)

    with pytest.raises(ValueError, match="seconds"):
        schedule_fifo([forged], concurrency=1, deadline_s=10)


def test_schedule_rejects_exact_job_duration_with_missing_fields() -> None:
    forged = object.__new__(JobDuration)

    with pytest.raises((TypeError, ValueError), match="missing"):
        schedule_fifo([forged], concurrency=1, deadline_s=10)


def test_job_duration_rejects_blank_string_subclass_spoof() -> None:
    class BlankSpoof(str):
        def strip(self, chars: str | None = None) -> str:
            return "spoofed-nonblank"

    with pytest.raises(TypeError, match="built-in str"):
        JobDuration(BlankSpoof(""), 1)


def test_job_duration_rejects_numeric_subclass() -> None:
    class NumericSpoof(float):
        pass

    with pytest.raises(TypeError, match="built-in int or float"):
        JobDuration("numeric-spoof", NumericSpoof(1))


def test_schedule_rejects_nonfinite_derived_completion() -> None:
    with pytest.raises(ValueError, match="completion"):
        schedule_fifo(
            [JobDuration("first", 1e308), JobDuration("second", 1e308)],
            concurrency=1,
            deadline_s=1e308,
        )


def test_positive_job_must_advance_completion_after_float_addition() -> None:
    with pytest.raises(ValueError, match="advance"):
        schedule_fifo(
            [JobDuration("large", 1e308), JobDuration("lost", 1)],
            concurrency=1,
            deadline_s=1e308,
        )


@pytest.mark.parametrize("concurrency", [True, False, 0, -1, 1.5])
def test_schedule_rejects_invalid_concurrency(concurrency: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        schedule_fifo(
            [], concurrency=concurrency, deadline_s=10  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("raw_value", [-1, 0])
def test_schedule_rejects_int_subclass_concurrency_before_math(raw_value: int) -> None:
    class ComparisonSpoof(int):
        def __le__(self, other: object) -> bool:
            return False

    with pytest.raises(TypeError, match="exact built-in int"):
        schedule_fifo(
            [JobDuration("job", 1)],
            concurrency=ComparisonSpoof(raw_value),
            deadline_s=10,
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
    report = schedule_fifo(
        [],
        concurrency=3,
        deadline_s=10,
        reserve_s=2,
        reserve_label="two-second-cleanup-buffer",
        reserve_provenance="preregistered local scenario",
    )

    assert report.jobs == ()
    assert report.makespan_s == 0
    assert report.wave_count == 0
    assert report.wave_sizes == ()
    assert report.raw_slack_s == 10
    assert report.effective_slack_s == 8
    assert report.reserve_label == "two-second-cleanup-buffer"
    assert report.reserve_provenance == "preregistered local scenario"
    assert not report.deadline_risk


def test_completion_exactly_at_effective_deadline_is_available() -> None:
    report = schedule_fifo(
        [JobDuration("boundary", 8)],
        concurrency=1,
        deadline_s=10,
        reserve_s=2,
        reserve_label="boundary-buffer",
        reserve_provenance="boundary fixture",
    )

    assert report.jobs[0].available_by_effective_deadline
    assert report.jobs[0].overshoot_s == 0
    assert not report.deadline_risk


def test_reserve_marks_only_the_final_26_jobs_at_risk() -> None:
    report = schedule_fifo(
        _jobs(110, 7_920),
        concurrency=28,
        deadline_s=32_400,
        reserve_s=900,
        reserve_label="cleanup-reserve",
        reserve_provenance="explicit sensitivity scenario",
    )

    assert report.effective_deadline_s == 31_500
    assert report.effective_slack_s == -180
    assert report.at_risk_names == tuple(
        f"job-{index:03d}" for index in range(84, 110)
    )
    assert report.at_risk_count == 26
    assert report.deadline_risk
    assert [job.overshoot_s for job in report.jobs[84:]] == [180] * 26


def test_nonzero_reserve_requires_explicit_label_and_provenance() -> None:
    with pytest.raises(ValueError, match="reserve_label"):
        schedule_fifo([], concurrency=1, deadline_s=10, reserve_s=1)
    with pytest.raises(ValueError, match="reserve_provenance"):
        schedule_fifo(
            [],
            concurrency=1,
            deadline_s=10,
            reserve_s=1,
            reserve_label="cleanup-reserve",
        )


def test_positive_reserve_must_reduce_effective_deadline_in_float_arithmetic() -> None:
    with pytest.raises(ValueError, match="effective deadline"):
        schedule_fifo(
            [],
            concurrency=1,
            deadline_s=1e308,
            reserve_s=1,
            reserve_label="absorbed-reserve-probe",
            reserve_provenance="max-float regression",
        )


def test_zero_reserve_has_clear_default_scenario_identity() -> None:
    report = schedule_fifo([], concurrency=1, deadline_s=10)

    assert report.reserve_label == "no-reserve"
    assert report.reserve_provenance == "schedule_fifo default zero-reserve scenario"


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


def test_nearest_rank_rejects_numeric_subclass_percentile() -> None:
    class PercentileSpoof(float):
        def __mul__(self, other: object) -> float:
            return 0.0

    with pytest.raises(TypeError, match="exact built-in int or float"):
        nearest_rank([1, 2, 3], PercentileSpoof(0.95))


def test_sensitivity_median_remains_finite_for_large_finite_values() -> None:
    summary = summarize_durations([1e308, 1e308])

    assert summary.median_s == 1e308
    assert math.isfinite(summary.median_s)


def test_sensitivity_rejects_nonfinite_derived_factor() -> None:
    with pytest.raises(ValueError, match="factor"):
        summarize_durations([1e308], nominal_s=5e-324)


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

    assert report.game.end_to_end.as_dict() == {
        "value_s": 3_600.5,
        "status": "observed",
        "provenance": "b1 result.json GameRun",
        "semantic": "game.end_to_end",
    }
    unknown_components = (
        report.harness.slot_launch,
        report.harness.slot_completion,
        report.harness.slot_delay,
        report.harness.slot_active,
        report.client.request_start,
        report.client.response,
        report.client.round_trip,
        report.endpoint.queue,
        report.endpoint.model_service,
        report.endpoint.generation,
        report.game.lifecycle_start,
        report.game.lifecycle_end,
    )
    for component in unknown_components:
        assert component.value_s is None
        assert component.status == "unknown_missing_timestamp"
    # In particular, pre-slot lifecycle delay must not be relabeled endpoint queue.
    assert report.endpoint.queue.value_s is None


def test_known_zero_is_observed_not_unknown() -> None:
    component = build_runtime_telemetry(
        client_request_start=Timestamp(
            0,
            "client-clock",
            "client",
            "client_request_start",
            "request timestamp",
        )
    ).client.request_start

    assert component.value_s == 0
    assert component.status == "observed"
    assert component.semantic == "client.request_start"


def test_same_clock_timestamps_can_derive_a_duration() -> None:
    component = derive_same_clock_duration(
        Timestamp(
            10,
            "client-monotonic",
            "client",
            "client_request_start",
            "request log",
        ),
        Timestamp(
            12.5,
            "client-monotonic",
            "client",
            "client_response",
            "response log",
        ),
        provenance="request/response timestamps",
    )

    assert component.value_s == 2.5
    assert component.status == "derived_same_clock"
    assert component.provenance == "request/response timestamps"
    assert component.semantic == "client.round_trip"


def test_different_clock_timestamps_cannot_be_subtracted() -> None:
    with pytest.raises(ValueError, match="same clock"):
        derive_same_clock_duration(
            Timestamp(
                10,
                "client-monotonic",
                "client",
                "client_request_start",
                "request log",
            ),
            Timestamp(
                12.5,
                "server-wall",
                "client",
                "client_response",
                "server log",
            ),
            provenance="invalid cross-clock duration",
        )


def test_direct_derivation_rejects_timestamp_subclass_bypass() -> None:
    class BypassTimestamp(Timestamp):
        def __post_init__(self) -> None:
            pass

    invalid_start = BypassTimestamp(
        -5,
        "",
        "client",
        "client_request_start",
        "invalid subclass",
    )
    valid_end = Timestamp(
        10,
        "client-clock",
        "client",
        "client_response",
        "valid response",
    )

    with pytest.raises(TypeError, match="exact Timestamp"):
        derive_same_clock_duration(
            invalid_start,
            valid_end,
            provenance="subclass bypass probe",
        )


def _forged_timestamp(
    *,
    value_s: object,
    clock_id: object,
    domain: object,
    kind: object,
    provenance: object,
) -> Timestamp:
    forged = object.__new__(Timestamp)
    object.__setattr__(forged, "value_s", value_s)
    object.__setattr__(forged, "clock_id", clock_id)
    object.__setattr__(forged, "domain", domain)
    object.__setattr__(forged, "kind", kind)
    object.__setattr__(forged, "provenance", provenance)
    return forged


def test_direct_derivation_rejects_exact_forged_timestamp_raw_values() -> None:
    forged_start = _forged_timestamp(
        value_s=-5,
        clock_id="client-clock",
        domain="client",
        kind="client_request_start",
        provenance="forged negative timestamp",
    )
    valid_end = Timestamp(
        10,
        "client-clock",
        "client",
        "client_response",
        "valid response",
    )

    with pytest.raises(ValueError, match="timestamp value_s"):
        derive_same_clock_duration(
            forged_start,
            valid_end,
            provenance="raw validation probe",
        )


def test_timestamp_rejects_blank_string_subclass_spoof() -> None:
    class BlankSpoof(str):
        def strip(self, chars: str | None = None) -> str:
            return "spoofed-nonblank"

    with pytest.raises(TypeError, match="built-in str"):
        Timestamp(
            1,
            BlankSpoof(""),
            "client",
            "client_request_start",
            "provenance",
        )


def test_direct_derivation_rejects_exact_timestamp_with_missing_fields() -> None:
    forged = object.__new__(Timestamp)
    valid_end = Timestamp(
        10,
        "client-clock",
        "client",
        "client_response",
        "valid response",
    )

    with pytest.raises((TypeError, ValueError), match="missing"):
        derive_same_clock_duration(
            forged,
            valid_end,
            provenance="missing timestamp fields",
        )


def test_same_clock_with_wrong_semantic_kind_cannot_be_subtracted() -> None:
    with pytest.raises(ValueError, match="authorized"):
        derive_same_clock_duration(
            Timestamp(
                10,
                "client-monotonic",
                "client",
                "client_request_start",
                "first",
            ),
            Timestamp(
                12,
                "client-monotonic",
                "client",
                "client_request_start",
                "second",
            ),
            provenance="semantically invalid pair",
        )


def test_caller_cannot_authorize_an_unsupported_semantic_pair() -> None:
    with pytest.raises(ValueError, match="authorized"):
        derive_same_clock_duration(
            Timestamp(
                10,
                "endpoint-monotonic",
                "endpoint",
                "endpoint_service_end",
                "service end",
            ),
            Timestamp(
                12,
                "endpoint-monotonic",
                "endpoint",
                "endpoint_generation_end",
                "generation end",
            ),
            provenance="caller-invented authority",
        )


def test_runtime_builder_separates_harness_delay_from_endpoint_queue() -> None:
    report = build_runtime_telemetry(
        harness_wait_start=Timestamp(
            5, "harness-monotonic", "harness", "harness_wait_start", "semaphore wait"
        ),
        harness_slot_launch=Timestamp(
            8, "harness-monotonic", "harness", "harness_slot_launch", "slot acquired"
        ),
    )

    assert report.harness.slot_delay.value_s == 3
    assert report.harness.slot_delay.status == "derived_same_clock"
    assert (
        report.harness.slot_delay.provenance
        == "harness wait-start to slot-launch timestamps"
    )
    assert report.harness.slot_delay.semantic == "harness.slot_delay"
    assert report.endpoint.queue.status == "unknown_missing_timestamp"
    assert report.endpoint.queue.value_s is None


def test_runtime_builder_derives_only_the_typed_client_pair() -> None:
    report = build_runtime_telemetry(
        client_request_start=Timestamp(
            20, "client-monotonic", "client", "client_request_start", "request"
        ),
        client_response=Timestamp(
            24.5, "client-monotonic", "client", "client_response", "response"
        ),
    )

    assert report.client.round_trip.value_s == 4.5
    assert report.client.round_trip.status == "derived_same_clock"
    assert report.endpoint.queue.status == "unknown_missing_timestamp"


def test_runtime_builder_derives_typed_endpoint_and_game_pairs() -> None:
    report = build_runtime_telemetry(
        endpoint_request_received=Timestamp(
            1, "endpoint-monotonic", "endpoint", "endpoint_request_received", "recv"
        ),
        endpoint_service_start=Timestamp(
            3, "endpoint-monotonic", "endpoint", "endpoint_service_start", "start"
        ),
        endpoint_service_end=Timestamp(
            9, "endpoint-monotonic", "endpoint", "endpoint_service_end", "end"
        ),
        endpoint_generation_start=Timestamp(
            4,
            "endpoint-monotonic",
            "endpoint",
            "endpoint_generation_start",
            "gen start",
        ),
        endpoint_generation_end=Timestamp(
            8, "endpoint-monotonic", "endpoint", "endpoint_generation_end", "gen end"
        ),
        game_lifecycle_start=Timestamp(
            0, "game-monotonic", "game", "game_lifecycle_start", "game start"
        ),
        game_lifecycle_end=Timestamp(
            20, "game-monotonic", "game", "game_lifecycle_end", "game end"
        ),
    )

    assert report.endpoint.queue.value_s == 2
    assert report.endpoint.model_service.value_s == 6
    assert report.endpoint.generation.value_s == 4
    assert report.game.end_to_end.value_s == 20
    assert report.game.end_to_end.status == "derived_same_clock"


def test_timestamp_rejects_kind_from_a_different_domain() -> None:
    with pytest.raises(ValueError, match="does not belong"):
        Timestamp(
            1,
            "shared-clock",
            "harness",
            "endpoint_request_received",  # type: ignore[arg-type]
            "cross-domain label",
        )


def test_runtime_builder_rejects_harness_timestamp_in_endpoint_domain() -> None:
    with pytest.raises(ValueError, match="domain"):
        build_runtime_telemetry(
            endpoint_request_received=Timestamp(
                1, "shared-clock", "harness", "harness_wait_start", "wrong source"
            )
        )


@pytest.mark.parametrize("include_pair_mate", [False, True])
def test_builder_rejects_timestamp_subclass_bypass_even_for_partial_pair(
    include_pair_mate: bool,
) -> None:
    class BypassTimestamp(Timestamp):
        def __post_init__(self) -> None:
            pass

    invalid_received = BypassTimestamp(
        -1,
        "",
        "endpoint",
        "endpoint_request_received",
        "invalid subclass",
    )
    service_start = (
        Timestamp(
            2,
            "endpoint-clock",
            "endpoint",
            "endpoint_service_start",
            "valid service start",
        )
        if include_pair_mate
        else None
    )

    with pytest.raises(TypeError, match="exact Timestamp"):
        build_runtime_telemetry(
            endpoint_request_received=invalid_received,
            endpoint_service_start=service_start,
        )


@pytest.mark.parametrize("include_pair_mate", [False, True])
def test_builder_rejects_exact_forged_timestamp_for_partial_and_full_pair(
    include_pair_mate: bool,
) -> None:
    forged_received = _forged_timestamp(
        value_s=-1,
        clock_id="",
        domain="endpoint",
        kind="endpoint_request_received",
        provenance="forged endpoint receive",
    )
    forged_start = (
        _forged_timestamp(
            value_s=2,
            clock_id="",
            domain="endpoint",
            kind="endpoint_service_start",
            provenance="forged endpoint start",
        )
        if include_pair_mate
        else None
    )

    with pytest.raises((TypeError, ValueError), match="timestamp value_s|clock_id"):
        build_runtime_telemetry(
            endpoint_request_received=forged_received,
            endpoint_service_start=forged_start,
        )


def test_runtime_telemetry_report_is_frozen() -> None:
    report = build_runtime_telemetry()

    with pytest.raises(FrozenInstanceError):
        report.endpoint = report.endpoint  # type: ignore[misc]


def test_client_round_trip_cannot_be_relabelled_as_endpoint_queue() -> None:
    client_report = build_runtime_telemetry(
        client_request_start=Timestamp(
            1, "client-clock", "client", "client_request_start", "request"
        ),
        client_response=Timestamp(
            4, "client-clock", "client", "client_response", "response"
        ),
    )
    empty = build_runtime_telemetry()

    with pytest.raises(ValueError, match="endpoint.queue"):
        EndpointTelemetry(
            queue=client_report.client.round_trip,
            model_service=empty.endpoint.model_service,
            generation=empty.endpoint.generation,
        )


def test_observed_component_cannot_move_between_client_fields() -> None:
    report = build_runtime_telemetry(
        client_request_start=Timestamp(
            1, "client-clock", "client", "client_request_start", "request"
        ),
        client_response=Timestamp(
            4, "client-clock", "client", "client_response", "response"
        ),
    )

    with pytest.raises(ValueError, match="client.request_start"):
        ClientTelemetry(
            request_start=report.client.response,
            response=report.client.response,
            round_trip=report.client.round_trip,
        )


def test_unknown_component_cannot_move_between_semantic_domains() -> None:
    empty = build_runtime_telemetry()

    with pytest.raises(ValueError, match="endpoint.queue"):
        EndpointTelemetry(
            queue=empty.client.round_trip,
            model_service=empty.endpoint.model_service,
            generation=empty.endpoint.generation,
        )


def test_runtime_report_rejects_wrong_nested_container_type() -> None:
    empty = build_runtime_telemetry()

    with pytest.raises(TypeError, match="endpoint"):
        RuntimeTelemetryReport(
            harness=empty.harness,
            client=empty.client,
            endpoint=empty.client,  # type: ignore[arg-type]
            game=empty.game,
        )


@pytest.mark.parametrize(
    "component_path",
    ["derived", "observed", "unknown"],
)
def test_dataclass_replace_cannot_forge_component_semantic(
    component_path: str,
) -> None:
    report = build_runtime_telemetry(
        client_request_start=Timestamp(
            1, "client-clock", "client", "client_request_start", "request"
        ),
        client_response=Timestamp(
            4, "client-clock", "client", "client_response", "response"
        ),
    )
    components = {
        "derived": report.client.round_trip,
        "observed": report.client.response,
        "unknown": report.endpoint.generation,
    }

    with pytest.raises((TypeError, ValueError)):
        replace(components[component_path], semantic="endpoint.queue")


def test_direct_constructor_cannot_forge_derived_endpoint_queue() -> None:
    empty = build_runtime_telemetry()

    with pytest.raises((TypeError, ValueError)):
        forged = TelemetryComponent(
            3,
            "derived_same_clock",
            "caller-forged client duration",
            "endpoint.queue",
        )
        EndpointTelemetry(
            queue=forged,
            model_service=empty.endpoint.model_service,
            generation=empty.endpoint.generation,
        )

    concrete_queue_type = type(empty.endpoint.queue)
    with pytest.raises(TypeError, match="validated builders"):
        concrete_queue_type(
            3,
            "derived_same_clock",
            "direct exact-type forgery",
        )


def test_subclass_cannot_suppress_endpoint_validation_at_report_boundary() -> None:
    class BypassEndpointTelemetry(EndpointTelemetry):
        def __post_init__(self) -> None:
            pass

    report = build_runtime_telemetry(
        client_request_start=Timestamp(
            1, "client-clock", "client", "client_request_start", "request"
        ),
        client_response=Timestamp(
            4, "client-clock", "client", "client_response", "response"
        ),
    )
    bypass = BypassEndpointTelemetry(
        queue=report.client.round_trip,
        model_service=report.endpoint.model_service,
        generation=report.endpoint.generation,
    )

    with pytest.raises(TypeError, match="endpoint"):
        RuntimeTelemetryReport(
            harness=report.harness,
            client=report.client,
            endpoint=bypass,
            game=report.game,
        )


def test_component_serialization_preserves_semantic_identity() -> None:
    component = build_runtime_telemetry().endpoint.queue

    assert component.as_dict()["semantic"] == "endpoint.queue"


@pytest.mark.parametrize(
    ("value_s", "status", "provenance", "match"),
    [
        (-1, "observed", "source", "value_s"),
        (1, "invented", "source", "status"),
        (1, "observed", "", "provenance"),
    ],
)
def test_container_rejects_exact_component_forged_without_initialization(
    value_s: object,
    status: object,
    provenance: object,
    match: str,
) -> None:
    empty = build_runtime_telemetry()
    forged = object.__new__(type(empty.endpoint.queue))
    object.__setattr__(forged, "value_s", value_s)
    object.__setattr__(forged, "status", status)
    object.__setattr__(forged, "provenance", provenance)

    with pytest.raises((TypeError, ValueError), match=match):
        EndpointTelemetry(
            queue=forged,
            model_service=empty.endpoint.model_service,
            generation=empty.endpoint.generation,
        )
    with pytest.raises((TypeError, ValueError), match=match):
        forged.as_dict()


def test_container_rejects_exact_component_with_missing_fields() -> None:
    empty = build_runtime_telemetry()
    forged = object.__new__(type(empty.endpoint.queue))

    with pytest.raises((TypeError, ValueError), match="missing"):
        EndpointTelemetry(
            queue=forged,
            model_service=empty.endpoint.model_service,
            generation=empty.endpoint.generation,
        )


def test_top_report_revalidates_exact_nested_container_contents() -> None:
    empty = build_runtime_telemetry()
    forged = object.__new__(type(empty.endpoint.queue))
    object.__setattr__(forged, "value_s", -1)
    object.__setattr__(forged, "status", "observed")
    object.__setattr__(forged, "provenance", "nested raw forgery")
    object.__setattr__(empty.endpoint, "queue", forged)

    with pytest.raises(ValueError, match="value_s"):
        RuntimeTelemetryReport(
            harness=empty.harness,
            client=empty.client,
            endpoint=empty.endpoint,
            game=empty.game,
        )


def test_top_report_rejects_exact_nested_container_with_missing_fields_stably() -> None:
    empty = build_runtime_telemetry()
    forged_endpoint = object.__new__(EndpointTelemetry)

    with pytest.raises((TypeError, ValueError), match="missing"):
        RuntimeTelemetryReport(
            harness=empty.harness,
            client=empty.client,
            endpoint=forged_endpoint,
            game=empty.game,
        )


def test_top_report_uses_nonvirtual_nested_revalidation() -> None:
    empty = build_runtime_telemetry()
    forged = object.__new__(type(empty.endpoint.queue))
    object.__setattr__(forged, "value_s", -1)
    object.__setattr__(forged, "status", "observed")
    object.__setattr__(forged, "provenance", "nonvirtual probe")
    object.__setattr__(empty.endpoint, "queue", forged)
    object.__setattr__(empty.endpoint, "__post_init__", lambda: None)

    with pytest.raises(ValueError, match="value_s"):
        RuntimeTelemetryReport(
            harness=empty.harness,
            client=empty.client,
            endpoint=empty.endpoint,
            game=empty.game,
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
