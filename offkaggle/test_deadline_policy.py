from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from offkaggle.deadline_policy import DeadlineBudget, DeadlineJob, fair_round_robin
from offkaggle import run_wave


class FakeClock:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


def _budget(clock: FakeClock, jobs: tuple[DeadlineJob, ...] = ()) -> DeadlineBudget:
    return DeadlineBudget(
        jobs=jobs,
        total_s=100.0,
        setup_reserve_s=10.0,
        finalization_reserve_s=10.0,
        request_reserve_s=20.0,
        tool_reserve_s=5.0,
        cancellation_grace_s=5.0,
        clock=clock,
    )


def test_cycle_admission_and_request_caps_use_exact_monotonic_boundaries() -> None:
    clock = FakeClock()
    budget = _budget(clock)

    assert budget.setup_admissible() is True
    budget.mark_setup_complete()
    clock.value = 160.0  # exactly request + tool + finalization + cancellation
    assert budget.remaining_s() == 40.0
    assert budget.cycle_admissible() is True
    assert budget.request_timeout_s(900.0) == 20.0
    assert budget.request_timeout_s(7.5) == 7.5
    assert budget.tool_timeout_s(900.0) == 25.0

    clock.value = math.nextafter(160.0, math.inf)
    assert budget.cycle_admissible() is False
    assert budget.request_timeout_s(900.0) < 20.0


def test_setup_boundary_and_setup_completion_are_explicit() -> None:
    clock = FakeClock()
    budget = _budget(clock)
    clock.value = 175.0  # setup + finalization + cancellation remains exactly
    assert budget.setup_admissible() is True
    assert budget.cycle_admissible() is False
    budget.mark_setup_complete()
    with pytest.raises(RuntimeError, match="already complete"):
        budget.mark_setup_complete()

    clock.value = math.nextafter(175.0, math.inf)
    assert budget.setup_admissible() is False


def test_clock_rollback_permanently_fails_closed() -> None:
    clock = FakeClock()
    budget = _budget(clock)
    budget.mark_setup_complete()
    clock.value = 110.0
    assert budget.remaining_s() == 90.0
    clock.value = 109.0

    assert budget.remaining_s() == 0.0
    assert budget.cycle_admissible() is False
    assert budget.request_timeout_s(900.0) == 0.0
    clock.value = 120.0
    assert budget.remaining_s() == 0.0
    assert budget.coverage_report()["clock"] == {
        "failed_closed": True,
        "failure": "monotonic_clock_rollback",
    }


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf, -math.inf, True])
def test_invalid_budget_numbers_are_rejected(bad: float) -> None:
    kwargs = dict(
        jobs=(), total_s=100.0, setup_reserve_s=1.0,
        finalization_reserve_s=1.0, request_reserve_s=1.0,
        tool_reserve_s=1.0, cancellation_grace_s=1.0,
        clock=FakeClock(),
    )
    kwargs["request_reserve_s"] = bad
    with pytest.raises((TypeError, ValueError)):
        DeadlineBudget(**kwargs)


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf, True])
def test_invalid_requested_timeouts_are_rejected(bad: float) -> None:
    budget = _budget(FakeClock())
    budget.mark_setup_complete()
    with pytest.raises((TypeError, ValueError)):
        budget.request_timeout_s(bad)


def test_fair_round_robin_is_stable_for_grouped_110_jobs_over_25_sources() -> None:
    grouped = tuple(
        DeadlineJob(job_id=f"{source}-{clone}", source_id=f"source-{source:02d}")
        for source in range(25)
        for clone in range(5 if source < 10 else 4)
    )
    assert len(grouped) == 110

    ordered = fair_round_robin(grouped)
    first_28_sources = [job.source_id for job in ordered[:28]]
    assert len(set(first_28_sources)) == 25
    assert max(first_28_sources.count(source) for source in set(first_28_sources)) == 2
    assert [job.job_id for job in ordered if job.source_id == "source-00"] == [
        f"0-{clone}" for clone in range(5)
    ]
    assert fair_round_robin(grouped) == ordered


def test_lifecycle_is_atomic_and_starved_excludes_launched_cancellations() -> None:
    clock = FakeClock()
    jobs = tuple(DeadlineJob(f"k{i:03d}", f"source-{i % 3}") for i in range(6))
    budget = _budget(clock, jobs)
    budget.mark_setup_complete()

    budget.record_launch("k000")
    budget.record_completion("k000", "completed")
    budget.record_launch("k001")
    budget.record_cancellation("k001", "global_deadline")

    report = budget.coverage_report()
    assert report["counts"] == {
        "registered": 6,
        "launched": 2,
        "completed": 1,
        "launched_cancelled": 1,
        "launched_incomplete": 0,
        "starved": 4,
    }
    assert report["launched"] == ["k000", "k001"]
    assert report["completed"] == ["k000"]
    assert report["launched_cancelled"] == ["k001"]
    assert report["starved"] == ["k002", "k003", "k004", "k005"]
    assert json.loads(json.dumps(report)) == report

    with pytest.raises(RuntimeError, match="terminal"):
        budget.record_completion("k001", "completed")
    with pytest.raises(RuntimeError, match="not launched"):
        budget.record_completion("k002", "completed")


def test_concurrent_launch_has_one_winner_and_no_partial_transition() -> None:
    clock = FakeClock()
    budget = _budget(clock, (DeadlineJob("k000", "source-0"),))
    errors: list[Exception] = []

    def launch() -> None:
        try:
            budget.record_launch("k000")
        except Exception as exc:  # the losing transition is expected
            errors.append(exc)

    threads = [threading.Thread(target=launch) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(errors) == 7
    report = budget.coverage_report()
    assert report["counts"]["launched"] == 1
    assert report["starved"] == []


def test_clock_rollback_cannot_partially_commit_a_terminal_transition() -> None:
    readings = iter((100.0, 110.0, 109.0, 120.0))
    budget = DeadlineBudget(
        jobs=(DeadlineJob("k000", "source-0"),),
        total_s=100.0,
        setup_reserve_s=0.0,
        finalization_reserve_s=0.0,
        request_reserve_s=0.0,
        tool_reserve_s=0.0,
        cancellation_grace_s=0.0,
        clock=lambda: next(readings),
    )
    budget.record_launch("k000")

    with pytest.raises(RuntimeError, match="failed closed"):
        budget.record_completion("k000")

    report = budget.coverage_report()
    assert report["launched_incomplete"] == ["k000"]
    assert report["completed"] == []


def test_jobs_require_unique_nonempty_string_identifiers() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _budget(FakeClock(), (
            DeadlineJob("k000", "source-a"),
            DeadlineJob("k000", "source-b"),
        ))
    with pytest.raises(ValueError, match="non-empty"):
        DeadlineJob("", "source-a")
    with pytest.raises(ValueError, match="non-empty"):
        DeadlineJob("k000", "")


def test_local_runner_observer_records_actual_terminal_state_and_restores_class() -> None:
    clock = FakeClock()
    jobs = (
        DeadlineJob("k000", "source-a"),
        DeadlineJob("k001", "source-b"),
    )
    budget = _budget(clock, jobs)
    budget.mark_setup_complete()

    class Solver:
        def _play_one(self, game, index, pass_index, local_server=None):
            del index, pass_index, local_server
            game.game_run.state = "cancelled" if game.game_run.game_id == "k001" else "won"

    original = Solver._play_one
    observer = run_wave.install_deadline_observer(Solver(), budget)
    try:
        solver = Solver()
        solver._play_one(SimpleNamespace(game_run=SimpleNamespace(
            game_id="k000", state="playing")), 0, 0)
        solver._play_one(SimpleNamespace(game_run=SimpleNamespace(
            game_id="k001", state="playing")), 1, 0)
    finally:
        observer.restore()

    assert Solver._play_one is original
    report = budget.coverage_report()
    assert report["terminal_states"] == {"k000": "won"}
    assert report["launched_cancelled"] == ["k001"]
    assert observer.errors == []


def test_local_runner_observer_never_masks_original_base_exception() -> None:
    budget = _budget(FakeClock(), (DeadlineJob("k000", "source-a"),))

    class StopNow(BaseException):
        pass

    class Solver:
        def _play_one(self, game, index, pass_index, local_server=None):
            del game, index, pass_index, local_server
            raise StopNow("original")

    original = Solver._play_one
    observer = run_wave.install_deadline_observer(Solver(), budget)
    game = SimpleNamespace(game_run=SimpleNamespace(game_id="k000", state="playing"))
    try:
        with pytest.raises(StopNow, match="original"):
            Solver()._play_one(game, 0, 0)
    finally:
        observer.restore()

    assert Solver._play_one is original
    report = budget.coverage_report()
    assert report["launched"] == ["k000"]
    assert report["completed"] == []
    assert report["starved"] == []


def test_observer_context_restores_after_enclosing_failure() -> None:
    budget = _budget(FakeClock())

    class Solver:
        def _play_one(self, *args):
            return None

    original = Solver._play_one
    observer = run_wave.install_deadline_observer(Solver(), budget)
    with pytest.raises(RuntimeError, match="pc_main failed"):
        try:
            raise RuntimeError("pc_main failed")
        finally:
            observer.restore()
    assert Solver._play_one is original


def test_deadline_sidecar_is_json_safe_atomic_and_binds_policy_bytes(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    budget = _budget(clock, (DeadlineJob("k000", "source-a"),))
    destination = tmp_path / "deadline_policy_report.json"

    run_wave.write_deadline_policy_report(
        destination,
        budget=budget,
        observer_errors=[],
        policy_sha256="a" * 64,
        toolkit_revision="f12822c4d550121c35a275008d964afbbed47d2f",
    )

    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["identity"] == {
        "deadline_policy_sha256": "a" * 64,
        "toolkit_revision": "f12822c4d550121c35a275008d964afbbed47d2f",
    }
    assert payload["observer_errors"] == []
    assert not destination.with_name(destination.name + ".tmp").exists()


def test_deadline_policy_is_an_explicit_verified_identity_input() -> None:
    paths = run_wave.identity_code_paths(Path(run_wave.__file__).resolve())
    assert paths["deadline_policy"] == Path(run_wave.__file__).with_name(
        "deadline_policy.py")


def test_run_seam_restores_and_writes_sidecar_when_pc_main_raises(tmp_path: Path) -> None:
    budget = _budget(FakeClock(), (DeadlineJob("k000", "source-a"),))

    class Solver:
        def _play_one(self, *args):
            return None

    original = Solver._play_one

    async def failing_pc_main():
        raise RuntimeError("pc-main-sentinel")

    destination = tmp_path / "deadline_policy_report.json"
    with pytest.raises(RuntimeError, match="pc-main-sentinel"):
        run_wave.run_with_deadline_observation(
            solver=Solver(),
            budget=budget,
            run=failing_pc_main,
            report_path=destination,
            policy_sha256="b" * 64,
            toolkit_revision="f12822c4d550121c35a275008d964afbbed47d2f",
        )

    assert Solver._play_one is original
    assert destination.is_file()
    assert json.loads(destination.read_text(encoding="utf-8"))["observer_errors"] == []
