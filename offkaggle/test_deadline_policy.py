from __future__ import annotations

import json
import math
import threading
import time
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
    assert budget.request_timeout_s(900.0) == 0.0


def test_setup_boundary_and_setup_completion_are_explicit() -> None:
    clock = FakeClock()
    budget = _budget(clock)
    clock.value = 110.0  # setup may consume its complete reserved allowance
    assert budget.setup_admissible() is True
    assert budget.cycle_admissible() is False
    budget.mark_setup_complete()
    assert budget.setup_admissible() is False
    with pytest.raises(RuntimeError, match="already complete"):
        budget.mark_setup_complete()



def test_setup_epsilon_over_its_own_deadline_fails_even_with_total_time_left() -> None:
    clock = FakeClock()
    budget = _budget(clock)
    clock.value = math.nextafter(110.0, math.inf)
    assert budget.setup_admissible() is False
    with pytest.raises(RuntimeError, match="cannot admit setup"):
        budget.mark_setup_complete()


@pytest.mark.parametrize(
    "overrides",
    [
        {"total_s": 19.0},  # setup + finalization + cancellation cannot fit
        {"total_s": 49.0},  # setup plus one admitted cycle cannot fit
        {"total_s": 1e308, "setup_reserve_s": 1e308,
         "finalization_reserve_s": 1e308},  # derived sum overflows
    ],
)
def test_budget_rejects_impossible_or_overflowing_reserve_combinations(overrides) -> None:
    kwargs = dict(
        jobs=(), total_s=100.0, setup_reserve_s=10.0,
        finalization_reserve_s=10.0, request_reserve_s=20.0,
        tool_reserve_s=5.0, cancellation_grace_s=5.0,
        clock=FakeClock(),
    )
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        DeadlineBudget(**kwargs)


def test_finite_inputs_that_overflow_absolute_deadlines_are_rejected() -> None:
    with pytest.raises(ValueError, match="derived"):
        DeadlineBudget(
            jobs=(), total_s=1e308, setup_reserve_s=0.0,
            finalization_reserve_s=0.0, request_reserve_s=0.0,
            tool_reserve_s=0.0, cancellation_grace_s=0.0,
            clock=FakeClock(1e308),
        )


def test_later_clock_value_cannot_emit_nonfinite_elapsed_or_json() -> None:
    clock = FakeClock(-1e308)
    budget = DeadlineBudget(
        jobs=(DeadlineJob("k000", "source-a"),), total_s=1e308,
        setup_reserve_s=0.0, finalization_reserve_s=0.0,
        request_reserve_s=0.0, tool_reserve_s=0.0,
        cancellation_grace_s=0.0, clock=clock,
    )
    budget.mark_setup_complete()
    clock.value = 1e308
    with pytest.raises(RuntimeError, match="failed closed"):
        budget.record_launch("k000")
    report = budget.coverage_report()
    json.dumps(report, allow_nan=False)
    assert report["clock"]["failed_closed"] is True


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
        async def _run_games(self, games):
            return games

        def _play_one(self, game, index, pass_index, local_server=None):
            del index, pass_index, local_server
            game.game_run.state = "cancelled" if game.game_run.game_id == "k001" else "won"

    original = Solver._play_one
    original_run_games = Solver._run_games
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
    assert Solver._run_games is original_run_games
    report = budget.coverage_report()
    assert report["terminal_states"] == {"k000": "won"}
    assert report["launched_cancelled"] == ["k001"]
    assert observer.errors == []


def test_local_runner_observer_never_masks_original_base_exception() -> None:
    budget = _budget(FakeClock(), (DeadlineJob("k000", "source-a"),))

    class StopNow(BaseException):
        pass

    class Solver:
        async def _run_games(self, games):
            return games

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
        async def _run_games(self, games):
            return games

        def _play_one(self, *args):
            return None

    original = Solver._play_one
    original_run_games = Solver._run_games
    observer = run_wave.install_deadline_observer(Solver(), budget)
    with pytest.raises(RuntimeError, match="pc_main failed"):
        try:
            raise RuntimeError("pc_main failed")
        finally:
            observer.restore()
    assert Solver._play_one is original
    assert Solver._run_games is original_run_games


def _grouped_jobs_and_games():
    jobs = tuple(
        DeadlineJob(job_id=f"k{source:02d}-{clone}", source_id=f"source-{source:02d}")
        for source in range(25)
        for clone in range(5 if source < 10 else 4)
    )
    games = [SimpleNamespace(game_run=SimpleNamespace(game_id=job.job_id, state="playing"))
             for job in jobs]
    return jobs, games


def test_observer_fair_order_governs_actual_post_semaphore_launches() -> None:
    jobs, games = _grouped_jobs_and_games()
    budget = DeadlineBudget(
        jobs=jobs, total_s=100.0, setup_reserve_s=0.0,
        finalization_reserve_s=0.0, request_reserve_s=0.0,
        tool_reserve_s=0.0, cancellation_grace_s=0.0,
        clock=FakeClock(),
    )
    budget.mark_setup_complete()

    class Solver:
        concurrency = 28

        async def _run_games(self, submitted):
            semaphore = __import__("asyncio").Semaphore(self.concurrency)

            async def one(index, game):
                async with semaphore:
                    await __import__("asyncio").to_thread(self._play_one, game, index, 0)

            await __import__("asyncio").gather(
                *[one(index, game) for index, game in enumerate(submitted)])

        def _play_one(self, game, index, pass_index, local_server=None):
            del index, pass_index, local_server
            if len(actual_launches) < 28:
                actual_launches.append(game.game_run.game_id)
            time.sleep(0.01)
            game.game_run.state = "won"

    actual_launches: list[str] = []
    original_run_games = Solver._run_games
    original_play_one = Solver._play_one
    observer = run_wave.install_deadline_observer(Solver(), budget)
    try:
        __import__("asyncio").run(Solver()._run_games(games))
    finally:
        observer.restore()

    assert len({budget.source_id_for(job_id) for job_id in actual_launches}) == 25
    expected = [job.job_id for job in fair_round_robin(jobs)]
    assert actual_launches == expected[:28]
    for source_id in {job.source_id for job in jobs}:
        original = [job.job_id for job in jobs if job.source_id == source_id]
        admitted = [job_id for job_id in expected if budget.source_id_for(job_id) == source_id]
        assert admitted == original
    assert Solver._run_games is original_run_games
    assert Solver._play_one is original_play_one


@pytest.mark.parametrize(
    "bad_ids", [["k000", "unknown"], ["k000", "k000"], ["k000", ["bad"]]])
def test_observer_rejects_unknown_or_duplicate_actual_game_ids(bad_ids) -> None:
    budget = _budget(FakeClock(), (
        DeadlineJob("k000", "source-a"), DeadlineJob("k001", "source-b")))

    class Solver:
        async def _run_games(self, games):
            pytest.fail("invalid games must not reach original _run_games")

        def _play_one(self, *args):
            pytest.fail("invalid games must not launch")

    games = [SimpleNamespace(game_run=SimpleNamespace(game_id=job_id, state="playing"))
             for job_id in bad_ids]
    observer = run_wave.install_deadline_observer(Solver(), budget)
    try:
        with pytest.raises(RuntimeError, match="registered job IDs"):
            __import__("asyncio").run(Solver()._run_games(games))
    finally:
        observer.restore()
    assert observer.errors == ["admission:invalid_game_ids"]


def test_observer_rejects_nested_install_before_mutating_either_method() -> None:
    budget = _budget(FakeClock())

    class Solver:
        async def _run_games(self, games):
            return games

        def _play_one(self, *args):
            return None

    original_run_games = Solver._run_games
    original_play_one = Solver._play_one
    first = run_wave.install_deadline_observer(Solver(), budget)
    installed_run_games = Solver._run_games
    installed_play_one = Solver._play_one
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            run_wave.install_deadline_observer(Solver(), budget)
        assert Solver._run_games is installed_run_games
        assert Solver._play_one is installed_play_one
    finally:
        first.restore()
    assert Solver._run_games is original_run_games
    assert Solver._play_one is original_play_one


def test_observer_concurrent_install_has_one_owner_and_exact_restoration() -> None:
    budget = _budget(FakeClock())

    class Solver:
        async def _run_games(self, games):
            return games

        def _play_one(self, *args):
            return None

    original = (Solver._run_games, Solver._play_one)
    barrier = threading.Barrier(8)
    owners = []
    failures = []

    def install():
        barrier.wait()
        try:
            owners.append(run_wave.install_deadline_observer(Solver(), budget))
        except RuntimeError as exc:
            failures.append(exc)

    threads = [threading.Thread(target=install) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(owners) == 1
    assert len(failures) == 7
    owners[0].restore()
    assert (Solver._run_games, Solver._play_one) == original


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
        run_outcome="succeeded",
        phase="complete",
        failure_type=None,
    )

    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["identity"] == {
        "deadline_policy_sha256": "a" * 64,
        "toolkit_revision": "f12822c4d550121c35a275008d964afbbed47d2f",
    }
    assert payload["observer_errors"] == []
    assert {key: payload[key] for key in ("run_outcome", "phase", "failure_type")} == {
        "run_outcome": "succeeded", "phase": "complete", "failure_type": None,
    }
    assert not destination.with_name(destination.name + ".tmp").exists()


@pytest.mark.parametrize(
    ("run_outcome", "phase", "failure_type"),
    [
        ("succeeded", "pc_main", None),
        ("succeeded", "complete", "RuntimeError"),
        ("failed", "complete", "RuntimeError"),
        ("failed", "pc_main", None),
    ],
)
def test_deadline_sidecar_rejects_inconsistent_outcome_fields(
    tmp_path: Path, run_outcome: str, phase: str, failure_type: str | None,
) -> None:
    with pytest.raises(ValueError, match="outcome fields"):
        run_wave.write_deadline_policy_report(
            tmp_path / "report.json", budget=_budget(FakeClock()),
            observer_errors=[], policy_sha256="a" * 64,
            toolkit_revision="f12822c4d550121c35a275008d964afbbed47d2f",
            run_outcome=run_outcome, phase=phase, failure_type=failure_type)


def test_deadline_policy_is_an_explicit_verified_identity_input() -> None:
    paths = run_wave.identity_code_paths(Path(run_wave.__file__).resolve())
    assert paths["deadline_policy"] == Path(run_wave.__file__).with_name(
        "deadline_policy.py")


def test_run_seam_restores_and_writes_sidecar_when_pc_main_raises(tmp_path: Path) -> None:
    budget = _budget(FakeClock(), (DeadlineJob("k000", "source-a"),))

    class Solver:
        async def _run_games(self, games):
            return games

        def _play_one(self, *args):
            return None

    original = Solver._play_one
    original_run_games = Solver._run_games

    async def failing_pc_main():
        raise RuntimeError("pc-main-sentinel")

    destination = tmp_path / "deadline_policy_report.json"
    with pytest.raises(RuntimeError, match="pc-main-sentinel"):
        run_wave.run_with_deadline_observation(
            solver=Solver(),
            budget=budget,
            run=failing_pc_main,
            post_validate=lambda result: None,
            report_path=destination,
            policy_sha256="b" * 64,
            toolkit_revision="f12822c4d550121c35a275008d964afbbed47d2f",
        )

    assert Solver._play_one is original
    assert Solver._run_games is original_run_games
    assert destination.is_file()
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["observer_errors"] == []
    assert (payload["run_outcome"], payload["phase"], payload["failure_type"]) == (
        "failed", "pc_main", "RuntimeError")


def test_success_sidecar_is_emitted_only_after_post_validation(tmp_path: Path) -> None:
    budget = _budget(FakeClock())

    class Solver:
        async def _run_games(self, games):
            return games

        def _play_one(self, *args):
            return None

    async def successful_pc_main():
        return {"candidate": True}

    destination = tmp_path / "deadline_policy_report.json"
    seen = []

    def post_validate(result):
        assert result == {"candidate": True}
        assert not destination.exists()
        seen.append("validated")

    result = run_wave.run_with_deadline_observation(
        solver=Solver(), budget=budget, run=successful_pc_main,
        post_validate=post_validate, report_path=destination,
        policy_sha256="c" * 64,
        toolkit_revision="f12822c4d550121c35a275008d964afbbed47d2f")
    assert result == {"candidate": True}
    assert seen == ["validated"]
    payload = json.loads(destination.read_text())
    assert (payload["run_outcome"], payload["phase"], payload["failure_type"]) == (
        "succeeded", "complete", None)


def test_post_validation_failure_is_reported_and_preserved(tmp_path: Path) -> None:
    budget = _budget(FakeClock())

    class PostFailure(BaseException):
        pass

    class Solver:
        async def _run_games(self, games):
            return games

        def _play_one(self, *args):
            return None

    async def successful_pc_main():
        return 1

    def post_validate(_result):
        raise PostFailure("post-sentinel")

    destination = tmp_path / "deadline_policy_report.json"
    with pytest.raises(PostFailure, match="post-sentinel"):
        run_wave.run_with_deadline_observation(
            solver=Solver(), budget=budget, run=successful_pc_main,
            post_validate=post_validate, report_path=destination,
            policy_sha256="d" * 64,
            toolkit_revision="f12822c4d550121c35a275008d964afbbed47d2f")
    payload = json.loads(destination.read_text())
    assert (payload["run_outcome"], payload["phase"], payload["failure_type"]) == (
        "failed", "post_validation", "PostFailure")


def test_sidecar_failure_never_masks_active_pc_main_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = _budget(FakeClock())

    class OriginalFailure(BaseException):
        pass

    class Solver:
        async def _run_games(self, games):
            return games

        def _play_one(self, *args):
            return None

    async def failing_pc_main():
        raise OriginalFailure("original-sentinel")

    monkeypatch.setattr(run_wave, "write_deadline_policy_report",
                        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("sidecar")))
    with pytest.raises(OriginalFailure, match="original-sentinel"):
        run_wave.run_with_deadline_observation(
            solver=Solver(), budget=budget, run=failing_pc_main,
            post_validate=lambda result: None,
            report_path=tmp_path / "report.json", policy_sha256="e" * 64,
            toolkit_revision="f12822c4d550121c35a275008d964afbbed47d2f")


def test_restore_failure_is_reported_but_never_masks_active_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = _budget(FakeClock())

    class OriginalFailure(BaseException):
        pass

    class Solver:
        async def _run_games(self, games):
            return games

        def _play_one(self, *args):
            return None

    observer = run_wave.install_deadline_observer(Solver(), budget)
    original_restore = observer.restore
    monkeypatch.setattr(run_wave, "install_deadline_observer",
                        lambda solver, budget: observer)
    monkeypatch.setattr(observer, "restore",
                        lambda: (_ for _ in ()).throw(RuntimeError("restore-sentinel")))

    async def failing_pc_main():
        raise OriginalFailure("original-sentinel")

    destination = tmp_path / "report.json"
    with pytest.raises(OriginalFailure, match="original-sentinel"):
        run_wave.run_with_deadline_observation(
            solver=Solver(), budget=budget, run=failing_pc_main,
            post_validate=lambda result: None,
            report_path=destination, policy_sha256="f" * 64,
            toolkit_revision="f12822c4d550121c35a275008d964afbbed47d2f")
    payload = json.loads(destination.read_text())
    assert (payload["run_outcome"], payload["phase"], payload["failure_type"]) == (
        "failed", "pc_main", "OriginalFailure")
    # Manually restore after removing the injected fault, so the class-level
    # ownership sentinel cannot leak into another test.
    monkeypatch.setattr(observer, "restore", original_restore)
    assert observer.restore() is True
