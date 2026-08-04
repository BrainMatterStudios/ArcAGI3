"""Runtime-safe evidence collectors shared by patch-closure notebooks and tests.

The notebook inlines this module after the patch layer.  It measures the sandbox
and scorecard seams that actually execute rather than inferring either condition
from a payload field that upstream never produces.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, Mapping, Sequence


EXPECTED_CLONE_IDS = frozenset(f"k{index:03d}" for index in range(28))
TERMINAL_RUN_STATES = frozenset({"won", "gave_up", "cancelled", "crashed"})
SCORECARD_OBSERVATION_MODE = "local-competition-terminal-heartbeat-v1"


def code_references_last_animation(code: str) -> bool:
    """Return whether executable sandbox code reads ``last_animation``."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, TypeError):
        return False
    return any(
        isinstance(node, ast.Name)
        and node.id == "last_animation"
        and isinstance(node.ctx, ast.Load)
        for node in ast.walk(tree)
    )


def _multi_frame(animation: Any) -> bool:
    try:
        return len(animation) > 1
    except TypeError:
        return False


@dataclass
class AnimationQueryObserver:
    """Count captured and queried animation evidence once per game run."""

    captured_game_runs: set[str] = field(default_factory=set)
    queried_game_runs: set[str] = field(default_factory=set)

    def record_capture(self, game_run_id: str | None, animation: Any) -> None:
        if game_run_id and _multi_frame(animation):
            self.captured_game_runs.add(str(game_run_id))

    def observe_sandbox(
        self,
        game_run_id: str | None,
        code: str,
        initial_state: Mapping[str, Any] | None,
        animation_before: Any,
        animation_after: Any,
    ) -> None:
        if not game_run_id or not code_references_last_animation(code):
            return
        state = initial_state or {}
        available_before = (
            state.get("last_animation")
            if "last_animation" in state
            else animation_before
        )
        if _multi_frame(available_before) or _multi_frame(animation_after):
            self.queried_game_runs.add(str(game_run_id))

    def snapshot(self) -> dict[str, int]:
        return {
            "captured_multi_frame_runs": len(self.captured_game_runs),
            "queried_runs": len(self.queried_game_runs),
        }


def install_sandbox_observer(
    original_run: Callable[..., dict[str, Any]],
    observer: AnimationQueryObserver,
    *,
    game_run_id: Callable[[], str | None],
    current_animation: Callable[[], Any],
) -> Callable[..., dict[str, Any]]:
    """Wrap the sandbox execution seam without changing its behavior."""
    if getattr(original_run, "_patch_closure_animation_observer", False):
        return original_run

    def run_sandboxed_python(
        *,
        code: str,
        timeout_seconds: int,
        initial_state: dict[str, Any],
        action_handler: Any,
    ) -> dict[str, Any]:
        run_id = game_run_id()
        animation_before = current_animation()
        observer.record_capture(run_id, animation_before)
        result = original_run(
            code=code,
            timeout_seconds=timeout_seconds,
            initial_state=initial_state,
            action_handler=action_handler,
        )
        animation_after = current_animation()
        observer.record_capture(run_id, animation_after)
        observer.observe_sandbox(
            run_id,
            code,
            initial_state,
            animation_before,
            animation_after,
        )
        return result

    run_sandboxed_python._patch_closure_animation_observer = True  # type: ignore[attr-defined]
    return run_sandboxed_python


@dataclass
class ScorecardCloseObserver:
    """Record actual shared-scorecard close attempts and exceptions."""

    observer_installed: bool = False
    finish_run_calls: int = 0
    closed_scorecards: int = 0
    exceptions: list[str] = field(default_factory=list)
    _lock: Any = field(default_factory=Lock, repr=False)

    def record_success(self, scorecard: Any) -> None:
        with self._lock:
            self.finish_run_calls += 1
            if bool(getattr(scorecard, "closed", False)):
                # The post-close observers run concurrently after the scorecard
                # lock is released.  This is one shared scorecard, so preserve
                # the lifecycle fact rather than counting racing observations.
                self.closed_scorecards = 1

    def record_exception(self, error: BaseException) -> None:
        with self._lock:
            self.finish_run_calls += 1
            self.exceptions.append(f"{type(error).__name__}: {error}")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "observer_installed": self.observer_installed,
                "finish_run_calls": self.finish_run_calls,
                "closed_scorecards": self.closed_scorecards,
                "exceptions": list(self.exceptions),
            }


def install_scorecard_close_observer(scorecard_cls: type, observer: ScorecardCloseObserver) -> None:
    """Instrument ``_CompetitionScorecard.finish_run`` and re-raise real errors."""
    original_finish_run = scorecard_cls.finish_run
    if getattr(original_finish_run, "_patch_closure_scorecard_observer", False):
        observer.observer_installed = True
        return

    def finish_run(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            result = original_finish_run(self, *args, **kwargs)
        except BaseException as error:
            observer.record_exception(error)
            raise
        observer.record_success(self)
        return result

    finish_run._patch_closure_scorecard_observer = True  # type: ignore[attr-defined]
    scorecard_cls.finish_run = finish_run
    observer.observer_installed = True


def build_scorecard_safety_evidence(
    rows: Sequence[Mapping[str, Any]],
    watchdog_states: Mapping[str, Mapping[str, Any]],
    close_observer: ScorecardCloseObserver,
    *,
    benchmark_exception: str | None,
    benchmark_completed: bool,
    configured_stall_seconds: int,
) -> dict[str, Any]:
    """Build the locally observable alternative to an unobservable live timer."""
    row_ids = [str(row.get("clone_id")) for row in rows]
    terminal_ids = sorted(
        str(row.get("clone_id"))
        for row in rows
        if str(row.get("clone_id")) in EXPECTED_CLONE_IDS
        and str(row.get("state")) in TERMINAL_RUN_STATES
    )
    terminal_complete = (
        len(rows) == len(EXPECTED_CLONE_IDS)
        and set(row_ids) == EXPECTED_CLONE_IDS
        and set(terminal_ids) == EXPECTED_CLONE_IDS
    )
    heartbeat_ids = sorted(
        clone_id
        for clone_id, state in watchdog_states.items()
        if clone_id in EXPECTED_CLONE_IDS and state.get("progress") is not None
    )
    watchdog_ids = {clone_id for clone_id in watchdog_states if clone_id in EXPECTED_CLONE_IDS}
    watchdog_complete = (
        watchdog_ids == EXPECTED_CLONE_IDS
        and set(heartbeat_ids) == EXPECTED_CLONE_IDS
    )
    def nonnegative_int(value: Any) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    watchdog_runs = {
        clone_id: {
            "progress": watchdog_states.get(clone_id, {}).get("progress"),
            "resets_done": nonnegative_int(
                watchdog_states.get(clone_id, {}).get("resets_done")
            ),
            "killed": watchdog_states.get(clone_id, {}).get("killed"),
        }
        for clone_id in sorted(EXPECTED_CLONE_IDS)
    }
    resets_done = sum(run["resets_done"] for run in watchdog_runs.values())
    killed = sorted(
        clone_id
        for clone_id, state in watchdog_states.items()
        if state.get("killed") is not None
    )
    close = close_observer.snapshot()
    safe = (
        terminal_complete
        and watchdog_complete
        and close["observer_installed"] is True
        and close["closed_scorecards"] == 1
        and not close["exceptions"]
        and benchmark_exception is None
        and benchmark_completed is True
    )
    return {
        "observation_mode": SCORECARD_OBSERVATION_MODE,
        "terminal_rows": {
            "expected": len(EXPECTED_CLONE_IDS),
            "observed": len(rows),
            "terminal_clone_ids": terminal_ids,
            "all_terminal": terminal_complete,
        },
        "watchdog": {
            "configured_stall_seconds": configured_stall_seconds,
            "observed_clone_ids": sorted(watchdog_ids),
            "heartbeat_clone_ids": heartbeat_ids,
            "heartbeat_sessions": len(heartbeat_ids),
            "resets_done": resets_done,
            "killed_clone_ids": killed,
            "runs": watchdog_runs,
        },
        "close": close,
        "stale_close_count": None,
        "benchmark_exception": benchmark_exception,
        "benchmark_completed": benchmark_completed,
        "safe": safe,
    }
