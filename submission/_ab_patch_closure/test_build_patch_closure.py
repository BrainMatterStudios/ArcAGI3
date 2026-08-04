import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock
from types import ModuleType, SimpleNamespace

import pytest

from build_patch_closure import build_arm, notebook_contract
from patch_closure_config import BASE_ENV, CANDIDATE_ENV
from patch_closure_diagnostics import (
    AnimationQueryObserver,
    ScorecardCloseObserver,
    build_scorecard_safety_evidence,
    install_sandbox_observer,
    install_scorecard_close_observer,
)


REPO = Path(__file__).resolve().parents[2]
TAAF_INFERENCE = REPO / "submission/_adopt/taaf-src/src/ARC3-Inference"
DUCK_PATCHED = REPO / "submission/_duck_patched"
if str(TAAF_INFERENCE) not in sys.path:
    sys.path.insert(0, str(TAAF_INFERENCE))
if str(DUCK_PATCHED) not in sys.path:
    sys.path.insert(0, str(DUCK_PATCHED))


def test_built_notebooks_share_base_hash_and_differ_only_in_arm_env(tmp_path):
    base = build_arm("base", output_root=tmp_path)
    candidate = build_arm("candidate", output_root=tmp_path)

    base_contract = notebook_contract(base)
    candidate_contract = notebook_contract(candidate)

    assert base_contract["source_base_sha256"] == candidate_contract["source_base_sha256"]
    assert base_contract["arm_env"] == BASE_ENV
    assert candidate_contract["arm_env"] == CANDIDATE_ENV


def test_built_notebook_result_contract_freezes_geometry_identity_and_evidence(tmp_path):
    notebook = build_arm("candidate", output_root=tmp_path)
    contract = notebook_contract(notebook)

    assert contract["result_path"] == "patch_closure_result.json"
    assert contract["schema_version"] == 1
    assert contract["hypothesis"] == "patch-closure-2026-08-04"
    assert contract["arm"] == "candidate"
    assert contract["geometry"] == {"clones": 28, "per_game_s": 7920, "concurrency": 28}
    assert contract["identity"] == {
        "source_base_sha256": contract["source_base_sha256"],
        "patch_sha256": contract["patch_sha256"],
    }


def test_sandbox_observer_counts_one_animation_query_per_game_run():
    observer = AnimationQueryObserver()
    sandbox_calls = []

    def real_sandbox(**kwargs):
        sandbox_calls.append(kwargs)
        return {"result": "sandbox ran"}

    wrapped = install_sandbox_observer(
        real_sandbox,
        observer,
        game_run_id=lambda: "k007",
        current_animation=lambda: [{"grid": [[1]]}, {"grid": [[2]]}],
    )
    observer.record_capture("k007", [{"grid": [[1]]}, {"grid": [[2]]}])

    assert wrapped(
        code="print(len(last_animation))",
        timeout_seconds=20,
        initial_state={},
        action_handler=lambda actions: {"state": {}},
    ) == {"result": "sandbox ran"}
    assert wrapped(
        code="print(last_animation[0])",
        timeout_seconds=20,
        initial_state={},
        action_handler=lambda actions: {"state": {}},
    ) == {"result": "sandbox ran"}
    assert wrapped(
        code='print("last_animation")',
        timeout_seconds=20,
        initial_state={},
        action_handler=lambda actions: {"state": {}},
    ) == {"result": "sandbox ran"}

    assert observer.snapshot() == {
        "captured_multi_frame_runs": 1,
        "queried_runs": 1,
    }
    assert len(sandbox_calls) == 3


def _generated_hook_source(notebook_path):
    notebook = json.loads(Path(notebook_path).read_text())
    return next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
        and "PATCH_CLOSURE_ARM =" in "".join(cell["source"])
    )


def _sandbox_state():
    return {
        "current_frame": {"ascii": "", "step": 1, "level": 1, "shape": [2, 2], "grid": [[0, 0], [0, 0]]},
        "history": [],
        "valid_actions": ["ACTION1"],
        "last_action_result": {},
    }


def _animation_frame(tag):
    return {
        "ascii": f"frame{tag}",
        "step": tag,
        "level": 1,
        "shape": [2, 2],
        "grid": [[tag, 0], [0, tag]],
    }


def test_generated_hook_counts_animation_read_after_an_action_creates_frames(tmp_path):
    """Regression: moving observation before the real sandbox loses this read."""
    notebook = build_arm("candidate", output_root=tmp_path)
    module_name = "__patch_closure_generated_test__"
    runtime_module = ModuleType(module_name)
    sys.modules[module_name] = runtime_module
    runtime = runtime_module.__dict__
    try:
        exec(_generated_hook_source(notebook), runtime)
    finally:
        sys.modules.pop(module_name, None)

    from inference.agent import tool_agent

    runtime["PATCH_CLOSURE_CONTEXT"].game_run_id = "k007"
    runtime["_ANIM_TLS"].frames = []

    def action_handler(actions):
        assert actions == [{"action": "ACTION1"}]
        runtime["_ANIM_TLS"].frames = [_animation_frame(7), _animation_frame(8)]
        return {"action_result": {"executed": True}, "state": _sandbox_state()}

    try:
        result = tool_agent.run_sandboxed_python(
            code=(
                "action([{'action': 'ACTION1'}])\n"
                "result = len(last_animation)\n"
            ),
            timeout_seconds=30,
            initial_state=_sandbox_state(),
            action_handler=action_handler,
        )
    finally:
        runtime["_ANIM_TLS"].frames = []

    assert not result.get("error"), result
    assert result["result"] == 2
    assert runtime["PATCH_CLOSURE_ANIMATION"].snapshot() == {
        "captured_multi_frame_runs": 1,
        "queried_runs": 1,
    }


def _terminal_rows():
    return [
        {"clone_id": f"k{index:03d}", "state": "gave_up"}
        for index in range(28)
    ]


def _heartbeat_states():
    return {
        f"k{index:03d}": {"progress": (index + 1, 0), "resets_done": 0, "killed": None}
        for index in range(28)
    }


def test_scorecard_observer_records_complete_heartbeat_safe_run():
    observer = ScorecardCloseObserver()

    class Scorecard:
        def __init__(self):
            self.closed = False
            self.active_runs = 28

        def finish_run(self):
            self.active_runs -= 1
            if self.active_runs == 0:
                self.closed = True
                return {"closed": True}
            return None

    install_scorecard_close_observer(Scorecard, observer)
    scorecard = Scorecard()
    for _ in range(27):
        assert scorecard.finish_run() is None
    assert scorecard.finish_run() == {"closed": True}

    evidence = build_scorecard_safety_evidence(
        _terminal_rows(),
        _heartbeat_states(),
        observer,
        benchmark_exception=None,
        benchmark_completed=True,
        configured_stall_seconds=600,
    )

    assert evidence["safe"] is True
    assert evidence["terminal_rows"]["observed"] == 28
    assert evidence["watchdog"]["heartbeat_sessions"] == 28
    assert evidence["watchdog"]["runs"]["k007"] == {
        "progress": (8, 0),
        "resets_done": 0,
        "killed": None,
    }
    assert evidence["close"] == {
        "observer_installed": True,
        "finish_run_calls": 28,
        "closed_scorecards": 1,
        "exceptions": [],
    }


def test_offline_scorecard_evidence_marks_live_stale_close_unobservable():
    observer = ScorecardCloseObserver(
        observer_installed=True,
        finish_run_calls=31,
        closed_scorecards=1,
    )

    evidence = build_scorecard_safety_evidence(
        _terminal_rows(),
        _heartbeat_states(),
        observer,
        benchmark_exception=None,
        benchmark_completed=True,
        configured_stall_seconds=600,
    )

    assert evidence["stale_close_count"] is None
    assert evidence["benchmark_completed"] is True
    assert evidence["watchdog"]["configured_stall_seconds"] == 600
    assert evidence["safe"] is True


def test_scorecard_observer_rejects_a_close_exception_despite_terminal_rows():
    observer = ScorecardCloseObserver()

    class FailingScorecard:
        def finish_run(self):
            raise RuntimeError("scorecard expired")

    install_scorecard_close_observer(FailingScorecard, observer)
    with pytest.raises(RuntimeError, match="scorecard expired"):
        FailingScorecard().finish_run()

    evidence = build_scorecard_safety_evidence(
        _terminal_rows(),
        _heartbeat_states(),
        observer,
        benchmark_exception=None,
        benchmark_completed=True,
        configured_stall_seconds=600,
    )

    assert evidence["safe"] is False
    assert evidence["close"]["exceptions"] == ["RuntimeError: scorecard expired"]


def test_scorecard_observer_counts_one_shared_close_under_concurrency():
    observer = ScorecardCloseObserver()

    class Scorecard:
        def __init__(self):
            self.closed = False
            self.active_runs = 28
            self._lock = Lock()
            self._barrier = Barrier(28)

        def finish_run(self):
            with self._lock:
                self.active_runs -= 1
                if self.active_runs == 0:
                    self.closed = True
            self._barrier.wait()

    install_scorecard_close_observer(Scorecard, observer)
    scorecard = Scorecard()
    with ThreadPoolExecutor(max_workers=28) as pool:
        list(pool.map(lambda _: scorecard.finish_run(), range(28)))

    assert observer.snapshot() == {
        "observer_installed": True,
        "finish_run_calls": 28,
        "closed_scorecards": 1,
        "exceptions": [],
    }


def test_win_replay_extra_finish_calls_preserve_local_scorecard_safety(monkeypatch):
    """The generated hook composes patch 10 with the scorecard observer."""
    import duck_patches
    from inference.framework import solver

    class Scorecard:
        def __init__(self):
            self.active_runs = 28
            self.closed = False

        def open_run(self):
            self.active_runs += 1

        def finish_run(self):
            self.active_runs -= 1
            if self.active_runs == 0:
                self.closed = True
                return {"closed": True}
            return None

    class WinReplayHarness:
        def __init__(self, scorecard):
            self.game = SimpleNamespace(
                _competition_scorecard=scorecard,
                env=None,
                game_run=None,
            )

        def _execute_action(self, action, *args, **kwargs):
            return {"executed": True}

        def play(self):
            self.game._competition_scorecard.finish_run()

    monkeypatch.setattr(solver, "_HarnessGameSession", WinReplayHarness)
    monkeypatch.setenv("TAAF_WIN_REPLAY", "1")
    assert duck_patches.patch_win_replay() == "patch10 win-replay: OK"

    observer = ScorecardCloseObserver()
    install_scorecard_close_observer(Scorecard, observer)
    scorecard = Scorecard()
    for _ in range(28):
        WinReplayHarness(scorecard).play()

    evidence = build_scorecard_safety_evidence(
        _terminal_rows(),
        _heartbeat_states(),
        observer,
        benchmark_exception=None,
        benchmark_completed=True,
        configured_stall_seconds=600,
    )

    assert observer.snapshot()["finish_run_calls"] == 56
    assert observer.snapshot()["closed_scorecards"] == 1
    assert evidence["safe"] is True


def test_metadata_is_private_commit_kernel():
    for arm in ("base", "candidate"):
        meta = json.loads(
            Path(f"submission/_ab_patch_closure/{arm}/kernel-metadata.json").read_text()
        )
        assert meta["is_private"] is True
        assert meta["enable_internet"] is False
        assert meta["machine_shape"] == "NvidiaRtxPro6000"
