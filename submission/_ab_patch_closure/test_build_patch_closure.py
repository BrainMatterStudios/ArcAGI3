import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock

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
        _terminal_rows(), _heartbeat_states(), observer, benchmark_exception=None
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


def test_scorecard_observer_rejects_a_close_exception_despite_terminal_rows():
    observer = ScorecardCloseObserver()

    class FailingScorecard:
        def finish_run(self):
            raise RuntimeError("scorecard expired")

    install_scorecard_close_observer(FailingScorecard, observer)
    with pytest.raises(RuntimeError, match="scorecard expired"):
        FailingScorecard().finish_run()

    evidence = build_scorecard_safety_evidence(
        _terminal_rows(), _heartbeat_states(), observer, benchmark_exception=None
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


def test_metadata_is_private_commit_kernel():
    for arm in ("base", "candidate"):
        meta = json.loads(
            Path(f"submission/_ab_patch_closure/{arm}/kernel-metadata.json").read_text()
        )
        assert meta["is_private"] is True
        assert meta["enable_internet"] is False
        assert meta["machine_shape"] == "NvidiaRtxPro6000"
