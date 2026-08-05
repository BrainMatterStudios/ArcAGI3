#!/usr/bin/env python3
"""Build the two isolated patch-closure commit kernels.

The source notebook is the checked-in 28-game rig artifact.  Both emitted arms
are derived from its exact bytes; their only experimental difference is the
frozen environment mapping from :mod:`patch_closure_config`.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from patch_closure_config import (
    ARM_ENV,
    ARM_HYPOTHESIS,
    EXPECTED_CLONE_SOURCE_MAP,
    EXPECTED_CLONE_VERSIONED_SOURCE_MAP,
    HYPOTHESIS,
    OFFICIAL_SOURCE_VERSION_MAP,
    normalize_versioned_source_game_id,
    normalized_clone_source_maps,
)
from patch_closure_identity import (
    DEFAULT_PAIR_MANIFEST,
    DIAGNOSTICS,
    PATCHES,
    PROBE,
    RUNTIME,
    SOURCE_BASE,
    STATUS,
    load_pair_manifest,
    validate_pair_manifest,
)
from patch_closure_runtime import BUNDLE_DATASET_SOURCE


REPO = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = Path(__file__).parent

RIG_HOOK_MARKERS = (
    "[rig] behavioural probe ACTIVE",
    "behav_report = report",
)
RIG_RUN_MARKER = "# rig: competition-simulated run. Replaces duck-base's submission cell"
RIG_DATASET_SOURCES_MARKER = "DATASET_SOURCES ="
RIG_ENVIRONMENT_MARKER = 'WORKING_DIR = Path("/kaggle/working")'
RIG_SOURCE_SETUP_MARKER = "def _source_path_entries(bundle_dir: Path)"
RIG_SERVE_MARKER = "# Solver setup commands (wheels, vLLM server startup, ...)"
RIG_LOAD_BENCHMARK_MARKER = "# Restore the deployment target and record the real submission state"
OBSOLETE_BUNDLE_DATASET_SOURCE = "jeroencottaar/taaf-kaggle-source-share"
GEOMETRY = {"clones": 28, "per_game_s": 7920, "concurrency": 28}
RESULT_NAME = "patch_closure_result.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inline_module(path: Path, *, strip_future: bool = False) -> str:
    """Inline a module into a notebook cell without illegal nested futures."""
    source = path.read_text()
    return source.replace("from __future__ import annotations\n", "", 1) if strip_future else source


def _metadata(arm: str) -> dict[str, Any]:
    slug = f"arc-agi-3-patch-closure-{arm}"
    return {
        "id": f"ahmedmobasher86/{slug}",
        "title": slug,
        "code_file": f"patch-closure-{arm}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": "NvidiaRtxPro6000",
        "dataset_sources": [
            "driessmit1/arc3-vllm-h100-wheelhouse-v3",
            "ahmedmobasher86/taaf-src-hybrid",
            "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot",
        ],
        "competition_sources": ["arc-prize-2026-arc-agi-3"],
        "kernel_sources": [],
        "model_sources": [],
    }


def _generated_code_cell(source: str, cell_id: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def _status_bootstrap_cell(contract: Mapping[str, Any]) -> str:
    return (
        "# Patch-closure authenticated status bootstrap.\n"
        f"{_inline_module(STATUS, strip_future=True).rstrip()}\n\n"
        f"PATCH_CLOSURE_CONTRACT = {dict(contract)!r}\n"
        "_patch_closure_result_path = (\n"
        "    Path(WORKING_DIR) / PATCH_CLOSURE_CONTRACT['result_path']\n"
        ")\n"
        "_patch_closure_status = initial_status_artifact(\n"
        "    PATCH_CLOSURE_CONTRACT, 'install_arc_runtime'\n"
        ")\n\n"
        "def _patch_closure_after_status_write(stage):\n"
        "    return None\n\n"
        "def _patch_closure_write_status(stage, **updates):\n"
        "    _patch_closure_status.update(copy.deepcopy(updates))\n"
        "    _patch_closure_status['stage'] = str(stage)\n"
        "    atomic_write_status(_patch_closure_result_path, _patch_closure_status)\n"
        "    _patch_closure_after_status_write(str(stage))\n"
        "    return _patch_closure_status\n\n"
        "_patch_closure_write_status('install_arc_runtime')\n"
    )


def _status_guard_cell(stage: str) -> str:
    return f"_patch_closure_write_status({stage!r})\n"


def _hook_cell(arm: str, contract: Mapping[str, Any]) -> str:
    pins = "\n".join(
        f'_patch_closure_os.environ[{name!r}] = {value!r}'
        for name, value in sorted(ARM_ENV[arm].items())
    )
    return (
        "# Patch-closure A/B hook. The complete patch and probe modules are inlined\n"
        "# so each Kaggle commit is self-contained. Edit their source files and rebuild.\n"
        f"{_inline_module(PATCHES)}\n"
        "\n"
        "# The selected arm environment is immediately before apply_all(): every\n"
        "# patch reads these pins at call time, before it installs its wrappers.\n"
        "import os as _patch_closure_os\n"
        f"PATCH_CLOSURE_ARM = {arm!r}\n"
        f"PATCH_CLOSURE_ARM_ENV = {dict(ARM_ENV[arm])!r}\n"
        f"PATCH_CLOSURE_CONTRACT = {dict(contract)!r}\n"
        f"{pins}\n"
        "_patch_closure_results = apply_all()\n"
        "_patch_closure_bad = [line for line in _patch_closure_results if 'FAIL' in line]\n"
        "if _patch_closure_bad:\n"
        "    raise RuntimeError(f'[patch-closure] patch application failed: {_patch_closure_bad}')\n"
        "\n"
        "# The behavioral probe is deliberately identical in both arms and wraps the\n"
        "# final patch chain, so it observes but cannot create the treatment delta.\n"
        f"{_inline_module(PROBE, strip_future=True)}\n"
        "\n"
        "_patch_closure_probe = install()\n"
        "if not _patch_closure_probe:\n"
        "    raise RuntimeError('[patch-closure] behavioural probe failed to install')\n"
        "behav_report = report\n"
        "behav_assert = assert_observed\n"
        "\n"
        "# Diagnostics use the execution seams themselves: sandbox source is parsed\n"
        "# for a real `last_animation` read, and shared-scorecard closes are observed.\n"
        f"{_inline_module(DIAGNOSTICS, strip_future=True)}\n"
        "\n"
        "import threading as _patch_closure_threading\n"
        "PATCH_CLOSURE_SESSIONS = []\n"
        "PATCH_CLOSURE_ANIMATION = AnimationQueryObserver()\n"
        "PATCH_CLOSURE_SCORECARD_CLOSE = ScorecardCloseObserver()\n"
        "PATCH_CLOSURE_CONTEXT = _patch_closure_threading.local()\n"
        "\n"
        "def _patch_closure_game_run_id(session):\n"
        "    run = getattr(getattr(session, 'game', None), 'game_run', None)\n"
        "    return str(getattr(run, 'game_id', '') or '') or None\n"
        "\n"
        "def _patch_closure_active_game_run_id():\n"
        "    return getattr(PATCH_CLOSURE_CONTEXT, 'game_run_id', None)\n"
        "\n"
        "def _patch_closure_install_diagnostic_wrappers():\n"
        "    from inference.agent import python_tool_sandbox as _patch_closure_sandbox\n"
        "    from inference.agent import tool_agent as _patch_closure_tool_agent\n"
        "    from inference.framework import solver as _patch_closure_solver\n"
        "    from taaf import game_api as _patch_closure_game_api\n"
        "    cls = _patch_closure_solver._HarnessGameSession\n"
        "    scorecard_cls = getattr(_patch_closure_game_api, '_CompetitionScorecard', None)\n"
        "    if scorecard_cls is not None:\n"
        "        install_scorecard_close_observer(scorecard_cls, PATCH_CLOSURE_SCORECARD_CLOSE)\n"
        "    if getattr(cls.play, '_patch_closure_registry', False):\n"
        "        return\n"
        "    original_play = cls.play\n"
        "    original_execute = cls._execute_action\n"
        "    original_sandbox_run = _patch_closure_sandbox.run_sandboxed_python\n"
        "\n"
        "    def play(self):\n"
        "        game_run_id = _patch_closure_game_run_id(self)\n"
        "        PATCH_CLOSURE_SESSIONS.append(self)\n"
        "        previous = getattr(PATCH_CLOSURE_CONTEXT, 'game_run_id', None)\n"
        "        PATCH_CLOSURE_CONTEXT.game_run_id = game_run_id\n"
        "        try:\n"
        "            return original_play(self)\n"
        "        finally:\n"
        "            PATCH_CLOSURE_CONTEXT.game_run_id = previous\n"
        "\n"
        "    def execute(self, action, *args, **kwargs):\n"
        "        payload = original_execute(self, action, *args, **kwargs)\n"
        "        PATCH_CLOSURE_ANIMATION.record_capture(\n"
        "            _patch_closure_game_run_id(self), _animation_current_payload()\n"
        "        )\n"
        "        return payload\n"
        "\n"
        "    observed_sandbox_run = install_sandbox_observer(\n"
        "        original_sandbox_run,\n"
        "        PATCH_CLOSURE_ANIMATION,\n"
        "        game_run_id=_patch_closure_active_game_run_id,\n"
        "        current_animation=_animation_current_payload,\n"
        "    )\n"
        "    _forward_patch_markers(play, original_play)\n"
        "    _forward_patch_markers(execute, original_execute)\n"
        "    _forward_patch_markers(observed_sandbox_run, original_sandbox_run)\n"
        "    play._patch_closure_registry = True\n"
        "    execute._patch_closure_diagnostics = True\n"
        "    cls.play = play\n"
        "    cls._execute_action = execute\n"
        "    _patch_closure_sandbox.run_sandboxed_python = observed_sandbox_run\n"
        "    if getattr(_patch_closure_tool_agent, 'run_sandboxed_python', None) is not None:\n"
        "        _patch_closure_tool_agent.run_sandboxed_python = observed_sandbox_run\n"
        "\n"
        "def collect_patch_diagnostics(rows, benchmark_exception, benchmark_completed):\n"
        "    out = {'animation': PATCH_CLOSURE_ANIMATION.snapshot(), 'graph': {}}\n"
        "    watchdog_states = {}\n"
        "    for session in PATCH_CLOSURE_SESSIONS:\n"
        "        game_run_id = _patch_closure_game_run_id(session)\n"
        "        if game_run_id:\n"
        "            state = getattr(session, '_watchdog_state', None)\n"
        "            watchdog_states[game_run_id] = dict(state) if isinstance(state, dict) else {}\n"
        "        try:\n"
        "            for key, value in graph_diagnostics(session).items():\n"
        "                if isinstance(value, int):\n"
        "                    out['graph'][key] = out['graph'].get(key, 0) + value\n"
        "        except Exception:\n"
        "            continue\n"
        "    out['scorecard'] = build_scorecard_safety_evidence(\n"
        "        rows, watchdog_states, PATCH_CLOSURE_SCORECARD_CLOSE,\n"
        "        benchmark_exception=benchmark_exception,\n"
        "        benchmark_completed=benchmark_completed,\n"
        "        configured_stall_seconds=int(PATCH_CLOSURE_ARM_ENV['TAAF_WATCHDOG_STALL_S']),\n"
        "    )\n"
        "    out['compact'] = dict(COMPACT_DIAGNOSTICS)\n"
        "    out['antifreeze'] = dict(ANTIFREEZE_DIAGNOSTICS)\n"
        "    out['apply_results'] = list(_patch_closure_results)\n"
        "    return out\n"
        "\n"
        "_patch_closure_install_diagnostic_wrappers()\n"
        "print(f'[patch-closure] {PATCH_CLOSURE_ARM} arm ACTIVE', flush=True)\n"
    )


def _run_cell(contract: Mapping[str, Any]) -> str:
    """A one-wave, result-writing adaptation of the rig's commit-run cell."""
    template = '''# Patch-closure rig run. This replaces the submission gateway path because a
# private commit kernel has no gateway to poll. It writes a complete artifact on both
# success and error so the closure classifier can distinguish invalid runs from NO_GO.
import json
import os
import re
import time
import traceback
from pathlib import Path

__PATCH_CLOSURE_RUNTIME__

PATCH_CLOSURE_CONTRACT = __PATCH_CLOSURE_CONTRACT__
OFFICIAL_SOURCE_VERSION_MAP = __OFFICIAL_SOURCE_VERSION_MAP__
EXPECTED_CLONE_SOURCE_MAP = __EXPECTED_CLONE_SOURCE_MAP__
EXPECTED_CLONE_VERSIONED_SOURCE_MAP = __EXPECTED_CLONE_VERSIONED_SOURCE_MAP__

__NORMALIZE_VERSIONED_SOURCE_GAME_ID__

__NORMALIZED_CLONE_SOURCE_MAPS__

RIG_GAMES = 28
RIG_BUDGET = 7920
RIG_REPEATS = 1
RIG_CONCURRENCY = 28

_patch_closure_started = time.time()
_patch_closure_stage = "init"
_patch_closure_error = None
_patch_closure_rows = []
_patch_closure_completed = False
_patch_closure_server = None
_patch_closure_rig = None
_patch_closure_benchmark_exception = None
_patch_closure_sources = {}
_patch_closure_source_versions = {}
_patch_closure_runtime_snapshot = new_runtime_snapshot()


def _patch_closure_core_updates():
    return {
        "artifact_kind": "result" if _patch_closure_completed else "status",
        "identity": copy.deepcopy(PATCH_CLOSURE_CONTRACT["identity"]),
        "source_game_versions": dict(_patch_closure_source_versions),
        "runtime_snapshot": copy.deepcopy(_patch_closure_runtime_snapshot),
        "rows": list(_patch_closure_rows),
        "completed": _patch_closure_completed,
        "error": _patch_closure_error,
        "elapsed_s": round(time.time() - _patch_closure_started, 1),
    }


def _patch_closure_transition(stage):
    global _patch_closure_stage
    _patch_closure_stage = str(stage)
    return _patch_closure_write_status(
        _patch_closure_stage, **_patch_closure_core_updates()
    )


def _patch_closure_row(game_run):
    clone_id = getattr(game_run, "game_id", None)
    history = list(getattr(game_run, "history", []) or [])
    return {
        "clone_id": clone_id,
        "source_game": _patch_closure_sources.get(clone_id),
        "source_game_versioned": _patch_closure_source_versions.get(clone_id),
        "levels_completed": getattr(game_run, "levels_completed", None),
        "levels_total": getattr(game_run, "number_of_levels", None),
        "actions_per_level": list(
            getattr(game_run, "actions_per_level", []) or []
        ),
        "actions_total": len(history),
        "state": str(getattr(game_run, "state", None)),
        "wallclock_s": getattr(game_run, "final_wallclock_seconds", None),
        "gen_tokens": getattr(game_run, "final_generated_tokens", None),
    }


def _patch_closure_collect_rows():
    observed = {}
    game_runs = getattr(_patch_closure_rig, "game_runs", None) or []
    for game_run in game_runs:
        row = _patch_closure_row(game_run)
        clone_id = row.get("clone_id")
        if clone_id is not None:
            observed[str(clone_id)] = row
    _patch_closure_rows[:] = [observed[clone_id] for clone_id in sorted(observed)]
    return _patch_closure_rows


def _patch_closure_enrich_failure():
    observed = {}
    try:
        observed["behavior"] = behav_report()
    except Exception as error:
        print(f"[patch-closure] behavior unavailable after failure: {error}", flush=True)
    try:
        observed["patch_diagnostics"] = collect_patch_diagnostics(
            _patch_closure_rows,
            _patch_closure_benchmark_exception,
            False,
        )
    except Exception as error:
        print(f"[patch-closure] diagnostics unavailable after failure: {error}", flush=True)
    if observed:
        _patch_closure_write_status(
            _patch_closure_stage,
            **_patch_closure_core_updates(),
            **observed,
        )


def _patch_closure_fail(exception):
    global _patch_closure_benchmark_exception
    global _patch_closure_completed
    global _patch_closure_error
    _patch_closure_completed = False
    _patch_closure_benchmark_exception = (
        f"{type(exception).__name__}: {exception}"
    )
    _patch_closure_error = "".join(
        traceback.format_exception(type(exception), exception, exception.__traceback__)
    )
    if _patch_closure_rig is not None:
        _patch_closure_collect_rows()
    _patch_closure_write_status(
        _patch_closure_stage, **_patch_closure_core_updates()
    )
    _patch_closure_enrich_failure()
    print(
        f"[patch-closure] FAILED at {_patch_closure_stage}:\\n{_patch_closure_error}",
        flush=True,
    )
    return False


def _patch_closure_complete():
    global _patch_closure_completed
    global _patch_closure_stage
    expected_clones = {f"k{index:03d}" for index in range(RIG_GAMES)}
    if {row["clone_id"] for row in _patch_closure_rows} != expected_clones:
        raise RuntimeError("run did not return exactly k000 through k027")
    if any(row["state"] not in TERMINAL_RUN_STATES for row in _patch_closure_rows):
        raise RuntimeError("run did not return terminal evidence for every clone")
    behav_assert()
    behavior = behav_report()
    diagnostics = collect_patch_diagnostics(
        _patch_closure_rows,
        None,
        True,
    )
    _patch_closure_completed = True
    _patch_closure_stage = "completed"
    _patch_closure_write_status(
        "completed",
        **_patch_closure_core_updates(),
        behavior=behavior,
        patch_diagnostics=diagnostics,
    )
    return True


async def _patch_closure_run_to_artifact():
    try:
        _patch_closure_transition("run_benchmark")
        await _patch_closure_rig.run(
            soft_end_time=None,
            runtime_environment=target,
            minimal_diagnostics=False,
        )
        _patch_closure_transition("collect")
        _patch_closure_collect_rows()
        return _patch_closure_complete()
    except Exception as exception:
        return _patch_closure_fail(exception)


_patch_closure_transition("run_preamble")


try:
    print((BUNDLE_DIR / "preamble.txt").read_text())
    os.environ.setdefault("RECORDINGS_DIR", str(Path(WORKING_DIR) / "server_recording"))

    _patch_closure_transition("runtime_identity")
    from inference.agent import tool_agent as _patch_closure_agent
    _patch_closure_config = {
        "temperature": float(_patch_closure_agent._LOCAL_ANALYZER_TEMPERATURE),
        "top_k": int(_patch_closure_agent._LOCAL_ANALYZER_TOP_K),
        "top_p": float(_patch_closure_agent._LOCAL_ANALYZER_TOP_P),
        "seed": int(_patch_closure_agent._LOCAL_ANALYZER_SEED),
        "context_window": int(_patch_closure_agent._LOCAL_ANALYZER_CONTEXT_WINDOW),
        "concurrency": RIG_CONCURRENCY,
        "per_game_budget": RIG_BUDGET,
        "n_games": RIG_GAMES,
        "n_repeats": RIG_REPEATS,
    }

    import arc_agi
    import taaf.benchmark
    import taaf.competition_arcade as _patch_closure_arcade
    import taaf.game_api
    from inference.framework import solver as _patch_closure_solver_module
    _patch_closure_benchmark_module = taaf.benchmark
    capture_runtime_identity(
        _patch_closure_runtime_snapshot,
        analyzer_module=_patch_closure_agent,
        solver=bm.solver,
        bundle_dir=BUNDLE_DIR,
        input_paths=kaggle_input_paths,
        loaded_modules={
            "inference.agent.tool_agent": _patch_closure_agent,
            "inference.framework.solver": _patch_closure_solver_module,
            "taaf.benchmark": _patch_closure_benchmark_module,
        },
        environ=os.environ,
        working_dir=WORKING_DIR,
        proc_root=_runtime_proc_root,
        process_alive=_runtime_process_alive,
        request_json=_runtime_request_json,
    )
    _patch_closure_env_dir = os.environ.get(
        "ARC_ENVIRONMENTS_DIR",
        "/kaggle/input/arc-prize-2026-arc-agi-3/environment_files",
    )
    _patch_closure_arc = arc_agi.Arcade(
        operation_mode=arc_agi.OperationMode.OFFLINE,
        environments_dir=_patch_closure_env_dir,
    )
    _patch_closure_official = sorted(
        environment.game_id for environment in _patch_closure_arc.available_environments
    )
    if len(_patch_closure_official) != 25:
        raise RuntimeError(
            f"expected 25 official environments, got {len(_patch_closure_official)}"
        )

    _patch_closure_transition("start_arcade_server")
    _patch_closure_server = _patch_closure_arcade.CompetitionArcadeServer(
        game_ids=tuple(_patch_closure_official),
        total_runs=RIG_GAMES,
        environments_dir=_patch_closure_env_dir,
    ).start()
    _patch_closure_clones = _patch_closure_server.exposed_game_ids
    if len(_patch_closure_clones) != RIG_GAMES:
        raise RuntimeError(f"expected {RIG_GAMES} clones, got {len(_patch_closure_clones)}")
    _patch_closure_sources, _patch_closure_source_versions = normalized_clone_source_maps(
        _patch_closure_server._arcade.available_environments
    )

    _patch_closure_transition("build_benchmark")
    _patch_closure_games = [
        taaf.game_api.GameAPI(env_name=clone, arcade_spec=_patch_closure_server.arcade_spec)
        for clone in _patch_closure_clones
    ]
    _patch_closure_rig = taaf.benchmark.Benchmark(
        label=f"patch_closure_{PATCH_CLOSURE_CONTRACT['arm']}",
        games=_patch_closure_games,
        solver=bm.solver,
        n_passes=RIG_REPEATS,
    )
    _patch_closure_rig.solver.concurrency = RIG_CONCURRENCY
    for _patch_closure_attr in ("max_runtime_s_per_game", "max_runtime_s"):
        if hasattr(_patch_closure_rig.solver, _patch_closure_attr):
            setattr(_patch_closure_rig.solver, _patch_closure_attr, RIG_BUDGET)
    capture_benchmark_runtime(
        _patch_closure_runtime_snapshot,
        benchmark=_patch_closure_rig,
        per_game_budget_s=RIG_BUDGET,
    )

    await _patch_closure_run_to_artifact()
except Exception as _patch_closure_exception:
    _patch_closure_fail(_patch_closure_exception)
finally:
    if _patch_closure_server is not None:
        try:
            _patch_closure_server.stop()
        except Exception:
            pass
'''
    return (
        template.replace(
            "__PATCH_CLOSURE_RUNTIME__",
            _inline_module(RUNTIME, strip_future=True).rstrip(),
        )
        .replace("__PATCH_CLOSURE_CONTRACT__", repr(dict(contract)))
        .replace(
            "__OFFICIAL_SOURCE_VERSION_MAP__",
            repr(dict(OFFICIAL_SOURCE_VERSION_MAP)),
        )
        .replace(
            "__EXPECTED_CLONE_SOURCE_MAP__",
            repr(dict(EXPECTED_CLONE_SOURCE_MAP)),
        )
        .replace(
            "__EXPECTED_CLONE_VERSIONED_SOURCE_MAP__",
            repr(dict(EXPECTED_CLONE_VERSIONED_SOURCE_MAP)),
        )
        .replace(
            "__NORMALIZE_VERSIONED_SOURCE_GAME_ID__",
            inspect.getsource(normalize_versioned_source_game_id).rstrip(),
        )
        .replace(
            "__NORMALIZED_CLONE_SOURCE_MAPS__",
            inspect.getsource(normalized_clone_source_maps).rstrip(),
        )
    )


def _compile_notebook(notebook: Mapping[str, Any], label: str) -> None:
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        compile(
            source,
            f"{label}:cell-{index}",
            "exec",
            flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
            dont_inherit=True,
        )


def _contract(
    arm: str,
    source_hash: str,
    patch_hash: str,
    pair_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    pair = validate_pair_manifest(pair_manifest)
    identity = {
        "pair_id": pair["pair_id"],
        "execution_order": list(pair["execution_order"]),
        "arm_position": pair["positions"][arm],
        "hypothesis": HYPOTHESIS,
        "arm": arm,
        "arm_hypothesis": ARM_HYPOTHESIS[arm],
        "expected_arm_env": dict(ARM_ENV[arm]),
        "shared": dict(pair["shared_identity"]),
        "source_base_sha256": source_hash,
        "patch_sha256": patch_hash,
    }
    return {
        "schema_version": 1,
        "hypothesis": HYPOTHESIS,
        "arm": arm,
        "arm_hypothesis": ARM_HYPOTHESIS[arm],
        "pair_id": pair["pair_id"],
        "execution_order": list(pair["execution_order"]),
        "arm_position": pair["positions"][arm],
        "arm_env": dict(ARM_ENV[arm]),
        "source_base_sha256": source_hash,
        "patch_sha256": patch_hash,
        "geometry": dict(GEOMETRY),
        "identity": identity,
        "result_path": RESULT_NAME,
    }


def build_arm(
    arm: Literal["base", "candidate"],
    output_root: Path | None = None,
    pair_manifest: Mapping[str, Any] | None = None,
) -> Path:
    """Build one self-contained private commit notebook and return its path."""
    if arm not in ARM_ENV:
        raise ValueError(f"unknown patch-closure arm: {arm!r}")
    if not SOURCE_BASE.is_file():
        raise FileNotFoundError(f"checked-in rig source notebook is missing: {SOURCE_BASE}")

    source_hash = _sha256(SOURCE_BASE)
    patch_hash = _sha256(PATCHES)
    pair = load_pair_manifest() if pair_manifest is None else validate_pair_manifest(pair_manifest)
    contract = _contract(arm, source_hash, patch_hash, pair)
    notebook = json.loads(SOURCE_BASE.read_text())
    seen = {
        "datasets": False,
        "environment": False,
        "source_setup": False,
        "serve": False,
        "load_benchmark": False,
        "hook": False,
        "run": False,
    }
    cells = []
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") == "code":
            guard_stage = None
            if RIG_DATASET_SOURCES_MARKER in source:
                guard_stage = "resolve_inputs"
                if source.count(OBSOLETE_BUNDLE_DATASET_SOURCE) != 1:
                    raise RuntimeError(
                        "rig dataset setup lost the one reviewed obsolete bundle source"
                    )
                source = source.replace(
                    OBSOLETE_BUNDLE_DATASET_SOURCE,
                    BUNDLE_DATASET_SOURCE,
                )
                seen["datasets"] = True
            if RIG_SOURCE_SETUP_MARKER in source:
                guard_stage = "prepare_bundle"
                if source.count(RIG_SERVE_MARKER) != 1:
                    raise RuntimeError("rig source setup lost the reviewed serve anchor")
                source = source.replace(
                    RIG_SERVE_MARKER,
                    "_patch_closure_write_status('serve_model')\n\n"
                    + RIG_SERVE_MARKER,
                )
                seen["source_setup"] = True
                seen["serve"] = True
            if RIG_LOAD_BENCHMARK_MARKER in source:
                guard_stage = "load_benchmark"
                seen["load_benchmark"] = True
            if all(marker in source for marker in RIG_HOOK_MARKERS):
                guard_stage = "apply_hook"
                source = _hook_cell(arm, contract)
                seen["hook"] = True
            elif RIG_RUN_MARKER in source:
                guard_stage = "run_kernel"
                source = _run_cell(contract)
                seen["run"] = True
            if guard_stage is not None:
                cells.append(
                    _generated_code_cell(
                        _status_guard_cell(guard_stage),
                        f"patch-closure-status-{guard_stage.replace('_', '-')}",
                    )
                )
        emitted = dict(cell)
        emitted["source"] = source.splitlines(keepends=True)
        if emitted.get("cell_type") == "code":
            emitted["execution_count"] = None
            emitted["outputs"] = []
        lost = set(cell) - set(emitted)
        if lost:
            raise RuntimeError(f"source cell lost keys {sorted(lost)}")
        cells.append(emitted)
        if cell.get("cell_type") == "code" and RIG_ENVIRONMENT_MARKER in source:
            cells.append(
                _generated_code_cell(
                    _status_bootstrap_cell(contract),
                    "patch-closure-status-bootstrap",
                )
            )
            seen["environment"] = True

    missing = [name for name, found in seen.items() if not found]
    if missing:
        raise RuntimeError(f"rig source notebook lost required anchors: {missing}")
    notebook["cells"] = cells
    _compile_notebook(notebook, f"patch-closure-{arm}")

    arm_dir = (Path(output_root) if output_root is not None else OUTPUT_ROOT) / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    output = arm_dir / f"patch-closure-{arm}.ipynb"
    output.write_text(json.dumps(notebook, indent=1) + "\n")
    return output


def notebook_contract(notebook_path: Path) -> dict[str, Any]:
    """Read the executable result contract from a generated notebook."""
    notebook = json.loads(Path(notebook_path).read_text())
    sources = [
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    ]
    contract = None
    for source in sources:
        tree = ast.parse(source)
        for statement in tree.body:
            if (
                isinstance(statement, ast.Assign)
                and any(
                    isinstance(target, ast.Name)
                    and target.id == "PATCH_CLOSURE_CONTRACT"
                    for target in statement.targets
                )
            ):
                candidate = ast.literal_eval(statement.value)
                if isinstance(candidate, dict):
                    contract = candidate
    if contract is None:
        raise ValueError(f"notebook has no patch-closure result contract: {notebook_path}")
    return contract


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="build both arms")
    parser.add_argument("--arm", choices=tuple(ARM_ENV), help="build one arm")
    parser.add_argument("--pair-manifest", type=Path, default=DEFAULT_PAIR_MANIFEST)
    args = parser.parse_args(argv)
    if args.all == bool(args.arm):
        parser.error("choose exactly one of --all or --arm")
    arms = tuple(ARM_ENV) if args.all else (args.arm,)
    for arm in arms:
        assert arm is not None
        output = build_arm(arm, pair_manifest=load_pair_manifest(args.pair_manifest))
        contract = notebook_contract(output)
        print(
            f"wrote {output} source_base_sha256={contract['source_base_sha256']} "
            f"arm={contract['arm']} arm_env={json.dumps(contract['arm_env'], sort_keys=True)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
