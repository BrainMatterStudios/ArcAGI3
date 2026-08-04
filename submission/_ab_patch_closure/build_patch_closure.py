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
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from patch_closure_config import ARM_ENV


REPO = Path(__file__).resolve().parents[2]
SOURCE_BASE = REPO / "submission/_rig/base/rig-base.ipynb"
PATCHES = REPO / "submission/_duck_patched/duck_patches.py"
PROBE = REPO / "submission/_rig/behav_probe.py"
OUTPUT_ROOT = Path(__file__).parent

RIG_HOOK_MARKERS = (
    "[rig] behavioural probe ACTIVE",
    "behav_report = report",
)
RIG_RUN_MARKER = "# rig: competition-simulated run. Replaces duck-base's submission cell"
GEOMETRY = {"clones": 28, "per_game_s": 7920, "concurrency": 28}
HYPOTHESIS = "patch-closure-2026-08-04"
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
        "# Result diagnostics are collected from the final live wrappers and sessions.\n"
        "# Their schema is stable even when a mechanism has no opportunity to fire.\n"
        "PATCH_CLOSURE_SESSIONS = []\n"
        "PATCH_CLOSURE_DIAGNOSTICS = {\n"
        "    'animation': {'captured_multi_frame_runs': 0, 'queried_runs': 0},\n"
        "    'graph': {'grinder_age_triggers': 0},\n"
        "    'scorecard': {'stale_close_count': 0},\n"
        "}\n"
        "\n"
        "def _patch_closure_install_diagnostic_wrappers():\n"
        "    from inference.framework import solver as _patch_closure_solver\n"
        "    cls = _patch_closure_solver._HarnessGameSession\n"
        "    if getattr(cls.play, '_patch_closure_registry', False):\n"
        "        return\n"
        "    original_play = cls.play\n"
        "    original_execute = cls._execute_action\n"
        "\n"
        "    def play(self):\n"
        "        PATCH_CLOSURE_SESSIONS.append(self)\n"
        "        return original_play(self)\n"
        "\n"
        "    def execute(self, action, *args, **kwargs):\n"
        "        payload = original_execute(self, action, *args, **kwargs)\n"
        "        if isinstance(payload, dict):\n"
        "            if int(payload.get('animation_frame_count', 0) or 0) > 1:\n"
        "                PATCH_CLOSURE_DIAGNOSTICS['animation']['captured_multi_frame_runs'] += 1\n"
        "            if payload.get('animation_queried'):\n"
        "                PATCH_CLOSURE_DIAGNOSTICS['animation']['queried_runs'] += 1\n"
        "            if payload.get('stale_scorecard'):\n"
        "                PATCH_CLOSURE_DIAGNOSTICS['scorecard']['stale_close_count'] += 1\n"
        "        return payload\n"
        "\n"
        "    _forward_patch_markers(play, original_play)\n"
        "    _forward_patch_markers(execute, original_execute)\n"
        "    play._patch_closure_registry = True\n"
        "    execute._patch_closure_diagnostics = True\n"
        "    cls.play = play\n"
        "    cls._execute_action = execute\n"
        "\n"
        "def collect_patch_diagnostics():\n"
        "    out = {section: dict(values) for section, values in PATCH_CLOSURE_DIAGNOSTICS.items()}\n"
        "    graph = out['graph']\n"
        "    for session in PATCH_CLOSURE_SESSIONS:\n"
        "        try:\n"
        "            for key, value in graph_diagnostics(session).items():\n"
        "                if isinstance(value, int):\n"
        "                    graph[key] = graph.get(key, 0) + value\n"
        "        except Exception:\n"
        "            continue\n"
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
import time
import traceback
from pathlib import Path

PATCH_CLOSURE_CONTRACT = __PATCH_CLOSURE_CONTRACT__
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


def _patch_closure_dump():
    result = {
        **PATCH_CLOSURE_CONTRACT,
        "identity": dict(PATCH_CLOSURE_CONTRACT["identity"]),
        "rows": list(_patch_closure_rows),
        "behavior": behav_report(),
        "patch_diagnostics": collect_patch_diagnostics(),
        "stage": _patch_closure_stage,
        "completed": _patch_closure_completed,
        "error": _patch_closure_error,
        "elapsed_s": round(time.time() - _patch_closure_started, 1),
    }
    (Path(WORKING_DIR) / PATCH_CLOSURE_CONTRACT["result_path"]).write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str)
    )


try:
    _patch_closure_stage = "preamble"
    print((BUNDLE_DIR / "preamble.txt").read_text())
    os.environ.setdefault("RECORDINGS_DIR", str(Path(WORKING_DIR) / "server_recording"))

    _patch_closure_stage = "config_snapshot"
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

    _patch_closure_stage = "official_ids"
    import arc_agi
    import taaf.benchmark
    import taaf.competition_arcade as _patch_closure_arcade
    import taaf.game_api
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

    _patch_closure_stage = "start_arcade_server"
    _patch_closure_server = _patch_closure_arcade.CompetitionArcadeServer(
        game_ids=tuple(_patch_closure_official),
        total_runs=RIG_GAMES,
        environments_dir=_patch_closure_env_dir,
    ).start()
    _patch_closure_clones = _patch_closure_server.exposed_game_ids
    if len(_patch_closure_clones) != RIG_GAMES:
        raise RuntimeError(f"expected {RIG_GAMES} clones, got {len(_patch_closure_clones)}")
    _patch_closure_sources = {}
    for _patch_closure_environment in _patch_closure_server._arcade.available_environments:
        _patch_closure_source = next(
            (
                str(tag).split(":", 1)[1]
                for tag in (_patch_closure_environment.private_tags or [])
                if str(tag).startswith("taaf_source_game:")
            ),
            None,
        )
        _patch_closure_sources[_patch_closure_environment.game_id] = _patch_closure_source
    if any(source is None for source in _patch_closure_sources.values()):
        raise RuntimeError(f"incomplete clone source map: {_patch_closure_sources}")

    _patch_closure_stage = "build_benchmark"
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

    _patch_closure_stage = "run"
    await _patch_closure_rig.run(
        soft_end_time=None,
        runtime_environment=target,
        minimal_diagnostics=False,
    )

    _patch_closure_stage = "collect"
    for _patch_closure_game_run in (_patch_closure_rig.game_runs or []):
        _patch_closure_clone = getattr(_patch_closure_game_run, "game_id", None)
        _patch_closure_history = list(getattr(_patch_closure_game_run, "history", []) or [])
        _patch_closure_rows.append(
            {
                "clone_id": _patch_closure_clone,
                "source_game": _patch_closure_sources.get(_patch_closure_clone),
                "levels_completed": getattr(_patch_closure_game_run, "levels_completed", None),
                "levels_total": getattr(_patch_closure_game_run, "number_of_levels", None),
                "actions_per_level": list(
                    getattr(_patch_closure_game_run, "actions_per_level", []) or []
                ),
                "actions_total": len(_patch_closure_history),
                "state": str(getattr(_patch_closure_game_run, "state", None)),
                "wallclock_s": getattr(_patch_closure_game_run, "final_wallclock_seconds", None),
                "gen_tokens": getattr(_patch_closure_game_run, "final_generated_tokens", None),
            }
        )
    _patch_closure_expected_clones = {f"k{index:03d}" for index in range(RIG_GAMES)}
    if {row["clone_id"] for row in _patch_closure_rows} != _patch_closure_expected_clones:
        raise RuntimeError("run did not return exactly k000 through k027")
    behav_assert()
    _patch_closure_completed = True
    _patch_closure_stage = "completed"
except Exception:
    _patch_closure_error = traceback.format_exc()
    _patch_closure_stage = "failed"
    print(f"[patch-closure] FAILED at {_patch_closure_stage}:\\n{_patch_closure_error}", flush=True)
finally:
    _patch_closure_dump()
    if _patch_closure_server is not None:
        try:
            _patch_closure_server.stop()
        except Exception:
            pass
'''
    return template.replace("__PATCH_CLOSURE_CONTRACT__", repr(dict(contract)))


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


def _contract(arm: str, source_hash: str, patch_hash: str) -> dict[str, Any]:
    identity = {
        "source_base_sha256": source_hash,
        "patch_sha256": patch_hash,
    }
    return {
        "schema_version": 1,
        "hypothesis": HYPOTHESIS,
        "arm": arm,
        "arm_env": dict(ARM_ENV[arm]),
        "source_base_sha256": source_hash,
        "patch_sha256": patch_hash,
        "geometry": dict(GEOMETRY),
        "identity": identity,
        "result_path": RESULT_NAME,
    }


def build_arm(arm: Literal["base", "candidate"], output_root: Path | None = None) -> Path:
    """Build one self-contained private commit notebook and return its path."""
    if arm not in ARM_ENV:
        raise ValueError(f"unknown patch-closure arm: {arm!r}")
    if not SOURCE_BASE.is_file():
        raise FileNotFoundError(f"checked-in rig source notebook is missing: {SOURCE_BASE}")

    source_hash = _sha256(SOURCE_BASE)
    patch_hash = _sha256(PATCHES)
    contract = _contract(arm, source_hash, patch_hash)
    notebook = json.loads(SOURCE_BASE.read_text())
    seen = {"hook": False, "run": False}
    cells = []
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") == "code":
            if all(marker in source for marker in RIG_HOOK_MARKERS):
                source = _hook_cell(arm, contract)
                seen["hook"] = True
            elif RIG_RUN_MARKER in source:
                source = _run_cell(contract)
                seen["run"] = True
        emitted = dict(cell)
        emitted["source"] = source.splitlines(keepends=True)
        if emitted.get("cell_type") == "code":
            emitted["execution_count"] = None
            emitted["outputs"] = []
        cells.append(emitted)

    missing = [name for name, found in seen.items() if not found]
    if missing:
        raise RuntimeError(f"rig source notebook lost required anchors: {missing}")
    for index, (before, after) in enumerate(zip(notebook["cells"], cells)):
        lost = set(before) - set(after)
        if lost:
            raise RuntimeError(f"cell {index} lost keys {sorted(lost)}")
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
    joined = "\n".join(sources)
    return {
        **contract,
        "evidence": {
            "patches_applied": "_patch_closure_results = apply_all()" in joined,
            "behavior_probe": "behav_report = report" in joined,
            "completed": '"completed": _patch_closure_completed' in joined,
            "patch_diagnostics": '"patch_diagnostics": collect_patch_diagnostics()' in joined,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="build both arms")
    parser.add_argument("--arm", choices=tuple(ARM_ENV), help="build one arm")
    args = parser.parse_args(argv)
    if args.all == bool(args.arm):
        parser.error("choose exactly one of --all or --arm")
    arms = tuple(ARM_ENV) if args.all else (args.arm,)
    for arm in arms:
        assert arm is not None
        output = build_arm(arm)
        contract = notebook_contract(output)
        print(
            f"wrote {output} source_base_sha256={contract['source_base_sha256']} "
            f"arm={contract['arm']} arm_env={json.dumps(contract['arm_env'], sort_keys=True)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
