import ast
import asyncio
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

from build_patch_closure import build_arm
from classify import classify_result
from dry_run import _behavior, _scorecard_evidence, dry_run_arm
from patch_closure_config import (
    EXPECTED_CLONE_SOURCE_MAP,
    EXPECTED_CLONE_VERSIONED_SOURCE_MAP,
)
from patch_closure_runtime import synthetic_runtime_snapshot


def _notebook_sources(notebook_path):
    notebook = json.loads(Path(notebook_path).read_text())
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]


def _bootstrap_and_transitions(notebook_path):
    bootstrap = None
    transitions = []
    for source in _notebook_sources(notebook_path):
        tree = ast.parse(source)
        if any(
            isinstance(node, ast.FunctionDef)
            and node.name == "_patch_closure_write_status"
            for node in tree.body
        ):
            bootstrap = compile(tree, "<emitted-status-bootstrap>", "exec")
            continue
        for node in tree.body:
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "_patch_closure_write_status"
                and node.value.args
                and isinstance(node.value.args[0], ast.Constant)
            ):
                transitions.append(
                    (
                        node.value.args[0].value,
                        compile(
                            ast.fix_missing_locations(
                                ast.Module(body=[node], type_ignores=[])
                            ),
                            "<emitted-status-transition>",
                            "exec",
                        ),
                    )
                )
    if bootstrap is None:
        raise AssertionError("generated notebook has no status bootstrap")
    return bootstrap, transitions


def _run_orchestration_program(notebook_path):
    run_source = next(
        source
        for source in _notebook_sources(notebook_path)
        if "# Patch-closure rig run." in source
    )
    required = {
        "_patch_closure_core_updates",
        "_patch_closure_transition",
        "_patch_closure_row",
        "_patch_closure_collect_rows",
        "_patch_closure_enrich_failure",
        "_patch_closure_fail",
        "_patch_closure_complete",
        "_patch_closure_run_to_artifact",
    }
    selected = [
        node
        for node in ast.parse(run_source).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in required
    ]
    if {node.name for node in selected} != required:
        raise AssertionError("generated run cell lacks the reviewed orchestration helpers")
    return compile(
        ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
        "<emitted-run-orchestration>",
        "exec",
    )


def _serve_program(notebook_path):
    source = next(
        source
        for source in _notebook_sources(notebook_path)
        if "_patch_closure_write_status('serve_model')" in source
        and "setup_commands.json" in source
    )
    selected = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == "_command_env":
            selected.append(node)
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "_patch_closure_write_status"
        ):
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "env"
            for target in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.If) and any(
            isinstance(child, ast.For)
            and isinstance(child.target, ast.Name)
            and child.target.id == "command"
            for child in ast.walk(node)
        ):
            selected.append(node)
    if len(selected) != 4:
        raise AssertionError("generated setup cell lost the executable serve path")
    return compile(
        ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
        "<emitted-serve-orchestration>",
        "exec",
    )


def _game_runs(count):
    return [
        SimpleNamespace(
            game_id=clone_id,
            history=[{"action": "ACTION1"}, {"action": "ACTION2"}],
            levels_completed=1,
            number_of_levels=1,
            actions_per_level=[2],
            state="gave_up",
            final_wallclock_seconds=1.0,
            final_generated_tokens=30,
        )
        for clone_id in tuple(EXPECTED_CLONE_SOURCE_MAP)[:count]
    ]


def _run_child(notebook_path, output_dir, scenario):
    output_dir.mkdir(parents=True, exist_ok=True)
    bootstrap, transitions = _bootstrap_and_transitions(notebook_path)
    runtime = {"WORKING_DIR": output_dir}
    exec(bootstrap, runtime)

    if scenario == "zero_row_setup_failure":
        target = "prepare_bundle"

        def injected_failure(stage):
            if stage == target:
                raise RuntimeError(f"injected {target} failure")

        runtime["_patch_closure_after_status_write"] = injected_failure
        observed = False
        try:
            for _, program in transitions:
                exec(program, runtime)
        except RuntimeError as error:
            observed = str(error) == f"injected {target} failure"
        return 0 if observed else 2

    if scenario == "serve_failure":
        bundle_dir = output_dir / "bundle"
        bundle_dir.mkdir()
        (bundle_dir / "setup_commands.json").write_text(
            json.dumps(["fake-serve-command"])
        )
        setup_env_path = output_dir / "setup_env.json"
        setup_env_path.write_text("{}\n")

        def fail_serve(*args, **kwargs):
            raise RuntimeError("injected vLLM serve failure")

        runtime.update(
            {
                "BUNDLE_DIR": bundle_dir,
                "SETUP_ENV_PATH": setup_env_path,
                "json": json,
                "os": __import__("os"),
                "subprocess": SimpleNamespace(run=fail_serve),
                "sys": sys,
            }
        )
        try:
            exec(_serve_program(notebook_path), runtime)
        except RuntimeError as error:
            return 0 if str(error) == "injected vLLM serve failure" else 2
        return 2

    count = 4 if scenario == "partial_benchmark_failure" else 28

    class FakeRig:
        def __init__(self):
            self.game_runs = []

        async def run(self, **kwargs):
            self.game_runs = _game_runs(count)
            if scenario == "partial_benchmark_failure":
                raise RuntimeError("injected benchmark worker failure")

    rig = FakeRig()

    def diagnostics(rows, benchmark_exception, benchmark_completed):
        return {
            "animation": {
                "captured_multi_frame_runs": int(benchmark_completed),
                "queried_runs": int(benchmark_completed),
            },
            "graph": {
                "vetoes_issued": 0,
                "vetoes_capped": 0,
                "grinder_engagements": int(benchmark_completed),
                "grinder_age_triggers": int(benchmark_completed),
                "grinder_actions": 0,
                "levels_unlocked_by_grinder": 0,
                "narrations_injected": 0,
            },
            "scorecard": _scorecard_evidence(
                rows,
                600,
            )
            if benchmark_completed
            else {
                "benchmark_exception": benchmark_exception,
                "benchmark_completed": False,
                "stale_close_count": None,
                "safe": False,
            },
        }

    runtime.update(
        {
            "copy": __import__("copy"),
            "time": time,
            "traceback": traceback,
            "TERMINAL_RUN_STATES": frozenset(
                {"won", "gave_up", "cancelled", "crashed"}
            ),
            "RIG_GAMES": 28,
            "_patch_closure_started": time.time(),
            "_patch_closure_stage": "run_kernel",
            "_patch_closure_error": None,
            "_patch_closure_rows": [],
            "_patch_closure_completed": False,
            "_patch_closure_benchmark_exception": None,
            "_patch_closure_sources": dict(EXPECTED_CLONE_SOURCE_MAP),
            "_patch_closure_source_versions": dict(
                EXPECTED_CLONE_VERSIONED_SOURCE_MAP
            ),
            "_patch_closure_runtime_snapshot": synthetic_runtime_snapshot(
                "candidate"
            ),
            "_patch_closure_rig": rig,
            "target": object(),
            "behav_assert": lambda: None,
            "behav_report": lambda: _behavior(runtime["_patch_closure_rows"]),
            "collect_patch_diagnostics": diagnostics,
        }
    )
    exec(_run_orchestration_program(notebook_path), runtime)
    completed = asyncio.run(runtime["_patch_closure_run_to_artifact"]())
    if scenario == "partial_benchmark_failure":
        runtime["_patch_closure_collect_rows"]()
        runtime["_patch_closure_collect_rows"]()
        return 0 if completed is False else 2
    return 0 if completed is True else 2


@pytest.mark.parametrize(
    ("scenario", "expected_state", "expected_stage", "expected_rows"),
    (
        ("zero_row_setup_failure", "INFRA_FAILURE", "prepare_bundle", 0),
        ("serve_failure", "INFRA_FAILURE", "serve_model", 0),
        ("partial_benchmark_failure", "INFRA_FAILURE", "run_benchmark", 4),
        ("normal_completion", "NO_GO", "completed", 28),
    ),
)
def test_emitted_orchestration_persists_and_classifies_from_disk(
    tmp_path, scenario, expected_state, expected_stage, expected_rows
):
    notebook = build_arm("candidate", output_root=tmp_path / "notebook")
    output_dir = tmp_path / scenario
    child = subprocess.run(
        [
            sys.executable,
            str(Path(__file__)),
            "--child",
            str(notebook),
            str(output_dir),
            scenario,
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    assert child.returncode == 0, child.stdout + child.stderr

    candidate_path = output_dir / "patch_closure_result.json"
    candidate = json.loads(candidate_path.read_text())
    base_dir = tmp_path / f"{scenario}-base"
    dry_run_arm("base", base_dir)
    base = json.loads((base_dir / "patch_closure_result.json").read_text())
    candidate = json.loads(candidate_path.read_text())

    assert candidate["stage"] == expected_stage
    assert candidate["completed"] is (scenario == "normal_completion")
    assert len(candidate["rows"]) == expected_rows
    assert len({row["clone_id"] for row in candidate["rows"]}) == expected_rows
    if expected_rows == 0:
        assert "behavior" not in candidate
        assert "patch_diagnostics" not in candidate
    assert classify_result(base, candidate)["state"] == expected_state


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--child":
        raise SystemExit(2)
    raise SystemExit(
        _run_child(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    )
