import ast
import copy
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, Lock
from types import ModuleType, SimpleNamespace

import pytest

from build_patch_closure import build_arm, notebook_contract
from classify import classify_result
from dry_run import dry_run_arm
import patch_closure_config
from patch_closure_config import BASE_ENV, CANDIDATE_ENV
from patch_closure_identity import load_pair_manifest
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


OFFICIAL_VERSIONED_SOURCES = (
    "ar25-0c556536",
    "bp35-0a0ad940",
    "cd82-fb555c5d",
    "cn04-2fe56bfb",
    "dc22-fdcac232",
    "ft09-0d8bbf25",
    "g50t-5849a774",
    "ka59-38d34dbb",
    "lf52-271a04aa",
    "lp85-305b61c3",
    "ls20-9607627b",
    "m0r0-492f87ba",
    "r11l-495a7899",
    "re86-8af5384d",
    "s5i5-18d95033",
    "sb26-7fbdac44",
    "sc25-635fd71a",
    "sk48-d8078629",
    "sp80-589a99af",
    "su15-1944f8ab",
    "tn36-ef4dde99",
    "tr87-cd924810",
    "tu93-0768757b",
    "vc33-5430563c",
    "wa30-ee6fef47",
)
EXPECTED_VERSIONED_SOURCES = OFFICIAL_VERSIONED_SOURCES + OFFICIAL_VERSIONED_SOURCES[:3]
EXPECTED_VERSIONED_SOURCE_MAP = {
    f"k{index:03d}": source
    for index, source in enumerate(EXPECTED_VERSIONED_SOURCES)
}
EXPECTED_NORMALIZED_SOURCE_MAP = {
    clone_id: source[:4]
    for clone_id, source in EXPECTED_VERSIONED_SOURCE_MAP.items()
}
EXPECTED_GENERATED_DATASET_SOURCES = [
    "ahmedmobasher86/taaf-src-hybrid",
    "driessmit1/arc3-vllm-h100-wheelhouse-v3",
    "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot",
]


def test_dry_run_emits_classifiable_pair(tmp_path):
    """A complete dry-run pair is a valid, neutral closure result."""
    base_dir = tmp_path / "base"
    candidate_dir = tmp_path / "candidate"
    dry_run_arm("base", base_dir)
    dry_run_arm("candidate", candidate_dir)
    base = json.loads((base_dir / "patch_closure_result.json").read_text())
    candidate = json.loads((candidate_dir / "patch_closure_result.json").read_text())

    assert base["schema_version"] == candidate["schema_version"] == 1
    assert base["source_game_versions"] == EXPECTED_VERSIONED_SOURCE_MAP
    assert {
        row["clone_id"]: row["source_game_versioned"] for row in base["rows"]
    } == EXPECTED_VERSIONED_SOURCE_MAP
    assert classify_result(base, candidate)["state"] == "NO_GO"


def _clone_environments(versioned_sources=EXPECTED_VERSIONED_SOURCES):
    return [
        SimpleNamespace(
            game_id=f"k{index:03d}",
            private_tags=[f"taaf_source_game:{source}"],
        )
        for index, source in enumerate(versioned_sources)
    ]


def test_production_source_tag_normalizer_accepts_only_reviewed_version_ids():
    normalize = patch_closure_config.normalize_versioned_source_game_id

    assert tuple(normalize(source) for source in OFFICIAL_VERSIONED_SOURCES) == tuple(
        source[:4] for source in OFFICIAL_VERSIONED_SOURCES
    )
    for rejected in (
        "ar25",
        "ar25-0C556536",
        "zz99-12345678",
        "ar25-00000000",
        None,
    ):
        with pytest.raises(ValueError):
            normalize(rejected)


@pytest.mark.parametrize(
    "private_tags",
    (
        [],
        ["taaf_source_game:ar25-0c556536", "taaf_source_game:ar25-0c556536"],
        ["taaf_source_game:zz99-12345678"],
    ),
)
def test_production_source_tag_mapping_rejects_missing_duplicate_or_unknown_tags(
    private_tags,
):
    environments = _clone_environments()
    environments[0].private_tags = private_tags

    with pytest.raises(ValueError):
        patch_closure_config.normalized_clone_source_maps(environments)


def _generated_run_source(notebook_path):
    notebook = json.loads(Path(notebook_path).read_text())
    return next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
        and "# Patch-closure rig run." in "".join(cell["source"])
    )


def _generated_input_mapping_program(notebook_path):
    notebook = json.loads(Path(notebook_path).read_text())
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
        and "DATASET_SOURCES =" in "".join(cell["source"])
    )
    tree = ast.parse(source)
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "DATASET_SOURCES"
            for target in node.targets
        ):
            selected.append(node)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "kaggle_input_paths"
        ):
            selected.append(node)
        elif (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Tuple)
            and [item.id for item in node.target.elts if isinstance(item, ast.Name)]
            == ["i", "ref"]
        ):
            selected.append(node)
            break
    assert len(selected) == 3
    return compile(
        ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
        "<generated-input-mapping>",
        "exec",
    )


def _generated_status_programs(notebook_path):
    notebook = json.loads(Path(notebook_path).read_text())
    bootstrap = None
    transitions = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell["source"])
        tree = ast.parse(source)
        if any(
            isinstance(node, ast.FunctionDef)
            and node.name == "_patch_closure_write_status"
            for node in tree.body
        ):
            bootstrap = compile(tree, "<generated-status-bootstrap>", "exec")
            continue
        for node in tree.body:
            if not (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "_patch_closure_write_status"
                and node.value.args
                and isinstance(node.value.args[0], ast.Constant)
            ):
                continue
            transitions.append(
                (
                    node.value.args[0].value,
                    compile(
                        ast.fix_missing_locations(
                            ast.Module(body=[node], type_ignores=[])
                        ),
                        "<generated-status-transition>",
                        "exec",
                    ),
                )
            )
    assert bootstrap is not None
    return bootstrap, transitions


@pytest.mark.parametrize("arm", ("base", "candidate"))
def test_generated_guards_persist_every_pre_kernel_stage(tmp_path, arm):
    notebook = build_arm(arm, output_root=tmp_path / "notebook")
    bootstrap, transitions = _generated_status_programs(notebook)
    working_dir = tmp_path / arm
    working_dir.mkdir()
    runtime = {"WORKING_DIR": working_dir}

    exec(bootstrap, runtime)
    result_path = working_dir / "patch_closure_result.json"
    observed = [json.loads(result_path.read_text())["stage"]]
    for _, program in transitions:
        exec(program, runtime)
        observed.append(json.loads(result_path.read_text())["stage"])

    assert observed == [
        "install_arc_runtime",
        "resolve_inputs",
        "prepare_bundle",
        "serve_model",
        "load_benchmark",
        "apply_hook",
        "run_kernel",
    ]
    early = json.loads(result_path.read_text())
    assert early["completed"] is False
    assert "behavior" not in early
    assert "patch_diagnostics" not in early


def test_generated_status_is_durable_before_an_injected_stage_failure(tmp_path):
    notebook = build_arm("candidate", output_root=tmp_path / "notebook")
    bootstrap, transitions = _generated_status_programs(notebook)
    working_dir = tmp_path / "working"
    working_dir.mkdir()
    runtime = {"WORKING_DIR": working_dir}
    exec(bootstrap, runtime)

    def fail_after_write(stage):
        raise RuntimeError(f"injected failure at {stage}")

    runtime["_patch_closure_after_status_write"] = fail_after_write
    stage, program = transitions[1]
    with pytest.raises(RuntimeError, match=f"injected failure at {stage}"):
        exec(program, runtime)

    persisted = json.loads((working_dir / "patch_closure_result.json").read_text())
    assert persisted["stage"] == "prepare_bundle"
    assert persisted["completed"] is False
    assert persisted["error"] is None


@pytest.mark.parametrize("arm", ("base", "candidate"))
def test_generated_setup_executes_the_attached_frozen_bundle_mapping(tmp_path, arm):
    notebook = build_arm(arm, output_root=tmp_path)
    bundle_mount = tmp_path / "taaf-src-hybrid"
    wheelhouse_mount = tmp_path / "arc3-vllm-h100-wheelhouse-v3"
    model_mount = tmp_path / "vrfai-qwen3-6-27b-fp8-hf-snapshot"
    mounts = {
        EXPECTED_GENERATED_DATASET_SOURCES[1]: wheelhouse_mount,
        EXPECTED_GENERATED_DATASET_SOURCES[2]: model_mount,
    }
    runtime = {
        "BUNDLE_DIR": bundle_mount,
        "_dataset_mount_candidates": lambda ref: [mounts.get(ref, tmp_path / "obsolete")],
        "_first_existing": lambda candidates: candidates[0],
    }

    exec(_generated_input_mapping_program(notebook), runtime)

    assert runtime["DATASET_SOURCES"] == EXPECTED_GENERATED_DATASET_SOURCES
    assert runtime["kaggle_input_paths"] == {
        "ahmedmobasher86/taaf-src-hybrid": str(bundle_mount),
        "driessmit1/arc3-vllm-h100-wheelhouse-v3": str(wheelhouse_mount),
        "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot": str(model_mount),
    }
    assert "jeroencottaar/taaf-kaggle-source-share" not in runtime["kaggle_input_paths"]


def _source_map_program(run_source):
    tree = ast.parse(run_source)
    selected = []
    mapping_assignment = None
    helper_names = {
        "normalize_versioned_source_game_id",
        "normalized_clone_source_maps",
    }
    constant_names = {
        "OFFICIAL_SOURCE_VERSION_MAP",
        "EXPECTED_CLONE_SOURCE_MAP",
        "EXPECTED_CLONE_VERSIONED_SOURCE_MAP",
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in helper_names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            target_names = {
                name.id
                for target in node.targets
                for name in ast.walk(target)
                if isinstance(name, ast.Name)
            }
            if target_names & constant_names:
                selected.append(node)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        target_names = {
            name.id
            for target in node.targets
            for name in ast.walk(target)
            if isinstance(name, ast.Name)
        }
        if {
            "_patch_closure_sources",
            "_patch_closure_source_versions",
        } <= target_names:
            mapping_assignment = node
            break
    assert mapping_assignment is not None
    selected.append(mapping_assignment)
    return compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), "<generated-source-map>", "exec")


def _generated_statement_program(run_source, predicate, label):
    tree = ast.parse(run_source)
    statement = next(node for node in ast.walk(tree) if predicate(node))
    return compile(
        ast.fix_missing_locations(ast.Module(body=[statement], type_ignores=[])),
        label,
        "exec",
    )


def _generated_definitions_program(run_source, names, label):
    tree = ast.parse(run_source)
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in names
    ]
    assert {node.name for node in selected} == set(names)
    return compile(
        ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
        label,
        "exec",
    )


def test_generated_partial_row_collection_is_idempotent_and_ordered(tmp_path):
    notebook = build_arm("candidate", output_root=tmp_path)
    run_source = _generated_run_source(notebook)
    game_runs = [
        SimpleNamespace(
            game_id=clone_id,
            history=[{"action": "ACTION1"}],
            levels_completed=0,
            number_of_levels=10,
            actions_per_level=[],
            state="gave_up",
            final_wallclock_seconds=1.0,
            final_generated_tokens=30,
        )
        for clone_id in ("k003", "k001", "k002", "k000")
    ]
    runtime = {
        "_patch_closure_rows": [],
        "_patch_closure_rig": SimpleNamespace(game_runs=game_runs),
        "_patch_closure_sources": EXPECTED_NORMALIZED_SOURCE_MAP,
        "_patch_closure_source_versions": EXPECTED_VERSIONED_SOURCE_MAP,
    }
    exec(
        _generated_definitions_program(
            run_source,
            {"_patch_closure_row", "_patch_closure_collect_rows"},
            "<generated-idempotent-row-collector>",
        ),
        runtime,
    )

    runtime["_patch_closure_collect_rows"]()
    runtime["_patch_closure_collect_rows"]()

    rows = runtime["_patch_closure_rows"]
    assert [row["clone_id"] for row in rows] == ["k000", "k001", "k002", "k003"]
    assert len({row["clone_id"] for row in rows}) == len(rows) == 4
    assert {row["clone_id"]: row["source_game"] for row in rows} == {
        clone_id: EXPECTED_NORMALIZED_SOURCE_MAP[clone_id]
        for clone_id in ("k000", "k001", "k002", "k003")
    }


def test_generated_run_cell_normalizes_realistic_source_tags_and_preserves_versions(tmp_path):
    notebook = build_arm("candidate", output_root=tmp_path)
    run_source = _generated_run_source(notebook)
    runtime = {
        "re": re,
        "_patch_closure_server": SimpleNamespace(
            _arcade=SimpleNamespace(available_environments=_clone_environments())
        ),
    }

    exec(_source_map_program(run_source), runtime)

    assert runtime["_patch_closure_sources"] == EXPECTED_NORMALIZED_SOURCE_MAP
    assert runtime["_patch_closure_source_versions"] == EXPECTED_VERSIONED_SOURCE_MAP

    runtime["_patch_closure_rows"] = []
    runtime["_patch_closure_rig"] = SimpleNamespace(
        game_runs=[
            SimpleNamespace(
                game_id=clone_id,
                history=[{"action": "ACTION1"}],
                levels_completed=0,
                number_of_levels=10,
                actions_per_level=[],
                state="gave_up",
                final_wallclock_seconds=1.0,
                final_generated_tokens=30,
            )
            for clone_id in EXPECTED_VERSIONED_SOURCE_MAP
        ]
    )
    exec(
        _generated_statement_program(
            run_source,
            lambda node: isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_patch_closure_game_run",
            "<generated-row-collection>",
        ),
        runtime,
    )
    assert {
        row["clone_id"]: row["source_game"] for row in runtime["_patch_closure_rows"]
    } == EXPECTED_NORMALIZED_SOURCE_MAP
    assert {
        row["clone_id"]: row["source_game_versioned"]
        for row in runtime["_patch_closure_rows"]
    } == EXPECTED_VERSIONED_SOURCE_MAP

    runtime.update(
        {
            "PATCH_CLOSURE_CONTRACT": {
                "identity": {},
                "result_path": "patch_closure_result.json",
            },
            "Path": Path,
            "WORKING_DIR": str(tmp_path),
            "behav_report": lambda: {},
            "collect_patch_diagnostics": lambda *args: {},
            "json": json,
            "copy": copy,
            "time": time,
            "_patch_closure_runtime_snapshot": {
                "schema_version": 1,
                "capture_phase": "benchmark_configured",
            },
            "_patch_closure_started": time.time(),
            "_patch_closure_benchmark_exception": None,
            "_patch_closure_completed": True,
            "_patch_closure_stage": "completed",
            "_patch_closure_error": None,
        }
    )
    exec(
        _generated_statement_program(
            run_source,
            lambda node: isinstance(node, ast.FunctionDef)
            and node.name == "_patch_closure_dump",
            "<generated-result-dump>",
        ),
        runtime,
    )
    runtime["_patch_closure_dump"]()
    emitted = json.loads((tmp_path / "patch_closure_result.json").read_text())
    assert emitted["source_game_versions"] == EXPECTED_VERSIONED_SOURCE_MAP
    assert emitted["runtime_snapshot"] == {
        "schema_version": 1,
        "capture_phase": "benchmark_configured",
    }


def test_dry_run_uses_builder_contract_and_production_behavior_schema(tmp_path):
    result_dir = tmp_path / "candidate-result"
    dry_run_arm("candidate", result_dir)
    result = json.loads((result_dir / "patch_closure_result.json").read_text())
    contract = notebook_contract(build_arm("candidate", output_root=tmp_path / "notebook"))

    assert {key: result[key] for key in contract} == contract
    assert set(result["behavior"]) == {
        "unresolved_games",
        "n_games",
        "corpus",
        "per_game",
    }
    assert result["behavior"]["n_games"] == len(result["behavior"]["per_game"])
    assert set(result["behavior"]["corpus"]) == {
        "actions",
        "turns",
        "actions_per_turn",
        "noop_raw",
        "noop_masked",
        "dead_reissue_of_actions",
        "dead_reissue_of_opportunities",
        "immediate_repeat",
        "key_repeat",
        "click_repeat",
        "distinct_states_per_action",
        "distinct_states_per_turn",
        "productive_actions_per_turn",
    }
    assert all(
        set(game) == {
            "actions",
            "noop_raw",
            "noop_masked",
            "dead_reissue_of_actions",
            "dead_reissue_of_opportunities",
            "immediate_repeat",
            "distinct_states_per_action",
        }
        for game in result["behavior"]["per_game"].values()
    )
    assert all(row["actions_total"] > 0 and row["gen_tokens"] > 0 for row in result["rows"])


def test_dry_run_animation_evidence_respects_each_persisted_arm_pin(tmp_path):
    base_path = tmp_path / "base"
    candidate_path = tmp_path / "candidate"
    dry_run_arm("base", base_path)
    dry_run_arm("candidate", candidate_path)

    base = json.loads((base_path / "patch_closure_result.json").read_text())
    candidate = json.loads(
        (candidate_path / "patch_closure_result.json").read_text()
    )

    assert base["arm_env"]["TAAF_ANIMATION"] == "0"
    assert base["patch_diagnostics"]["animation"] == {
        "captured_multi_frame_runs": 0,
        "queried_runs": 0,
    }
    assert candidate["arm_env"]["TAAF_ANIMATION"] == "1"
    assert candidate["patch_diagnostics"]["animation"] == {
        "captured_multi_frame_runs": 1,
        "queried_runs": 1,
    }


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
    pair = load_pair_manifest()
    assert contract["pair_id"] == pair["pair_id"]
    assert contract["execution_order"] == pair["execution_order"]
    assert contract["arm_position"] == pair["positions"]["candidate"]
    assert contract["identity"] == {
        "pair_id": pair["pair_id"],
        "execution_order": pair["execution_order"],
        "arm_position": pair["positions"]["candidate"],
        "hypothesis": "patch-closure-2026-08-04",
        "arm": "candidate",
        "arm_hypothesis": "animation-grinder-heartbeat-600-candidate",
        "expected_arm_env": CANDIDATE_ENV,
        "shared": pair["shared_identity"],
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


def _hook_mutation_snapshot():
    from inference.agent import python_tool_sandbox, tool_agent
    from inference.framework import solver
    from taaf import game_api

    return {
        "tool_agent.sandbox": tool_agent.run_sandboxed_python,
        "tool_agent.prompt": tool_agent._build_system_prompt,
        "python_tool_sandbox.run": python_tool_sandbox.run_sandboxed_python,
        "solver.session": solver._HarnessGameSession,
        "scorecard": game_api._CompetitionScorecard,
        "diagnostics.sandbox": install_sandbox_observer,
        "diagnostics.scorecard": install_scorecard_close_observer,
    }


_HOOK_CHILD_ENV = "PATCH_CLOSURE_HOOK_TEST_CHILD"


def _run_generated_hook_test_in_subprocess(test_name, tmp_path):
    """Run a mutation-heavy generated hook test outside the parent interpreter."""
    artifact_dir = tmp_path / f"{test_name}-artifacts"
    artifact_dir.mkdir()
    environment = dict(os.environ)
    environment[_HOOK_CHILD_ENV] = "1"
    environment["TMPDIR"] = str(artifact_dir)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            f"{Path(__file__).resolve()}::{test_name}",
            "-q",
        ],
        cwd=artifact_dir,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_generated_hook_exec_does_not_mutate_parent_process(tmp_path):
    """Generated-hook integration work must never leak wrappers into pytest."""
    before = _hook_mutation_snapshot()
    _run_generated_hook_test_in_subprocess(
        "test_generated_hook_counts_animation_read_after_an_action_creates_frames",
        tmp_path,
    )

    assert _hook_mutation_snapshot() == before


def test_generated_hook_counts_animation_read_after_an_action_creates_frames(tmp_path):
    """Regression: moving observation before the real sandbox loses this read."""
    if os.environ.get(_HOOK_CHILD_ENV) != "1":
        _run_generated_hook_test_in_subprocess(
            "test_generated_hook_counts_animation_read_after_an_action_creates_frames",
            tmp_path,
        )
        return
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


def test_generated_hook_win_replay_extra_finish_calls_preserve_scorecard_safety(
    tmp_path, monkeypatch
):
    """The emitted candidate hook keeps scorecard closure open for its replay hold."""
    if os.environ.get(_HOOK_CHILD_ENV) != "1":
        _run_generated_hook_test_in_subprocess(
            "test_generated_hook_win_replay_extra_finish_calls_preserve_scorecard_safety",
            tmp_path,
        )
        return
    import arcengine

    from inference.framework import solver
    from taaf import game_api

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
        def __init__(self, scorecard, game_id):
            self.game_run = SimpleNamespace(game_id=game_id, levels_completed=0)
            self.current_state = SimpleNamespace(
                levels_completed=0,
                animation_frames=[],
                frame=SimpleNamespace(data=((0,),)),
                raw=SimpleNamespace(state=arcengine.GameState.NOT_FINISHED),
            )
            self.game = SimpleNamespace(
                _competition_scorecard=scorecard,
                env=SimpleNamespace(
                    reset=lambda: SimpleNamespace(levels_completed=0),
                    step=lambda action, data=None: SimpleNamespace(
                        levels_completed=1,
                        state=arcengine.GameState.WIN,
                    ),
                ),
                game_run=self.game_run,
                current_state=self.current_state,
                number_of_levels=1,
            )
            self.action_count = 1
            self.solver = SimpleNamespace(
                max_runtime_s_per_game=1,
                soft_time_remaining_seconds=lambda: None,
            )
            self.started_at = 0
            self.stop_event = Event()

        def _execute_action(self, action, *args, **kwargs):
            self.current_state.levels_completed = 1
            self.current_state.raw.state = arcengine.GameState.WIN
            self.game_run.levels_completed = 1
            return {"executed": True}

        def should_stop(self):
            return False

        def play(self):
            self._execute_action(
                SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            )
            self.action_count += 1
            self.should_stop()
            self.game._competition_scorecard.finish_run()

    monkeypatch.setattr(solver, "_HarnessGameSession", WinReplayHarness)
    monkeypatch.setattr(game_api, "_CompetitionScorecard", Scorecard)
    monkeypatch.setenv("TAAF_WIN_REPLAY", "1")
    notebook = build_arm("candidate", output_root=tmp_path)
    module_name = "__patch_closure_win_replay_generated_test__"
    runtime_module = ModuleType(module_name)
    sys.modules[module_name] = runtime_module
    runtime = runtime_module.__dict__
    try:
        exec(_generated_hook_source(notebook), runtime)
    finally:
        sys.modules.pop(module_name, None)

    assert "patch10 win-replay: OK" in runtime["_patch_closure_results"]
    assert getattr(solver._HarnessGameSession.play, "_patch_closure_registry", False)
    scorecard = Scorecard()
    sessions = []
    for index in range(28):
        session = WinReplayHarness(scorecard, f"k{index:03d}")
        session.play()
        sessions.append(session)

    diagnostics = runtime["collect_patch_diagnostics"](
        _terminal_rows(),
        benchmark_exception=None,
        benchmark_completed=True,
    )

    assert diagnostics["scorecard"]["close"] == {
        "observer_installed": True,
        "finish_run_calls": 56,
        "closed_scorecards": 1,
        "exceptions": [],
    }
    assert diagnostics["scorecard"]["safe"] is True
    assert len(runtime["PATCH_CLOSURE_SESSIONS"]) == 28
    assert all(session._win_replay_result["status"] == "replayed" for session in sessions)


def test_metadata_is_private_commit_kernel():
    for arm in ("base", "candidate"):
        meta = json.loads(
            Path(f"submission/_ab_patch_closure/{arm}/kernel-metadata.json").read_text()
        )
        assert meta["is_private"] is True
        assert meta["enable_internet"] is False
        assert meta["machine_shape"] == "NvidiaRtxPro6000"
