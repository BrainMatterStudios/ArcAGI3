import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from build_patch_closure import build_arm
from patch_closure_runtime import (
    BUNDLE_DATASET_SOURCE,
    MODEL_DATASET_SOURCE,
    capture_benchmark_runtime,
    capture_runtime_identity,
    new_runtime_snapshot,
    runtime_snapshot_invalid_reasons,
    stable_runtime_identity,
    synthetic_runtime_snapshot,
)


DECLARED_ENVIRONMENT = {
    "LOCAL_ANALYZER_BASE_URL": "http://127.0.0.1:1234/v1",
    "OPENAI_BASE_URL": "http://127.0.0.1:1234/v1",
    "LOCAL_ANALYZER_PROVIDER": "vllm",
    "OPENAI_PROVIDER": "vllm",
    "LOCAL_ANALYZER_MODEL_ID": "vrfai/Qwen3.6-27B-FP8",
    "INFERENCE_ANALYZER_MODEL": "vrfai/Qwen3.6-27B-FP8",
    "LOCAL_ANALYZER_CONTEXT_WINDOW": "32768",
    "LOCAL_ANALYZER_TEMPERATURE": "0.6",
    "LOCAL_ANALYZER_TOP_P": "0.95",
    "LOCAL_ANALYZER_TOP_K": "20",
}
MODEL_CONFIG = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "quantization_config": {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "config_groups": {"group_0": {"targets": ["Linear"]}},
    },
}
MARKER = {
    "schema_version": 1,
    "created_at": "2026-06-12T09:57:04.082789",
    "benchmark_label": "duck-harness-kaggle",
    "notebook": "taaf_kaggle_run_share.ipynb",
}


class HarnessSolver:
    def __init__(self):
        self.model = "local"
        self.concurrency = 28
        self.max_runtime_s_per_game = 7920


def _write_runtime_tree(tmp_path, token="arm"):
    model_root = tmp_path / f"{token}-model"
    bundle_root = tmp_path / f"{token}-bundle"
    model_root.mkdir()
    bundle_root.mkdir()
    config_path = model_root / "config.json"
    config_path.write_text(json.dumps(MODEL_CONFIG, separators=(",", ":")))
    marker_path = bundle_root / "taaf-kaggle-bundle.json"
    marker_path.write_text(json.dumps(MARKER, separators=(",", ":")))
    setup_path = bundle_root / "setup_commands.json"
    setup_path.write_text('["verified launcher"]')

    module_paths = {
        "inference.agent.tool_agent": bundle_root
        / "src/ARC3-Inference/inference/agent/tool_agent.py",
        "inference.framework.solver": bundle_root
        / "src/ARC3-Inference/inference/framework/solver.py",
        "taaf.benchmark": bundle_root
        / "src/tufa-arc-agi-framework/src/taaf/benchmark.py",
    }
    for name, path in module_paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# scored {name}\n")

    working_dir = tmp_path / f"{token}-working"
    proc_root = tmp_path / f"{token}-proc"
    working_dir.mkdir()
    (proc_root / "4321").mkdir(parents=True)
    (working_dir / "vllm-openai-server.pid").write_text("4321\n")
    argv = [
        "/usr/bin/python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model_root),
        "--served-model-name",
        "vrfai/Qwen3.6-27B-FP8",
        "--host",
        "127.0.0.1",
        "--port",
        "1234",
        "--tensor-parallel-size",
        "1",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--generation-config",
        "vllm",
        "--enable-prefix-caching",
        "--default-chat-template-kwargs",
        '{"preserve_thinking": true}',
        "--reasoning-parser",
        "qwen3",
        "--max-model-len",
        "65536",
    ]
    (proc_root / "4321" / "cmdline").write_bytes(b"\0".join(part.encode() for part in argv) + b"\0")
    return SimpleNamespace(
        model_root=model_root,
        bundle_root=bundle_root,
        config_path=config_path,
        marker_path=marker_path,
        setup_path=setup_path,
        module_paths=module_paths,
        working_dir=working_dir,
        proc_root=proc_root,
        argv=argv,
    )


def _analyzer_module(path):
    return SimpleNamespace(
        __file__=str(path),
        _LOCAL_ANALYZER_TEMPERATURE=0.6,
        _LOCAL_ANALYZER_TOP_P=0.95,
        _LOCAL_ANALYZER_TOP_K=20,
        _LOCAL_ANALYZER_SEED=-1,
        _LOCAL_ANALYZER_CONTEXT_WINDOW=32768,
        _resolve_analyzer_model=lambda selector: SimpleNamespace(
            provider="vllm",
            base_url="http://127.0.0.1:1234/v1",
            model_id="vrfai/Qwen3.6-27B-FP8",
        ),
    )


def _models_response(root):
    return {
        "object": "list",
        "data": [
            {
                "id": "vrfai/Qwen3.6-27B-FP8",
                "object": "model",
                "created": 1785916800,
                "owned_by": "vllm",
                "root": str(root),
                "parent": None,
                "max_model_len": 65536,
                "permission": [{"id": "modelperm-runtime-only"}],
            }
        ],
    }


def _capture(tree):
    snapshot = new_runtime_snapshot()
    solver = HarnessSolver()
    modules = {
        name: _analyzer_module(path)
        if name == "inference.agent.tool_agent"
        else SimpleNamespace(__file__=str(path))
        for name, path in tree.module_paths.items()
    }
    capture_runtime_identity(
        snapshot,
        analyzer_module=modules["inference.agent.tool_agent"],
        solver=solver,
        bundle_dir=tree.bundle_root,
        input_paths={
            MODEL_DATASET_SOURCE: str(tree.model_root),
            BUNDLE_DATASET_SOURCE: str(tree.bundle_root),
        },
        loaded_modules=modules,
        environ=DECLARED_ENVIRONMENT,
        working_dir=tree.working_dir,
        proc_root=tree.proc_root,
        process_alive=lambda pid: pid == 4321,
        request_json=lambda url: _models_response(tree.model_root),
    )
    return snapshot, solver


def test_progressive_identity_collector_records_effective_runtime_and_real_files(tmp_path):
    tree = _write_runtime_tree(tmp_path)
    snapshot, _ = _capture(tree)

    assert snapshot["capture_phase"] == "identity_observed"
    assert snapshot["analyzer"] == {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "seed": -1,
        "context_window": 32768,
        "declared_environment": {**DECLARED_ENVIRONMENT, "LOCAL_ANALYZER_SEED": None},
        "resolved": {
            "selector": "local",
            "provider": "vllm",
            "base_url": "http://127.0.0.1:1234/v1",
            "model_id": "vrfai/Qwen3.6-27B-FP8",
        },
    }
    assert snapshot["model"]["config_sha256"] == hashlib.sha256(
        tree.config_path.read_bytes()
    ).hexdigest()
    assert snapshot["model"]["config_identity"] == {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "quantization": {
            "method": "compressed-tensors",
            "format": "float-quantized",
        },
    }
    assert snapshot["model"]["server_process"]["alive"] is True
    assert snapshot["model"]["server_process"]["argv"] == tree.argv
    assert snapshot["model"]["models_api"] == {
        "object": "list",
        "cards": [
            {
                "id": "vrfai/Qwen3.6-27B-FP8",
                "object": "model",
                "owned_by": "vllm",
                "root": str(tree.model_root.resolve()),
                "parent": None,
                "max_model_len": 65536,
            }
        ],
    }
    assert snapshot["bundle"]["marker"] == MARKER
    assert snapshot["bundle"]["loaded_modules"]["taaf.benchmark"]["sha256"] == hashlib.sha256(
        tree.module_paths["taaf.benchmark"].read_bytes()
    ).hexdigest()


@pytest.mark.parametrize("mapped_bundle", (None, ""))
def test_identity_collector_rejects_missing_or_empty_bundle_mapping(
    tmp_path, mapped_bundle
):
    tree = _write_runtime_tree(tmp_path)
    input_paths = {MODEL_DATASET_SOURCE: str(tree.model_root)}
    if mapped_bundle is not None:
        input_paths[BUNDLE_DATASET_SOURCE] = mapped_bundle

    with pytest.raises(ValueError, match="nonempty.*bundle dataset mapping"):
        capture_runtime_identity(
            new_runtime_snapshot(),
            analyzer_module=_analyzer_module(
                tree.module_paths["inference.agent.tool_agent"]
            ),
            solver=HarnessSolver(),
            bundle_dir=tree.bundle_root,
            input_paths=input_paths,
            loaded_modules={},
            environ=DECLARED_ENVIRONMENT,
            working_dir=tree.working_dir,
            proc_root=tree.proc_root,
            process_alive=lambda pid: pid == 4321,
            request_json=lambda url: _models_response(tree.model_root),
        )


def test_identity_collector_rejects_bundle_outside_its_mapped_mount(tmp_path):
    tree = _write_runtime_tree(tmp_path)
    unrelated_mount = tmp_path / "attached-but-unrelated"
    unrelated_mount.mkdir()

    with pytest.raises(ValueError, match="contained by.*bundle dataset mapping"):
        capture_runtime_identity(
            new_runtime_snapshot(),
            analyzer_module=_analyzer_module(
                tree.module_paths["inference.agent.tool_agent"]
            ),
            solver=HarnessSolver(),
            bundle_dir=tree.bundle_root,
            input_paths={
                MODEL_DATASET_SOURCE: str(tree.model_root),
                BUNDLE_DATASET_SOURCE: str(unrelated_mount),
            },
            loaded_modules={},
            environ=DECLARED_ENVIRONMENT,
            working_dir=tree.working_dir,
            proc_root=tree.proc_root,
            process_alive=lambda pid: pid == 4321,
            request_json=lambda url: _models_response(tree.model_root),
        )


def test_benchmark_collector_preserves_missing_and_unsupported_attribute_evidence(tmp_path):
    tree = _write_runtime_tree(tmp_path)
    snapshot, solver = _capture(tree)
    benchmark = SimpleNamespace(games=[object()] * 28, solver=solver, n_passes=1)

    capture_benchmark_runtime(snapshot, benchmark=benchmark, per_game_budget_s=7920)
    assert snapshot["capture_phase"] == "benchmark_configured"
    assert snapshot["benchmark"] == {
        "solver_class": "HarnessSolver",
        "concurrency": 28,
        "per_game_runtime_attributes": {"max_runtime_s_per_game": 7920.0},
        "n_games": 28,
        "n_repeats": 1,
        "per_game_budget_s": 7920.0,
    }

    del solver.max_runtime_s_per_game
    solver.max_runtime_s = 7920
    capture_benchmark_runtime(snapshot, benchmark=benchmark, per_game_budget_s=7920)
    assert snapshot["benchmark"]["per_game_runtime_attributes"] == {"max_runtime_s": 7920.0}
    assert any(
        "per_game_runtime_attributes" in reason
        for reason in runtime_snapshot_invalid_reasons(snapshot, require_complete=True)
    )


def test_benchmark_collector_preserves_nonnumeric_runtime_contamination(tmp_path):
    tree = _write_runtime_tree(tmp_path)
    snapshot, solver = _capture(tree)
    solver.max_runtime_s_per_game = "not-a-number"

    capture_benchmark_runtime(
        snapshot,
        benchmark=SimpleNamespace(games=[object()] * 28, solver=solver, n_passes=1),
        per_game_budget_s=7920,
    )

    assert snapshot["benchmark"]["per_game_runtime_attributes"] == {
        "max_runtime_s_per_game": "not-a-number"
    }
    assert any(
        "per_game_runtime_attributes" in reason
        for reason in runtime_snapshot_invalid_reasons(snapshot, require_complete=True)
    )


def test_analyzer_declarations_survive_resolution_failure(tmp_path):
    tree = _write_runtime_tree(tmp_path)
    snapshot = new_runtime_snapshot()
    analyzer = _analyzer_module(tree.module_paths["inference.agent.tool_agent"])
    analyzer._resolve_analyzer_model = lambda selector: (_ for _ in ()).throw(
        ValueError("missing served model")
    )

    with pytest.raises(ValueError, match="missing served model"):
        capture_runtime_identity(
            snapshot,
            analyzer_module=analyzer,
            solver=HarnessSolver(),
            bundle_dir=tree.bundle_root,
            input_paths={},
            loaded_modules={},
            environ=DECLARED_ENVIRONMENT,
            working_dir=tree.working_dir,
        )

    assert snapshot["analyzer"]["context_window"] == 32768
    assert snapshot["analyzer"]["declared_environment"] == {
        **DECLARED_ENVIRONMENT,
        "LOCAL_ANALYZER_SEED": None,
    }
    assert any(
        "analyzer.resolved" in reason
        for reason in runtime_snapshot_invalid_reasons(snapshot, require_complete=False)
    )


def test_model_process_and_api_may_link_to_the_recorded_real_path():
    snapshot = synthetic_runtime_snapshot("mount")
    mount_path = snapshot["model"]["mount_path"]
    real_path = "/resolved/datasets/model"
    snapshot["model"]["real_path"] = real_path
    process = snapshot["model"]["server_process"]
    process["argv"] = [real_path if item == mount_path else item for item in process["argv"]]
    process["parsed_flags"]["--model"] = real_path
    snapshot["model"]["models_api"]["cards"][0]["root"] = real_path

    assert runtime_snapshot_invalid_reasons(snapshot, require_complete=True) == []


@pytest.mark.parametrize(
    ("mutation", "value"),
    (
        ("missing", None),
        ("empty", ""),
        ("relative", "taaf-src-hybrid"),
        ("wrong", "/kaggle/input/different-attached-dataset"),
    ),
)
def test_completed_snapshot_rejects_unauthenticated_bundle_mount(mutation, value):
    snapshot = synthetic_runtime_snapshot("review-counterexample")
    bundle = snapshot["bundle"]
    if mutation == "missing":
        bundle.pop("dataset_mount_path")
    else:
        bundle["dataset_mount_path"] = value

    reasons = runtime_snapshot_invalid_reasons(snapshot, require_complete=True)

    assert any("bundle.dataset_mount_path" in reason for reason in reasons)


def test_completed_snapshot_rejects_equal_bundle_paths_unrelated_to_mount():
    snapshot = synthetic_runtime_snapshot("review-counterexample")
    bundle = snapshot["bundle"]
    unrelated = "/tmp/unrelated-but-self-consistent"
    bundle["path"] = unrelated
    bundle["real_path"] = unrelated
    bundle["marker_path"] = f"{unrelated}/taaf-kaggle-bundle.json"
    bundle["setup_commands_path"] = f"{unrelated}/setup_commands.json"
    for name, record in bundle["loaded_modules"].items():
        relative = {
            "inference.agent.tool_agent": "src/ARC3-Inference/inference/agent/tool_agent.py",
            "inference.framework.solver": "src/ARC3-Inference/inference/framework/solver.py",
            "taaf.benchmark": "src/tufa-arc-agi-framework/src/taaf/benchmark.py",
        }[name]
        record["path"] = f"{unrelated}/{relative}"
        record["real_path"] = f"{unrelated}/{relative}"

    reasons = runtime_snapshot_invalid_reasons(snapshot, require_complete=True)

    assert any("bundle.path" in reason and "dataset_mount_path" in reason for reason in reasons)


def test_phase_validation_accepts_only_truthful_partial_evidence():
    snapshot = new_runtime_snapshot()
    assert snapshot == {"schema_version": 1, "capture_phase": "run_cell_started"}
    assert runtime_snapshot_invalid_reasons(snapshot, require_complete=False) == []
    assert any(
        "benchmark_configured" in reason
        for reason in runtime_snapshot_invalid_reasons(snapshot, require_complete=True)
    )

    snapshot["analyzer"] = {"context_window": 65536}
    reasons = runtime_snapshot_invalid_reasons(snapshot, require_complete=False)
    assert any("analyzer.context_window" in reason for reason in reasons)

    impossible = synthetic_runtime_snapshot("impossible-order")
    impossible["capture_phase"] = "run_cell_started"
    impossible.pop("benchmark")
    assert any(
        "identity_observed" in reason
        for reason in runtime_snapshot_invalid_reasons(
            impossible, require_complete=False
        )
    )


def test_notebook_started_phase_is_truthful_only_without_runtime_evidence():
    snapshot = {"schema_version": 1, "capture_phase": "notebook_started"}

    assert runtime_snapshot_invalid_reasons(snapshot, require_complete=False) == []
    assert any(
        "benchmark_configured" in reason
        for reason in runtime_snapshot_invalid_reasons(snapshot, require_complete=True)
    )

    snapshot["analyzer"] = {"context_window": 32768}
    reasons = runtime_snapshot_invalid_reasons(snapshot, require_complete=False)
    assert any("unavailable at notebook_started" in reason for reason in reasons)


def test_stable_identity_normalizes_mounts_process_paths_and_api_timestamps(tmp_path):
    left_tree = _write_runtime_tree(tmp_path, "left")
    right_tree = _write_runtime_tree(tmp_path, "right")
    left, _ = _capture(left_tree)
    right, _ = _capture(right_tree)

    assert left != right
    assert stable_runtime_identity(left) == stable_runtime_identity(right)

    right["model"]["models_api"]["cards"][0]["id"] = "wrong/alias"
    assert stable_runtime_identity(left) != stable_runtime_identity(right)


def _generated_run_source(notebook_path):
    notebook = json.loads(Path(notebook_path).read_text())
    return next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
        and "# Patch-closure rig run." in "".join(cell["source"])
    )


def _generated_runtime_program(run_source):
    tree = ast.parse(run_source)
    preamble = []
    for node in tree.body:
        if isinstance(node, ast.Try):
            break
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "_patch_closure_transition"
        ):
            continue
        preamble.append(node)
    return compile(
        ast.fix_missing_locations(ast.Module(body=preamble, type_ignores=[])),
        "<generated-runtime-preamble>",
        "exec",
    )


def _generated_call_program(run_source, function_name):
    tree = ast.parse(run_source)
    statement = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == function_name
    )
    return compile(
        ast.fix_missing_locations(ast.Module(body=[statement], type_ignores=[])),
        f"<generated-{function_name}>",
        "exec",
    )


def test_generated_run_executes_actual_runtime_capture_statements(tmp_path):
    tree = _write_runtime_tree(tmp_path, "generated")
    notebook = build_arm("candidate", output_root=tmp_path / "notebook")
    run_source = _generated_run_source(notebook)
    runtime = {}
    exec(_generated_runtime_program(run_source), runtime)

    solver = HarnessSolver()
    analyzer = _analyzer_module(tree.module_paths["inference.agent.tool_agent"])
    runtime.update(
        {
            "BUNDLE_DIR": tree.bundle_root,
            "WORKING_DIR": tree.working_dir,
            "kaggle_input_paths": {
                MODEL_DATASET_SOURCE: str(tree.model_root),
                BUNDLE_DATASET_SOURCE: str(tree.bundle_root),
            },
            "bm": SimpleNamespace(solver=solver),
            "_patch_closure_agent": analyzer,
            "_patch_closure_solver_module": SimpleNamespace(
                __file__=str(tree.module_paths["inference.framework.solver"])
            ),
            "_patch_closure_benchmark_module": SimpleNamespace(
                __file__=str(tree.module_paths["taaf.benchmark"])
            ),
            "_patch_closure_rig": SimpleNamespace(
                games=[object()] * 28,
                solver=solver,
                n_passes=1,
            ),
            "_runtime_process_alive": lambda pid: pid == 4321,
            "_runtime_request_json": lambda url: _models_response(tree.model_root),
            "_runtime_proc_root": tree.proc_root,
        }
    )
    exec(_generated_call_program(run_source, "capture_runtime_identity"), runtime)
    exec(_generated_call_program(run_source, "capture_benchmark_runtime"), runtime)

    snapshot = runtime["_patch_closure_runtime_snapshot"]
    assert snapshot["capture_phase"] == "benchmark_configured"
    assert snapshot["analyzer"]["context_window"] == 32768
    assert snapshot["model"]["server_process"]["parsed_flags"]["--max-model-len"] == "65536"
    assert snapshot["benchmark"]["per_game_runtime_attributes"] == {
        "max_runtime_s_per_game": 7920.0
    }
