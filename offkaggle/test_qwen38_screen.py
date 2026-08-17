from __future__ import annotations

import base64
import asyncio
import builtins
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import importlib
import importlib.util
import json
import math
import pickle
from pathlib import Path
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest
from PIL import Image

_RUN_WAVE_PATH = Path(__file__).with_name("run_wave.py")
_SPEC = importlib.util.spec_from_file_location("qwen38_test_run_wave", _RUN_WAVE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
run_wave = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_wave)


def load_screen_module():
    path = Path(__file__).with_name("qwen38_screen.py")
    assert path.is_file(), f"missing screen orchestrator: {path}"
    spec = importlib.util.spec_from_file_location("qwen38_test_screen", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_qwen38_serve_module():
    path = Path(__file__).with_name("modal_vllm_serve_qwen38.py")
    spec = importlib.util.spec_from_file_location("qwen38_test_serve", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pc_driver_module():
    path = run_wave.AB / "pc_driver.py"
    spec = importlib.util.spec_from_file_location("qwen38_test_pc_driver", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_result_contract_module():
    path = Path(__file__).with_name("qwen38_result_contract.py")
    spec = importlib.util.spec_from_file_location(
        "qwen38_test_result_contract_equivalence", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_focus_games_preserves_requested_order() -> None:
    assert run_wave.parse_focus_games("ar25,cd82,ft09") == (
        "ar25",
        "cd82",
        "ft09",
    )


@pytest.mark.parametrize("raw", ["", "  ", ",,"])
def test_parse_focus_games_rejects_empty_selection(raw: str) -> None:
    with pytest.raises(ValueError, match="at least one"):
        run_wave.parse_focus_games(raw)


def test_parse_focus_games_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        run_wave.parse_focus_games("ar25,cd82,ar25")


def test_parse_focus_games_rejects_unknown_games() -> None:
    with pytest.raises(ValueError, match="unknown focus games"):
        run_wave.parse_focus_games("ar25,zz99")


def test_validated_env_overrides_accepts_screen_values() -> None:
    assert run_wave.validated_env_overrides(
        {
            "LOCAL_ANALYZER_TEMPERATURE": "1.0",
            "LOCAL_ANALYZER_SEED": "38101",
            "MULTIMODAL_UPSCALE": "8",
        }
    ) == {
        "LOCAL_ANALYZER_TEMPERATURE": "1.0",
        "LOCAL_ANALYZER_SEED": "38101",
        "MULTIMODAL_UPSCALE": "8",
    }


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", str(math.inf)])
def test_validated_env_overrides_rejects_nonfinite_temperature(value: str) -> None:
    with pytest.raises(ValueError, match="finite"):
        run_wave.validated_env_overrides({"LOCAL_ANALYZER_TEMPERATURE": value})


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "lots"])
def test_validated_env_overrides_rejects_invalid_upscale(value: str) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        run_wave.validated_env_overrides({"MULTIMODAL_UPSCALE": value})


def test_validated_env_overrides_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unsupported experiment override"):
        run_wave.validated_env_overrides({"LOCAL_ANALYZER_MODEL_ID": "wrong-model"})


def test_resolve_environment_files_prefers_worktree_copy(tmp_path: Path) -> None:
    repo = tmp_path / "worktree"
    common_git = tmp_path / "main" / ".git"
    local = repo / "environment_files"
    shared = common_git.parent / "environment_files"
    local.mkdir(parents=True)
    shared.mkdir(parents=True)
    assert run_wave.resolve_environment_files(repo, common_git) == local


def test_resolve_environment_files_falls_back_to_main_checkout(tmp_path: Path) -> None:
    repo = tmp_path / "worktree"
    common_git = tmp_path / "main" / ".git"
    shared = common_git.parent / "environment_files"
    repo.mkdir(parents=True)
    shared.mkdir(parents=True)
    assert run_wave.resolve_environment_files(repo, common_git) == shared


def test_resolve_environment_files_rejects_missing_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="environment_files"):
        run_wave.resolve_environment_files(tmp_path / "worktree", tmp_path / "main/.git")


def test_resolve_checkout_path_falls_back_to_main_checkout(tmp_path: Path) -> None:
    repo = tmp_path / "worktree"
    common_git = tmp_path / "main" / ".git"
    shared_toolkit = common_git.parent / "reference" / "arc-agi-toolkit"
    repo.mkdir(parents=True)
    shared_toolkit.mkdir(parents=True)

    assert run_wave.resolve_checkout_path(
        repo, common_git, Path("reference/arc-agi-toolkit")
    ) == shared_toolkit


def test_resolve_checkout_path_accepts_shared_file(tmp_path: Path) -> None:
    repo = tmp_path / "worktree"
    common_git = tmp_path / "main" / ".git"
    shared_notebook = common_git.parent / "submission" / "base.ipynb"
    repo.mkdir(parents=True)
    shared_notebook.parent.mkdir(parents=True)
    shared_notebook.write_text("{}", encoding="utf-8")

    assert run_wave.resolve_checkout_path(
        repo, common_git, Path("submission/base.ipynb")
    ) == shared_notebook


def test_git_common_dir_is_resolved_for_the_current_worktree() -> None:
    common = run_wave._git_common_dir(run_wave.REPO)
    assert common.name == ".git"
    assert common.is_dir()


def test_solver_artifacts_are_isolated_under_the_arm_workdir(tmp_path: Path) -> None:
    solver = SimpleNamespace(job_dir=None)

    path = run_wave.isolate_solver_artifacts(solver, tmp_path / "control-run")

    assert path == tmp_path / "control-run" / "taaf_harness_artifacts"
    assert solver.job_dir == path


def test_wave_benchmark_preserves_isolated_solver_job_dir(tmp_path: Path) -> None:
    import taaf.benchmark

    driver = load_pc_driver_module()
    isolated = tmp_path / "control" / "taaf_harness_artifacts"
    solver = SimpleNamespace(job_dir=isolated)
    source_benchmark = SimpleNamespace(solver=solver)

    wave = driver._pc_make_wave_benchmark(
        taaf.benchmark, source_benchmark, [], "shipped"
    )

    assert wave.job_dir == isolated
    assert wave.solver is solver


def test_environment_manifest_hash_binds_full_ids_bytes_and_toolkit_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "environment_files"
    game = root / "ar25" / "0c556536"
    game.mkdir(parents=True)
    metadata = game / "metadata.json"
    implementation = game / "ar25.py"
    metadata.write_text(
        json.dumps({"game_id": "ar25-0c556536", "baseline_actions": [3, 4]}),
        encoding="utf-8",
    )
    implementation.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(run_wave, "toolkit_revision", lambda: "toolkit-a")
    monkeypatch.setattr(run_wave, "_official_games", lambda: ("ar25",))

    original = run_wave.environment_manifest_sha256(root)
    implementation.write_text("VALUE = 2\n", encoding="utf-8")
    bytes_changed = run_wave.environment_manifest_sha256(root)
    monkeypatch.setattr(run_wave, "toolkit_revision", lambda: "toolkit-b")
    revision_changed = run_wave.environment_manifest_sha256(root)

    assert len(original) == 64
    assert len({original, bytes_changed, revision_changed}) == 3


def test_environment_manifest_ignores_unrelated_files_and_rejects_symlink_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "environment_files"
    game = root / "ar25" / "0c556536"
    game.mkdir(parents=True)
    metadata = game / "metadata.json"
    implementation = game / "ar25.py"
    metadata.write_text(json.dumps({"game_id": "ar25-0c556536"}), encoding="utf-8")
    implementation.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(run_wave, "toolkit_revision", lambda: "toolkit-a")
    monkeypatch.setattr(run_wave, "_official_games", lambda: ("ar25",))

    original = run_wave.environment_manifest_sha256(root)
    (root / ".DS_Store").write_text("noise", encoding="utf-8")
    (game / "__pycache__").mkdir()
    (game / "__pycache__/ar25.pyc").write_bytes(b"noise")
    assert run_wave.environment_manifest_sha256(root) == original

    implementation.unlink()
    implementation.symlink_to(tmp_path / "outside.py")
    with pytest.raises(ValueError, match="regular file"):
        run_wave.environment_manifest_sha256(root)


def test_full_environment_ids_requires_complete_official_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    game = tmp_path / "ar25" / "hash"
    game.mkdir(parents=True)
    (game / "metadata.json").write_text(
        json.dumps({"game_id": "ar25-hash"}), encoding="utf-8")
    monkeypatch.setattr(run_wave, "_official_games", lambda: ("ar25", "cd82"))

    with pytest.raises(ValueError, match="complete official set"):
        run_wave.full_environment_ids(tmp_path)


def test_effective_config_reads_imported_runtime_constants() -> None:
    driver = load_pc_driver_module()
    effective_module = SimpleNamespace(
        _LOCAL_ANALYZER_TEMPERATURE=0.73,
        _LOCAL_ANALYZER_TOP_P=0.91,
        _LOCAL_ANALYZER_TOP_K=17,
        _LOCAL_ANALYZER_SEED=38101,
        _LOCAL_ANALYZER_CONTEXT_WINDOW=32768,
        _LOCAL_ANALYZER_MAX_OUTPUT=0,
        _LOCAL_ANALYZER_TOOL_STEPS=0,
        _LOCAL_ANALYZER_TOOL_TIMEOUT=30,
        _LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS=1024,
        _LOCAL_ANALYZER_YIELD_SECONDS=60.0,
        _LOCAL_ANALYZER_ENABLE_THINKING=True,
        _LOCAL_ANALYZER_TIMEOUT=0.0,
        _build_system_prompt=lambda **kwargs: "system prompt",
    )
    solver = SimpleNamespace(
        analyzer_model=SimpleNamespace(model_id="effective-model"),
        analyzer_timeout=900,
        max_runtime_s_per_game=3600,
        max_actions_per_game=None,
        concurrency=7,
    )

    observed = driver._pc_effective_config(effective_module, solver, upscale=8)

    assert observed == {
        "temperature": 0.73,
        "top_p": 0.91,
        "top_k": 17,
        "seed": 38101,
        "context_window": 32768,
        "max_output_tokens": None,
        "stop_tokens": [],
        "thinking": True,
        "multimodal_upscale": 8,
        "tool_steps": None,
        "tool_timeout_s": 30,
        "tool_output_tokens": 1024,
        "yield_seconds": 60.0,
        "request_timeout_s": 900.0,
        "per_game_s": 3600.0,
        "max_actions_per_game": None,
        "concurrency": 7,
        "model": "effective-model",
        "tool_schema_sha256": "259b74e297c3ac5bf018d43c8f14dc217807a3e4423468ea4d318f0528b035a7",
        "system_prompt_sha256": hashlib.sha256(b"system prompt").hexdigest(),
        "request_schema_version": 1,
        "message_schema_version": 1,
        "image_schema_version": 1,
        "image_count": 1,
        "request_payload_keys": [
            "chat_template_kwargs", "messages", "model", "seed", "stream",
            "temperature", "tool_choice", "tools", "top_k", "top_p",
        ],
        "stream": False,
        "tool_choice": "auto",
    }


def test_request_sample_is_actual_sanitized_and_accounts_for_image_and_tokens() -> None:
    driver = load_pc_driver_module()
    image = Image.new("RGB", (12, 8), (255, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    payload = {
        "model": "effective-model",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "secret prompt text"},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }],
        "stream": False,
        "temperature": 0.73,
        "top_p": 0.91,
        "top_k": 17,
        "seed": 38101,
        "chat_template_kwargs": {"enable_thinking": True},
        "tools": [{"type": "function", "function": {"name": "python"}}],
        "tool_choice": "required",
    }

    sample = driver._pc_sanitize_request_sample(
        "https://secret.example/v1/chat/completions",
        {"Authorization": "Bearer super-secret", "Content-Type": "application/json"},
        payload,
        {"prompt_tokens": 123, "completion_tokens": 45, "total_tokens": 168},
    )

    assert sample["payload"] == {
        "raw_keys": [
            "chat_template_kwargs", "messages", "model", "seed", "stream",
            "temperature", "tool_choice", "tools", "top_k", "top_p",
        ],
        "model": "effective-model",
        "stream": False,
        "temperature": 0.73,
        "top_p": 0.91,
        "top_k": 17,
        "seed": 38101,
        "max_tokens": None,
        "thinking": True,
        "tool_choice": "required",
        "message_roles": ["user"],
        "message_schema_version": 0,
        "message_content_kinds": [],
        "message_nested_schema": [],
        "message_nested_schema_sha256": hashlib.sha256(b"[]").hexdigest(),
        "system_prompt_sha256": None,
        "tool_names": ["python"],
        "tool_schema_sha256": "c1bbbd0ddb9727a8feb07e375ff4a7397c771fa581ce5de5e3e0590e89215244",
    }
    assert sample["endpoint"] == {
        "scheme": "https",
        "path": "/v1/chat/completions",
        "authority_sha256": "71128b90cf647493d2398f8c2bdd34bcc15d548b6f2c18a00fba4dd7f258b2a2",
    }
    assert sample["authorization_present"] is True
    assert sample["header_names"] == ["Content-Type"]
    assert sample["image_schema_version"] == 1
    assert sample["images"] == [{"width": 12, "height": 8, "png_bytes": len(buffer.getvalue())}]
    assert sample["tokens"] == {
        "input": 123,
        "visual": None,
        "output": 45,
        "total": 168,
        "visual_status": "unknown_not_reported_by_endpoint",
    }
    serialized = json.dumps(sample)
    assert "super-secret" not in serialized
    assert "password" not in serialized
    assert "secret prompt text" not in serialized
    assert image_url not in serialized


@pytest.mark.parametrize("replacement", ["none", "outside", "symlink", "shared"])
def test_wave_benchmark_rejects_r3_inner_solver_path_replacement(
    tmp_path: Path, replacement: str
) -> None:
    driver = load_pc_driver_module()
    arm_root = tmp_path / "block" / "control"
    isolated = arm_root / "taaf_harness_artifacts"
    isolated.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    shared = tmp_path / "block" / "candidate" / "taaf_harness_artifacts"
    shared.mkdir(parents=True)
    alias = arm_root / "alias"
    alias.symlink_to(outside, target_is_directory=True)
    values = {"none": None, "outside": outside, "symlink": alias, "shared": shared}

    class ReplacingBenchmark:
        def __init__(self, **kwargs):
            self.job_dir = kwargs["job_dir"]
            self.solver = SimpleNamespace(job_dir=values[replacement])

    benchmark_module = SimpleNamespace(Benchmark=ReplacingBenchmark)
    outer = SimpleNamespace(solver=SimpleNamespace(job_dir=isolated))

    with pytest.raises(RuntimeError, match="effective wave solver"):
        driver._pc_make_wave_benchmark(
            benchmark_module, outer, [], "shipped"
        )


def test_session_artifact_attestation_records_paths_and_unique_reread_nonces(
    tmp_path: Path
) -> None:
    driver = load_pc_driver_module()
    arm_root = tmp_path / "block" / "control"
    artifacts = arm_root / "taaf_harness_artifacts" / "artifacts"
    transcripts = arm_root / "taaf_harness_artifacts" / "transcripts"
    artifacts.mkdir(parents=True)
    transcripts.mkdir(parents=True)
    sessions = []
    for index in range(2):
        state_path = artifacts / f"k{index:03d}_tool_runtime_state.json"
        viewer_path = artifacts / f"k{index:03d}_viewer_data.json"
        transcript_path = transcripts / f"k{index:03d}.txt"
        state_path.write_text("{}", encoding="utf-8")
        viewer_path.write_text("{}", encoding="utf-8")
        transcript_path.write_text("", encoding="utf-8")
        sessions.append(SimpleNamespace(
            state_path=state_path,
            viewer_data_path=viewer_path,
            transcript_path=transcript_path,
            solver=SimpleNamespace(job_dir=arm_root / "taaf_harness_artifacts"),
        ))

    attestations = driver._pc_attest_sessions(
        sessions,
        arm_root,
        lambda state_path: state_path.parent / f"{state_path.stem}_requests.jsonl",
    )

    assert len(attestations) == 2
    assert len({item["nonce"] for item in attestations}) == 2
    for item in attestations:
        assert item["nonce_reread"] is True
        assert Path(item["nonce_path"]).read_text(encoding="ascii") == item["nonce"]
        assert Path(item["runtime_state_path"]).is_relative_to(arm_root)
        assert Path(item["transcript_path"]).is_relative_to(arm_root)
        assert Path(item["viewer_path"]).is_relative_to(arm_root)
        assert Path(item["request_log_path"]).is_relative_to(arm_root)


def test_session_artifact_attestation_rejects_played_solver_escape(tmp_path: Path) -> None:
    driver = load_pc_driver_module()
    arm_root = tmp_path / "block" / "control"
    artifacts = arm_root / "taaf_harness_artifacts" / "artifacts"
    artifacts.mkdir(parents=True)
    state_path = artifacts / "k000_tool_runtime_state.json"
    state_path.write_text("{}", encoding="utf-8")
    session = SimpleNamespace(
        state_path=state_path,
        viewer_data_path=artifacts / "k000_viewer_data.json",
        transcript_path=arm_root / "taaf_harness_artifacts/transcripts/k000.txt",
        solver=SimpleNamespace(job_dir=tmp_path / "shared-artifacts"),
    )

    with pytest.raises(RuntimeError, match="played solver"):
        driver._pc_attest_sessions(
            [session], arm_root, lambda state: state.parent / "requests.jsonl"
        )


def test_registered_identity_config_pins_request_runtime_and_serving_controls() -> None:
    assert run_wave.registered_identity_config(
        temperature=0.6, seed=38101, upscale=4, per_game_s=3600, concurrency=7
    ) == {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "tool_schema_sha256": "259b74e297c3ac5bf018d43c8f14dc217807a3e4423468ea4d318f0528b035a7",
        "system_prompt_sha256": "2ffc92d92f494419d8c97105d9045d203edcbc63bb0970e6a0ce64f9a70f4ccc",
        "request_schema_version": 1,
        "message_schema_version": 1,
        "image_schema_version": 1,
        "image_count": 1,
        "request_payload_keys": [
            "chat_template_kwargs", "messages", "model", "seed", "stream",
            "temperature", "tool_choice", "tools", "top_k", "top_p",
        ],
        "stream": False,
        "tool_choice": "auto",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 38101,
        "context_window": 32768,
        "max_output_tokens": None,
        "stop_tokens": [],
        "thinking": True,
        "multimodal_upscale": 4,
        "tool_steps": None,
        "tool_timeout_s": 30,
        "tool_output_tokens": 1024,
        "yield_seconds": 60.0,
        "request_timeout_s": 900.0,
        "per_game_s": 3600.0,
        "max_actions_per_game": None,
        "concurrency": 7,
        "policy": {
            "retry_policy": "context_overflow_trim_retry",
            "cancellation_policy": "benchmark_no_soft_end_time",
            "scorecard_cleanup_mode": "local_server_no_cleanup_loop",
        },
    }


def test_stage1_registration_is_explicit_and_legacy_contract_is_unchanged() -> None:
    legacy = run_wave.registered_identity_config(
        temperature=0.6, seed=38101, upscale=4, per_game_s=3600, concurrency=7
    )

    assert run_wave.ARMS == ("shipped", "base", "stage1")
    assert legacy["tool_schema_sha256"] == (
        "259b74e297c3ac5bf018d43c8f14dc217807a3e4423468ea4d318f0528b035a7"
    )
    assert not any(key.startswith("stage1_") for key in legacy)

    candidate = run_wave.registered_identity_config(
        arm="stage1", temperature=0.6, seed=38101, upscale=4,
        per_game_s=3600, concurrency=7,
    )
    assert candidate["stage1_enabled"] is True
    assert candidate["stage1_schema_version"] == 1
    assert len(candidate["stage1_source_sha256"]) == 64
    assert candidate["tool_schema_sha256"] != legacy["tool_schema_sha256"]


def test_stage1_source_is_bound_only_for_stage1_arm() -> None:
    runner = Path(run_wave.__file__).resolve()
    legacy = run_wave.identity_code_paths(runner)
    candidate = run_wave.identity_code_paths(runner, arm="stage1")

    assert "stage1_patch" not in legacy
    assert candidate["stage1_patch"] == (
        run_wave.REPO / "submission/_qwen38_stage1/stage1_patch.py"
    )


def test_legacy_registration_does_not_import_stage1(monkeypatch: pytest.MonkeyPatch) -> None:
    canonical = "submission._qwen38_stage1.stage1_patch"
    monkeypatch.delitem(sys.modules, canonical, raising=False)

    run_wave.registered_identity_config(
        arm="shipped", temperature=0.6, seed=38101, upscale=4,
        per_game_s=3600, concurrency=7,
    )
    run_wave.identity_code_paths(Path(run_wave.__file__).resolve(), arm="base")

    assert canonical not in sys.modules


def test_stage1_registration_reads_schema_without_importing_patch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canonical = "submission._qwen38_stage1.stage1_patch"
    monkeypatch.delitem(sys.modules, canonical, raising=False)
    original_import = builtins.__import__
    imported = []
    identities = (
        run_wave.registered_tool_schema,
        run_wave.identity_code_paths,
        run_wave.verified_source_roots,
    )

    def guarded_import(name, *args, **kwargs):
        if name.startswith("submission._qwen38_stage1"):
            imported.append(name)
            raise AssertionError("registration imported Stage 1 executable code")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    config = run_wave.registered_identity_config(
        arm="stage1", temperature=0.6, seed=38101, upscale=4,
        per_game_s=3600, concurrency=7,
    )

    assert config["stage1_enabled"] is True
    assert canonical not in sys.modules
    assert imported == []
    assert identities == (
        run_wave.registered_tool_schema,
        run_wave.identity_code_paths,
        run_wave.verified_source_roots,
    )


def test_runner_stage1_installer_binds_verified_source_and_secret_free_order_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, object] = {}
    schema = [{"type": "function", "function": {"name": "python"}}]
    tool_agent = SimpleNamespace(ToolAgent=type("BaseAgent", (), {}))

    class Stage1:
        @staticmethod
        def install(**kwargs):
            calls.update(kwargs)
            tool_agent.ToolAgent = type(
                "Stage1ToolAgent", (), {"_qwen38_stage1_agent": True})
            tool_agent._QWEN38_STAGE1_INSTALLATION = {
                "schema_version": 1,
                "source_sha256": kwargs["source_sha256"],
                "tool_schema": schema,
                "patch_order": [
                    "duck_patches", "behavior_probe", "stage1", "pc_driver",
                ],
                "transfer_explorer_allowed": False,
                "plan_queue_direct_actions_allowed": False,
                "plan_queue_wrapper_observed": True,
            }
            return True

    monkeypatch.setattr(run_wave, "module_from_verified_bytes", lambda *args: Stage1)
    source = b"verified-stage1-source"
    proof = run_wave.install_stage1_adapter(
        workdir=tmp_path / "run", snapshot_root=tmp_path / "snapshot",
        execution_inputs={"stage1_patch": source},
        tool_agent_module=tool_agent, solver_module=object(), sandbox_module=object(),
    )

    assert calls["source_sha256"] == hashlib.sha256(source).hexdigest()
    assert calls["artifact_root"] == tmp_path / "run/stage1"
    assert proof == {
        "schema_version": 1,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "patch_order": ["duck_patches", "behavior_probe", "stage1", "pc_driver"],
        "transfer_explorer_allowed": False,
        "plan_queue_direct_actions_allowed": False,
        "plan_queue_wrapper_observed": True,
    }


def test_stage1_registered_schema_matches_exported_runtime_transform() -> None:
    stage1_path = run_wave.REPO / "submission/_qwen38_stage1/stage1_patch.py"
    spec = importlib.util.spec_from_file_location("qwen38_stage1_schema_test", stage1_path)
    assert spec is not None and spec.loader is not None
    stage1 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stage1
    spec.loader.exec_module(stage1)
    try:
        expected = hashlib.sha256(json.dumps(
            stage1.tool_schema(run_wave.registered_tool_schema()),
            sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        ).encode("utf-8")).hexdigest()
    finally:
        sys.modules.pop(spec.name, None)

    assert run_wave.registered_tool_schema_sha256("stage1") == expected


@pytest.mark.parametrize("image_enabled,expected_count", [(True, 1), (False, 0)])
def test_pc_effective_config_uses_installed_schema_and_exact_image_mode(
    image_enabled: bool, expected_count: int,
) -> None:
    driver = load_pc_driver_module()
    runtime_schema = [{"type": "function", "function": {
        "name": "python", "description": "stage1", "parameters": {
            "type": "object", "properties": {
                "code": {"type": "string"},
                "state_update": {"type": "object"},
            }, "required": ["code"], "additionalProperties": False,
        },
    }}]
    effective_module = SimpleNamespace(
        _LOCAL_ANALYZER_TEMPERATURE=0.6,
        _LOCAL_ANALYZER_TOP_P=0.95,
        _LOCAL_ANALYZER_TOP_K=20,
        _LOCAL_ANALYZER_SEED=38101,
        _LOCAL_ANALYZER_CONTEXT_WINDOW=32768,
        _LOCAL_ANALYZER_MAX_OUTPUT=0,
        _LOCAL_ANALYZER_TOOL_STEPS=0,
        _LOCAL_ANALYZER_TOOL_TIMEOUT=30,
        _LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS=1024,
        _LOCAL_ANALYZER_YIELD_SECONDS=60.0,
        _LOCAL_ANALYZER_ENABLE_THINKING=True,
        _build_system_prompt=lambda **kwargs: "system prompt",
        current_grid_image_enabled=lambda: image_enabled,
        _QWEN38_STAGE1_INSTALLATION={
            "schema_version": 1,
            "source_sha256": "a" * 64,
            "tool_schema": runtime_schema,
        },
    )
    solver = SimpleNamespace(
        analyzer_model=SimpleNamespace(model_id="effective-model"),
        analyzer_timeout=900, max_runtime_s_per_game=3600,
        max_actions_per_game=None, concurrency=7,
    )

    observed = driver._pc_effective_config(effective_module, solver, upscale=4)

    assert observed["image_count"] == expected_count
    assert observed["tool_schema_sha256"] == driver._pc_tool_schema_sha256(runtime_schema)
    assert observed["stage1_enabled"] is True
    assert observed["stage1_schema_version"] == 1
    assert observed["stage1_source_sha256"] == "a" * 64


def test_stage1_request_accepts_candidate_schema_and_rejects_legacy_hash() -> None:
    driver = load_pc_driver_module()
    stage1_schema = [{"type": "function", "function": {
        "name": "python", "description": "stage1", "parameters": {
            "type": "object", "properties": {
                "code": {"type": "string"},
                "state_update": {"type": "object"},
            }, "required": ["code"], "additionalProperties": False,
        },
    }}]
    system_prompt = "exact system"
    payload = {
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "current state"},
        ],
        "model": "effective-model", "seed": 38101, "stream": False,
        "temperature": 0.6, "tool_choice": "auto", "tools": stage1_schema,
        "top_k": 20, "top_p": 0.95,
    }
    observed = driver._pc_request_contract_record(
        "https://example.test/v1/chat/completions",
        {"Authorization": "Bearer test", "Content-Type": "application/json"},
        payload, 900.0,
    )
    expected = {
        "request_schema_version": 1,
        "endpoint": driver._pc_sanitized_endpoint(
            "https://example.test/v1/chat/completions"),
        "model": "effective-model", "temperature": 0.6, "top_p": 0.95,
        "top_k": 20, "seed": 38101, "max_tokens": None, "thinking": True,
        "request_timeout_s": 900.0, "stream": False, "tool_choice": "auto",
        "stop_tokens": [], "system_prompt_sha256": hashlib.sha256(
            system_prompt.encode()).hexdigest(),
        "message_schema_version": 1, "image_schema_version": 1,
        "image_count": 0,
        "payload_keys": sorted(payload), "tool_names": ["python"],
        "tool_schema_sha256": driver._pc_tool_schema_sha256(stage1_schema),
    }

    driver._pc_validate_request_contract(observed, expected)
    expected["tool_schema_sha256"] = run_wave.registered_tool_schema_sha256("base")
    with pytest.raises(RuntimeError, match="tool_schema_sha256"):
        driver._pc_validate_request_contract(observed, expected)


def test_identity_code_hashes_bind_content_not_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {}
    for name in (
        "source", "evaluator", "driver", "notebook", "bundle", "harness_pickle",
        "replay_code", "runner", "serving", "tool_agent", "request_builder",
        "vision_encoder",
    ):
        path = tmp_path / name
        path.write_text(f"{name}-one\n", encoding="utf-8")
        files[name] = path
    monkeypatch.setattr(run_wave, "identity_code_paths", lambda runner: files)
    monkeypatch.setattr(run_wave, "verified_source_roots", lambda: {})

    original = run_wave.identity_code_hashes(files["runner"])
    files["request_builder"].write_text("request-builder-two\n", encoding="utf-8")
    changed = run_wave.identity_code_hashes(files["runner"])

    assert set(original) == set(files) | {"verified_source_graph"}
    assert all(len(value) == 64 for value in original.values())
    assert original["request_builder"] != changed["request_builder"]
    assert all("/" not in value for value in original.values())


def test_screen_commands_pass_external_manifest_and_experimental_arm(tmp_path: Path) -> None:
    screen = load_screen_module()
    specs = screen.build_screen_commands(
        python=Path("python3"),
        runner=Path("offkaggle/run_wave.py"),
        base_url="https://example--q38.modal.run/v1",
        output_root=tmp_path,
        seed=38101,
    )

    for spec in specs:
        manifest_index = spec.argv.index("--contract-manifest")
        arm_index = spec.argv.index("--experimental-arm")
        assert spec.argv[manifest_index + 1] == str(tmp_path / "screen_manifest.json")
        assert spec.argv[arm_index + 1] == spec.name


def test_screen_stage1_arm_flows_into_commands_manifest_config_and_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    screen = load_screen_module()
    specs = screen.build_screen_commands(
        python=Path("python3"), runner=Path("offkaggle/run_wave.py"),
        base_url="https://example--q38.modal.run/v1", output_root=tmp_path,
        seed=38101, runner_arm="stage1",
    )
    assert all(spec.runner_arm == "stage1" for spec in specs)
    assert all(spec.argv[spec.argv.index("--arm") + 1] == "stage1" for spec in specs)

    full_ids = tuple(f"{stem}-hash" for stem in screen.FOCUS_GAMES)
    monkeypatch.setattr(screen, "screen_environment_identity", lambda: {
        "full_game_ids": full_ids,
        "environment_manifest_sha256": "e" * 64,
        "toolkit_revision": "toolkit-rev",
    })
    calls = []

    def code_hashes(runner, *, arm=None):
        calls.append(arm)
        return {"runner": "a" * 64, "stage1_patch": "b" * 64}

    monkeypatch.setattr(screen, "identity_code_hashes", code_hashes)
    expectation = screen.build_block_expectation(
        specs, block_id="stage1-block", created_utc="2026-08-17T12:00:00Z")

    assert calls == ["stage1"] * 4
    assert all(arm.runner_arm == "stage1" for arm in expectation.arms)
    assert all(arm.config["stage1_enabled"] is True for arm in expectation.arms)
    assert all("stage1_patch" in arm.mandatory_hashes for arm in expectation.arms)


def test_stage1_manifest_round_trip_supports_real_runner_host_check(
    tmp_path: Path,
) -> None:
    screen = load_screen_module()
    output_root = tmp_path / "stage1-block"
    specs = screen.build_screen_commands(
        python=Path(sys.executable), runner=_RUN_WAVE_PATH.resolve(),
        base_url="https://example--q38.modal.run/v1", output_root=output_root,
        seed=38101, runner_arm="stage1",
    )

    screen.write_manifest(output_root, specs)
    expectation = screen.load_block_expectation(output_root)
    assert tuple(expectation.arm_roots) == tuple(sorted(expectation.arm_roots))

    screen.preflight_host(specs[0])


@pytest.mark.parametrize("runner_arm", ["", "candidate", "STAGE1", "stage1 "])
def test_screen_rejects_unknown_runner_arm_before_manifest(
    tmp_path: Path, runner_arm: str,
) -> None:
    screen = load_screen_module()
    with pytest.raises(ValueError, match="runner_arm"):
        screen.build_screen_commands(
            python=Path("python3"), runner=Path("offkaggle/run_wave.py"),
            base_url="https://example--q38.modal.run/v1", output_root=tmp_path,
            seed=38101, runner_arm=runner_arm,
        )
    assert list(tmp_path.iterdir()) == []


def test_screen_rejects_secret_bearing_endpoint_before_manifest(tmp_path: Path) -> None:
    screen = load_screen_module()

    with pytest.raises(ValueError, match="credentials"):
        screen.build_screen_commands(
            python=Path("python3"),
            runner=Path("offkaggle/run_wave.py"),
            base_url="https://user:password@example.invalid/v1",
            output_root=tmp_path,
            seed=38101,
        )


def test_block_expectation_pins_full_environment_and_code_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    screen = load_screen_module()
    specs = screen.build_screen_commands(
        python=Path("python3"),
        runner=Path("offkaggle/run_wave.py"),
        base_url="https://example--q38.modal.run/v1",
        output_root=tmp_path,
        seed=38101,
    )
    full_ids = (
        "ar25-0c556536", "cd82-fb555c5d", "sc25-635fd71a", "vc33-5430563c",
        "ft09-0d8bbf25", "dc22-fdcac232", "tr87-cd924810",
    )
    code_hashes = {
        name: str(index) * 64
        for index, name in enumerate(
            ("source", "evaluator", "driver", "notebook", "bundle", "harness_pickle",
             "replay_code", "runner", "serving", "tool_agent", "request_builder",
             "vision_encoder", "toolkit_checkout"),
            start=1,
        )
    }
    monkeypatch.setattr(screen, "screen_environment_identity", lambda: {
        "full_game_ids": full_ids,
        "environment_manifest_sha256": "e" * 64,
        "toolkit_revision": "f12822c4d550121c35a275008d964afbbed47d2f",
    })
    monkeypatch.setattr(screen, "identity_code_hashes", lambda runner: code_hashes)

    expectation = screen.build_block_expectation(
        specs, block_id="block-effective", created_utc="2026-08-16T12:00:00Z"
    )
    control = expectation.arms[0]

    assert control.source_ids == full_ids
    assert control.clone_map == tuple(
        (f"k{index:03d}", source_id) for index, source_id in enumerate(full_ids)
    )
    assert control.geometry == {
        "clones": 7, "concurrency": 7, "per_game_s": 3600,
        "games": list(screen.FOCUS_GAMES),
    }
    assert control.config == run_wave.registered_identity_config(
        temperature=0.6, seed=38101, upscale=4, per_game_s=3600, concurrency=7
    )
    assert control.mandatory_hashes == {
        **code_hashes,
        "environment_manifest_sha256": "e" * 64,
        "toolkit_revision_sha256": "fb37dfdea599ffa285cb11f485bffb946a081e0c153e1e729ca317e851c1fe1d",
    }


def test_runner_loads_ids_and_contract_hash_from_external_manifest(tmp_path: Path) -> None:
    screen = load_screen_module()
    arm_root = tmp_path / "block" / "control"
    arm_root.mkdir(parents=True)
    arm = screen.ArmExpectation(
        experimental_arm="control",
        runner_arm="shipped",
        block_id="block-effective",
        run_id="run-control-unique",
        source_ids=("ar25-0c556536",),
        environment_ids=("ar25-0c556536",),
        clone_map=(("k000", "ar25-0c556536"),),
        geometry={"clones": 1, "concurrency": 1, "per_game_s": 60},
        model=screen.QWEN38_MODEL,
        config={"seed": 38101},
        mandatory_hashes={"driver": "d" * 64},
        arm_root=arm_root,
        result_root=arm_root,
        endpoint="https://example.invalid/v1",
        endpoint_fingerprint=screen.canonical_endpoint_fingerprint(
            "https://example.invalid/v1"),
        endpoint_policy="shared_allowed",
        run_start_utc="2026-08-16T12:00:00Z",
        run_end_utc="2026-08-16T13:00:00Z",
    )
    block = screen.BlockExpectation(
        block_id="block-effective",
        purpose="queue_stress",
        created_utc="2026-08-16T11:59:00Z",
        block_root=tmp_path / "block",
        arm_roots={"control": arm_root},
        environment_ids=("ar25-0c556536",),
        arms=(arm,),
    )
    manifest = tmp_path / "block/screen_manifest.json"
    manifest.write_text(
        json.dumps({
            "schema_version": 2,
            "block_contract_schema_version": 1,
            "block_contract_sha256": screen.canonical_block_contract_sha256(block),
            "contract": screen.expectation_to_dict(block),
        }), encoding="utf-8"
    )

    observed = run_wave.load_arm_provenance(manifest, "control")

    assert observed == {
        "schema_version": 2,
        "block_id": "block-effective",
        "block_contract_sha256": screen.canonical_block_contract_sha256(block),
        "run_id": "run-control-unique",
        "experimental_arm": "control",
        "runner_arm": "shipped",
        "contract_sha256": screen.canonical_contract_sha256(arm),
        "arm_root": str(arm_root),
        "source_ids": ["ar25-0c556536"],
        "environment_ids": ["ar25-0c556536"],
        "clone_map": [["k000", "ar25-0c556536"]],
        "expected_model": screen.QWEN38_MODEL,
        "expected_config": {"seed": 38101},
        "expected_hashes": {"driver": "d" * 64},
        "endpoint_fingerprint": screen.canonical_endpoint_fingerprint(
            "https://example.invalid/v1"),
    }


def test_request_recorder_observes_real_post_without_serializing_secrets() -> None:
    driver = load_pc_driver_module()
    calls = []

    class Response:
        def json(self):
            return {"usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}

    def real_post(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    effective_module = SimpleNamespace(requests=SimpleNamespace(post=real_post))
    sink = {"sample": None}
    driver._pc_install_request_recorder(effective_module, sink)

    response = effective_module.requests.post(
        "https://secret.example/v1/chat/completions",
        headers={"Authorization": "Bearer hidden", "Content-Type": "application/json",
                 "X-PRIVATE-PROMPT": "private header"},
        json={
            "model": "effective-model",
            "messages": [{"role": "user", "content": "private prompt"}],
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 38101,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": True},
        },
        timeout=900,
    )

    assert isinstance(response, Response)
    assert len(calls) == 1
    assert sink["sample"]["payload"]["seed"] == 38101
    assert sink["sample"]["tokens"]["input"] == 9
    serialized = json.dumps(sink)
    assert "hidden" not in serialized
    assert "password" not in serialized
    assert "private prompt" not in serialized
    assert "token=nope" not in serialized
    assert "X-PRIVATE-PROMPT" not in serialized


def test_request_recorder_rebinds_sink_for_sequential_arms() -> None:
    driver = load_pc_driver_module()

    class Response:
        def json(self):
            return {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    module = SimpleNamespace(requests=SimpleNamespace(post=lambda url, **kwargs: Response()))
    first = {"sample": None}
    second = {"sample": None}
    driver._pc_install_request_recorder(module, first)
    module.requests.post(
        "https://example.test/v1/chat/completions", headers={"Content-Type": "application/json"},
        json={"seed": 1, "messages": []},
    )
    driver._pc_install_request_recorder(module, second)
    module.requests.post(
        "https://example.test/v1/chat/completions", headers={"Content-Type": "application/json"},
        json={"seed": 2, "messages": []},
    )

    assert first["sample"]["payload"]["seed"] == 1
    assert second["sample"]["payload"]["seed"] == 2


def test_request_recorder_restorers_restore_prior_sink_and_wrapper() -> None:
    driver = load_pc_driver_module()

    class Response:
        def json(self):
            return {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    original = lambda url, **kwargs: Response()
    module = SimpleNamespace(requests=SimpleNamespace(post=original))
    first, second = {"sample": None}, {"sample": None}
    restore_first = driver._pc_install_request_recorder(module, first)
    wrapper = module.requests.post
    restore_second = driver._pc_install_request_recorder(module, second)
    restore_second()
    module.requests.post("https://example.test/v1/chat/completions", json={"seed": 1})
    assert first["sample"]["payload"]["seed"] == 1
    assert second["sample"] is None
    assert module.requests.post is wrapper
    restore_first()
    assert module.requests.post is original


@pytest.mark.parametrize("url", [
    "https://user:secret@example.test/v1/chat/completions",
    "https://example.test/v1/chat/completions?token=secret",
    "https://example.test/v1/chat/completions#secret",
    "https://example.test/v1/models",
])
def test_request_evidence_rejects_unsafe_or_unexpected_effective_url(url: str) -> None:
    driver = load_pc_driver_module()

    with pytest.raises(ValueError):
        driver._pc_sanitize_request_sample(url, {}, {}, {})


def test_request_recorder_rejects_unsafe_url_before_wrapped_http_call() -> None:
    driver = load_pc_driver_module()
    called = {"http": False}
    module = SimpleNamespace(requests=SimpleNamespace(post=lambda *a, **k: called.__setitem__("http", True)))
    driver._pc_install_request_recorder(module, {"sample": None})
    with pytest.raises(ValueError):
        module.requests.post("https://user:secret@example.test/v1/chat/completions")
    assert called["http"] is False


@pytest.mark.parametrize("mutation", ["source", "schema"])
def test_request_recorder_revalidates_stage1_installation_before_every_send(
    mutation: str,
) -> None:
    driver = load_pc_driver_module()
    called = {"http": 0}
    schema = [{"type": "function", "function": {"name": "python"}}]
    marker = {
        "schema_version": 1,
        "source_sha256": "a" * 64,
        "tool_schema": schema,
        "patch_order": ["duck_patches", "behavior_probe", "stage1", "pc_driver"],
        "transfer_explorer_allowed": False,
        "plan_queue_direct_actions_allowed": False,
        "plan_queue_wrapper_observed": True,
    }

    def real_post(*args, **kwargs):
        called["http"] += 1
        return SimpleNamespace(json=lambda: {"usage": {}})

    module = SimpleNamespace(
        requests=SimpleNamespace(post=real_post),
        _QWEN38_STAGE1_INSTALLATION=marker,
    )
    expected = {
        "stage1_enabled": True,
        "stage1_schema_version": 1,
        "stage1_source_sha256": "a" * 64,
        "tool_schema_sha256": driver._pc_tool_schema_sha256(schema),
    }
    driver._pc_install_request_recorder(module, {"sample": None, "expected": expected})
    if mutation == "source":
        marker["source_sha256"] = "b" * 64
    else:
        marker["tool_schema"] = []

    with pytest.raises(RuntimeError, match="stage1_"):
        module.requests.post("https://example.test/v1/chat/completions", json={})
    assert called["http"] == 0


@pytest.mark.parametrize("mutation", [
    "model", "seed", "temperature", "top_p", "stream", "tool_choice", "stop",
    "model_subclass", "seed_float", "temperature_subclass", "top_p_subclass",
    "top_k_float", "stream_int_zero", "thinking_int", "tool_choice_subclass",
    "timeout_int", "content_type_subclass", "authorization_subclass",
    "payload_key_subclass", "url_subclass",
    "remove_system", "system_prompt", "tool_description", "tool_schema",
    "image_count", "unknown_payload_key", "unknown_chat_template_key",
    "assistant_tool_calls_mapping", "tool_call_function_extra",
    "assistant_reasoning_object", "tool_call_id_type", "image_first",
    "user_before_tool", "tool_results_out_of_order", "consecutive_user",
])
def test_request_recorder_validates_every_request_before_send_and_hashes_log(
    tmp_path: Path, mutation: str,
) -> None:
    driver = load_pc_driver_module()
    sent = []

    class Response:
        def json(self):
            return {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    def real_post(url, **kwargs):
        sent.append(kwargs["json"]["model"])
        return Response()

    module = SimpleNamespace(requests=SimpleNamespace(post=real_post))
    log_path = tmp_path / "request-attestation.jsonl"
    sink = {
        "sample": None,
        "log_path": log_path,
        "expected": {
            "request_schema_version": 1,
            "endpoint": driver._pc_sanitized_endpoint(
                "https://example.test/v1/chat/completions"),
            "model": "effective-model", "temperature": 0.6, "top_p": 0.95,
            "top_k": 20, "seed": 38101, "max_tokens": None,
                "thinking": True, "request_timeout_s": 900.0, "stream": False,
                "tool_choice": "auto", "stop_tokens": [],
                "system_prompt_sha256": hashlib.sha256(
                    b"immutable system prompt").hexdigest(),
                "message_schema_version": 1, "image_schema_version": 1,
                "image_count": 1, "tool_names": ["python"],
                "payload_keys": [
                    "chat_template_kwargs", "max_tokens", "messages", "model", "seed",
                    "stream", "temperature", "tool_choice", "tools", "top_k", "top_p",
                ],
                "tool_schema_sha256": "2fd93c88e6d80b641ea7f01ae67688b95449a8b03b1cae26d1317c18d52f448a",
        },
    }
    png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    driver._pc_install_request_recorder(module, sink)
    base_payload = {
        "model": "effective-model",
        "messages": [
            {"role": "system", "content": "immutable system prompt"},
            {"role": "user", "content": [
                {"type": "text", "text": "private"},
                {"type": "image_url", "image_url": {"url": png}},
            ]},
        ],
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 38101,
        "max_tokens": None, "stream": False,
        "chat_template_kwargs": {"enable_thinking": True},
        "tools": [{"type": "function", "function": {
            "name": "python", "description": "exact model-visible tool",
            "parameters": {
                "type": "object",
                "properties": {"code": {
                    "type": "string", "description": "exact code description",
                }},
                "required": ["code"],
            },
        }}],
        "tool_choice": "auto",
    }
    module.requests.post(
        "https://example.test/v1/chat/completions",
        headers={"Authorization": "Bearer hidden", "Content-Type": "application/json"},
        json=base_payload, timeout=900.0,
    )
    wrong = copy.deepcopy(base_payload)
    if mutation == "model":
        wrong["model"] = "wrong-model"
    elif mutation == "model_subclass":
        wrong["model"] = type("StringSubclass", (str,), {})("effective-model")
    elif mutation == "seed":
        wrong["seed"] = 99
    elif mutation == "seed_float":
        wrong["seed"] = 38101.0
    elif mutation == "temperature":
        wrong["temperature"] = 1.0
    elif mutation == "temperature_subclass":
        wrong["temperature"] = type("FloatSubclass", (float,), {})(0.6)
    elif mutation == "top_p":
        wrong["top_p"] = 0.5
    elif mutation == "top_p_subclass":
        wrong["top_p"] = type("FloatSubclass", (float,), {})(0.95)
    elif mutation == "top_k_float":
        wrong["top_k"] = 20.0
    elif mutation == "stream":
        wrong["stream"] = True
    elif mutation == "stream_int_zero":
        wrong["stream"] = 0
    elif mutation == "thinking_int":
        wrong["chat_template_kwargs"]["enable_thinking"] = 1
    elif mutation == "tool_choice":
        wrong["tool_choice"] = "none"
    elif mutation == "tool_choice_subclass":
        wrong["tool_choice"] = type("StringSubclass", (str,), {})("auto")
    elif mutation == "timeout_int":
        pass
    elif mutation == "payload_key_subclass":
        key = type("StringSubclass", (str,), {})("model")
        wrong[key] = wrong.pop("model")
    elif mutation in {"content_type_subclass", "authorization_subclass", "url_subclass"}:
        pass
    elif mutation == "stop":
        wrong["stop"] = ["later-drift"]
    elif mutation == "remove_system":
        wrong["messages"] = wrong["messages"][1:]
    elif mutation == "system_prompt":
        wrong["messages"][0]["content"] = "changed system prompt"
    elif mutation == "tool_description":
        wrong["tools"][0]["function"]["description"] = "changed description"
    elif mutation == "tool_schema":
        wrong["tools"][0]["function"]["parameters"]["required"] = []
    elif mutation == "image_count":
        wrong["messages"][1]["content"] = wrong["messages"][1]["content"][:1]
    elif mutation == "unknown_chat_template_key":
        wrong["chat_template_kwargs"]["unexpected_control"] = True
    elif mutation in {
        "assistant_tool_calls_mapping", "tool_call_function_extra",
        "assistant_reasoning_object", "tool_call_id_type", "user_before_tool",
    }:
        tool_call = {
            "id": "call-1", "type": "function",
            "function": {"name": "python", "arguments": '{"code":"pass"}'},
        }
        assistant = {
            "role": "assistant", "content": None,
            "reasoning": "compact reasoning", "tool_calls": [tool_call],
        }
        tool = {"role": "tool", "tool_call_id": "call-1", "content": "result"}
        wrong["messages"].extend([assistant, tool])
        if mutation == "assistant_tool_calls_mapping":
            assistant["tool_calls"] = {"call-1": tool_call}
        elif mutation == "tool_call_function_extra":
            tool_call["function"]["unexpected_control"] = True
        elif mutation == "assistant_reasoning_object":
            assistant["reasoning"] = {"private": "object"}
        elif mutation == "user_before_tool":
            wrong["messages"].insert(-1, {"role": "user", "content": "interleaved"})
        else:
            tool["tool_call_id"] = 7
    elif mutation == "image_first":
        wrong["messages"][1]["content"].reverse()
    elif mutation == "tool_results_out_of_order":
        tool_calls = [{
            "id": call_id, "type": "function",
            "function": {"name": "python", "arguments": '{"code":"pass"}'},
        } for call_id in ("call-1", "call-2")]
        wrong["messages"].extend([
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {"role": "tool", "tool_call_id": "call-2", "content": "second"},
            {"role": "tool", "tool_call_id": "call-1", "content": "first"},
        ])
    elif mutation == "consecutive_user":
        wrong["messages"].append({"role": "user", "content": "interleaved"})
    else:
        wrong["unexpected_control"] = True
    wrong_headers = {
        "Authorization": "Bearer hidden", "Content-Type": "application/json",
    }
    if mutation == "content_type_subclass":
        wrong_headers["Content-Type"] = type("StringSubclass", (str,), {})(
            "application/json")
    elif mutation == "authorization_subclass":
        wrong_headers["Authorization"] = type("StringSubclass", (str,), {})(
            "Bearer hidden")
    with pytest.raises(RuntimeError, match="immutable request contract"):
        module.requests.post(
            (type("StringSubclass", (str,), {})(
                "https://example.test/v1/chat/completions")
             if mutation == "url_subclass"
             else "https://example.test/v1/chat/completions"),
            headers=wrong_headers,
            json=wrong, timeout=(900 if mutation == "timeout_int" else 900.0),
        )

    assert sent == ["effective-model"]
    assert sink["count"] == 1
    assert len(sink["rolling_sha256"]) == 64
    assert len(sink["log_sha256"]) == 64
    assert hashlib.sha256(log_path.read_bytes()).hexdigest() == sink["log_sha256"]
    serialized = log_path.read_text(encoding="utf-8")
    assert "hidden" not in serialized
    assert "private" not in serialized


def test_nested_message_evidence_accepts_exact_tool_history_without_content() -> None:
    driver = load_pc_driver_module()
    png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    contract = driver._pc_message_contract([
        {"role": "system", "content": "system secret"},
        {"role": "user", "content": [
            {"type": "text", "text": "user secret"},
            {"type": "image_url", "image_url": {"url": png}},
        ]},
        {
            "role": "assistant", "content": None, "reasoning": "reasoning secret",
            "tool_calls": [{
                "id": "call-secret", "type": "function",
                "function": {"name": "python", "arguments": '{"code":"secret"}'},
            }],
        },
        {"role": "tool", "tool_call_id": "call-secret", "content": "tool secret"},
    ])

    assert contract["message_roles"] == ["system", "user", "assistant", "tool"]
    assert contract["content_kinds"] == ["text", "text+image_url", "none", "text"]
    schema = contract["nested_schema"]
    assert contract["nested_schema_sha256"] == hashlib.sha256(json.dumps(
        schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")).hexdigest()
    serialized = json.dumps(contract, sort_keys=True)
    for secret in ("system secret", "user secret", "reasoning secret", "call-secret",
                   "tool secret", "secret"):
        assert secret not in serialized


def test_nested_message_contract_accepts_followup_only_at_completed_boundaries() -> None:
    driver = load_pc_driver_module()
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "completed"},
        {"role": "user", "content": "follow-up"},
        {"role": "assistant", "tool_calls": [{
            "id": "call-1", "type": "function",
            "function": {"name": "python", "arguments": '{"code":"pass"}'},
        }]},
        {"role": "tool", "tool_call_id": "call-1", "content": "result"},
        {"role": "user", "content": "next turn"},
    ]

    contract = driver._pc_message_contract(messages)

    assert contract["message_roles"] == [message["role"] for message in messages]


def test_nested_message_contract_scopes_raw_tool_ids_to_each_completed_sequence() -> None:
    driver = load_pc_driver_module()
    tool_call = {
        "id": "provider-local-id", "type": "function",
        "function": {"name": "python", "arguments": '{"code":"pass"}'},
    }
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "tool_calls": [copy.deepcopy(tool_call)]},
        {"role": "tool", "tool_call_id": "provider-local-id", "content": "first"},
        {"role": "assistant", "tool_calls": [copy.deepcopy(tool_call)]},
        {"role": "tool", "tool_call_id": "provider-local-id", "content": "second"},
    ]

    contract = driver._pc_message_contract(messages)

    assert [contract["nested_schema"][index]["tool_call_id"] for index in (3, 5)] == [
        "call_0", "call_1",
    ]


def test_driver_and_final_validator_share_canonical_v1_conversation_evidence() -> None:
    driver = load_pc_driver_module()
    result_contract = load_result_contract_module()
    png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    evidence = driver._pc_message_contract([
        {"role": "system", "content": "system secret"},
        {"role": "user", "content": [
            {"type": "text", "text": "user secret"},
            {"type": "image_url", "image_url": {"url": png}},
        ]},
        {"role": "assistant", "tool_calls": [{
            "id": "provider-secret", "type": "function",
            "function": {"name": "python", "arguments": '{"code":"secret"}'},
        }]},
        {"role": "tool", "tool_call_id": "provider-secret", "content": "tool secret"},
    ])
    payload = {
        "message_nested_schema": evidence["nested_schema"],
        "message_nested_schema_sha256": evidence["nested_schema_sha256"],
        "message_roles": evidence["message_roles"],
        "message_content_kinds": evidence["content_kinds"],
    }

    violations = result_contract._message_schema_evidence_violations(
        payload, "request", expected_image_count=1)

    assert violations == []


@pytest.mark.parametrize("mutation", ["mutate", "delete", "replace_same_bytes"])
def test_request_evidence_log_mutation_or_deletion_invalidates_result(
    tmp_path: Path, mutation: str,
) -> None:
    screen = load_screen_module()
    expectation, paths = _contracted_block(screen, tmp_path)
    arm = expectation.arms[0]
    result = json.loads(paths[arm.experimental_arm].read_text(encoding="utf-8"))
    evidence = result["identity"]["requests"]
    log_path = Path(evidence["log_path"])

    original = log_path.read_bytes()
    if mutation == "mutate":
        log_path.write_bytes(original + b"{}\n")
    elif mutation == "delete":
        log_path.unlink()
    else:
        replacement = log_path.with_suffix(".replacement")
        replacement.write_bytes(original)
        replacement.replace(log_path)
    violations = screen.validate_block_results(expectation, {
        name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()
    }, paths)
    assert any("request" in item and (
        "missing" in item or "digest" in item or "inode" in item or "identity" in item
    ) for item in violations), violations


def test_request_recorder_serializes_concurrent_append_only_records(tmp_path: Path) -> None:
    driver = load_pc_driver_module()

    class Response:
        def json(self):
            return {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    module = SimpleNamespace(requests=SimpleNamespace(post=lambda *args, **kwargs: Response()))
    url = "https://example.test/v1/chat/completions"
    log_path = tmp_path / "requests.jsonl"
    sink = {
        "sample": None, "log_path": log_path,
        "expected": {
            "request_schema_version": 1,
            "endpoint": driver._pc_sanitized_endpoint(url),
            "model": "effective-model", "temperature": 0.6, "top_p": 0.95,
            "top_k": 20, "seed": 38101, "max_tokens": None,
            "thinking": True, "request_timeout_s": 900.0,
            "stream": False, "tool_choice": "auto", "stop_tokens": [],
            "system_prompt_sha256": hashlib.sha256(b"system prompt").hexdigest(),
            "message_schema_version": 1, "image_schema_version": 1,
            "image_count": 0,
            "payload_keys": [
                "chat_template_kwargs", "max_tokens", "messages", "model", "seed",
                "stream", "temperature", "tool_choice", "tools", "top_k", "top_p",
            ],
            "tool_names": ["python"],
            "tool_schema_sha256": "c1bbbd0ddb9727a8feb07e375ff4a7397c771fa581ce5de5e3e0590e89215244",
        },
    }
    driver._pc_install_request_recorder(module, sink)
    payload = {
        "model": "effective-model", "messages": [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "private"},
        ],
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 38101,
        "max_tokens": None, "stream": False,
        "chat_template_kwargs": {"enable_thinking": True},
        "tools": [{"type": "function", "function": {"name": "python"}}],
        "tool_choice": "auto",
    }

    def send(_index: int) -> None:
        module.requests.post(
            url, headers={"Authorization": "Bearer hidden", "Content-Type": "application/json"},
            json=payload, timeout=900.0,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(send, range(32)))

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [record["sequence"] for record in records] == list(range(32))
    assert sink["count"] == 32
    assert hashlib.sha256(log_path.read_bytes()).hexdigest() == sink["rolling_sha256"]


def test_cli_endpoint_validation_accepts_canonical_alias() -> None:
    expected = run_wave.endpoint_fingerprint("https://example.test/v1")
    assert run_wave.validate_cli_endpoint("HTTPS://EXAMPLE.TEST:443/v1//", expected) == (
        "HTTPS://EXAMPLE.TEST:443/v1//")


def test_serving_probe_rejects_unsafe_effective_url_before_network(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = load_pc_driver_module()
    called = {"network": False}
    monkeypatch.setenv("LOCAL_ANALYZER_BASE_URL", "https://user:secret@example.test/v1")
    monkeypatch.setattr(
        driver._pc_urlreq, "urlopen",
        lambda *args, **kwargs: called.__setitem__("network", True),
    )

    with pytest.raises(ValueError):
        driver._pc_serving_probe()

    assert called["network"] is False


def test_pc_main_failure_artifact_uses_fixed_schema_without_exception_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = load_pc_driver_module()
    tmp_path.mkdir(exist_ok=True)
    monkeypatch.setattr(
        driver, "_pc_verify_arm_env",
        lambda *args: (_ for _ in ()).throw(RuntimeError(
            "secret prompt Authorization: Bearer token https://user:pass@example.test")),
    )

    result = asyncio.run(driver.pc_main(
        bm=SimpleNamespace(solver=SimpleNamespace()), target=None, working_dir=tmp_path,
        arm="shipped", arm_env={}, hypothesis="test", geometry={},
        source_base_sha256="a", patch_sha256="b", dry_run=True,
    ))

    assert result["error"] == {
        "code": "pc_stage_failed", "stage": "verify_arm_env",
        "exception_class": "RuntimeError",
    }
    serialized = (tmp_path / "patch_closure_result.json").read_text(encoding="utf-8")
    for secret in ("secret prompt", "Bearer token", "user:pass"):
        assert secret not in serialized


def test_pc_main_restores_request_wrapper_on_base_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = load_pc_driver_module()
    original = lambda *args, **kwargs: None
    tool_agent = types.ModuleType("inference.agent.tool_agent")
    tool_agent.requests = SimpleNamespace(post=original)
    vision = types.ModuleType("inference.agent.vision_context")
    package = types.ModuleType("inference.agent")
    package.tool_agent, package.vision_context = tool_agent, vision
    monkeypatch.setitem(sys.modules, "inference.agent", package)
    monkeypatch.setitem(sys.modules, "inference.agent.tool_agent", tool_agent)
    monkeypatch.setitem(sys.modules, "inference.agent.vision_context", vision)
    monkeypatch.setattr(driver, "_pc_verify_arm_env", lambda *args: {})
    monkeypatch.setattr(driver, "_pc_patch_proof", lambda: {"complete": True})
    monkeypatch.setattr(driver, "_pc_animation_probe", lambda *args: {"present": False})
    monkeypatch.setattr(
        driver, "_pc_serving_probe",
        lambda: (_ for _ in ()).throw(KeyboardInterrupt("stop")),
    )

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(driver.pc_main(
            bm=SimpleNamespace(solver=SimpleNamespace()), target=None,
            working_dir=tmp_path, arm="shipped", arm_env={}, hypothesis="test",
            geometry={}, source_base_sha256="a", patch_sha256="b", dry_run=True,
        ))

    assert tool_agent.requests.post is original


def test_post_check_identity_drift_is_rejected() -> None:
    driver = load_pc_driver_module()

    with pytest.raises(RuntimeError, match="post-run"):
        driver._pc_verified_attestation(
            lambda: {"driver": "changed"}, {"driver": "expected"}, "post-run")


def test_identity_hash_rejects_symlink_ancestor(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (real / "loaded.py").write_text("VALUE = 1\n", encoding="utf-8")
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        run_wave._sha256_content(alias / "loaded.py")


def test_identity_allowlist_covers_every_directly_loaded_setup_input() -> None:
    paths = run_wave.identity_code_paths(run_wave.Path(run_wave.__file__))

    assert {
        "build_shipped_screen", "dry_run", "behav_probe", "deploy_target_pickle",
        "patch_closure_config", "shipped_screen_config", "duck_patches",
    }.issubset(paths)


def test_verified_execution_bytes_are_used_despite_mutate_and_restore(
    tmp_path: Path
) -> None:
    source = tmp_path / "executed.py"
    source.write_text("VALUE = 'verified'\n", encoding="utf-8")
    snapshot = run_wave.verified_execution_inputs({"executed": source})
    source.write_text("VALUE = 'mutated'\n", encoding="utf-8")
    module = run_wave.module_from_verified_bytes(
        "bound_execution_test", source, snapshot["executed"])
    source.write_text("VALUE = 'verified'\n", encoding="utf-8")

    assert module.VALUE == "verified"


def test_transitive_import_uses_verified_snapshot_after_live_mutate_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    package = source / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .helper import VALUE\n", encoding="utf-8")
    helper = package / "helper.py"
    helper.write_text("VALUE = 'verified'\n", encoding="utf-8")
    captured = run_wave.capture_verified_source_graph({"project": source})
    snapshot = tmp_path / "snapshot"
    run_wave.materialize_verified_source_graph(snapshot, captured)
    helper.write_text("VALUE = 'mutated'\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(snapshot / "project"))
    sys.modules.pop("pkg", None); sys.modules.pop("pkg.helper", None)
    import pkg
    helper.write_text("VALUE = 'verified'\n", encoding="utf-8")
    assert pkg.VALUE == "verified"
    assert Path(pkg.__file__).is_relative_to(snapshot)


def _snapshot_layout(tmp_path: Path) -> Path:
    snapshot = tmp_path / "snapshot"
    for label in ("ab", "rig", "toolkit", "inference", "taaf"):
        (snapshot / label).mkdir(parents=True)
    return snapshot


def test_install_paths_removes_relative_dot_and_symlink_live_root_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = tmp_path / "live"
    live.mkdir()
    alias = tmp_path / "live-alias"
    alias.symlink_to(live, target_is_directory=True)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    snapshot = _snapshot_layout(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_wave, "verified_source_roots", lambda: {"live": live})
    monkeypatch.setattr(
        sys, "path", ["", "live", "./live", str(alias), str(unrelated)]
    )

    run_wave._install_paths(snapshot)

    assert "" in sys.path
    assert str(unrelated) in sys.path
    assert all(
        not entry or Path(entry).resolve(strict=False) != live.resolve(strict=False)
        for entry in sys.path
    )


def test_install_paths_evicts_preloaded_live_package_and_submodule_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = tmp_path / "live"
    package = live / "fidelity_live_package"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from . import child\n", encoding="utf-8")
    (package / "child.py").write_text("VALUE = 'live'\n", encoding="utf-8")
    live_namespace = live / "fidelity_live_namespace"
    live_namespace.mkdir()
    snapshot = _snapshot_layout(tmp_path)
    unrelated_file = tmp_path / "unrelated.py"
    unrelated_file.write_text("VALUE = 'keep'\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend("live")
    imported = importlib.import_module("fidelity_live_package.child")
    imported_package = sys.modules["fidelity_live_package"]
    unrelated = types.ModuleType("fidelity_unrelated_module")
    unrelated.__file__ = str(unrelated_file)
    no_origin = types.ModuleType("fidelity_no_origin_module")
    namespace = types.ModuleType("fidelity_live_namespace")
    namespace.__file__ = None
    namespace.__path__ = [str(live_namespace)]
    monkeypatch.setitem(sys.modules, unrelated.__name__, unrelated)
    monkeypatch.setitem(sys.modules, no_origin.__name__, no_origin)
    monkeypatch.setitem(sys.modules, namespace.__name__, namespace)
    monkeypatch.setattr(run_wave, "verified_source_roots", lambda: {"live": live})

    run_wave._install_paths(snapshot)

    assert imported.VALUE == "live"
    assert not hasattr(imported_package, "child")
    assert "fidelity_live_package" not in sys.modules
    assert "fidelity_live_package.child" not in sys.modules
    assert "fidelity_live_namespace" not in sys.modules
    assert sys.modules[unrelated.__name__] is unrelated
    assert sys.modules[no_origin.__name__] is no_origin


def test_preloaded_live_pickle_global_resolves_to_snapshot_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = tmp_path / "live"
    live_package = live / "fidelity_pickle_package"
    live_package.mkdir(parents=True)
    (live_package / "__init__.py").write_text("", encoding="utf-8")
    (live_package / "payload.py").write_text(
        "class Payload:\n"
        "    def behavior(self):\n"
        "        return 'live'\n",
        encoding="utf-8",
    )
    snapshot = _snapshot_layout(tmp_path)
    snapshot_package = snapshot / "inference" / "fidelity_pickle_package"
    snapshot_package.mkdir()
    (snapshot_package / "__init__.py").write_text("", encoding="utf-8")
    (snapshot_package / "payload.py").write_text(
        "class Payload:\n"
        "    def behavior(self):\n"
        "        return 'snapshot'\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend("live")
    payload_module = importlib.import_module("fidelity_pickle_package.payload")
    serialized = pickle.dumps(payload_module.Payload())
    monkeypatch.setattr(run_wave, "verified_source_roots", lambda: {"live": live})

    run_wave._install_paths(snapshot)
    restored = pickle.loads(serialized)

    assert restored.behavior() == "snapshot"
    assert Path(sys.modules[restored.__class__.__module__].__file__).is_relative_to(snapshot)


def test_install_paths_rejects_relevant_preloaded_module_outside_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = tmp_path / "live"
    live.mkdir()
    snapshot = _snapshot_layout(tmp_path)
    snapshot_inference = snapshot / "inference" / "inference"
    snapshot_inference.mkdir()
    (snapshot_inference / "__init__.py").write_text("", encoding="utf-8")
    outside = tmp_path / "outside" / "inference" / "__init__.py"
    outside.parent.mkdir(parents=True)
    outside.write_text("", encoding="utf-8")
    rogue = types.ModuleType("inference")
    rogue.__file__ = str(outside)
    rogue.__path__ = [str(outside.parent)]
    monkeypatch.setitem(sys.modules, "inference", rogue)
    monkeypatch.setattr(run_wave, "verified_source_roots", lambda: {"live": live})

    with pytest.raises(RuntimeError, match="outside verified snapshot"):
        run_wave._install_paths(snapshot)


def test_runner_rejects_endpoint_drift_before_creating_output_or_installing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm_root = tmp_path / "arm"
    called = {"install": False}
    monkeypatch.setattr(run_wave, "SERVED_MODEL_NAME", run_wave.QWEN38_MODEL_NAME)
    monkeypatch.setattr(run_wave, "load_arm_provenance", lambda *args: {
        "runner_arm": "shipped", "expected_model": run_wave.QWEN38_MODEL_NAME,
        "arm_root": str(arm_root),
        "endpoint_fingerprint": run_wave.endpoint_fingerprint(
            "https://expected.example/v1"),
    })
    monkeypatch.setattr(
        run_wave, "_install_env",
        lambda *args: called.__setitem__("install", True),
    )

    with pytest.raises(SystemExit):
        run_wave.main([
            "--arm", "shipped", "--base-url", "https://different.example/v1",
            "--token", "test-token", "--out", str(arm_root),
            "--contract-manifest", str(tmp_path / "manifest.json"),
            "--experimental-arm", "control",
        ])

    assert called["install"] is False
    assert not arm_root.exists()


def test_zero_gpu_pc_main_json_is_ineligible_through_production_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real driver entry point, emitted JSON, and production reader."""
    screen = load_screen_module()
    driver = load_pc_driver_module()
    arm_root = tmp_path / "block" / "control"
    workdir = arm_root / "run"
    artifacts = arm_root / "artifacts"
    workdir.mkdir(parents=True)
    artifacts.mkdir()
    endpoint = "https://example.test/v1"
    model = screen.QWEN38_MODEL
    all_ids = tuple(f"g{i:02d}-hash" for i in range(24)) + ("ar25-0c556536",)
    hashes = {
        "driver": "a" * 64,
        "environment_manifest_sha256": "b" * 64,
        "toolkit_revision_sha256": hashlib.sha256(b"toolkit-rev").hexdigest(),
    }
    config = run_wave.registered_identity_config(
        temperature=0.6, seed=38101, upscale=4, per_game_s=60, concurrency=1)
    system_prompt = "test immutable system prompt"
    config["system_prompt_sha256"] = hashlib.sha256(system_prompt.encode()).hexdigest()
    arm = screen.ArmExpectation(
        experimental_arm="control", runner_arm="shipped", block_id="block-live",
        run_id="run-live", source_ids=("ar25-0c556536",), environment_ids=all_ids,
        clone_map=(("k000", "ar25-0c556536"),),
        geometry={"clones": 1, "concurrency": 1, "per_game_s": 60,
                  "games": ["ar25"]},
        model=model, config=config, mandatory_hashes=hashes,
        arm_root=arm_root, result_root=workdir, endpoint=endpoint,
        endpoint_fingerprint=screen.canonical_endpoint_fingerprint(endpoint),
        endpoint_policy="shared_allowed", run_start_utc="2020-01-01T00:00:00Z",
        run_end_utc="2099-01-01T00:00:00Z",
    )
    block = screen.BlockExpectation(
        block_id="block-live", purpose="queue_stress",
        created_utc="2020-01-01T00:00:00Z", block_root=arm_root.parent,
        arm_roots={"control": arm_root}, environment_ids=all_ids, arms=(arm,),
    )

    tool_agent = types.ModuleType("inference.agent.tool_agent")
    for key, value in {
        "_LOCAL_ANALYZER_TEMPERATURE": 0.6, "_LOCAL_ANALYZER_TOP_P": 0.95,
        "_LOCAL_ANALYZER_TOP_K": 20, "_LOCAL_ANALYZER_SEED": 38101,
        "_LOCAL_ANALYZER_CONTEXT_WINDOW": 32768, "_LOCAL_ANALYZER_MAX_OUTPUT": 0,
        "_LOCAL_ANALYZER_TOOL_STEPS": 0, "_LOCAL_ANALYZER_TOOL_TIMEOUT": 30,
        "_LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS": 1024,
        "_LOCAL_ANALYZER_YIELD_SECONDS": 60.0,
        "_LOCAL_ANALYZER_ENABLE_THINKING": True,
    }.items():
        setattr(tool_agent, key, value)
    tool_agent._build_system_prompt = lambda **kwargs: system_prompt
    tool_agent._PYTHON_TOOL_DESCRIPTION = "test exact python tool"
    config["tool_schema_sha256"] = driver._pc_expected_tool_schema_sha256(tool_agent)

    png_buffer = io.BytesIO()
    Image.new("RGB", (2, 3)).save(png_buffer, format="PNG")
    image_url = "data:image/png;base64," + base64.b64encode(png_buffer.getvalue()).decode()

    class AnalyzerResponse:
        def json(self):
            return {"usage": {"prompt_tokens": 10, "completion_tokens": 2,
                              "total_tokens": 12}}

    tool_agent.requests = SimpleNamespace(post=lambda url, **kwargs: AnalyzerResponse())
    tool_agent._resolve_request_log_path = lambda state: state.parent / "requests.jsonl"
    def fake_analyze(self):
        return _is_context_length_error, self._trim_messages_for_context  # noqa: F821
    tool_agent.ToolAgent = type("ToolAgent", (), {"analyze": fake_analyze})
    vision = types.ModuleType("inference.agent.vision_context")
    vision.current_grid_image_upscale = lambda: 4
    inference = types.ModuleType("inference")
    inference_agent = types.ModuleType("inference.agent")
    inference_agent.tool_agent = tool_agent
    inference_agent.vision_context = vision
    monkeypatch.setitem(sys.modules, "inference", inference)
    monkeypatch.setitem(sys.modules, "inference.agent", inference_agent)
    monkeypatch.setitem(sys.modules, "inference.agent.tool_agent", tool_agent)
    monkeypatch.setitem(sys.modules, "inference.agent.vision_context", vision)

    official = [SimpleNamespace(game_id=game_id) for game_id in all_ids]
    arc_agi = types.ModuleType("arc_agi")
    arc_agi.OperationMode = SimpleNamespace(OFFLINE="offline")
    arc_agi.Arcade = lambda **kwargs: SimpleNamespace(available_environments=official)
    monkeypatch.setitem(sys.modules, "arc_agi", arc_agi)

    game_run = SimpleNamespace(
        game_id="k000", actions_per_level=[3, 0], history=[1, 2, 3],
        levels_completed=1, number_of_levels=2, state="completed",
        final_wallclock_seconds=1.0,
    )
    state_path = artifacts / "state.json"
    state_path.write_text("{}", encoding="utf-8")
    session = SimpleNamespace(
        solver=None, state_path=state_path, transcript_path=artifacts / "transcript.txt",
        viewer_data_path=artifacts / "viewer.json",
        analyzer=SimpleNamespace(_model=SimpleNamespace(model_id=model)),
        game=SimpleNamespace(game_run=game_run),
    )
    for path in (session.transcript_path, session.viewer_data_path,
                 artifacts / "requests.jsonl"):
        path.write_text("", encoding="utf-8")

    solver = SimpleNamespace(
        job_dir=artifacts, analyzer_model=SimpleNamespace(model_id=model),
        analyzer_timeout=900.0, max_runtime_s_per_game=60.0,
        max_actions_per_game=None, concurrency=1,
    )
    session.solver = solver

    class FakeWave:
        job_dir = artifacts
        game_runs = [game_run]

        def __init__(self):
            self.solver = solver

        async def run(self, **kwargs):
            tool_agent.requests.post(
                endpoint + "/chat/completions",
                headers={"Authorization": "Bearer secret", "Content-Type": "application/json"},
                timeout=900.0,
                    json={
                        "model": model, "stream": False, "temperature": 0.6,
                        "top_p": 0.95, "top_k": 20, "seed": 38101,
                        "chat_template_kwargs": {"enable_thinking": True},
                        "tool_choice": "auto", "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": [
                                {"type": "text", "text": "PRIVATE PROMPT"},
                                {"type": "image_url", "image_url": {"url": image_url}},
                            ]},
                        ],
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "python",
                                "description": tool_agent._PYTHON_TOOL_DESCRIPTION,
                                "parameters": {
                                    "type": "object",
                                    "properties": {"code": {
                                        "type": "string",
                                        "description": (
                                            "Python code to run. The snippet is ephemeral and is not saved across tool calls."
                                        ),
                                    }},
                                "required": ["code"],
                            },
                        },
                    }],
                },
            )
            driver.PC_SESSIONS.append((driver._PC_RUN["token"], session))

    benchmark = types.ModuleType("taaf.benchmark")
    game_api = types.ModuleType("taaf.game_api")
    game_api.GameAPI = lambda **kwargs: SimpleNamespace(**kwargs)
    competition = types.ModuleType("taaf.competition_arcade")

    class FakeServer:
        exposed_game_ids = ("k000",)
        arcade_spec = "fake"
        _arcade = SimpleNamespace(available_environments=[SimpleNamespace(
            game_id="k000", private_tags=["taaf_source_game:ar25-0c556536"])])
        base_url = "http://local"
        _api = SimpleNamespace(on_scorecard_close=None)

        def start(self):
            return self

        def stop(self):
            return None

    competition.CompetitionArcadeServer = lambda **kwargs: FakeServer()
    taaf = types.ModuleType("taaf")
    taaf.benchmark = benchmark
    taaf.competition_arcade = competition
    taaf.game_api = game_api
    monkeypatch.setitem(sys.modules, "taaf", taaf)
    monkeypatch.setitem(sys.modules, "taaf.benchmark", benchmark)
    monkeypatch.setitem(sys.modules, "taaf.competition_arcade", competition)
    monkeypatch.setitem(sys.modules, "taaf.game_api", game_api)

    class ModelsResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"data": [{
                "id": model, "owned_by": "PRIVATE OWNER", "root": "SECRET ROOT",
            }]}).encode()

    monkeypatch.setenv("LOCAL_ANALYZER_BASE_URL", endpoint)
    monkeypatch.setenv("LOCAL_ANALYZER_MODEL_ID", model)
    monkeypatch.setenv("ARC_ENVIRONMENTS_DIR", str(tmp_path))
    monkeypatch.setattr(driver._pc_urlreq, "urlopen", lambda *args, **kwargs: ModelsResponse())
    monkeypatch.setattr(driver, "_pc_verify_arm_env", lambda *args: {})
    monkeypatch.setattr(driver, "_pc_patch_proof", lambda: {"complete": True})
    monkeypatch.setattr(driver, "_pc_animation_probe", lambda *args: {"present": False})
    monkeypatch.setattr(driver, "_pc_install_registry", lambda: True)
    monkeypatch.setattr(driver, "_pc_install_turn_counter", lambda: True)
    monkeypatch.setattr(driver, "_pc_install_animation_counter", lambda: True)
    monkeypatch.setattr(driver, "_pc_make_wave_benchmark", lambda *args: FakeWave())
    monkeypatch.setattr(driver, "pc_load_baselines", lambda root: {"ar25-0c556536": [1]})
    monkeypatch.setattr(driver, "pc_env_score", lambda *args: 12.5)
    monkeypatch.setattr(driver, "_pc_row_tokens", lambda run: {})
    monkeypatch.setattr(driver, "collect_patch_diagnostics", lambda *args, **kwargs: {
        "watchdog": {"stall_s_observed": [], "stall_kills": 0}, "graph": {},
    })
    driver.PC_SESSIONS[:] = []
    provenance = {
        "schema_version": 2, "block_id": arm.block_id, "run_id": arm.run_id,
        "block_contract_sha256": screen.canonical_block_contract_sha256(block),
        "experimental_arm": arm.experimental_arm, "runner_arm": arm.runner_arm,
        "contract_sha256": screen.canonical_contract_sha256(arm),
        "arm_root": str(arm_root), "expected_model": model,
        "expected_config": config, "expected_hashes": hashes,
        "actual_hashes": hashes,
        "endpoint_fingerprint": dict(arm.endpoint_fingerprint),
        "actual_environment": {
            "manifest_sha256": hashes["environment_manifest_sha256"],
            "toolkit_revision": "toolkit-rev", "full_game_ids": list(all_ids),
        },
    }
    (block.block_root / "screen_manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "block_contract_schema_version": 1,
        "block_contract_sha256": screen.canonical_block_contract_sha256(block),
        "contract": screen.expectation_to_dict(block),
    }), encoding="utf-8")

    result = asyncio.run(driver.pc_main(
        bm=SimpleNamespace(solver=solver), target=None, working_dir=workdir,
        arm="shipped", arm_env={}, hypothesis="test", geometry=dict(arm.geometry),
        source_base_sha256="source", patch_sha256="patch", provenance=provenance,
        identity_re_attest=lambda: hashes,
    ))
    artifact = workdir / "patch_closure_result.json"
    emitted = json.loads(artifact.read_text(encoding="utf-8"))
    summary = screen.summarize_block(block, {"control": artifact})

    assert result["stage"] == "done"
    assert emitted["identity"]["code"] == {
        phase: hashes for phase in ("pre_setup", "post_construction", "post_run")}
    assert emitted["identity"]["request_sample"]["payload"]["seed"] == 38101
    assert summary["status"] == "ineligible", summary
    serialized = json.dumps(emitted)
    for secret in ("PRIVATE PROMPT", "PRIVATE OWNER", "SECRET ROOT", "Bearer secret"):
        assert secret not in serialized


def test_qwen38_web_function_timeout_covers_long_analyzer_calls() -> None:
    serve = load_qwen38_serve_module()
    source = Path(serve.__file__).read_text(encoding="utf-8")
    decorator = source.split("    @app.function(\n", 1)[1].split(
        "    @modal.concurrent", 1
    )[0]

    assert serve.PROXY_UPSTREAM_TIMEOUT_S >= 900
    assert "timeout=PROXY_UPSTREAM_TIMEOUT_S" in decorator


def test_screen_builds_four_isolated_balanced_arms(tmp_path: Path) -> None:
    screen = load_screen_module()
    specs = screen.build_screen_commands(
        python=Path("python3"),
        runner=Path("offkaggle/run_wave.py"),
        base_url="https://example--q38.modal.run/v1",
        output_root=tmp_path,
        seed=38101,
        per_game_s=3600,
    )

    assert [spec.name for spec in specs] == [
        "control",
        "temp1",
        "vision8",
        "temp1_vision8",
    ]
    assert sum(spec.concurrency for spec in specs) == 28
    assert all(spec.clones == 7 for spec in specs)
    assert all(spec.games == screen.FOCUS_GAMES for spec in specs)
    assert len({spec.output_root for spec in specs}) == 4
    assert all(spec.env["ARC3_WAVE_SERVED_MODEL"] == screen.QWEN38_MODEL for spec in specs)
    assert [(spec.temperature, spec.upscale) for spec in specs] == [
        (0.6, 4),
        (1.0, 4),
        (0.6, 8),
        (1.0, 8),
    ]
    assert all("--skip-preflight" in spec.argv for spec in specs)


def test_host_preflight_uses_exact_runner_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    screen = load_screen_module()
    spec = screen.build_screen_commands(
        python=Path("/verified/venv/python"),
        runner=Path("offkaggle/run_wave.py"),
        base_url="https://example--q38.modal.run/v1",
        output_root=tmp_path,
        seed=38101,
    )[0]
    observed: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        observed["argv"] = argv
        observed["cwd"] = kwargs["cwd"]
        observed["env"] = kwargs["env"]
        return subprocess.CompletedProcess(argv, 0, stdout="host setup OK\n")

    monkeypatch.setattr(screen.subprocess, "run", fake_run)
    screen.preflight_host(spec)

    assert observed["argv"] == [*spec.argv, "--host-check"]
    assert observed["cwd"] == screen.REPO
    assert observed["env"]["ARC3_WAVE_SERVED_MODEL"] == screen.QWEN38_MODEL


def test_screen_budget_rejects_more_than_28_streams(tmp_path: Path) -> None:
    screen = load_screen_module()
    specs = screen.build_screen_commands(
        python=Path("python3"),
        runner=Path("offkaggle/run_wave.py"),
        base_url="https://example--q38.modal.run/v1",
        output_root=tmp_path,
        seed=38101,
        per_game_s=3600,
    )
    overloaded = [spec if i else spec.__class__(**{**spec.__dict__, "concurrency": 8})
                  for i, spec in enumerate(specs)]
    with pytest.raises(ValueError, match="aggregate concurrency"):
        screen.validate_screen_budget(overloaded)


def test_screen_budget_rejects_long_initial_box(tmp_path: Path) -> None:
    screen = load_screen_module()
    with pytest.raises(ValueError, match="3600"):
        screen.build_screen_commands(
            python=Path("python3"),
            runner=Path("offkaggle/run_wave.py"),
            base_url="https://example--q38.modal.run/v1",
            output_root=tmp_path,
            seed=38101,
            per_game_s=3601,
        )


def _fake_result(screen, scores: list[float], levels: list[int]) -> dict:
    rows = []
    by_source = {}
    for game, score, depth in zip(screen.FOCUS_GAMES, scores, levels, strict=True):
        rows.append(
            {
                "source_game": game,
                "score": score,
                "levels_completed": depth,
                "actions_total": 10,
                "analyzer_tokens": {"generated": 100},
            }
        )
        by_source[game] = {"levels": depth, "actions_total": 10}
    return {
        "stage": "done",
        "error": None,
        "rows": rows,
        "rows_by_source": by_source,
        "adoption": {"llm_turns": 14, "actions_total": 70},
    }


def test_summarize_block_requires_external_contract_and_explicit_paths() -> None:
    screen = load_screen_module()
    control = _fake_result(screen, [1, 2, 3, 4, 5, 6, 7], [0, 1, 1, 2, 0, 1, 0])
    better = _fake_result(screen, [2, 3, 4, 5, 6, 7, 8], [1, 1, 2, 2, 0, 1, 0])
    with pytest.raises(TypeError):
        screen.summarize_block({
            "control": control,
            "temp1": better,
            "vision8": control,
            "temp1_vision8": control,
        })


def test_synthetic_metrics_helper_never_claims_contract_validity() -> None:
    screen = load_screen_module()
    control = _fake_result(screen, [1, 2, 3, 4, 5, 6, 7], [0, 1, 1, 2, 0, 1, 0])
    metrics = screen._summarize_metrics({
        name: control for name in ("control", "temp1", "vision8", "temp1_vision8")
    })

    assert "valid" not in metrics
    assert "promotion_ready" not in metrics


def _contracted_block(screen, tmp_path: Path):
    block_root = tmp_path / "block"
    arms = []
    results = {}
    paths = {}
    for index, name in enumerate(("control", "candidate")):
        arm_root = block_root / name
        arm_root.mkdir(parents=True)
        arm = screen.ArmExpectation(
            experimental_arm=name,
            runner_arm="shipped",
            block_id="block-20260816",
            run_id=f"run-{index}",
            source_ids=("full/ar25.json", "full/cd82.json"),
            environment_ids=("full/ar25.json", "full/cd82.json", "full/zz99.json"),
            clone_map=((f"{name}-0", "full/ar25.json"), (f"{name}-1", "full/cd82.json")),
            geometry={"clones": 2, "concurrency": 2, "per_game_s": 3600},
            model=screen.QWEN38_MODEL,
            config={
                "model": screen.QWEN38_MODEL,
                "tool_schema_sha256": "259b74e297c3ac5bf018d43c8f14dc217807a3e4423468ea4d318f0528b035a7",
                "system_prompt_sha256": hashlib.sha256(b"system prompt").hexdigest(),
                "request_schema_version": 1,
                "message_schema_version": 1,
                "image_schema_version": 1,
                "image_count": 1,
                "request_payload_keys": [
                    "chat_template_kwargs", "messages", "model", "stream",
                    "temperature", "tool_choice", "tools",
                ],
                "stream": True,
                "tool_choice": "auto",
                "stop_tokens": [],
                "temperature": 0.6,
                "multimodal_upscale": 4,
                "thinking": False,
                "policy": {
                    "retry_policy": "context_overflow_trim_retry",
                    "cancellation_policy": "benchmark_no_soft_end_time",
                    "scorecard_cleanup_mode": "local_server_no_cleanup_loop",
                },
            },
            mandatory_hashes={
                "driver": "a" * 64,
                "environment_manifest_sha256": "b" * 64,
                "toolkit_revision_sha256": hashlib.sha256(b"toolkit-rev").hexdigest(),
            },
            arm_root=arm_root,
            result_root=arm_root,
            endpoint=f"https://{name}.example/v1",
            endpoint_fingerprint=screen.canonical_endpoint_fingerprint(
                f"https://{name}.example/v1"),
            endpoint_policy="unique",
            run_start_utc=f"2026-08-16T{12 + index:02d}:00:00Z",
            run_end_utc=f"2026-08-16T{13 + index:02d}:00:00Z",
        )
        arms.append(arm)
    expectation = screen.BlockExpectation(
        block_id="block-20260816",
        purpose="quality",
        created_utc="2026-08-16T11:59:00Z",
        block_root=block_root,
        arm_roots={arm.experimental_arm: arm.arm_root for arm in arms},
        environment_ids=("full/ar25.json", "full/cd82.json", "full/zz99.json"),
        arms=tuple(arms),
    )
    (block_root / "screen_manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "block_contract_schema_version": 1,
        "block_contract_sha256": screen.canonical_block_contract_sha256(expectation),
        "contract": screen.expectation_to_dict(expectation),
    }), encoding="utf-8")
    for index, arm in enumerate(arms):
        nonce_paths = []
        sessions = []
        for session_index in range(2):
            nonce_path = arm.arm_root / f"session-{session_index}.run-nonce"
            nonce = f"nonce-{arm.experimental_arm}-{session_index}"
            nonce_path.write_text(nonce, encoding="ascii")
            nonce_paths.append(nonce_path)
            state_path = arm.arm_root / f"artifacts/state-{session_index}.json"
            transcript_path = arm.arm_root / f"transcripts/{session_index}.txt"
            viewer_path = arm.arm_root / f"artifacts/viewer-{session_index}.json"
            request_log_path = arm.arm_root / f"requests-{session_index}.jsonl"
            for file_path, content in (
                (state_path, "{}"), (transcript_path, "transcript"),
                (viewer_path, "{}"), (request_log_path, "{}\n"),
            ):
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_text(content, encoding="utf-8")
            sessions.append({
                "played_solver_root": str(arm.arm_root / "artifacts"),
                "runtime_state_path": str(state_path),
                "transcript_path": str(transcript_path),
                "viewer_path": str(viewer_path),
                "request_log_path": str(request_log_path),
                "nonce_path": str(nonce_path),
                "nonce": nonce,
                "nonce_reread": True,
            })
        rows = [
            {
                "clone_id": clone_id,
                "source_id": source_id,
                "levels_completed": 1,
                "levels_total": 2,
                "actions_per_level": [3, 0],
                "actions_total": 3,
                "action_count": 3,
                "apl_sum_matches_history": True,
                "state": "completed",
                "wallclock_s": 1.5,
                "score": 12.5 + index,
                "analyzer_tokens": {"generated": 100},
            }
            for clone_id, source_id in arm.clone_map
        ]
        nested_schema = [
            {"role": "system", "keys": ["content", "role"],
             "content": {"kind": "text"}},
            {
                "role": "user", "keys": ["content", "role"],
                "content": {"kind": "parts", "parts": [
                    {"type": "text", "keys": ["text", "type"], "text": "text"},
                    {
                        "type": "image_url", "keys": ["image_url", "type"],
                        "image_url": {"keys": ["url"], "url": "png_data_url"},
                    },
                ]},
            },
        ]
        nested_raw = json.dumps(
            nested_schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        ).encode("ascii")
        request_payload = {
            "raw_keys": list(arm.config["request_payload_keys"]),
            "model": arm.model, "temperature": 0.6, "stream": True,
            "top_p": None, "top_k": None, "seed": None, "max_tokens": None,
            "thinking": False, "tool_choice": "auto",
            "message_schema_version": 1,
            "message_roles": ["system", "user"],
            "message_content_kinds": ["text", "text+image_url"],
            "message_nested_schema": nested_schema,
            "message_nested_schema_sha256": hashlib.sha256(nested_raw).hexdigest(),
            "system_prompt_sha256": arm.config["system_prompt_sha256"],
            "tool_names": ["python"],
            "tool_schema_sha256": arm.config["tool_schema_sha256"],
        }
        request_record = {
            "request_schema_version": 1,
            "endpoint": screen.canonical_endpoint_fingerprint(
                arm.endpoint + "/chat/completions"),
            "authorization_present": True, "header_names": ["Content-Type"],
            "transport_header_names": ["authorization", "content-type"],
            "content_type_json": True, "authorization_bearer": True,
            "payload": request_payload,
            "image_schema_version": 1,
            "images": [{"width": 12, "height": 8, "png_bytes": 71}],
            "request_timeout_s": None,
        }
        request_line = (json.dumps(
            {"request": request_record, "sequence": 0}, sort_keys=True,
            separators=(",", ":"), ensure_ascii=True,
        ) + "\n").encode("ascii")
        attestation_path = arm.arm_root / "request-attestation.jsonl"
        attestation_path.write_bytes(request_line)
        request_digest = hashlib.sha256(request_line).hexdigest()
        request_stat = attestation_path.stat()
        result = {
            "schema_version": 2,
            "block_id": arm.block_id,
            "block_contract_sha256": screen.canonical_block_contract_sha256(expectation),
            "run_id": arm.run_id,
            "experimental_arm": arm.experimental_arm,
            "runner_arm": arm.runner_arm,
            "contract_sha256": screen.canonical_contract_sha256(arm),
            "started_utc": f"2026-08-16T{12 + index:02d}:00:01Z",
            "ended_utc": f"2026-08-16T{12 + index:02d}:00:03Z",
            "started_monotonic_s": 100.0,
            "ended_monotonic_s": 102.0,
            "stage": "done",
            "error": None,
            "geometry": dict(arm.geometry),
            "identity": {
                "model": arm.model,
                "config": {key: value for key, value in arm.config.items() if key != "policy"},
                "policy": {
                    "configured": dict(arm.config["policy"]),
                    "observed": dict(arm.config["policy"]),
                },
                "serving": {
                    "endpoint": dict(arm.endpoint_fingerprint),
                    "configured": {"model": arm.model},
                    "observed": {
                        "expected_model_present": True,
                        "served_id_count": 1,
                        "served_ids_sha256": hashlib.sha256(
                            json.dumps([arm.model], separators=(",", ":")).encode()
                        ).hexdigest(),
                    },
                    "unknown": {
                        "fields": [
                            "chat_template_sha256", "dtype", "launch_flags",
                            "processor_sha256", "quantization", "reasoning_parser",
                            "runtime_versions", "tokenizer_sha256", "tool_parser",
                        ],
                        "status": "ineligible_unknown_remote_runtime",
                    },
                },
                "request_sample": {
                    "request_schema_version": 1,
                    "endpoint": screen.canonical_endpoint_fingerprint(
                        arm.endpoint + "/chat/completions"),
                    "authorization_present": True,
                    "payload": request_payload,
                    "image_schema_version": 1,
                    "images": [{"width": 12, "height": 8, "png_bytes": 71}],
                    "tokens": {"input": 10, "visual": None, "output": 2, "total": 12,
                               "visual_status": "unknown_not_reported_by_endpoint"},
                    "header_names": ["Content-Type"],
                },
                "requests": {
                    "count": 1, "rolling_sha256": request_digest,
                    "log_path": str(attestation_path), "log_sha256": request_digest,
                    "log_device": request_stat.st_dev, "log_inode": request_stat.st_ino,
                    "log_size": request_stat.st_size,
                    "log_mtime_ns": request_stat.st_mtime_ns,
                    "log_ctime_ns": request_stat.st_ctime_ns,
                    "log_nlink": request_stat.st_nlink,
                },
                "runtime": {
                    "scorecard_cleanup_mode": "local_server_does_not_start_cleanup_loop",
                    "post_construction": {
                        "outer_solver_root": str(arm.arm_root / "artifacts"),
                        "wave_benchmark_root": str(arm.arm_root / "artifacts"),
                        "wave_solver_root": str(arm.arm_root / "artifacts"),
                    },
                    "post_run": {
                        "wave_benchmark_root": str(arm.arm_root / "artifacts"),
                        "wave_solver_root": str(arm.arm_root / "artifacts"),
                        "sessions": sessions,
                    },
                },
                "code": {
                    "pre_setup": dict(arm.mandatory_hashes),
                    "post_construction": dict(arm.mandatory_hashes),
                    "post_run": dict(arm.mandatory_hashes),
                },
                "environment": {
                    "manifest_sha256": arm.mandatory_hashes["environment_manifest_sha256"],
                    "toolkit_revision": "toolkit-rev",
                    "full_game_ids": list(arm.environment_ids),
                },
            },
            "hashes": dict(arm.mandatory_hashes),
            "rows": rows,
            "rows_by_source": {
                source_id: {"levels": 1, "levels_total": 2, "n_clones": 1,
                            "actions_total": 3, "clone_ids": [clone_id]}
                for clone_id, source_id in arm.clone_map
            },
            "adoption": {"actions_total": 6, "llm_turns": 2},
        }
        path = arm_root = arm.arm_root / "result.json"
        path.write_text(json.dumps(result), encoding="utf-8")
        results[arm.experimental_arm] = result
        paths[arm.experimental_arm] = path
    return expectation, paths


def test_production_summarize_block_marks_unknown_remote_identity_ineligible(tmp_path: Path) -> None:
    screen = load_screen_module()
    expectation, paths = _contracted_block(screen, tmp_path)

    summary = screen.summarize_block(expectation, paths)

    assert summary["status"] == "ineligible"
    assert summary["promotion_ready"] is False
    assert summary["replay_status"] == "not_run"
    assert any(item.startswith("INELIGIBLE:") for item in summary["violations"])


@pytest.mark.parametrize("mutation", [
    "seed_nan", "seed_infinity", "seed_negative_infinity", "raw_keys_integer",
])
def test_summarize_block_marks_malformed_rehashed_request_logs_invalid(
    tmp_path: Path, mutation: str,
) -> None:
    screen = load_screen_module()
    expectation, paths = _contracted_block(screen, tmp_path)
    arm = expectation.arms[0]
    result_path = paths[arm.experimental_arm]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    evidence = result["identity"]["requests"]
    log_path = Path(evidence["log_path"])
    record = json.loads(log_path.read_text(encoding="ascii"))
    if mutation == "seed_nan":
        record["request"]["payload"]["seed"] = float("nan")
    elif mutation == "seed_infinity":
        record["request"]["payload"]["seed"] = float("inf")
    elif mutation == "seed_negative_infinity":
        record["request"]["payload"]["seed"] = float("-inf")
    else:
        record["request"]["payload"]["raw_keys"] = 7
    raw = (json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ) + "\n").encode("ascii")
    log_path.write_bytes(raw)
    request_stat = log_path.stat()
    evidence.update({
        "rolling_sha256": hashlib.sha256(raw).hexdigest(),
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "log_device": request_stat.st_dev,
        "log_inode": request_stat.st_ino,
        "log_size": request_stat.st_size,
        "log_mtime_ns": request_stat.st_mtime_ns,
        "log_ctime_ns": request_stat.st_ctime_ns,
        "log_nlink": request_stat.st_nlink,
    })
    result_path.write_text(json.dumps(result), encoding="utf-8")

    summary = screen.summarize_block(expectation, paths)

    assert summary["status"] == "invalid"
    assert summary["promotion_ready"] is False
    assert any("requests[0]" in item or "result validation failed" in item
               for item in summary["violations"]), summary


@pytest.mark.parametrize("mutation", [
    "promotion_mode", "purpose", "deadline_cancellation", "created_utc",
    "declared_root", "arm_set",
])
def test_summarize_reopens_manifest_and_rejects_block_contract_mutation(
    tmp_path: Path, mutation: str,
) -> None:
    screen = load_screen_module()
    expectation, paths = _contracted_block(screen, tmp_path)
    manifest_path = expectation.block_root / "screen_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    contract_payload = manifest["contract"]
    if mutation == "promotion_mode":
        contract_payload["promotion_mode"] = True
    elif mutation == "purpose":
        contract_payload["purpose"] = "queue_stress"
    elif mutation == "deadline_cancellation":
        contract_payload["allow_deadline_cancellation"] = True
    elif mutation == "created_utc":
        contract_payload["created_utc"] = "2026-08-16T11:58:00Z"
    elif mutation == "declared_root":
        contract_payload["block_root"] += "-other"
    else:
        contract_payload["arms"].reverse()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    summary = screen.summarize_block(expectation, paths)

    assert summary["status"] == "invalid"
    assert any("manifest" in item for item in summary["violations"]), summary


def test_summarize_block_rejects_self_consistent_zero_arm_manifest(tmp_path: Path) -> None:
    screen = load_screen_module()
    root = tmp_path / "empty-block"
    root.mkdir()
    expectation = screen.BlockExpectation(
        block_id="empty-block", purpose="queue_stress",
        created_utc="2026-08-16T12:00:00Z", block_root=root,
        arm_roots={}, environment_ids=("ar25-0c556536",), arms=(),
    )
    digest = screen.canonical_block_contract_sha256(expectation)
    (root / "screen_manifest.json").write_text(json.dumps({
        "schema_version": 2, "block_contract_schema_version": 1,
        "block_contract_sha256": digest,
        "contract": screen.expectation_to_dict(expectation),
    }), encoding="utf-8")

    summary = screen.summarize_block(expectation, {})

    assert summary["status"] == "invalid"
    assert summary["promotion_ready"] is False
    assert any("arm" in item for item in summary["violations"]), summary


def test_promotion_mode_fails_closed_without_explicit_complete_replay_sidecars(
    tmp_path: Path,
) -> None:
    screen = load_screen_module()
    expectation, paths = _contracted_block(screen, tmp_path)
    object.__setattr__(expectation, "promotion_mode", True)
    object.__setattr__(expectation, "purpose", "queue_stress")

    summary = screen.summarize_block(expectation, paths)

    assert summary["status"] == "invalid"
    assert summary["promotion_ready"] is False
    assert summary["replay_status"] == "incomplete"
    assert "promotion mode requires explicit replay sidecars" in summary["violations"]
    assert "queue-stress screens are structurally non-promotion" in summary["violations"]


def test_complete_replay_gate_never_sets_overall_promotion_ready_and_uses_bound_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    screen = load_screen_module()
    expectation, paths = _contracted_block(screen, tmp_path)
    object.__setattr__(expectation, "promotion_mode", True)
    replay_paths = {}
    for arm in expectation.arms:
        arm.config["seed"] = 38101
        replay_path = arm.arm_root / "explicit-replay.json"
        replay_path.write_text("{}", encoding="utf-8")
        replay_paths[arm.experimental_arm] = replay_path
    block_digest = screen.canonical_block_contract_sha256(expectation)
    bound_results = {}
    for arm in expectation.arms:
        payload = json.loads(paths[arm.experimental_arm].read_text(encoding="utf-8"))
        payload["block_contract_sha256"] = block_digest
        payload["contract_sha256"] = screen.canonical_contract_sha256(arm)
        paths[arm.experimental_arm].write_text(json.dumps(payload), encoding="utf-8")
        bound_results[arm.experimental_arm] = payload
    (expectation.block_root / "screen_manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "block_contract_schema_version": 1,
        "block_contract_sha256": block_digest,
        "contract": screen.expectation_to_dict(expectation),
    }), encoding="utf-8")
    observed: dict[str, object] = {}

    def fake_revalidate(**kwargs: object):
        arm = str(kwargs["experimental_arm"])
        return screen.ReplayValidation(
            violations=(), result_payload=bound_results[arm],
            result_sha256="a" * 64, sidecar_sha256=("b" if arm == "control" else "c") * 64,
        )

    def fake_validate(block: object, results: object, result_paths: object) -> list[str]:
        observed["results"] = results
        return []

    monkeypatch.setattr(screen, "revalidate_replay_sidecar_bound", fake_revalidate)
    monkeypatch.setattr(screen, "validate_block_quarantine", lambda *args: [])
    monkeypatch.setattr(screen, "validate_block_results", fake_validate)
    monkeypatch.setattr(screen, "resolve_environment_files", lambda *args: tmp_path)
    monkeypatch.setattr(screen, "environment_manifest_sha256", lambda root: "e" * 64)
    monkeypatch.setattr(screen, "toolkit_revision", lambda: "rev")
    monkeypatch.setattr(screen, "identity_code_paths", lambda runner: {
        "toolkit_scorecard": tmp_path / "scorecard.py", "replay_code": tmp_path / "replay.py",
    })
    source_ids = sorted({source for arm in expectation.arms for _, source in arm.clone_map})
    dependency_paths = {}
    roles = [
        *(f"environment:{source}:source" for source in source_ids),
        *(f"environment:{source}:metadata" for source in source_ids),
        "toolkit_scorecard", "replay_code", "replay_attestor", "arcengine:__init__.py",
    ]
    for role in roles:
        dependency = tmp_path / "dependencies" / role.replace(":", "-")
        dependency.parent.mkdir(parents=True, exist_ok=True)
        dependency.write_text(role, encoding="utf-8")
        dependency_paths[role] = dependency

    def dependency_resolver(**kwargs: object) -> dict[str, Path]:
        benchmarks = dict(kwargs["benchmark_paths"])
        for path in benchmarks.values():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text("{}", encoding="utf-8")
        return {
            **dependency_paths,
            **{f"benchmark:{name}": Path(path) for name, path in benchmarks.items()},
        }

    real_authority = screen.ReplayAuthority
    monkeypatch.setattr(
        screen, "production_replay_authority",
        lambda: real_authority(
            environments_dir=tmp_path,
            environment_manifest_sha256="e" * 64,
            toolkit_revision="rev",
            replay_code_path=dependency_paths["replay_code"],
            arcengine_version="test",
            dependency_resolver=dependency_resolver,
            test_authority=screen.TEST_ONLY_REPLAY_AUTHORITY,
        ),
    )

    summary = screen.summarize_block(expectation, paths, replay_paths)

    assert observed["results"] == bound_results
    assert summary["status"] == screen.COMPLETE_VALID_STATUS
    assert summary["replay_status"] == "complete"
    assert summary["promotion_ready"] is False
    assert summary["replay_sidecar_sha256"] == {
        "candidate": "c" * 64, "control": "b" * 64,
    }
    assert summary["remaining_global_gates"] == [
        "one-use finalist evaluation",
        "protected holdout decision",
        "GPU saturation and runtime attestation",
        "competition submission evidence",
    ]


def test_promotion_screen_converts_numeric_attestation_overflow_to_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    screen = load_screen_module()
    expectation, paths = _contracted_block(screen, tmp_path)
    object.__setattr__(expectation, "promotion_mode", True)
    replay_paths = {}
    for arm in expectation.arms:
        arm.config["seed"] = 38101
        replay_path = arm.arm_root / "explicit-replay.json"
        replay_path.write_text("{}", encoding="utf-8")
        replay_paths[arm.experimental_arm] = replay_path

    monkeypatch.setattr(
        screen, "revalidate_replay_sidecar_bound",
        lambda **kwargs: (_ for _ in ()).throw(OverflowError("huge integer")),
    )
    monkeypatch.setattr(screen, "validate_block_quarantine", lambda *args: [])
    monkeypatch.setattr(screen, "resolve_environment_files", lambda *args: tmp_path)
    monkeypatch.setattr(screen, "environment_manifest_sha256", lambda root: "e" * 64)
    monkeypatch.setattr(screen, "toolkit_revision", lambda: "rev")
    monkeypatch.setattr(screen, "identity_code_paths", lambda runner: {
        "toolkit_scorecard": tmp_path / "scorecard.py", "replay_code": tmp_path / "replay.py",
    })

    summary = screen.summarize_block(expectation, paths, replay_paths)

    assert summary["status"] == "invalid"
    assert summary["promotion_ready"] is False
    assert "replay dependency attestation failed:OverflowError" in summary["violations"]


def test_parse_replay_paths_is_explicit_exact_and_contained(tmp_path: Path) -> None:
    screen = load_screen_module()
    expectation, _ = _contracted_block(screen, tmp_path)
    raw = []
    for arm in expectation.arms:
        path = arm.arm_root / "replay.json"
        raw.append(f"{arm.experimental_arm}={path}")
    parsed = screen.parse_replay_paths(raw, expectation)
    assert parsed == {
        arm.experimental_arm: arm.arm_root / "replay.json" for arm in expectation.arms
    }
    with pytest.raises(ValueError, match="declared arm root"):
        screen.parse_replay_paths([
            *raw[:-1], f"{expectation.arms[-1].experimental_arm}={tmp_path / 'outside.json'}",
        ], expectation)


def test_summarize_cli_passes_explicit_replays_and_persists_gate_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    screen = load_screen_module()
    expectation, result_paths = _contracted_block(screen, tmp_path)
    replay_paths = {}
    argv = ["--summarize", str(expectation.block_root)]
    for arm in expectation.arms:
        replay = arm.arm_root / "explicit-replay.json"
        replay.write_text("{}", encoding="utf-8")
        replay_paths[arm.experimental_arm] = replay
        argv.extend(["--result", f"{arm.experimental_arm}={result_paths[arm.experimental_arm]}"])
        argv.extend(["--replay", f"{arm.experimental_arm}={replay}"])
    observed: dict[str, object] = {}
    summary = {
        "block_id": expectation.block_id, "status": "invalid",
        "promotion_ready": False, "replay_status": "invalid",
        "replay_sidecar_sha256": {"control": "a" * 64},
        "remaining_global_gates": list(screen.REMAINING_GLOBAL_GATES),
        "violations": ["test failure"],
    }
    monkeypatch.setattr(screen, "load_block_expectation", lambda root: expectation)

    def fake_summary(block: object, results: object, replays: object) -> dict:
        observed["results"] = results
        observed["replays"] = replays
        return summary

    monkeypatch.setattr(screen, "summarize_block", fake_summary)
    monkeypatch.setattr(screen, "atomic_write_json", lambda path, payload: observed.update({
        "state_path": path, "state": payload,
    }))

    assert screen.main(argv) == 2
    assert observed["results"] == result_paths
    assert observed["replays"] == replay_paths
    assert observed["state"] == summary
    assert observed["state_path"] == expectation.block_root / "screen_summary.json"
    assert json.loads(capsys.readouterr().out) == summary


def test_write_manifest_clears_stale_success_before_manifest_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    screen = load_screen_module()
    output_root = tmp_path / "block"
    output_root.mkdir()
    summary_path = output_root / "screen_summary.json"
    summary_path.write_text(
        json.dumps({"block_id": "stale", "status": "complete_valid"}), encoding="utf-8"
    )
    specs = screen.build_screen_commands(
        python=Path("python3"),
        runner=Path("offkaggle/run_wave.py"),
        base_url="https://example--q38.modal.run/v1",
        output_root=output_root,
        seed=38101,
    )

    def fail_manifest_write(*_args, **_kwargs):
        raise RuntimeError("simulate interruption before manifest publication")

    monkeypatch.setattr(screen, "atomic_write_json", fail_manifest_write)
    with pytest.raises(RuntimeError, match="interruption"):
        screen.write_manifest(output_root, specs)

    state = json.loads(summary_path.read_text(encoding="utf-8"))
    assert state["status"] == "running/incomplete"
    assert state["block_id"] != "stale"
