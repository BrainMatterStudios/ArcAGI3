from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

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
            clone_map=((f"{name}-0", "full/ar25.json"), (f"{name}-1", "full/cd82.json")),
            geometry={"clones": 2, "concurrency": 2, "per_game_s": 3600},
            model=screen.QWEN38_MODEL,
            config={"temperature": 0.6, "upscale": 4},
            mandatory_hashes={"driver": "a" * 64},
            arm_root=arm_root,
            result_root=arm_root,
            endpoint=f"https://{name}.example/v1",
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
        arms=tuple(arms),
    )
    for index, arm in enumerate(arms):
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
        result = {
            "schema_version": 2,
            "block_id": arm.block_id,
            "run_id": arm.run_id,
            "experimental_arm": arm.experimental_arm,
            "runner_arm": arm.runner_arm,
            "contract_sha256": screen.canonical_contract_sha256(arm),
            "started_utc": f"2026-08-16T{12 + index:02d}:00:01Z",
            "ended_utc": f"2026-08-16T{12 + index:02d}:00:03Z",
            "stage": "done",
            "error": None,
            "geometry": dict(arm.geometry),
            "identity": {"model": arm.model, "config": dict(arm.config)},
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


def test_production_summarize_block_accepts_a_valid_contracted_fixture(tmp_path: Path) -> None:
    screen = load_screen_module()
    expectation, paths = _contracted_block(screen, tmp_path)

    summary = screen.summarize_block(expectation, paths)

    assert summary["status"] == "complete_valid"
    assert summary["promotion_ready"] is False
    assert summary["paired_vs_control"]["candidate"]["n_games"] == 2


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
