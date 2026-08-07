from __future__ import annotations

import json
import inspect
import pickle
from pathlib import Path
import threading
import pytest

import capability_driver
from capability_config import (
    BASELINE_CONTRACT,
    CAPABILITY_HARNESS_PROOF,
    CANDIDATES,
    CONTEXT_WINDOW,
    GAME_BUDGET_S,
    PANEL,
    classify_candidate,
)
from capability_driver import CapabilityInputs, build_capability_benchmark, run_capability_gate


ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "submission" / "_adopt" / "taaf-src"
ENVIRONMENTS = ROOT / "environment_files"
EXPECTED_VERSIONED_IDS = (
    "dc22-fdcac232",
    "m0r0-492f87ba",
    "sk48-d8078629",
    "tr87-cd924810",
    "ft09-0d8bbf25",
    "su15-1944f8ab",
)
V7_ARTIFACTS = {
    "patch": ROOT / "submission" / "_duck_patched" / "duck_patches.py",
    "config": ROOT / "submission" / "_ab_patch_closure" / "patch_closure_config.py",
    "notebook": ROOT / "submission" / "_rig" / "base" / "rig-base.ipynb",
}


def test_collects_the_exact_runtime_v7_and_source_byte_proof():
    proof = capability_driver.collect_harness_proof(
        BUNDLE / "benchmark_initial.pkl", v7_artifact_paths=V7_ARTIFACTS
    )

    assert proof == dict(CAPABILITY_HARNESS_PROOF)


def test_prompt_source_byte_drift_stops_before_probe_and_cannot_classify(
    tmp_path
):
    from inference.agent import tool_agent

    source = Path(inspect.getsourcefile(tool_agent) or "")
    mutated = tmp_path / "tool_agent.py"
    mutated.write_bytes(source.read_bytes() + b"\n# injected prompt drift\n")
    proof = capability_driver.collect_harness_proof(
        BUNDLE / "benchmark_initial.pkl",
        v7_artifact_paths=V7_ARTIFACTS,
        source_paths={"tool_agent": mutated},
    )
    assert proof["tool_agent_sha256"] != CAPABILITY_HARNESS_PROOF[
        "tool_agent_sha256"
    ]
    probe_calls = []
    inputs = _stub_inputs(
        tmp_path,
        harness_source_paths={"tool_agent": mutated},
    )
    inputs = CapabilityInputs(
        **{**vars(inputs), "probe": lambda spec, path: probe_calls.append((spec, path))}
    )

    result = run_capability_gate(CANDIDATES["qwen36"], tmp_path, inputs=inputs)

    assert result["stage"] == "identity_observed"
    assert "harness identity mismatch" in result["harness_error"]
    assert probe_calls == []
    assert classify_candidate(result, _baseline())["state"] == "INVALID"


@pytest.mark.parametrize("artifact", tuple(V7_ARTIFACTS))
@pytest.mark.parametrize("failure", ("mutated", "missing"))
def test_each_actual_v7_artifact_is_hashed_and_rejected_before_probe(
    tmp_path, artifact, failure
):
    copied = {}
    for name, source in V7_ARTIFACTS.items():
        target = tmp_path / f"{name}{source.suffix}"
        target.write_bytes(source.read_bytes())
        copied[name] = target
    if failure == "mutated":
        copied[artifact].write_bytes(
            copied[artifact].read_bytes() + b"\n# injected v7 drift\n"
        )
    else:
        copied[artifact] = tmp_path / f"missing-{artifact}"
    probe_calls = []
    inputs = _stub_inputs(tmp_path, v7_artifact_paths=copied)
    inputs = CapabilityInputs(
        **{**vars(inputs), "probe": lambda spec, path: probe_calls.append((spec, path))}
    )

    result = run_capability_gate(CANDIDATES["qwen36"], tmp_path, inputs=inputs)

    assert result["stage"] == "identity_observed"
    assert "harness identity" in result["harness_error"]
    assert probe_calls == []
    assert classify_candidate(result, _baseline())["state"] == "INVALID"


def _ordinary_duck_benchmark():
    with (BUNDLE / "benchmark_initial.pkl").open("rb") as handle:
        return pickle.load(handle)


def test_builds_exact_panel_with_real_version_resolution_and_budget_attestation():
    template = _ordinary_duck_benchmark()
    before = vars(pickle.loads(pickle.dumps(template.solver)))

    benchmark, attestation = build_capability_benchmark(template, ENVIRONMENTS)

    assert tuple(game.external_game_id for game in benchmark.games) == PANEL
    assert tuple(game.env_name for game in benchmark.games) == EXPECTED_VERSIONED_IDS
    assert all(type(game).__name__ == "GameAPI" for game in benchmark.games)
    assert len(benchmark.games) == 6
    assert benchmark.solver.concurrency == 6
    assert attestation == {
        "solver_class": "HarnessSolver",
        "concurrency": 6,
        "per_game_runtime_attributes": {"max_runtime_s_per_game": 283.0},
    }
    for name in ("max_runtime_s_per_game", "max_runtime_s"):
        if hasattr(benchmark.solver, name):
            assert getattr(benchmark.solver, name) == GAME_BUDGET_S

    # Brain-only swap: everything except the explicitly frozen geometry remains
    # byte/pickle-equivalent to the ordinary duck solver configuration.
    after = vars(benchmark.solver)
    for name, value in before.items():
        if not name.startswith("_") and name not in {"concurrency", "max_runtime_s_per_game", "max_runtime_s"}:
            assert pickle.dumps(after[name]) == pickle.dumps(value)
    assert template.solver.concurrency == 28
    assert template.solver.max_runtime_s_per_game == 7920.0


def test_rejects_missing_or_ambiguous_versioned_panel_environment(tmp_path):
    template = _ordinary_duck_benchmark()

    with pytest.raises(RuntimeError, match="panel environments"):
        build_capability_benchmark(template, tmp_path)


def test_sets_every_supported_runtime_attribute_not_only_the_preferred_one():
    template = _ordinary_duck_benchmark()
    template.solver.max_runtime_s = 999.0

    benchmark, attestation = build_capability_benchmark(template, ENVIRONMENTS)

    assert benchmark.solver.max_runtime_s_per_game == GAME_BUDGET_S
    assert benchmark.solver.max_runtime_s == GAME_BUDGET_S
    assert attestation["per_game_runtime_attributes"] == {
        "max_runtime_s_per_game": 283.0,
        "max_runtime_s": 283.0,
    }


def _identity(spec, model_path):
    return {
        "candidate_key": spec.key,
        "source": spec.source,
        "path_token": spec.path_token,
        "served_name": spec.served_name,
        "realpath": str(model_path.resolve()),
        "weight_index_sha256": "a" * 64,
        "config_sha256": "d" * 64,
        "config": {
            "_name_or_path": spec.model_name,
            "model_type": spec.model_type,
            "architectures": list(spec.architectures),
            "quantization_config": dict(spec.config_quantization) if spec.config_quantization else None,
        },
        "raw_config": {
            "model_type": spec.model_type,
            "architectures": list(spec.architectures),
            "quantization_config": dict(spec.config_quantization) if spec.config_quantization else None,
        },
    }


def _serve(spec, model_path):
    return {
        "healthy": True,
        "server_crashed": False,
        "cpu_offload": False,
        "serve_startup_elapsed_s": 2.0,
        "models_response": {"data": [{"id": spec.served_name}]},
        "server_cmdline": [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(model_path.resolve()),
            "--served-model-name", spec.served_name,
            "--host", "127.0.0.1", "--port", "1234",
            "--max-model-len", str(CONTEXT_WINDOW),
            "--tensor-parallel-size", "1",
            "--max-num-seqs", "512",
        ],
        "temperature_zero_fingerprint": {
            "model": spec.served_name,
            "temperature": 0.0,
            "prompt_sha256": "e" * 64,
            "tokens": ["capability"],
            "logprobs": [-0.1],
        },
        "throughput_probe": {
            "requested_max_tokens": 400,
            "completion_tokens": 100,
            "elapsed_s": 10.0,
            "tokens_per_second": 10.0,
        },
    }


def _stub_inputs(
    tmp_path,
    *,
    after_write=None,
    v7_artifact_paths=None,
    harness_source_paths=None,
):
    template = _ordinary_duck_benchmark()
    template.solver.max_actions_per_game = 1

    def analyzer_factory(_game, _index):
        from inference.agent.tool_agent import ToolAgent

        analyzer = ToolAgent(model="local")
        analyzer._python_timeout = 1
        return analyzer

    template.solver.analyzer_factory = analyzer_factory
    model_path = tmp_path / CANDIDATES["qwen36"].path_token
    model_path.mkdir()
    return CapabilityInputs(
        benchmark_template=template,
        benchmark_path=BUNDLE / "benchmark_initial.pkl",
        environment_dir=ENVIRONMENTS,
        model_path=model_path,
        v7_artifact_paths=v7_artifact_paths or V7_ARTIFACTS,
        harness_source_paths=harness_source_paths,
        collect_identity=lambda path: _identity(CANDIDATES["qwen36"], path),
        probe=lambda spec, path: _serve(spec, path),
        after_atomic_write=after_write,
    )


def _completion(code, *, tokens=3):
    from inference.agent.tool_agent import _ChatCompletionResult

    return _ChatCompletionResult(
        message={
            "role": "assistant",
            "tool_calls": [{
                "id": "python_1",
                "type": "function",
                "function": {"name": "python", "arguments": json.dumps({"code": code})},
            }],
        },
        finish_reason="tool_calls",
        usage={"completion_tokens": tokens, "total_tokens": tokens + 10},
    )


def test_real_analyzer_requests_use_the_frozen_effective_runtime(
    tmp_path, monkeypatch
):
    from inference.agent import tool_agent

    observed_instances = []
    observed_requests = []
    observation_lock = threading.Lock()
    original_init = tool_agent.ToolAgent.__init__
    original_globals = {
        name: getattr(tool_agent, name)
        for name in (
            "_LOCAL_ANALYZER_CONTEXT_WINDOW",
            "_LOCAL_ANALYZER_TEMPERATURE",
            "_LOCAL_ANALYZER_TOP_P",
            "_LOCAL_ANALYZER_TOP_K",
            "_ANALYZER_PASS_DIVERSITY",
        )
    }

    def observed_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        with observation_lock:
            observed_instances.append(
                {
                    "temperature": self._temperature,
                    "top_p": self._top_p,
                    "context_window": (
                        self._context_budget_tokens
                        + self._reply_reserve_tokens
                        + self._request_safety_margin_tokens
                    ),
                }
            )

    class Response:
        status_code = 200
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": _completion("action(['RESET'])").message,
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"completion_tokens": 3, "total_tokens": 13},
            }

    def post(_url, *, json, **_kwargs):
        with observation_lock:
            observed_requests.append(dict(json))
        return Response()

    monkeypatch.setenv("LOCAL_ANALYZER_TEMPERATURE", "9.0")
    monkeypatch.setenv("LOCAL_ANALYZER_TOP_P", "0.1")
    monkeypatch.setenv("LOCAL_ANALYZER_TOP_K", "1")
    monkeypatch.setenv("LOCAL_ANALYZER_CONTEXT_WINDOW", "1024")
    monkeypatch.setenv("ANALYZER_PASS_DIVERSITY", "true")
    monkeypatch.setattr(tool_agent.ToolAgent, "__init__", observed_init)
    monkeypatch.setattr(tool_agent.requests, "post", post)

    result = run_capability_gate(
        CANDIDATES["qwen36"], tmp_path, inputs=_stub_inputs(tmp_path)
    )

    assert result["stage"] == "complete"
    assert len(observed_instances) >= len(PANEL)
    assert observed_instances == [
        {"temperature": 0.6, "top_p": 0.95, "context_window": 65536}
    ] * len(observed_instances)
    assert len(observed_requests) == len(PANEL)
    assert all(request["temperature"] == 0.6 for request in observed_requests)
    assert all(request["top_p"] == 0.95 for request in observed_requests)
    assert all(request["top_k"] == 20 for request in observed_requests)
    assert result["config"]["analyzer_runtime"] == {
        "context_window": 65536,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "pass_diversity": False,
    }
    assert __import__("os").environ["LOCAL_ANALYZER_TEMPERATURE"] == "9.0"
    assert __import__("os").environ["ANALYZER_PASS_DIVERSITY"] == "true"
    assert {
        name: getattr(tool_agent, name) for name in original_globals
    } == original_globals


def test_effective_analyzer_runtime_mismatch_hard_fails_before_play(
    tmp_path, monkeypatch
):
    from inference.agent import tool_agent

    monkeypatch.setattr(tool_agent, "_pass_sampling", lambda _pass_index: (0.3, 0.9))
    monkeypatch.setattr(
        tool_agent.ToolAgent,
        "_chat_completion",
        lambda self, messages, **kwargs: _completion("action(['RESET'])"),
    )

    result = run_capability_gate(
        CANDIDATES["qwen36"], tmp_path, inputs=_stub_inputs(tmp_path)
    )

    assert result["stage"] == "driver_failed"
    assert result["rows"] == []
    assert "effective analyzer runtime mismatch" in result["driver_error"]
    assert classify_candidate(result, _baseline())["state"] == "INFRA_FAILURE"


def test_partial_analyzer_setup_failure_restores_environment_and_module_globals(
    tmp_path, monkeypatch
):
    import os
    from inference.agent import tool_agent

    key = "LOCAL_ANALYZER_TEMPERATURE"
    monkeypatch.setenv(key, "restore-me")
    original_globals = {
        name: getattr(tool_agent, name)
        for name in (
            "_LOCAL_ANALYZER_CONTEXT_WINDOW",
            "_LOCAL_ANALYZER_TEMPERATURE",
            "_LOCAL_ANALYZER_TOP_P",
            "_LOCAL_ANALYZER_TOP_K",
            "_ANALYZER_PASS_DIVERSITY",
        )
    }

    def interrupted_update(_values):
        os.environ[key] = "partially-mutated"
        raise RuntimeError("injected analyzer setup interruption")

    monkeypatch.setattr(os.environ, "update", interrupted_update)

    result = run_capability_gate(
        CANDIDATES["qwen36"], tmp_path, inputs=_stub_inputs(tmp_path)
    )

    assert result["stage"] == "driver_failed"
    assert "injected analyzer setup interruption" in result["driver_error"]
    assert os.environ[key] == "restore-me"
    assert {
        name: getattr(tool_agent, name) for name in original_globals
    } == original_globals


def test_stub_brain_executes_real_driver_games_and_persists_every_terminal_atomically(
    tmp_path, monkeypatch
):
    from inference.agent import python_tool_sandbox, tool_agent
    from taaf.game import Game

    original_chat = tool_agent.ToolAgent._chat_completion
    original_dispatch = tool_agent.ToolAgent._run_python_tool
    original_sandbox_module = python_tool_sandbox.run_sandboxed_python
    original_sandbox_alias = tool_agent.run_sandboxed_python
    original_finish = Game.finish_game
    snapshots = []
    monkeypatch.setenv("LOCAL_ANALYZER_MODEL_ID", "restore-me")

    def stub_chat(self, messages, **kwargs):
        return _completion("action(['RESET'])")

    monkeypatch.setattr(tool_agent.ToolAgent, "_chat_completion", stub_chat)

    def after_write(path):
        snapshots.append(json.loads(path.read_text()))

    result = run_capability_gate(
        CANDIDATES["qwen36"], tmp_path, inputs=_stub_inputs(tmp_path, after_write=after_write)
    )

    assert result["stage"] == "complete"
    assert tuple(row["source_game"] for row in result["rows"]) == PANEL
    assert tuple(row["game_id"] for row in result["rows"]) == PANEL
    assert tuple(row["environment_id"] for row in result["rows"]) == EXPECTED_VERSIONED_IDS
    assert all(type(row["levels_completed"]) is int for row in result["rows"])
    assert all(type(row["generated_tokens"]) is int for row in result["rows"])
    assert all(row["state"] in {"won", "gave_up", "cancelled", "crashed"} for row in result["rows"])
    assert all(row["timed_out"] is False for row in result["rows"])
    assert all(0 <= row["wallclock_s"] <= GAME_BUDGET_S for row in result["rows"])
    assert all(type(row["server_crashed"]) is bool for row in result["rows"])
    assert result["protocol"] == {
        "assistant_turns": 6,
        "parseable_tool_attempts": 6,
        "successful_tool_executions": 6,
        "rejected_actions": 0,
        "timeouts": 0,
    }
    assert snapshots[0]["stage"] == "identity_observed"
    assert snapshots[1]["stage"] == "serve_verified"
    terminal_snapshots = [item for item in snapshots[2:] if item["stage"] == "driver_running"]
    assert len(terminal_snapshots) == 6
    assert sorted(len(item.get("rows", [])) for item in terminal_snapshots) == [1, 2, 3, 4, 5, 6]
    assert snapshots[-1] == result
    assert json.loads((tmp_path / "capability_result.json").read_text()) == result
    assert tool_agent.ToolAgent._chat_completion is stub_chat
    assert tool_agent.ToolAgent._run_python_tool is original_dispatch
    assert python_tool_sandbox.run_sandboxed_python is original_sandbox_module
    assert tool_agent.run_sandboxed_python is original_sandbox_alias
    assert Game.finish_game is original_finish
    assert __import__("os").environ["LOCAL_ANALYZER_MODEL_ID"] == "restore-me"


@pytest.mark.parametrize(
    "first_code,expected",
    [
        (
            "if:",
            {"assistant_turns": 12, "parseable_tool_attempts": 12,
             "successful_tool_executions": 6, "rejected_actions": 0, "timeouts": 0},
        ),
        (
            "action(['NOT_REAL'])",
            {"assistant_turns": 12, "parseable_tool_attempts": 12,
             "successful_tool_executions": 6, "rejected_actions": 6, "timeouts": 0},
        ),
        (
            "while True: pass",
            {"assistant_turns": 12, "parseable_tool_attempts": 12,
             "successful_tool_executions": 6, "rejected_actions": 0, "timeouts": 6},
        ),
    ],
    ids=("malformed-python", "rejected-action", "sandbox-timeout"),
)
def test_stub_brain_protocol_failures_are_counted_at_real_call_sites(
    tmp_path, monkeypatch, first_code, expected
):
    from inference.agent import tool_agent

    def stub_chat(self, messages, **kwargs):
        turn = getattr(self, "_capability_stub_turn", 0)
        self._capability_stub_turn = turn + 1
        return _completion(first_code if turn == 0 else "action(['RESET'])")

    monkeypatch.setattr(tool_agent.ToolAgent, "_chat_completion", stub_chat)

    result = run_capability_gate(
        CANDIDATES["qwen36"], tmp_path, inputs=_stub_inputs(tmp_path)
    )

    assert result["stage"] == "complete"
    assert result["protocol"] == expected


def test_analyzer_request_timeout_is_an_assistant_attempt_and_protocol_timeout(
    tmp_path, monkeypatch
):
    import requests
    from inference.agent import tool_agent

    def stub_chat(self, messages, **kwargs):
        turn = getattr(self, "_capability_stub_turn", 0)
        self._capability_stub_turn = turn + 1
        if turn == 0:
            raise requests.Timeout("stub analyzer timed out")
        return _completion("action(['RESET'])")

    monkeypatch.setattr(tool_agent.ToolAgent, "_chat_completion", stub_chat)
    monkeypatch.setattr("inference.framework.solver.ANALYZER_RETRY_BACKOFF_SECONDS", 0.0)

    result = run_capability_gate(
        CANDIDATES["qwen36"], tmp_path, inputs=_stub_inputs(tmp_path)
    )

    assert result["stage"] == "complete"
    assert result["protocol"] == {
        "assistant_turns": 12,
        "parseable_tool_attempts": 6,
        "successful_tool_executions": 6,
        "rejected_actions": 0,
        "timeouts": 6,
    }


@pytest.mark.parametrize(
    "message,liveness_crashed",
    [
        ("server crashed before probe", True),
        ("malformed probe response", False),
        ("error text says crashed but process is alive", False),
    ],
)
def test_server_or_probe_failure_stops_before_the_duck_driver(
    tmp_path, message, liveness_crashed
):
    inputs = _stub_inputs(tmp_path)
    inputs = CapabilityInputs(
        **{
            **vars(inputs),
            "probe": lambda _spec, _path: (_ for _ in ()).throw(RuntimeError(message)),
            "server_crashed": lambda: liveness_crashed,
        }
    )

    result = run_capability_gate(CANDIDATES["qwen36"], tmp_path, inputs=inputs)

    assert result["stage"] == "identity_observed"
    assert result["serve"]["healthy"] is False
    assert result["serve"]["server_crashed"] is liveness_crashed
    assert "rows" not in result
    assert "protocol" not in result
    assert json.loads((tmp_path / "capability_result.json").read_text()) == result


def _baseline():
    proof = {
        "model_config_sha256": "6122cae6a3eb778c512277fed9feba16fc81f00e8d1f1c599fe973a1b07674f7",
        "v7_patch_sha256": "12ece97985714a3956010122f81e4faf013723d72e2eab6a5f22fc0aa5b27711",
        "v7_config_sha256": "8657ef9b7584427d5071341c2c950db963fbb5bbf3d233f9629b4c83817b71ac",
        "v7_notebook_sha256": "1fc7503b310eab8dcdd79c803552e6b428b7d98cacce67c098059ed59030d3c2",
    }
    return {
        "schema_version": 1,
        "v7": dict(BASELINE_CONTRACT["v7"]),
        "identity": {
            **BASELINE_CONTRACT["identity"],
            "config": dict(BASELINE_CONTRACT["identity"]["config"]),
            "raw_config": {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "quantization_config": {"quant_method": "compressed-tensors", "format": "float-quantized"},
            },
        },
        "panel": list(PANEL),
        "rows": [{"source_game": game, "levels_completed": 0} for game in PANEL],
        "provenance": {
            group: {
                game: {
                    "n": 2,
                    "raw_values": [0, 0],
                    "median": 0,
                    "source_files": [
                        {"path": f"{game}-{index}.json", "sha256": str(index) * 64, **proof}
                        for index in (1, 2)
                    ],
                }
                for game in games
            }
            for group, games in (("targets", PANEL[:4]), ("controls", PANEL[4:]))
        },
    }


def test_partial_real_benchmark_failure_uses_driver_failed_and_keeps_three_rows(
    tmp_path, monkeypatch
):
    from inference.agent import python_tool_sandbox, tool_agent
    from taaf.game import Game

    original_python = tool_agent.ToolAgent._run_python_tool
    original_sandbox = python_tool_sandbox.run_sandboxed_python
    original_alias = tool_agent.run_sandboxed_python
    original_finish = Game.finish_game

    def stub_chat(self, messages, **kwargs):
        return _completion("action(['RESET'])")

    monkeypatch.setattr(tool_agent.ToolAgent, "_chat_completion", stub_chat)
    inputs = _stub_inputs(tmp_path)

    async def partial_runner(benchmark):
        benchmark.games = benchmark.games[:3]
        await benchmark.run(minimal_diagnostics=True)
        raise RuntimeError("injected post-worker benchmark failure")

    inputs = CapabilityInputs(**{**vars(inputs), "benchmark_runner": partial_runner})

    result = run_capability_gate(CANDIDATES["qwen36"], tmp_path, inputs=inputs)

    assert result["stage"] == "driver_failed"
    assert tuple(row["source_game"] for row in result["rows"]) == PANEL[:3]
    assert result["driver_error"] == "RuntimeError: injected post-worker benchmark failure"
    assert classify_candidate(result, _baseline())["state"] == "INFRA_FAILURE"
    assert tool_agent.ToolAgent._chat_completion is stub_chat
    assert tool_agent.ToolAgent._run_python_tool is original_python
    assert python_tool_sandbox.run_sandboxed_python is original_sandbox
    assert tool_agent.run_sandboxed_python is original_alias
    assert Game.finish_game is original_finish


def test_post_serve_driver_setup_failure_is_persisted_without_stage_downgrade(tmp_path):
    inputs = _stub_inputs(tmp_path)
    empty_environments = tmp_path / "empty-environments"
    empty_environments.mkdir()
    inputs = CapabilityInputs(**{**vars(inputs), "environment_dir": empty_environments})

    result = run_capability_gate(CANDIDATES["qwen36"], tmp_path, inputs=inputs)

    assert result["stage"] == "driver_failed"
    assert result["rows"] == []
    assert result["protocol"] == {
        "assistant_turns": 0,
        "parseable_tool_attempts": 0,
        "successful_tool_executions": 0,
        "rejected_actions": 0,
        "timeouts": 0,
    }
    assert "panel environments" in result["driver_error"]
    assert classify_candidate(result, _baseline())["state"] == "INFRA_FAILURE"


def test_oversized_setup_error_is_bounded_and_still_classifies_infrastructure(
    tmp_path
):
    class ExplodingSolver:
        def __deepcopy__(self, _memo):
            raise RuntimeError("setup detail " + "s" * 6000)

    inputs = _stub_inputs(tmp_path)
    inputs.benchmark_template.solver = ExplodingSolver()

    result = run_capability_gate(CANDIDATES["qwen36"], tmp_path, inputs=inputs)

    assert result["stage"] == "driver_failed"
    assert 0 < len(result["driver_error"]) <= 4096
    assert result["driver_error"].startswith("RuntimeError: setup detail ")
    assert result["driver_error"].endswith("...[truncated]")
    assert classify_candidate(result, _baseline())["state"] == "INFRA_FAILURE"


def test_oversized_mid_benchmark_error_keeps_rows_and_classifies_infrastructure(
    tmp_path, monkeypatch
):
    from inference.agent import tool_agent

    monkeypatch.setattr(
        tool_agent.ToolAgent,
        "_chat_completion",
        lambda self, messages, **kwargs: _completion("action(['RESET'])"),
    )
    inputs = _stub_inputs(tmp_path)

    async def partial_runner(benchmark):
        benchmark.games = benchmark.games[:3]
        await benchmark.run(minimal_diagnostics=True)
        raise RuntimeError("worker detail " + "w" * 6000)

    inputs = CapabilityInputs(**{**vars(inputs), "benchmark_runner": partial_runner})

    result = run_capability_gate(CANDIDATES["qwen36"], tmp_path, inputs=inputs)

    assert result["stage"] == "driver_failed"
    assert tuple(row["source_game"] for row in result["rows"]) == PANEL[:3]
    assert 0 < len(result["driver_error"]) <= 4096
    assert result["driver_error"].startswith("RuntimeError: worker detail ")
    assert result["driver_error"].endswith("...[truncated]")
    assert classify_candidate(result, _baseline())["state"] == "INFRA_FAILURE"


@pytest.mark.parametrize("signal", [KeyboardInterrupt, SystemExit])
def test_process_control_exceptions_are_restored_and_re_raised(tmp_path, signal):
    inputs = _stub_inputs(tmp_path)

    def interrupt(_benchmark):
        raise signal("stop now")

    inputs = CapabilityInputs(**{**vars(inputs), "benchmark_runner": interrupt})

    with pytest.raises(signal, match="stop now"):
        run_capability_gate(CANDIDATES["qwen36"], tmp_path, inputs=inputs)

    persisted = json.loads((tmp_path / "capability_result.json").read_text())
    assert persisted["stage"] == "serve_verified"


def test_normal_real_driver_output_composes_with_task1_classifier(tmp_path, monkeypatch):
    from inference.agent import tool_agent

    monkeypatch.setattr(
        tool_agent.ToolAgent,
        "_chat_completion",
        lambda self, messages, **kwargs: _completion("action(['RESET'])"),
    )

    result = run_capability_gate(
        CANDIDATES["qwen36"], tmp_path, inputs=_stub_inputs(tmp_path)
    )

    classified = classify_candidate(result, _baseline())
    assert classified["state"] == "NO_GO"
    assert classified["reasons"] == ["target_unlocks"]


def test_server_crash_during_real_benchmark_is_attested_per_row(tmp_path, monkeypatch):
    from inference.agent import tool_agent

    monkeypatch.setattr(
        tool_agent.ToolAgent,
        "_chat_completion",
        lambda self, messages, **kwargs: _completion("action(['RESET'])"),
    )
    inputs = _stub_inputs(tmp_path)
    inputs = CapabilityInputs(**{**vars(inputs), "server_crashed": lambda: True})

    result = run_capability_gate(CANDIDATES["qwen36"], tmp_path, inputs=inputs)

    assert result["stage"] == "complete"
    assert all(row["server_crashed"] is True for row in result["rows"])
    assert classify_candidate(result, _baseline())["state"] == "INFRA_FAILURE"


def test_per_game_protocol_metric_is_printed_and_persisted(
    tmp_path, monkeypatch, capsys
):
    from inference.agent import tool_agent

    monkeypatch.setattr(
        tool_agent.ToolAgent,
        "_chat_completion",
        lambda self, messages, **kwargs: _completion("action(['RESET'])"),
    )

    result = run_capability_gate(
        CANDIDATES["qwen36"], tmp_path, inputs=_stub_inputs(tmp_path)
    )

    assert result["stage"] == "complete"
    assert tuple(result["protocol_per_game"]) == PANEL
    for game in PANEL:
        assert result["protocol_per_game"][game] == {
            "assistant_turns": 1,
            "parseable_tool_attempts": 1,
            "successful_tool_executions": 1,
            "rejected_actions": 0,
            "timeouts": 0,
        }
    output = capsys.readouterr().out
    for game in PANEL:
        assert f"PROTOCOL: game={game} ok=1/1 retried=0 dropped=0" in output
    assert "PROTOCOL_TOTAL ok_rate=1.0000" in output
    assert json.loads((tmp_path / "capability_result.json").read_text()) == result


@pytest.mark.parametrize(
    "first_code,per_game,line",
    [
        (
            "action(['NOT_REAL'])",
            {"assistant_turns": 2, "parseable_tool_attempts": 2,
             "successful_tool_executions": 1, "rejected_actions": 1, "timeouts": 0},
            "ok=1/2 retried=1 dropped=0",
        ),
        (
            "if:",
            {"assistant_turns": 2, "parseable_tool_attempts": 2,
             "successful_tool_executions": 1, "rejected_actions": 0, "timeouts": 0},
            "ok=1/2 retried=0 dropped=1",
        ),
    ],
    ids=("retried-turn", "dropped-turn"),
)
def test_per_game_protocol_metric_counts_retried_and_dropped_turns(
    tmp_path, monkeypatch, capsys, first_code, per_game, line
):
    from inference.agent import tool_agent

    def stub_chat(self, messages, **kwargs):
        turn = getattr(self, "_capability_stub_turn", 0)
        self._capability_stub_turn = turn + 1
        return _completion(first_code if turn == 0 else "action(['RESET'])")

    monkeypatch.setattr(tool_agent.ToolAgent, "_chat_completion", stub_chat)

    result = run_capability_gate(
        CANDIDATES["qwen36"], tmp_path, inputs=_stub_inputs(tmp_path)
    )

    assert result["stage"] == "complete"
    for game in PANEL:
        assert result["protocol_per_game"][game] == per_game
    output = capsys.readouterr().out
    for game in PANEL:
        assert f"PROTOCOL: game={game} {line}" in output
    assert "PROTOCOL_TOTAL ok_rate=0.5000" in output


def test_driver_failure_persists_partial_per_game_protocol_and_total_line(
    tmp_path, monkeypatch, capsys
):
    from inference.agent import tool_agent

    monkeypatch.setattr(
        tool_agent.ToolAgent,
        "_chat_completion",
        lambda self, messages, **kwargs: _completion("action(['RESET'])"),
    )
    inputs = _stub_inputs(tmp_path)

    async def partial_runner(benchmark):
        benchmark.games = benchmark.games[:3]
        await benchmark.run(minimal_diagnostics=True)
        raise RuntimeError("injected post-worker benchmark failure")

    inputs = CapabilityInputs(**{**vars(inputs), "benchmark_runner": partial_runner})

    result = run_capability_gate(CANDIDATES["qwen36"], tmp_path, inputs=inputs)

    assert result["stage"] == "driver_failed"
    assert tuple(result["protocol_per_game"]) == PANEL
    played = {row["source_game"] for row in result["rows"]}
    for game in PANEL:
        expected_turns = 1 if game in played else 0
        assert result["protocol_per_game"][game]["assistant_turns"] == expected_turns
    output = capsys.readouterr().out
    for game in played:
        assert f"PROTOCOL: game={game} ok=1/1 retried=0 dropped=0" in output
    assert "PROTOCOL_TOTAL ok_rate=1.0000" in output
    assert classify_candidate(result, _baseline())["state"] == "INFRA_FAILURE"


class _TerminalRun:
    def __init__(self, **overrides):
        self.game_id = "dc22"
        self.levels_completed = 1
        self.final_generated_tokens = 3
        self.history = []
        self.final_wallclock_seconds = 313.7
        self.state = "gave_up"
        for name, value in overrides.items():
            setattr(self, name, value)


def test_budget_exhausted_gave_up_row_keeps_honest_overshoot_wallclock():
    row = capability_driver._row_from_run(
        _TerminalRun(), "dc22-fdcac232", server_crashed=False
    )

    assert row["wallclock_s"] == 313.7
    assert row["state"] == "gave_up"
    assert row["timed_out"] is False


@pytest.mark.parametrize("value", [-0.1, float("inf"), float("nan")])
def test_row_rejects_negative_or_non_finite_wallclock(value):
    with pytest.raises(RuntimeError, match="invalid wallclock"):
        capability_driver._row_from_run(
            _TerminalRun(final_wallclock_seconds=value),
            "dc22-fdcac232",
            server_crashed=False,
        )
