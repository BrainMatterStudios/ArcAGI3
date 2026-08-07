"""Production-equivalent six-game driver for the sparse capability gate."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import math
import os
import pickle
import threading
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import arc_agi
import taaf.benchmark
import taaf.game_api

from capability_config import (
    CAPABILITY_ANALYZER_RUNTIME,
    CAPABILITY_HARNESS_PROOF,
    CONTEXT_WINDOW,
    GAME_BUDGET_S,
    PANEL,
    SERVE_TIMEOUT_S,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    CandidateSpec,
)
from serving_probe import collect_static_identity, probe_server, resolve_model_path


RUNTIME_ATTRIBUTE_NAMES = ("max_runtime_s_per_game", "max_runtime_s")
CAPABILITY_CONCURRENCY = 6
MAX_DRIVER_ERROR_CHARS = 4096
ANALYZER_RUNTIME = dict(CAPABILITY_ANALYZER_RUNTIME)


def _server_not_crashed() -> bool:
    return False


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _format_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    suffix = "...[truncated]"
    if len(text) > MAX_DRIVER_ERROR_CHARS:
        return text[: MAX_DRIVER_ERROR_CHARS - len(suffix)] + suffix
    return text


def collect_harness_proof(
    benchmark_path: Path,
    *,
    v7_artifact_paths: Mapping[str, Path],
    source_paths: Mapping[str, Path] | None = None,
) -> dict[str, str]:
    """Hash the exact ordinary benchmark and execution sources used at runtime."""

    from inference.agent import python_tool_sandbox, tool_agent
    from inference.framework import solver

    defaults = {
        "tool_agent": Path(inspect.getsourcefile(tool_agent) or ""),
        "solver": Path(inspect.getsourcefile(solver) or ""),
        "sandbox": Path(inspect.getsourcefile(python_tool_sandbox) or ""),
    }
    if source_paths is not None:
        defaults.update({key: Path(value) for key, value in source_paths.items()})
    if set(v7_artifact_paths) != {"patch", "config", "notebook"}:
        raise RuntimeError("v7 artifact paths must name patch, config, and notebook")
    return {
        "v7_patch_sha256": _sha256_file(Path(v7_artifact_paths["patch"])),
        "v7_config_sha256": _sha256_file(Path(v7_artifact_paths["config"])),
        "v7_notebook_sha256": _sha256_file(Path(v7_artifact_paths["notebook"])),
        "benchmark_sha256": _sha256_file(Path(benchmark_path)),
        "tool_agent_sha256": _sha256_file(defaults["tool_agent"]),
        "solver_sha256": _sha256_file(defaults["solver"]),
        "sandbox_sha256": _sha256_file(defaults["sandbox"]),
    }


@dataclass(frozen=True)
class CapabilityInputs:
    """Inject only boundaries that differ between Kaggle and local E2E tests."""

    benchmark_template: taaf.benchmark.Benchmark
    benchmark_path: Path
    environment_dir: Path
    model_path: Path
    v7_artifact_paths: Mapping[str, Path]
    harness_source_paths: Mapping[str, Path] | None = None
    collect_identity: Callable[[Path], dict[str, Any]] = collect_static_identity
    probe: Callable[[CandidateSpec, Path], dict[str, Any]] | None = None
    after_atomic_write: Callable[[Path], None] | None = None
    benchmark_runner: Callable[[taaf.benchmark.Benchmark], Any] | None = None
    server_crashed: Callable[[], bool] = _server_not_crashed


_PROTOCOL_COUNTER_KEYS = (
    "assistant_turns",
    "parseable_tool_attempts",
    "successful_tool_executions",
    "rejected_actions",
    "timeouts",
)
_ACTIVE_PROTOCOL_GAME = threading.local()


def _check_protocol_invariants(values: Mapping[str, int], scope: str) -> None:
    if not (
        values["successful_tool_executions"] <= values["parseable_tool_attempts"] <= values["assistant_turns"]
        and values["successful_tool_executions"] + values["rejected_actions"] <= values["parseable_tool_attempts"]
        and values["timeouts"] <= values["assistant_turns"]
    ):
        raise RuntimeError(f"protocol counter invariant failed for {scope}: {values}")


class _ProtocolObserver:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._values = {key: 0 for key in _PROTOCOL_COUNTER_KEYS}
        self._per_game = {
            game: {key: 0 for key in _PROTOCOL_COUNTER_KEYS} for game in PANEL
        }

    def add(self, key: str, game: str | None = None) -> None:
        with self._lock:
            self._values[key] += 1
            if game in self._per_game:
                self._per_game[game][key] += 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            values = dict(self._values)
        _check_protocol_invariants(values, "total")
        return values

    def game_snapshot(self, game: str) -> dict[str, int]:
        with self._lock:
            values = dict(self._per_game[game])
        _check_protocol_invariants(values, game)
        return values

    def per_game_snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            per_game = {game: dict(values) for game, values in self._per_game.items()}
            totals = dict(self._values)
        for game, values in per_game.items():
            _check_protocol_invariants(values, game)
        for key in _PROTOCOL_COUNTER_KEYS:
            if sum(values[key] for values in per_game.values()) > totals[key]:
                raise RuntimeError(f"per-game protocol counters exceed totals for {key}")
        return per_game


def _protocol_line(game: str, counters: Mapping[str, int]) -> str:
    turns = counters["assistant_turns"]
    ok = counters["successful_tool_executions"]
    retried = counters["rejected_actions"]
    dropped = max(0, turns - ok - retried)
    return f"PROTOCOL: game={game} ok={ok}/{turns} retried={retried} dropped={dropped}"


def _protocol_total_line(counters: Mapping[str, int]) -> str:
    rate = counters["successful_tool_executions"] / max(counters["assistant_turns"], 1)
    return f"PROTOCOL_TOTAL ok_rate={rate:.4f}"


def _sandbox_rejected(result: Any) -> bool:
    if not isinstance(result, Mapping):
        return False
    action_results = result.get("action_results")
    if not isinstance(action_results, list):
        return False
    for action_result in action_results:
        if not isinstance(action_result, Mapping):
            continue
        if not bool(action_result.get("executed")):
            return True
        requested = action_result.get("requested_count")
        executed = action_result.get("executed_count")
        if isinstance(requested, int) and isinstance(executed, int) and executed < requested:
            return True
    return False


def _attest_effective_analyzer_runtime(analyzer: Any, tool_agent: Any) -> None:
    context_parts = (
        getattr(analyzer, "_context_budget_tokens", None),
        getattr(analyzer, "_reply_reserve_tokens", None),
        getattr(analyzer, "_request_safety_margin_tokens", None),
    )
    observed = {
        "context_window": sum(context_parts)
        if all(type(value) is int for value in context_parts)
        else None,
        "temperature": getattr(analyzer, "_temperature", None),
        "top_p": getattr(analyzer, "_top_p", None),
        "top_k": getattr(tool_agent, "_LOCAL_ANALYZER_TOP_K", None),
        "pass_diversity": getattr(tool_agent, "_ANALYZER_PASS_DIVERSITY", None),
    }
    if observed != ANALYZER_RUNTIME:
        raise RuntimeError(f"effective analyzer runtime mismatch: {observed}")


@contextmanager
def _frozen_analyzer_runtime(candidate: CandidateSpec):
    analyzer_environment = {
        "LOCAL_ANALYZER_MODEL_ID": candidate.served_name,
        "INFERENCE_ANALYZER_MODEL": candidate.served_name,
        "LOCAL_ANALYZER_BASE_URL": "http://127.0.0.1:1234/v1",
        "OPENAI_BASE_URL": "http://127.0.0.1:1234/v1",
        "LOCAL_ANALYZER_PROVIDER": "vllm",
        "OPENAI_PROVIDER": "vllm",
        "LOCAL_ANALYZER_CONTEXT_WINDOW": str(CONTEXT_WINDOW),
        "LOCAL_ANALYZER_TEMPERATURE": str(TEMPERATURE),
        "LOCAL_ANALYZER_TOP_P": str(TOP_P),
        "LOCAL_ANALYZER_TOP_K": str(TOP_K),
        "ANALYZER_PASS_DIVERSITY": "0",
    }
    analyzer_globals = {
        "_LOCAL_ANALYZER_CONTEXT_WINDOW": CONTEXT_WINDOW,
        "_LOCAL_ANALYZER_TEMPERATURE": TEMPERATURE,
        "_LOCAL_ANALYZER_TOP_P": TOP_P,
        "_LOCAL_ANALYZER_TOP_K": TOP_K,
        "_ANALYZER_PASS_DIVERSITY": False,
    }
    original_environment: dict[str, str | None] = {}
    original_analyzer_globals: dict[str, Any] = {}
    analyzer_tool_agent = None
    try:
        original_environment = {
            key: os.environ.get(key) for key in analyzer_environment
        }
        os.environ.update(analyzer_environment)
        from inference.agent import tool_agent as analyzer_tool_agent

        for key, value in analyzer_globals.items():
            original_analyzer_globals[key] = getattr(analyzer_tool_agent, key)
            setattr(analyzer_tool_agent, key, value)
        if any(
            getattr(analyzer_tool_agent, key) != value
            for key, value in analyzer_globals.items()
        ):
            raise RuntimeError("could not enforce frozen analyzer runtime")
        yield analyzer_tool_agent
    finally:
        try:
            if analyzer_tool_agent is not None:
                for key, value in original_analyzer_globals.items():
                    setattr(analyzer_tool_agent, key, value)
        finally:
            for key, value in original_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


class _Instrumentation:
    """Observe the real analyzer/tool/sandbox calls and restore them exactly."""

    def __init__(self, observer: _ProtocolObserver) -> None:
        self.observer = observer
        self._originals: tuple[Any, ...] | None = None

    def __enter__(self) -> "_Instrumentation":
        from inference.agent import python_tool_sandbox, tool_agent

        agent_cls = tool_agent.ToolAgent
        original_chat = agent_cls._chat_completion
        original_python = agent_cls._run_python_tool
        original_sandbox_module = python_tool_sandbox.run_sandboxed_python
        original_sandbox_alias = tool_agent.run_sandboxed_python
        observer = self.observer

        def observed_chat(instance: Any, *args: Any, **kwargs: Any) -> Any:
            game = getattr(instance, "_capability_game_id", None)
            observer.add("assistant_turns", game)
            try:
                result = original_chat(instance, *args, **kwargs)
            except Exception as exc:
                if "timeout" in type(exc).__name__.casefold() or "timed out" in str(exc).casefold():
                    observer.add("timeouts", game)
                raise
            return result

        def observed_python(instance: Any, *args: Any, **kwargs: Any) -> Any:
            game = getattr(instance, "_capability_game_id", None)
            observer.add("parseable_tool_attempts", game)
            previous = getattr(_ACTIVE_PROTOCOL_GAME, "game", None)
            _ACTIVE_PROTOCOL_GAME.game = game
            try:
                return original_python(instance, *args, **kwargs)
            finally:
                _ACTIVE_PROTOCOL_GAME.game = previous

        def observed_sandbox(*args: Any, **kwargs: Any) -> Any:
            game = getattr(_ACTIVE_PROTOCOL_GAME, "game", None)
            result = original_sandbox_module(*args, **kwargs)
            error = str(result.get("error", "") if isinstance(result, Mapping) else "")
            if "timed out" in error.casefold():
                observer.add("timeouts", game)
            elif _sandbox_rejected(result):
                observer.add("rejected_actions", game)
            elif isinstance(result, Mapping) and not error:
                observer.add("successful_tool_executions", game)
            return result

        agent_cls._chat_completion = observed_chat
        agent_cls._run_python_tool = observed_python
        python_tool_sandbox.run_sandboxed_python = observed_sandbox
        tool_agent.run_sandboxed_python = observed_sandbox
        self._originals = (
            agent_cls,
            original_chat,
            original_python,
            python_tool_sandbox,
            original_sandbox_module,
            tool_agent,
            original_sandbox_alias,
        )
        return self

    def __exit__(self, *_exc: Any) -> None:
        assert self._originals is not None
        agent_cls, original_chat, original_python, sandbox_module, original_sandbox_module, tool_agent, original_sandbox_alias = self._originals
        agent_cls._chat_completion = original_chat
        agent_cls._run_python_tool = original_python
        sandbox_module.run_sandboxed_python = original_sandbox_module
        tool_agent.run_sandboxed_python = original_sandbox_alias


def _atomic_json(path: Path, value: Mapping[str, Any], after_write: Callable[[Path], None] | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    if after_write is not None:
        after_write(path)


def _frozen_config(harness_proof: Mapping[str, str]) -> dict[str, Any]:
    return {
        "panel": list(PANEL),
        "game_budget_s": GAME_BUDGET_S,
        "serve_timeout_s": SERVE_TIMEOUT_S,
        "context_window": CONTEXT_WINDOW,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "analyzer_runtime": dict(ANALYZER_RUNTIME),
        "harness_proof": dict(harness_proof),
    }


def _versioned_panel_ids(environment_dir: Path) -> dict[str, str]:
    root = Path(environment_dir).resolve()
    arcade = arc_agi.Arcade(
        operation_mode=arc_agi.OperationMode.OFFLINE,
        environments_dir=str(root),
    )
    resolved: dict[str, list[str]] = {game: [] for game in PANEL}
    for environment in arcade.available_environments:
        versioned_id = str(environment.game_id)
        for game in PANEL:
            if versioned_id.startswith(f"{game}-"):
                resolved[game].append(versioned_id)
    bad = {game: ids for game, ids in resolved.items() if len(ids) != 1}
    if bad:
        raise RuntimeError(f"panel environments must resolve exactly once: {bad}")
    return {game: resolved[game][0] for game in PANEL}


def _runtime_attestation(solver: Any) -> dict[str, Any]:
    attributes = {
        name: float(getattr(solver, name))
        for name in RUNTIME_ATTRIBUTE_NAMES
        if hasattr(solver, name)
    }
    if not attributes or any(value != float(GAME_BUDGET_S) for value in attributes.values()):
        raise RuntimeError(f"per-game runtime attestation failed: {attributes}")
    if getattr(solver, "concurrency", None) != CAPABILITY_CONCURRENCY:
        raise RuntimeError("capability concurrency attestation failed")
    return {
        "solver_class": type(solver).__name__,
        "concurrency": CAPABILITY_CONCURRENCY,
        "per_game_runtime_attributes": attributes,
    }


def build_capability_benchmark(
    template: taaf.benchmark.Benchmark,
    environment_dir: Path,
) -> tuple[taaf.benchmark.Benchmark, Mapping[str, Any]]:
    """Clone only the ordinary duck solver and replace its run geometry."""

    versioned_ids = _versioned_panel_ids(Path(environment_dir))
    spec = taaf.game_api.ArcadeSpec(
        operation_mode=arc_agi.OperationMode.OFFLINE,
        environments_dir=str(Path(environment_dir).resolve()),
    )
    games = [
        taaf.game_api.GameAPI(
            env_name=versioned_ids[game],
            external_game_id=game,
            arcade_spec=spec,
        )
        for game in PANEL
    ]
    solver = copy.deepcopy(template.solver)
    if solver is None:
        raise RuntimeError("ordinary duck benchmark has no solver")
    solver.concurrency = CAPABILITY_CONCURRENCY
    for name in RUNTIME_ATTRIBUTE_NAMES:
        if hasattr(solver, name):
            setattr(solver, name, GAME_BUDGET_S)
    attestation = _runtime_attestation(solver)
    benchmark = taaf.benchmark.Benchmark(
        label="capability-gate",
        games=games,
        solver=solver,
        n_passes=1,
        game_weights=None,
    )
    return benchmark, attestation


def _default_inputs(candidate: CandidateSpec, working_dir: Path) -> CapabilityInputs:
    bundle = Path(os.environ.get("TAAF_KAGGLE_BUNDLE_DIR", "")).resolve()
    benchmark_path = bundle / "benchmark_initial.pkl"
    if not benchmark_path.is_file():
        raise RuntimeError("TAAF_KAGGLE_BUNDLE_DIR has no benchmark_initial.pkl")
    with benchmark_path.open("rb") as handle:
        benchmark_template = pickle.load(handle)
    environment_dir = Path(
        os.environ.get(
            "ARC_ENVIRONMENTS_DIR",
            "/kaggle/input/arc-prize-2026-arc-agi-3/environment_files",
        )
    )
    roots = [Path(item) for item in os.environ.get("CAPABILITY_MODEL_ROOTS", "/kaggle/input").split(os.pathsep) if item]
    model_path = resolve_model_path(candidate, roots)

    pid_path = working_dir / "vllm-openai-server.pid"

    def process_crashed() -> bool:
        try:
            pid = int(pid_path.read_text().strip())
            os.kill(pid, 0)
        except (OSError, ValueError):
            return True
        return False

    def production_probe(spec: CandidateSpec, resolved_path: Path) -> dict[str, Any]:
        pid = int(pid_path.read_text().strip())

        class Process:
            def __init__(self, process_id: int) -> None:
                self.pid = process_id

            def poll(self) -> int | None:
                try:
                    os.kill(self.pid, 0)
                except OSError:
                    return 1
                return None

        process = Process(pid)
        cmdline_path = Path("/proc") / str(pid) / "cmdline"
        log_path = working_dir / "vllm-openai-server.log"
        launch_timestamp = float(os.environ["CAPABILITY_SERVE_STARTED_MONOTONIC"])
        return probe_server(
            "http://127.0.0.1:1234/v1",
            spec,
            process=process,
            cmdline_reader=lambda: [
                item.decode("utf-8", errors="replace")
                for item in cmdline_path.read_bytes().split(b"\0")
                if item
            ],
            log_reader=lambda: log_path.read_text(encoding="utf-8", errors="replace"),
            startup_started_at=launch_timestamp,
            timeout_s=30.0,
            model_path=resolved_path,
        )

    return CapabilityInputs(
        benchmark_template=benchmark_template,
        benchmark_path=benchmark_path,
        environment_dir=environment_dir,
        model_path=model_path,
        v7_artifact_paths={
            "patch": Path(
                os.environ.get(
                    "CAPABILITY_V7_PATCH_PATH", bundle / "duck_patches.py"
                )
            ),
            "config": Path(
                os.environ.get(
                    "CAPABILITY_V7_CONFIG_PATH", bundle / "patch_closure_config.py"
                )
            ),
            "notebook": Path(
                os.environ.get(
                    "CAPABILITY_V7_NOTEBOOK_PATH", bundle / "rig-base.ipynb"
                )
            ),
        },
        probe=production_probe,
        server_crashed=process_crashed,
    )


def _row_from_run(run: Any, environment_id: str, *, server_crashed: bool) -> dict[str, Any]:
    levels = getattr(run, "levels_completed", None)
    final_tokens = getattr(run, "final_generated_tokens", None)
    history = getattr(run, "history", None)
    wallclock = getattr(run, "final_wallclock_seconds", None)
    state = getattr(run, "state", None)
    if type(levels) is not int or levels < 0:
        raise RuntimeError("game row has non-integer levels_completed")
    if type(final_tokens) is not int or final_tokens < 0 or not isinstance(history, list):
        raise RuntimeError("game row has invalid token evidence")
    tokens = final_tokens
    for record in history:
        value = getattr(record, "generated_tokens", None)
        if type(value) is not int or value < 0:
            raise RuntimeError("game row has non-integer generated tokens")
        tokens += value
    if isinstance(wallclock, bool) or not isinstance(wallclock, (int, float)):
        raise RuntimeError("game row has invalid wallclock")
    wallclock = float(wallclock)
    # The harness checks the runtime cap only between turns and stamps the full
    # elapsed time at finish_game, so a budget-exhausted game legitimately
    # records wallclock above GAME_BUDGET_S (bounded by one remaining-time
    # clamped analyzer call plus one sandbox execution). Record the honest
    # value; the classifier applies the budget-plus-slack bound.
    if not math.isfinite(wallclock) or wallclock < 0:
        raise RuntimeError("game row has invalid wallclock")
    if state not in {"won", "gave_up", "cancelled", "crashed"}:
        raise RuntimeError(f"game row is not terminal: {state!r}")
    game_id = str(getattr(run, "game_id", ""))
    if game_id not in PANEL:
        raise RuntimeError(f"game row has unexpected base id: {game_id!r}")
    return {
        "source_game": game_id,
        "game_id": game_id,
        "environment_id": environment_id,
        "levels_completed": levels,
        "generated_tokens": tokens,
        "wallclock_s": wallclock,
        "state": state,
        "timed_out": False,
        "server_crashed": server_crashed,
    }


def _run_coroutine(coroutine: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    output: list[Any] = []
    failure: list[BaseException] = []

    def target() -> None:
        try:
            output.append(asyncio.run(coroutine))
        except BaseException as exc:  # propagate into the notebook thread
            failure.append(exc)

    thread = threading.Thread(target=target, daemon=False)
    thread.start()
    thread.join()
    if failure:
        raise failure[0]
    return output[0] if output else None


def run_capability_gate(
    candidate: CandidateSpec,
    working_dir: Path,
    *,
    inputs: CapabilityInputs | None = None,
) -> dict[str, Any]:
    """Run the authenticated ordinary-duck capability panel and persist evidence."""

    if not isinstance(candidate, CandidateSpec):
        raise TypeError("candidate must be a CandidateSpec")
    working_path = Path(working_dir).resolve()
    output_path = working_path / "capability_result.json"
    runtime = inputs or _default_inputs(candidate, working_path)
    lock = threading.RLock()
    rows_by_game: dict[str, dict[str, Any]] = {}
    observer = _ProtocolObserver()

    identity = runtime.collect_identity(Path(runtime.model_path))
    try:
        harness_proof = collect_harness_proof(
            runtime.benchmark_path,
            v7_artifact_paths=runtime.v7_artifact_paths,
            source_paths=runtime.harness_source_paths,
        )
    except Exception as exc:
        result = {
            "stage": "identity_observed",
            "candidate": candidate.key,
            "identity": identity,
            "config": _frozen_config({}),
            "serve": {"healthy": False, "server_crashed": False, "cpu_offload": False},
            "harness_error": _format_error(
                RuntimeError(f"harness identity could not be collected: {exc}")
            ),
        }
        _atomic_json(output_path, result, runtime.after_atomic_write)
        return result

    result: dict[str, Any] = {
        "stage": "identity_observed",
        "candidate": candidate.key,
        "identity": identity,
        "config": _frozen_config(harness_proof),
        "serve": {"healthy": False, "server_crashed": False, "cpu_offload": False},
    }
    _atomic_json(output_path, result, runtime.after_atomic_write)
    if harness_proof != dict(CAPABILITY_HARNESS_PROOF):
        result["harness_error"] = "RuntimeError: harness identity mismatch"
        _atomic_json(output_path, result, runtime.after_atomic_write)
        return result

    try:
        if runtime.probe is None:
            raise RuntimeError("authenticated serve probe is required")
        result["serve"] = runtime.probe(candidate, Path(runtime.model_path))
        result["stage"] = "serve_verified"
        _atomic_json(output_path, result, runtime.after_atomic_write)
    except Exception as exc:
        crashed = runtime.server_crashed()
        if not isinstance(crashed, bool):
            raise RuntimeError("server crash observer did not return bool") from exc
        result["serve"] = {
            "healthy": False,
            "server_crashed": crashed,
            "cpu_offload": False,
        }
        result["probe_error"] = _format_error(exc)
        _atomic_json(output_path, result, runtime.after_atomic_write)
        return result

    try:
        benchmark, attestation = build_capability_benchmark(
            runtime.benchmark_template, Path(runtime.environment_dir)
        )
    except Exception as exc:
        result["rows"] = []
        result["protocol"] = observer.snapshot()
        result["protocol_per_game"] = observer.per_game_snapshot()
        result["driver_error"] = _format_error(exc)
        result["stage"] = "driver_failed"
        _atomic_json(output_path, result, runtime.after_atomic_write)
        return result
    benchmark.job_dir = working_path
    result["config"]["benchmark"] = attestation
    environment_ids = {
        str(game.external_game_id): str(game.env_name) for game in benchmark.games
    }

    original_make_analyzer = benchmark.solver._make_analyzer

    def tagged_make_analyzer(game: Any, index: Any, *args: Any, **kwargs: Any) -> Any:
        analyzer = original_make_analyzer(game, index, *args, **kwargs)
        run = getattr(game, "game_run", None)
        game_id = str(getattr(run, "game_id", "") or getattr(game, "external_game_id", ""))
        if game_id in environment_ids:
            analyzer._capability_game_id = game_id
        return analyzer

    benchmark.solver._make_analyzer = tagged_make_analyzer

    from taaf.game import Game

    original_finish = Game.finish_game
    def persist_terminal(game: Any, *args: Any, **kwargs: Any) -> Any:
        returned = original_finish(game, *args, **kwargs)
        run = getattr(game, "game_run", None)
        game_id = str(getattr(run, "game_id", ""))
        if game_id in environment_ids:
            crashed = runtime.server_crashed()
            if not isinstance(crashed, bool):
                raise RuntimeError("server crash observer did not return bool")
            row = _row_from_run(run, environment_ids[game_id], server_crashed=crashed)
            with lock:
                rows_by_game[game_id] = row
                result["rows"] = [rows_by_game[panel_game] for panel_game in PANEL if panel_game in rows_by_game]
                result["protocol"] = observer.snapshot()
                result["protocol_per_game"] = observer.per_game_snapshot()
                result["stage"] = "driver_running"
                _atomic_json(output_path, result, runtime.after_atomic_write)
            print(_protocol_line(game_id, observer.game_snapshot(game_id)), flush=True)
        return returned

    try:
        with _frozen_analyzer_runtime(candidate) as analyzer_tool_agent:
            Game.finish_game = persist_terminal
            preflight_analyzer = benchmark.solver._make_analyzer(
                benchmark.games[0], 0, pass_index=0
            )
            _attest_effective_analyzer_runtime(
                preflight_analyzer, analyzer_tool_agent
            )
            with _Instrumentation(observer):
                runner = runtime.benchmark_runner
                if runner is None:
                    _run_coroutine(
                        benchmark.run(
                            soft_end_time=None,
                            runtime_environment=None,
                            minimal_diagnostics=True,
                        )
                    )
                else:
                    value = runner(benchmark)
                    if asyncio.iscoroutine(value):
                        _run_coroutine(value)
        with lock:
            result["rows"] = [rows_by_game[game] for game in PANEL if game in rows_by_game]
            result["protocol"] = observer.snapshot()
            result["protocol_per_game"] = observer.per_game_snapshot()
            if len(result["rows"]) != len(PANEL):
                raise RuntimeError(f"benchmark produced {len(result['rows'])}/{len(PANEL)} terminal rows")
            result["stage"] = "complete"
            _atomic_json(output_path, result, runtime.after_atomic_write)
        print(_protocol_total_line(result["protocol"]), flush=True)
        return result
    except Exception as exc:
        with lock:
            result["rows"] = [rows_by_game[game] for game in PANEL if game in rows_by_game]
            result["protocol"] = observer.snapshot()
            result["protocol_per_game"] = observer.per_game_snapshot()
            result["driver_error"] = _format_error(exc)
            result["stage"] = "driver_failed"
            _atomic_json(output_path, result, runtime.after_atomic_write)
        print(_protocol_total_line(result["protocol"]), flush=True)
        return result
    finally:
        Game.finish_game = original_finish
