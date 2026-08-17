"""Adversarial tests for the opt-in Stage 1 harness adapter."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pytest


class _Dispatch:
    def __init__(self, content: str, step_executed: bool = False) -> None:
        self.content = content
        self.step_executed = step_executed


def _module():
    try:
        return importlib.import_module("submission._qwen38_stage1.stage1_patch")
    except ModuleNotFoundError:
        pytest.fail("the approved Stage 1 adapter API is missing")


def _fake_modules():
    class BaseAgent:
        marker = object()

        def _tools(self, state_path: Path):
            return [{"legacy": str(state_path)}]

    class Session:
        def play(self):
            return "played"

        def _execute_action(self, action, **kwargs):
            return {"action": action, **kwargs}

        def _execute_auto_reset(self):
            return "reset"

        def step_env(self, arguments):
            return dict(arguments)

    def sandbox(**kwargs):
        return dict(kwargs)

    sandbox._outer_marker = True
    tool_agent = SimpleNamespace(
        ToolAgent=BaseAgent,
        run_sandboxed_python=sandbox,
        _ToolDispatchResult=_Dispatch,
    )
    solver = SimpleNamespace(ToolAgent=BaseAgent, _HarnessGameSession=Session)
    sandbox_module = SimpleNamespace(
        run_sandboxed_python=sandbox,
        _SANDBOX_BOOTSTRAP=(
            "runtime_globals = {}\n"
            "def _refresh_state(state_payload):\n"
            "    action_result = {}\n"
            "    runtime_globals[\"last_action_result\"] = action_result\n"
        ),
    )
    return tool_agent, solver, sandbox_module


def _empty_update(revision: int = 0) -> dict[str, object]:
    return {
        "schema_version": 1,
        "base_revision": revision,
        "observed_through_transition": 0,
        "operations": [],
        "used_item_ids": [],
        "planned_action_prefix": [],
        "predicted_effect": "",
    }


def _transaction_modules(behavior: str = "clean"):
    holder: dict[str, object] = {"behavior": behavior, "sandbox_calls": 0}

    def sandbox(*, code, timeout_seconds, initial_state, action_handler):
        holder["sandbox_calls"] = int(holder["sandbox_calls"]) + 1
        holder["initial_state"] = initial_state
        if holder["behavior"] == "error":
            return {"error": "sandbox failed", "stdout": "", "action_results": []}
        if holder["behavior"] == "action_error":
            handled = action_handler([{"action": "UP"}])
            result = dict(handled["action_result"])
            return {"error": "failed after action", "stdout": "", "action_results": [result]}
        return {"stdout": "ok", "action_results": []}

    sandbox._outer_marker = "preserved"

    class BaseAgent:
        def __init__(self):
            self._summarized_knowledge = {"world_model": "obsolete"}
            self._history_messages = []
            self._session_total_tokens = 0
            self._session_generated_tokens = 0
            self._last_step_summary = None
            self._last_action_result = None

        def _ensure_session(self, state_path):
            self._base_session_path = state_path

        def _tools(self, state_path):
            return [{"type": "function", "function": {"name": "python", "description": "legacy"}}]

        def _build_user_prompt(self, *args, **kwargs):
            return (
                "Working world model carried from earlier turns:\n"
                "- World model: obsolete\n"
                "Only tool: `python`. It receives `current_frame` and `action(actions)`.\n"
                "Keep useful structural guidance.\n"
                "end of world model."
            )

        def _run_python_tool(self, state_path, arguments):
            result = tool_agent.run_sandboxed_python(
                code=arguments["code"],
                timeout_seconds=1,
                initial_state={"current_frame": {}, "history": [], "valid_actions": []},
                action_handler=lambda actions: {
                    "action_result": {"executed": True, "action_name": "UP"},
                    "state": {"current_frame": {}, "history": [], "valid_actions": []},
                },
            )
            return _Dispatch(
                json.dumps(result, sort_keys=True),
                step_executed=any(item.get("executed") for item in result.get("action_results", [])),
            )

        def _dispatch_tool(self, state_path, name, arguments):
            if name == "python":
                return self._run_python_tool(state_path, arguments)
            return _Dispatch(json.dumps({"error": "unknown"}))

        def _chat_completion(self, messages, **kwargs):
            return SimpleNamespace(
                message=holder.get("chat_message", {"content": ""}),
                finish_reason="tool_calls",
                usage={},
            )

        def analyze(self, state_path, *args, **kwargs):
            self._ensure_session(state_path)
            self._chat_completion([], tools=[{"type": "function"}])
            return SimpleNamespace(step_executed=False, retryable_failure=False)

    class Session:
        def play(self):
            return None

        def _execute_action(self, action, **kwargs):
            return {"executed": True, "action_name": "UP", **kwargs}

        def _execute_auto_reset(self):
            return None

        def step_env(self, arguments):
            return {"executed": True, "requested_count": len(arguments.get("actions", []))}

    tool_agent = SimpleNamespace(
        ToolAgent=BaseAgent,
        run_sandboxed_python=sandbox,
        _ToolDispatchResult=_Dispatch,
    )
    solver = SimpleNamespace(ToolAgent=BaseAgent, _HarnessGameSession=Session)
    sandbox_module = SimpleNamespace(
        run_sandboxed_python=sandbox,
        _SANDBOX_BOOTSTRAP=(
            "from types import SimpleNamespace\n"
            "runtime_globals = {\n    \"result\": None,\n}\n"
            "def _refresh_state(state_payload):\n"
            "    runtime_globals[\"last_action_result\"] = action_result\n"
        ),
    )
    holder["tool_agent"] = tool_agent
    holder["solver"] = solver
    holder["sandbox"] = sandbox_module
    return holder


def test_disabled_install_is_an_exact_noop(tmp_path: Path) -> None:
    module = _module()
    tool_agent, solver, sandbox = _fake_modules()
    identities = (
        tool_agent.ToolAgent,
        solver.ToolAgent,
        solver._HarnessGameSession.play,
        solver._HarnessGameSession._execute_action,
        solver._HarnessGameSession._execute_auto_reset,
        solver._HarnessGameSession.step_env,
        tool_agent.run_sandboxed_python,
        sandbox.run_sandboxed_python,
        sandbox._SANDBOX_BOOTSTRAP,
    )
    environment = dict(os.environ)
    artifact_root = tmp_path / "must-not-exist"

    assert module.install(
        enabled=False,
        tool_agent_module=tool_agent,
        solver_module=solver,
        sandbox_module=sandbox,
        artifact_root=artifact_root,
    ) is False

    assert identities == (
        tool_agent.ToolAgent,
        solver.ToolAgent,
        solver._HarnessGameSession.play,
        solver._HarnessGameSession._execute_action,
        solver._HarnessGameSession._execute_auto_reset,
        solver._HarnessGameSession.step_env,
        tool_agent.run_sandboxed_python,
        sandbox.run_sandboxed_python,
        sandbox._SANDBOX_BOOTSTRAP,
    )
    assert dict(os.environ) == environment
    assert not artifact_root.exists()


def test_enabled_install_subclasses_effective_agent_and_is_idempotent(tmp_path: Path) -> None:
    module = _module()
    tool_agent, solver, sandbox = _fake_modules()
    base = tool_agent.ToolAgent

    assert module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=solver,
        sandbox_module=sandbox,
        artifact_root=tmp_path,
    ) is True

    installed = tool_agent.ToolAgent
    assert installed is solver.ToolAgent
    assert issubclass(installed, base)
    assert installed.marker is base.marker
    assert installed.__name__ == "Stage1ToolAgent"
    first_seams = (
        installed,
        solver._HarnessGameSession.play,
        solver._HarnessGameSession._execute_action,
        solver._HarnessGameSession._execute_auto_reset,
        solver._HarnessGameSession.step_env,
        tool_agent.run_sandboxed_python,
        sandbox.run_sandboxed_python,
    )

    assert module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=solver,
        sandbox_module=sandbox,
        artifact_root=tmp_path,
    ) is False
    assert first_seams == (
        tool_agent.ToolAgent,
        solver._HarnessGameSession.play,
        solver._HarnessGameSession._execute_action,
        solver._HarnessGameSession._execute_auto_reset,
        solver._HarnessGameSession.step_env,
        tool_agent.run_sandboxed_python,
        sandbox.run_sandboxed_python,
    )


def test_tool_schema_requires_exact_code_and_allows_shallow_state_update(tmp_path: Path) -> None:
    module = _module()
    tool_agent, solver, sandbox = _fake_modules()
    assert module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=solver,
        sandbox_module=sandbox,
        artifact_root=tmp_path,
    )

    schema = tool_agent.ToolAgent()._tools(tmp_path / "state.json")

    assert len(schema) == 1
    function = schema[0]["function"]
    assert function["name"] == "python"
    parameters = function["parameters"]
    assert parameters["type"] == "object"
    assert parameters["required"] == ["code"]
    assert parameters["additionalProperties"] is False
    assert parameters["properties"]["code"]["type"] == "string"
    update = parameters["properties"]["state_update"]
    assert update["type"] == "object"
    assert update["additionalProperties"] is False
    assert set(update["required"]) == {
        "schema_version",
        "base_revision",
        "observed_through_transition",
        "operations",
        "used_item_ids",
        "planned_action_prefix",
        "predicted_effect",
    }
    assert update["properties"]["operations"]["type"] == "array"


def test_shallow_schema_publishes_host_bounds_without_claiming_deep_authority(tmp_path: Path) -> None:
    module = _module()
    tool_agent, solver, sandbox = _fake_modules()
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=solver,
        sandbox_module=sandbox,
        artifact_root=tmp_path,
    )

    properties = tool_agent.ToolAgent()._tools(tmp_path / "state.json")[0]["function"]["parameters"]["properties"]

    assert properties["code"]["minLength"] == 1
    update = properties["state_update"]["properties"]
    assert update["operations"] == {"type": "array", "maxItems": 6}
    assert update["used_item_ids"] == {"type": "array", "maxItems": 6}
    assert update["planned_action_prefix"] == {"type": "array", "maxItems": 8}
    assert update["predicted_effect"] == {"type": "string", "maxLength": 240}


def test_native_and_markup_calls_prepare_the_same_exact_arguments() -> None:
    module = _module()
    update = _empty_update()
    native = {
        "tool_calls": [{
            "id": "native-1",
            "type": "function",
            "function": {
                "name": "python",
                "arguments": json.dumps({"code": "print(1)", "state_update": update}),
            },
        }]
    }
    markup = {
        "content": (
            "<tool_call><function=python>"
            "<parameter=code>print(1)</parameter>"
            f"<parameter=state_update>{json.dumps(update)}</parameter>"
            "</function></tool_call>"
        )
    }

    prepared_native = module.prepare_tool_calls(native)
    prepared_markup = module.prepare_tool_calls(markup)

    assert prepared_native.poisoned is False
    assert prepared_markup.poisoned is False
    assert prepared_native.source == "native"
    assert prepared_markup.source == "markup"
    assert json.loads(prepared_native.tool_calls[0]["function"]["arguments"]) == {
        "code": "print(1)",
        "state_update": update,
    }
    assert json.loads(prepared_markup.tool_calls[0]["function"]["arguments"]) == {
        "code": "print(1)",
        "state_update": update,
    }


@pytest.mark.parametrize(
    "message",
    [
        {
            "tool_calls": [{
                "id": "duplicate-json",
                "type": "function",
                "function": {
                    "name": "python",
                    "arguments": '{"code":"pass","state_update":{},"state_update":{}}',
                },
            }]
        },
        {
            "content": (
                "<tool_call><function=python>"
                "<parameter=code>pass</parameter><parameter=code>print(1)</parameter>"
                "</function></tool_call>"
            )
        },
        {
            "tool_calls": [
                {
                    "id": "first",
                    "type": "function",
                    "function": {
                        "name": "python",
                        "arguments": json.dumps({"code": "pass", "state_update": _empty_update()}),
                    },
                },
                {
                    "id": "second",
                    "type": "function",
                    "function": {
                        "name": "python",
                        "arguments": json.dumps({"code": "pass", "state_update": _empty_update()}),
                    },
                },
            ]
        },
    ],
    ids=["duplicate-native-key", "duplicate-markup-parameter", "two-update-calls"],
)
def test_malformed_or_duplicate_update_responses_are_poisoned_as_a_unit(message) -> None:
    prepared = _module().prepare_tool_calls(message)

    assert prepared.poisoned is True
    assert prepared.errors
    assert prepared.tool_calls


def test_second_update_bearing_response_in_one_turn_is_poisoned() -> None:
    message = {
        "tool_calls": [{
            "id": "later",
            "type": "function",
            "function": {
                "name": "python",
                "arguments": json.dumps({"code": "pass", "state_update": _empty_update()}),
            },
        }]
    }

    prepared = _module().prepare_tool_calls(message, update_already_seen=True)

    assert prepared.poisoned is True
    assert "earlier" in " ".join(prepared.errors)


def test_chat_prescan_poison_blocks_every_dispatch_before_code(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    tool_agent = holder["tool_agent"]
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path,
    )
    holder["chat_message"] = {
        "tool_calls": [
            {
                "id": "bad",
                "type": "function",
                "function": {"name": "python", "arguments": '{"code":"pass","code":"act"}'},
            },
            {
                "id": "would-act",
                "type": "function",
                "function": {"name": "python", "arguments": '{"code":"pass"}'},
            },
        ]
    }
    agent = tool_agent.ToolAgent()
    response = agent._chat_completion([], tools=[])
    state_path = tmp_path / "poison_state.json"

    results = []
    for call in response.message["tool_calls"]:
        function = call["function"]
        results.append(
            agent._dispatch_tool(state_path, function["name"], json.loads(function["arguments"]))
        )

    assert holder["sandbox_calls"] == 0
    assert all("rejected before dispatch" in result.content for result in results)


def test_transaction_compiles_before_apply_and_rolls_back_only_before_action(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    tool_agent = holder["tool_agent"]
    assert module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path,
    )
    agent = tool_agent.ToolAgent()
    state_path = tmp_path / "session_state.json"

    syntax = agent._run_python_tool(
        state_path,
        {"code": "if", "state_update": _empty_update()},
    )
    assert "syntax" in syntax.content.lower()
    assert holder["sandbox_calls"] == 0
    assert agent._stage1_public_state(state_path)["revision"] == 0

    clean = agent._run_python_tool(
        state_path,
        {"code": "pass", "state_update": _empty_update()},
    )
    assert json.loads(clean.content)["state_update"] == {"accepted": True, "revision": 1}
    assert agent._stage1_public_state(state_path)["revision"] == 1

    holder["behavior"] = "error"
    failed = agent._run_python_tool(
        state_path,
        {"code": "pass", "state_update": _empty_update(1)},
    )
    assert "sandbox failed" in failed.content
    assert agent._stage1_public_state(state_path)["revision"] == 1

    holder["behavior"] = "action_error"
    retained = agent._run_python_tool(
        state_path,
        {"code": "pass", "state_update": _empty_update(1)},
    )
    assert retained.step_executed is True
    assert json.loads(retained.content)["state_update"] == {"accepted": True, "revision": 2}
    assert agent._stage1_public_state(state_path)["revision"] == 2


def test_prompt_uses_compact_typed_state_and_suppresses_obsolete_prose(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    tool_agent = holder["tool_agent"]
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path,
    )
    agent = tool_agent.ToolAgent()
    state_path = tmp_path / "prompt_state.json"
    agent._ensure_session(state_path)

    prompt = agent._build_user_prompt(0, valid_actions=["UP"])

    assert "STAGE1_AGENT_STATE" in prompt
    assert '"revision":0' in prompt
    assert "agent_state" in prompt
    assert "world model" not in prompt.lower()
    assert "obsolete" not in prompt.lower()
    assert "Keep useful structural guidance." in prompt


def test_full_state_path_not_parent_is_the_agent_session_boundary(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    tool_agent = holder["tool_agent"]
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path,
    )
    agent = tool_agent.ToolAgent()
    first = tmp_path / "shared" / "first_state.json"
    second = tmp_path / "shared" / "second_state.json"
    agent._ensure_session(first)
    agent._history_messages = [{"role": "user", "content": "private first session"}]
    agent._session_total_tokens = 99

    agent._ensure_session(second)

    assert agent._history_messages == []
    assert agent._session_total_tokens == 0
    assert agent._stage1_public_state(first)["revision"] == 0
    assert agent._stage1_public_state(second)["revision"] == 0


def test_sandbox_seam_refreshes_readonly_agent_state_without_secret_fields(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    tool_agent = holder["tool_agent"]
    sandbox = holder["sandbox"]
    original = sandbox.run_sandboxed_python
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=sandbox,
        artifact_root=tmp_path,
    )

    agent = tool_agent.ToolAgent()
    result = agent._run_python_tool(
        tmp_path / "sandbox_state.json",
        {"code": "pass", "state_update": _empty_update()},
    )

    assert result.content
    assert sandbox.run_sandboxed_python is tool_agent.run_sandboxed_python
    assert sandbox.run_sandboxed_python is not original
    assert sandbox.run_sandboxed_python._outer_marker == "preserved"
    state = holder["initial_state"]["agent_state"]
    assert state["revision"] == 1
    serialized = json.dumps(state, sort_keys=True).lower()
    assert "capability" not in serialized
    assert "recovery" not in serialized
    assert "hmac" not in serialized
    bootstrap = sandbox._SANDBOX_BOOTSTRAP
    assert "MappingProxyType" in bootstrap
    assert 'runtime_globals["agent_state"]' in bootstrap


def test_host_batch_cap_rejects_33_before_original_step_env(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    session_cls = holder["solver"]._HarnessGameSession
    original = session_cls.step_env
    original._outer_step_marker = True
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path,
    )
    session = session_cls()

    rejected = session.step_env({"actions": [{"action": "UP"}] * 33})
    accepted = session.step_env({"actions": [{"action": "UP"}] * 32})

    assert rejected["executed"] is False
    assert rejected["requested_count"] == 33
    assert "32" in rejected["error"]
    assert accepted["executed"] is True
    assert session_cls.step_env._outer_step_marker is True


def test_play_records_and_seals_unique_append_only_session_artifacts(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0, 0], [0, 0]]

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            action = SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            self._execute_action(action, batch_index=1, batch_size=1)

        def _execute_action(self, action, **kwargs):
            self.grid = [[1, 0], [0, 0]]
            return {
                "executed": True,
                "action_name": action.id.name,
                "action_data": {},
                "level": 1,
                "score": 0,
                "reward": 0.0,
                "board_changed": True,
                "valid_actions": ["UP", "ACTION7"],
                "done": False,
                "game_over": False,
                "level_completed": False,
                "run_complete": False,
                "batch_index": kwargs["batch_index"],
                "batch_size": kwargs["batch_size"],
            }

        def _execute_auto_reset(self):
            return None

        def step_env(self, arguments):
            return {"executed": False, "requested_count": len(arguments.get("actions", []))}

    Session.play._outer_play_marker = "kept"
    Session._execute_action._outer_action_marker = "kept"
    holder["solver"]._HarnessGameSession = Session
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    first = Session(tmp_path / "same" / "first_state.json")
    second = Session(tmp_path / "same" / "second_state.json")

    first.play()
    second.play()

    roots = [first._stage1_artifact_dir, second._stage1_artifact_dir]
    assert roots[0] != roots[1]
    assert Session.play._outer_play_marker == "kept"
    assert Session._execute_action._outer_action_marker == "kept"
    sequences = []
    for root in roots:
        manifest = json.loads((root / "manifest.json").read_text())
        assert manifest["status"] == "sealed"
        assert manifest["transition_count"] == 1
        assert manifest["event_count"] >= 3
        assert (root / "evidence" / "evidence.sqlite3").is_file()
        with sqlite3.connect(root / "evidence" / "evidence.sqlite3") as connection:
            assert connection.execute("SELECT COUNT(*) FROM transitions").fetchone()[0] == 1
        events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
        sequences.extend(event["sequence"] for event in events)
        serialized = json.dumps(events, sort_keys=True).lower()
        assert "recovery_key" not in serialized
        assert "batch_capability" not in serialized
        assert "hmac" not in serialized
    assert sequences == sorted(sequences)
    assert len(sequences) == len(set(sequences))


def test_partial_solver_batch_is_finalized_with_host_mapped_reason(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            self.step_env({"actions": [{"action": "UP"}] * 3})

        def _execute_action(self, action, **kwargs):
            self.grid = [[1]]
            return {
                "executed": True,
                "action_name": "ACTION1",
                "action_data": {},
                "level": 1,
                "score": 0,
                "reward": 0.0,
                "valid_actions": ["UP"],
                "done": False,
                "game_over": False,
                "level_completed": False,
                "run_complete": False,
                "batch_index": kwargs["batch_index"],
                "batch_size": kwargs["batch_size"],
            }

        def _execute_auto_reset(self):
            return None

        def step_env(self, arguments):
            action = SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            self._execute_action(action, batch_index=1, batch_size=3)
            return {
                "executed": True,
                "requested_count": 3,
                "executed_count": 1,
                "stopped_early": True,
                "stop_reason": "invalid_action",
            }

    holder["solver"]._HarnessGameSession = Session
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "partial_state.json")

    session.play()

    root = session._stage1_artifact_dir
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["status"] == "sealed"
    with sqlite3.connect(root / "evidence" / "evidence.sqlite3") as connection:
        row = connection.execute(
            "SELECT declared_size,executed_count,reason FROM batch_finalizations"
        ).fetchone()
    assert row == (3, 1, "legality_change")
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    assert [event["payload"]["reason"] for event in events if event["event_type"] == "batch_finalization"] == ["legality_change"]


def test_game_over_then_authenticated_auto_reset_records_cleanup(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]
            self.game_over = False

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            up = SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            self._execute_action(up, batch_index=1, batch_size=1)
            self._execute_auto_reset()

        def _execute_action(self, action, **kwargs):
            name = action.id.name
            if name == "ACTION1":
                self.grid = [[1]]
                self.game_over = True
            else:
                self.grid = [[0]]
                self.game_over = False
            return {
                "executed": True,
                "action_name": name,
                "action_data": {},
                "level": 1,
                "score": 0,
                "reward": 0.0,
                "valid_actions": [] if self.game_over else ["UP", "RESET"],
                "done": False,
                "game_over": self.game_over,
                "level_completed": False,
                "run_complete": False,
                "batch_index": kwargs["batch_index"],
                "batch_size": kwargs["batch_size"],
            }

        def _execute_auto_reset(self):
            reset = SimpleNamespace(id=SimpleNamespace(name="RESET"), data={})
            return self._execute_action(reset, batch_index=1, batch_size=1)

        def step_env(self, arguments):
            return {}

    holder["solver"]._HarnessGameSession = Session
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "reset_state.json")

    session.play()

    root = session._stage1_artifact_dir
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["status"] == "sealed"
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    outcomes = [event["payload"] for event in events if event["event_type"] == "action_outcome"]
    assert [outcome["action_origin"] for outcome in outcomes] == ["model", "engine_auto_reset"]
    clears = [event["payload"] for event in events if event["event_type"] == "clear_level"]
    assert [clear["reason"] for clear in clears] == ["engine_auto_reset"]


def test_attempt_and_finalized_turn_events_are_host_authored_and_bounded(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    holder["chat_message"] = {
        "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "python", "arguments": '{"code":"pass"}'},
        }]
    }
    tool_agent = holder["tool_agent"]

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]
            self.analyzer = tool_agent.ToolAgent()

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            self.analyzer.analyze(self.state_path, 0)

        def _execute_action(self, action, **kwargs):
            raise AssertionError("this test is actionless")

        def _execute_auto_reset(self):
            return None

        def step_env(self, arguments):
            return {}

    holder["solver"]._HarnessGameSession = Session
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "attempt_state.json")

    session.play()

    events = [
        json.loads(line)
        for line in (session._stage1_artifact_dir / "events.jsonl").read_text().splitlines()
    ]
    attempts = [event for event in events if event["event_type"] == "model_attempt"]
    finalized = [event for event in events if event["event_type"] == "finalized_turn"]
    assert len(attempts) == 1
    assert attempts[0]["payload"] == {
        "attempt_index": 0,
        "call_source": "native",
        "raw_response_present": True,
        "status": "valid_tool_call",
        "update_count": 0,
    }
    assert len(finalized) == 1
    assert finalized[0]["payload"]["step_executed"] is False
    serialized = json.dumps(events, sort_keys=True)
    assert "{\"code\":\"pass\"}" not in serialized


def test_model_free_direct_action_fails_closed_before_engine_mutation(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    tool_agent = holder["tool_agent"]

    class Session:
        calls = 0

        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]
            self.analyzer = tool_agent.ToolAgent()

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            action = SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            self._execute_action(action, batch_index=1, batch_size=1)

        def _execute_action(self, action, **kwargs):
            type(self).calls += 1
            self.grid = [[1]]
            return {}

        def _execute_auto_reset(self):
            return None

        def step_env(self, arguments):
            return {}

    holder["solver"]._HarnessGameSession = Session
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "direct_state.json")

    with pytest.raises(RuntimeError, match="model-free"):
        session.play()

    assert Session.calls == 0
    manifest = json.loads((session._stage1_artifact_dir / "manifest.json").read_text())
    assert manifest["status"] == "invalid"


def test_post_action_event_failure_invalidates_instead_of_claiming_rollback(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module()
    holder = _transaction_modules()

    class Session:
        calls = 0

        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            action = SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            try:
                self._execute_action(action, batch_index=1, batch_size=1)
            except OSError:
                pass

        def _execute_action(self, action, **kwargs):
            type(self).calls += 1
            self.grid = [[1]]
            return {
                "executed": True,
                "action_name": "ACTION1",
                "action_data": {},
                "level": 1,
                "score": 0,
                "reward": 0.0,
                "valid_actions": ["UP"],
                "done": False,
                "game_over": False,
                "level_completed": False,
                "run_complete": False,
                "batch_index": 1,
                "batch_size": 1,
            }

        def _execute_auto_reset(self):
            return None

        def step_env(self, arguments):
            return {}

    holder["solver"]._HarnessGameSession = Session
    original_append = module._Context.append_event

    def failing_append(self, state, event_type, payload):
        if event_type == "action_outcome":
            raise OSError("simulated event write failure")
        return original_append(self, state, event_type, payload)

    monkeypatch.setattr(module._Context, "append_event", failing_append)
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "post_action_failure_state.json")

    session.play()

    assert Session.calls == 1
    assert session.grid == [[1]]
    manifest = json.loads((session._stage1_artifact_dir / "manifest.json").read_text())
    assert manifest["status"] == "invalid"
    assert manifest["transition_count"] == 1


def test_pinned_child_sandbox_exposes_recursively_readonly_agent_state(monkeypatch) -> None:
    source_root = (
        Path(__file__).parents[2]
        / "scratchpad"
        / "taaf_scored_ref"
        / "src"
        / "ARC3-Inference"
    )
    monkeypatch.syspath_prepend(str(source_root))
    sandbox = importlib.import_module("inference.agent.python_tool_sandbox")
    tool_agent, solver, _ = _fake_modules()
    tool_agent.run_sandboxed_python = sandbox.run_sandboxed_python
    module = _module()
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=solver,
        sandbox_module=sandbox,
    )
    initial = {
        "current_frame": None,
        "history": [],
        "valid_actions": ["UP"],
        "last_action_result": {},
        "agent_state": {"revision": 3, "items": [{"item_id": "rule-1"}]},
    }

    top_level = sandbox.run_sandboxed_python(
        code='agent_state["revision"] = 9',
        timeout_seconds=3,
        initial_state=initial,
        action_handler=lambda actions: {},
    )
    nested = sandbox.run_sandboxed_python(
        code='agent_state["items"][0]["item_id"] = "forged"',
        timeout_seconds=3,
        initial_state=initial,
        action_handler=lambda actions: {},
    )
    readable = sandbox.run_sandboxed_python(
        code='result = {"revision": agent_state["revision"], "item": agent_state["items"][0]["item_id"]}',
        timeout_seconds=3,
        initial_state=initial,
        action_handler=lambda actions: {},
    )

    assert top_level["error"]
    assert nested["error"]
    assert readable["error"] == ""
    assert readable["result"] == {"revision": 3, "item": "rule-1"}
