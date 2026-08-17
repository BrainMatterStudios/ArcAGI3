"""Adversarial tests for the opt-in Stage 1 harness adapter."""

from __future__ import annotations

import base64
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import os
from pathlib import Path
import sqlite3
import struct
import sys
import threading
from types import SimpleNamespace

import pytest

from offkaggle.stage1_adoption import (
    CandidateAdoptionEvaluator,
    evaluate_adoption,
    evaluate_candidate_adoption,
)


class _Dispatch:
    def __init__(self, content: str, step_executed: bool = False) -> None:
        self.content = content
        self.step_executed = step_executed


def _module():
    try:
        return importlib.import_module("submission._qwen38_stage1.stage1_patch")
    except ModuleNotFoundError:
        pytest.fail("the approved Stage 1 adapter API is missing")


def _stage0_message_contract(messages):
    driver = importlib.import_module("submission._ab_patch_closure.pc_driver")
    return driver._pc_message_contract(messages)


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


def _pinned_image_part(payload: str = "frame") -> dict[str, object]:
    raw = (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + struct.pack(">II", 1, 1)
        + payload.encode("utf-8")
    )
    encoded = base64.b64encode(raw).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{encoded}"},
    }


def _image_count(messages: list[dict[str, object]]) -> int:
    return sum(
        1
        for message in messages
        if message.get("role") == "user" and type(message.get("content")) is list
        for part in message["content"]
        if type(part) is dict and part.get("type") == "image_url"
    )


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
            handler = getattr(
                self,
                "_action_handler",
                lambda actions: {
                    "action_result": {"executed": True, "action_name": "UP"},
                    "state": {"current_frame": {}, "history": [], "valid_actions": []},
                },
            )
            result = tool_agent.run_sandboxed_python(
                code=arguments["code"],
                timeout_seconds=1,
                initial_state={"current_frame": {}, "history": [], "valid_actions": []},
                action_handler=handler,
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
            if holder.get("validate_stage0"):
                _stage0_message_contract(messages)
            holder.setdefault("request_messages", []).append(
                json.loads(json.dumps(messages))
            )
            return SimpleNamespace(
                message=holder.get("chat_message", {"content": ""}),
                finish_reason="tool_calls",
                usage={},
            )

        def _persistent_history_messages(self, messages, **kwargs):
            return list(messages[1:])

        def _build_user_message(self, user_prompt, current_frame):
            image_payload = str(holder.get("image_payload", "pinned-frame"))
            active_content = holder.get(
                "active_content",
                [
                    {"type": "text", "text": "turn text\n\nCurrent grid image:"},
                    _pinned_image_part(image_payload),
                ],
            )
            return {"role": "user", "content": active_content}

        def analyze(self, state_path, *args, **kwargs):
            self._ensure_session(state_path)
            messages = [
                {"role": "system", "content": "system"},
                *self._history_messages,
                self._build_user_message("turn text", None),
            ]
            response = self._chat_completion(messages, tools=[{"type": "function"}])
            for additions in holder.get("same_turn_continuations", []):
                messages.extend(additions)
                response = self._chat_completion(
                    messages, tools=[{"type": "function"}]
                )
            executed = False
            calls = response.message.get("tool_calls", [])
            tool_messages = []
            for call in calls:
                function = call["function"]
                dispatched = self._dispatch_tool(
                    state_path,
                    function["name"],
                    json.loads(function["arguments"]),
                )
                executed = executed or dispatched.step_executed
                tool_messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": dispatched.content,
                })
            canonical_calls = (
                calls
                and all(call["function"]["name"] == "python" for call in calls)
                and all(call["id"] for call in calls)
                and len({call["id"] for call in calls}) == len(calls)
            )
            if canonical_calls:
                messages.append({
                    "role": "assistant",
                    "tool_calls": json.loads(json.dumps(calls)),
                })
                messages.extend(tool_messages)
            else:
                messages.append({"role": "assistant", "content": "completed"})
            self._history_messages = self._persistent_history_messages(messages)
            return SimpleNamespace(step_executed=executed, retryable_failure=False)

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
        current_grid_image_enabled=lambda: holder.get("multimodal_enabled", True),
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
    assert tool_agent._QWEN38_STAGE1_INSTALLATION["patch_order"] == [
        "duck_patches", "behavior_probe", "stage1", "pc_driver",
    ]
    assert tool_agent._QWEN38_STAGE1_INSTALLATION["transfer_explorer_allowed"] is False
    assert tool_agent._QWEN38_STAGE1_INSTALLATION[
        "plan_queue_direct_actions_allowed"] is False
    assert tool_agent._QWEN38_STAGE1_INSTALLATION["tool_schema"] == (
        installed()._tools(tmp_path / "state.json")
    )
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


def test_install_rejects_transfer_explorer_direct_action_wrapper(tmp_path: Path) -> None:
    module = _module()
    tool_agent, solver, sandbox = _fake_modules()

    def analyze(self, *args, **kwargs):
        return None

    analyze._tool_agent_patched = True
    tool_agent.ToolAgent.analyze = analyze

    with pytest.raises(RuntimeError, match="TransferExplorer"):
        module.install(
            enabled=True, tool_agent_module=tool_agent, solver_module=solver,
            sandbox_module=sandbox, artifact_root=tmp_path,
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


def test_sandbox_bootstrap_exposes_distinct_evidence_query_protocol(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path,
    )

    bootstrap = holder["sandbox"]._SANDBOX_BOOTSTRAP
    assert "def evidence_query(" in bootstrap
    assert module._EVIDENCE_QUERY_SENTINEL in bootstrap
    assert 'runtime_globals["evidence_query"]' in bootstrap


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
        assert manifest["session_seal_payload"]["transition_count"] == 1
        assert manifest["session_seal_payload"]["event_count"] >= 3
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

    with pytest.raises(RuntimeError, match="unauthenticated auto-reset"):
        session.play()

    root = session._stage1_artifact_dir
    assert json.loads((root / "INVALID").read_text())["status"] == "invalid"
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    outcomes = [event["payload"] for event in events if event["event_type"] == "action_outcome"]
    assert [outcome["action_origin"] for outcome in outcomes] == ["model"]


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
    assert set(attempts[0]["payload"]) == {
        "schema_version",
        "event_type",
        "session_id",
        "game_id",
        "turn_id",
        "attempt_index",
        "attempt_kind",
        "request_sequence",
        "response_sequence",
        "raw_response_present",
        "status",
        "call_source",
    }
    assert attempts[0]["payload"]["attempt_index"] == 0
    assert attempts[0]["payload"]["attempt_kind"] == "initial"
    assert attempts[0]["payload"]["call_source"] == "native"
    assert attempts[0]["payload"]["status"] == "valid_tool_call"
    assert attempts[0]["payload"]["response_sequence"] > attempts[0]["payload"]["request_sequence"]
    assert len(finalized) == 1
    assert finalized[0]["payload"]["executed_actions"] == []
    assert finalized[0]["payload"]["accepted_update"] is None
    serialized = json.dumps(events, sort_keys=True)
    assert "{\"code\":\"pass\"}" not in serialized


@pytest.mark.parametrize(
    ("message", "expected_status"),
    [
        (
            {
                "tool_calls": [{
                    "id": "syntax",
                    "type": "function",
                    "function": {"name": "python", "arguments": '{"code":"if"}'},
                }]
            },
            "invalid_python",
        ),
        (
            {
                "tool_calls": [{
                    "id": "unknown",
                    "type": "function",
                    "function": {"name": "shell", "arguments": "{}"},
                }]
            },
            "unknown_tool",
        ),
        ({"content": "", "tool_calls": []}, "missing_tool_call"),
    ],
)
def test_attempt_status_is_finalized_from_dispatch_not_prescan_guess(
    tmp_path: Path, message: dict[str, object], expected_status: str
) -> None:
    module = _module()
    holder = _transaction_modules()
    holder["chat_message"] = message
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
            raise AssertionError("status probes are actionless")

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
    session = Session(tmp_path / f"{expected_status}.json")
    session.play()

    attempt = json.loads(
        (session._stage1_artifact_dir / "attempts.jsonl").read_text().splitlines()[0]
    )
    assert attempt["status"] == expected_status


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
    assert json.loads((session._stage1_artifact_dir / "INVALID").read_text())["status"] == "invalid"


@pytest.mark.parametrize("failed_event", ["action_outcome", "clear_level"])
def test_post_action_event_failure_invalidates_instead_of_claiming_rollback(
    tmp_path: Path, monkeypatch, failed_event: str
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
                "action_name": "RESET" if failed_event == "clear_level" else "ACTION1",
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
        if event_type == failed_event:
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
    assert json.loads((session._stage1_artifact_dir / "INVALID").read_text())["status"] == "invalid"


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


def test_pinned_child_evidence_query_roundtrips_all_seven_queries_without_engine_action(
    tmp_path: Path, monkeypatch
) -> None:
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
    context = module._Context(tmp_path)
    state = context.session(tmp_path / "query-state.json")
    state.evidence = module.EvidenceStore(tmp_path / "evidence", state.session_id)
    assert state.evidence.record_initial_frame(
        [[1]],
        {
            "level": 1,
            "score": 0,
            "valid_actions": ["UP", "DOWN", "RESET"],
            "done": False,
            "game_over": False,
            "run_complete": False,
        },
    ).accepted
    transition = {
        "schema_version": 1,
        "action": "UP",
        "action_origin": "model",
        "data": {},
        "level": 1,
        "score": 1,
        "reward": 1.0,
        "board_changed": True,
        "valid_actions": ["UP", "DOWN", "RESET"],
        "done": False,
        "game_over": False,
        "level_completed": False,
        "run_complete": False,
        "batch_position": {"index": 1, "size": 1},
    }
    assert state.evidence.append_transition(transition, [[2]]).accepted
    state.initialized = True
    state.transition_count = 1
    state.current_transition = 0
    engine_calls: list[object] = []
    code = """
queries = {
    'frame': {'frame_indices': [0]},
    'transition': {'transition_indices': [0]},
    'repeated_states': {'frame_index': 0, 'limit': 1},
    'prior_actions': {'before_transition': 1, 'limit': 1, 'action': None, 'before_state': None, 'role': None},
    'changes': {'start_transition': 0, 'end_transition': 0, 'limit': 1},
    'ineffective_loops': {'before_transition': 1, 'limit': 1, 'max_period': 1, 'min_repeats': 2, 'scan_limit': 2},
    'contradictions': {'before_transition': 1, 'limit': 1},
}
result = {}
for name, params in queries.items():
    response = evidence_query(name, params)
    result[name] = [response['ok'], response['request_id'], response['evidence_snapshot_revision']]
"""
    module._TLS.transaction = state
    module._TLS.context = context
    module._TLS.pending_update = None
    module._TLS.attempt_index = 0
    try:
        output = sandbox.run_sandboxed_python(
            code=code,
            timeout_seconds=5,
            initial_state={
                "current_frame": {
                    "ascii": "1",
                    "step": 1,
                    "level": 1,
                    "shape": [1, 1],
                    "grid": [[1]],
                },
                "history": [],
                "valid_actions": ["UP"],
                "last_action_result": {},
            },
            action_handler=lambda actions: engine_calls.append(actions),
        )
    finally:
        module._TLS.transaction = None
        module._TLS.context = None
        module._TLS.pending_update = None
        module._TLS.attempt_index = None

    assert output["error"] == ""
    assert set(output["result"]) == set(module._EVIDENCE_QUERY_NAMES)
    assert all(value[0] is True for value in output["result"].values())
    assert len({value[1] for value in output["result"].values()}) == 7
    assert all(value[2] == state.evidence.revision for value in output["result"].values())
    assert engine_calls == []

    module._TLS.transaction = state
    module._TLS.context = context
    module._TLS.pending_update = None
    module._TLS.attempt_index = 0
    try:
        same_attempt = sandbox.run_sandboxed_python(
            code=(
                "evidence_query('frame', {'frame_indices': [0]})\n"
                "action('UP')"
            ),
            timeout_seconds=5,
            initial_state={
                "current_frame": {
                    "ascii": "1",
                    "step": 1,
                    "level": 1,
                    "shape": [1, 1],
                    "grid": [[1]],
                },
                "history": [],
                "valid_actions": ["UP"],
                "last_action_result": {},
            },
            action_handler=lambda actions: engine_calls.append(actions),
        )
    finally:
        module._TLS.transaction = None
        module._TLS.context = None
        module._TLS.pending_update = None
        module._TLS.attempt_index = None

    assert same_attempt["error"]
    assert engine_calls == [], "query sentinels and blocked same-attempt actions must never reach the engine"

    state.current_turn = module._new_turn(state)
    module._TLS.transaction = state
    module._TLS.context = context
    module._TLS.pending_update = None
    module._TLS.attempt_index = 0
    try:
        first_native_call = sandbox.run_sandboxed_python(
            code="result = evidence_query('frame', {'frame_indices': [0]})['ok']",
            timeout_seconds=5,
            initial_state={
                "current_frame": None,
                "history": [],
                "valid_actions": ["UP"],
                "last_action_result": {},
            },
            action_handler=lambda actions: engine_calls.append(actions),
        )
        second_native_call = sandbox.run_sandboxed_python(
            code="action('UP')",
            timeout_seconds=5,
            initial_state={
                "current_frame": None,
                "history": [],
                "valid_actions": ["UP"],
                "last_action_result": {},
            },
            action_handler=lambda actions: engine_calls.append(actions),
        )
    finally:
        module._TLS.transaction = None
        module._TLS.context = None
        module._TLS.pending_update = None
        module._TLS.attempt_index = None
        state.current_turn = None

    assert first_native_call["error"] == "" and first_native_call["result"] is True
    assert second_native_call["error"]
    assert engine_calls == [], "a second native tool call in the same response is still the same attempt"

    def one_engine_action(actions):
        engine_calls.append(actions)
        return {
            "action_result": {"executed": True, "action_name": "UP"},
            "state": {
                "current_frame": {
                    "ascii": "1",
                    "step": 2,
                    "level": 1,
                    "shape": [1, 1],
                    "grid": [[1]],
                },
                "history": [],
                "valid_actions": ["UP"],
                "last_action_result": {"executed": True},
            },
        }

    module._TLS.transaction = state
    module._TLS.context = context
    module._TLS.pending_update = None
    module._TLS.attempt_index = 0
    module._TLS.action_seen = False
    try:
        action_first = sandbox.run_sandboxed_python(
            code=(
                "action('UP')\n"
                "query_result = evidence_query('frame', {'frame_indices': [0]})\n"
                "result = [query_result['ok'], query_result['error']]"
            ),
            timeout_seconds=5,
            initial_state={
                "current_frame": {
                    "ascii": "1",
                    "step": 1,
                    "level": 1,
                    "shape": [1, 1],
                    "grid": [[1]],
                },
                "history": [],
                "valid_actions": ["UP"],
                "last_action_result": {},
            },
            action_handler=one_engine_action,
        )
    finally:
        module._TLS.transaction = None
        module._TLS.context = None
        module._TLS.pending_update = None
        module._TLS.attempt_index = None
        module._TLS.action_seen = False

    assert action_first["error"] == ""
    assert action_first["result"][0] is False
    assert "before any action" in action_first["result"][1]
    assert len(engine_calls) == 1


def test_sandbox_payload_bounds_legacy_history_without_raw_grids() -> None:
    module = _module()
    giant_history = [
        {
            "action": "UP",
            "frame": {
                "ascii": "1" * 10_000,
                "step": index,
                "level": 1,
                "shape": [64, 64],
                "grid": [[1] * 64 for _ in range(64)],
            },
        }
        for index in range(10_000)
    ]

    bounded = module._bounded_sandbox_state(
        {
            "current_frame": giant_history[-1]["frame"],
            "history": giant_history,
            "valid_actions": ["UP"],
            "last_action_result": {"executed": True},
        },
        transaction=None,
        nonce="n" * 32,
    )

    assert len(bounded["history"]) == module._MAX_COMPAT_HISTORY
    assert all(entry["frame"]["grid"] == [] for entry in bounded["history"])
    assert len(json.dumps(bounded, separators=(",", ":")).encode()) < 64 * 1024


def test_evidence_query_validation_is_total_for_cycles_depth_replay_and_stale_snapshot(
    tmp_path: Path,
) -> None:
    module = _module()
    context = module._Context(tmp_path)
    state = context.session(tmp_path / "state.json")
    state.evidence = module.EvidenceStore(tmp_path / "evidence", state.session_id)
    state.evidence.record_initial_frame(
        [[1]],
        {
            "level": 1,
            "score": 0,
            "valid_actions": ["UP"],
            "done": False,
            "game_over": False,
            "run_complete": False,
        },
    )
    state.initialized = True
    nonce = "a" * 32
    base = {
        "schema_version": 1,
        "request_id": "request-1",
        "nonce": nonce,
        "evidence_snapshot_revision": 0,
        "query": "frame",
        "params": {"frame_indices": [0]},
    }
    seen: set[str] = set()
    accepted = module._handle_evidence_query(
        context, state, base, expected_nonce=nonce, seen_request_ids=seen
    )
    replay = module._handle_evidence_query(
        context, state, base, expected_nonce=nonce, seen_request_ids=seen
    )
    cyclic = copy.deepcopy(base)
    cyclic["request_id"] = "request-cycle"
    cyclic["params"]["cycle"] = cyclic
    cycle_result = module._handle_evidence_query(
        context, state, cyclic, expected_nonce=nonce, seen_request_ids=seen
    )
    deep: object = []
    for _ in range(12):
        deep = [deep]
    too_deep = copy.deepcopy(base)
    too_deep["request_id"] = "request-deep"
    too_deep["params"] = {"frame_indices": deep}
    depth_result = module._handle_evidence_query(
        context, state, too_deep, expected_nonce=nonce, seen_request_ids=seen
    )
    stale = copy.deepcopy(base)
    stale["request_id"] = "request-stale"
    stale["evidence_snapshot_revision"] = 999
    stale_result = module._handle_evidence_query(
        context, state, stale, expected_nonce=nonce, seen_request_ids=seen
    )

    assert accepted["ok"] is True
    assert replay["ok"] is False and "already used" in replay["error"]
    assert cycle_result["ok"] is False and "cycle" in cycle_result["error"]
    assert depth_result["ok"] is False and "bounded tree" in depth_result["error"]
    assert stale_result["ok"] is False and "stale" in stale_result["error"]
    assert all(frozenset(item) == module._EVIDENCE_RESPONSE_KEYS for item in [accepted, replay, cycle_result, depth_result, stale_result])


def test_host_grounded_precondition_query_earns_direct_and_retrospective_credit(
    tmp_path: Path,
) -> None:
    module = _module()
    context = module._Context(tmp_path)
    state = context.session(tmp_path / "causal.json")
    state.game_id = "game-a"
    state.artifact_dir = tmp_path / "artifacts"
    state.artifact_dir.mkdir()
    state.registry_path = state.artifact_dir / "issued_receipt_registry.json"
    test_secret = hashlib.sha256(b"memory-only-test-key").digest()
    state.authority = module.LiveHmacAuthority(test_secret)
    state.evidence = module.EvidenceStore(tmp_path / "evidence", state.session_id)
    state.evidence.record_initial_frame(
        [[1]],
        {
            "level": 1,
            "score": 0,
            "valid_actions": ["UP"],
            "done": False,
            "game_over": False,
            "run_complete": False,
        },
    )
    unchanged = {
        "schema_version": 1,
        "action": "UP",
        "action_origin": "model",
        "data": {},
        "level": 1,
        "score": 0,
        "reward": 0.0,
        "board_changed": False,
        "valid_actions": ["UP"],
        "done": False,
        "game_over": False,
        "level_completed": False,
        "run_complete": False,
        "batch_position": {"index": 1, "size": 1},
    }
    assert state.evidence.append_transition(unchanged, [[1]]).accepted
    assert state.evidence.append_transition(unchanged, [[1]]).accepted
    state.initialized = True
    state.transition_count = 2
    state.current_transition = 1
    state.evidence_owners = {0: state.session_id, 1: state.session_id}
    item = {
        "item_id": "wall-up",
        "item_kind": "confirmed_rule",
        "scope": "level",
        "statement": "up is blocked here",
        "evidence_indices": [0],
        "subject_role": "action",
        "relation": "blocks",
        "condition": "up",
    }
    avatar_item = {
        **item,
        "item_id": "avatar-wall-up",
        "statement": "the avatar may be blocked moving up",
        "subject_role": "avatar",
    }
    create_update = {
        "schema_version": 1,
        "base_revision": 0,
        "observed_through_transition": 0,
        "operations": [
            {"operation": "add", "item": item},
            {"operation": "add", "item": avatar_item},
        ],
        "used_item_ids": [],
        "planned_action_prefix": [{"action": "UP"}],
        "predicted_effect": "test the remembered blockage",
    }
    assert state.ledger.apply_update(
        create_update,
        current_transition=0,
        evidence_owners=state.evidence_owners,
    ).accepted
    reuse_update = {
        "schema_version": 1,
        "base_revision": 1,
        "observed_through_transition": 1,
        "operations": [],
        "used_item_ids": ["wall-up"],
        "planned_action_prefix": [{"action": "UP"}],
        "predicted_effect": "up remains blocked",
    }
    state.provisional = copy.deepcopy(state.ledger)
    assert state.provisional.apply_update(
        reuse_update,
        current_transition=1,
        evidence_owners=state.evidence_owners,
    ).accepted
    state.next_turn_id = 2
    state.current_turn = module._new_turn(state)
    context.sequence = 22
    module._TLS.pending_update = reuse_update
    module._TLS.attempt_index = 0
    nonce = "b" * 32
    seen: set[str] = set()
    ritual = module._handle_evidence_query(
        context,
        state,
        {
            "schema_version": 1,
            "request_id": "ritual-frame",
            "nonce": nonce,
            "evidence_snapshot_revision": 2,
            "query": "frame",
            "params": {"frame_indices": [0]},
        },
        expected_nonce=nonce,
        seen_request_ids=seen,
    )
    wrong_condition_update = copy.deepcopy(reuse_update)
    wrong_condition_update["planned_action_prefix"] = [{"action": "LEFT"}]
    module._TLS.pending_update = wrong_condition_update
    wrong_condition = module._handle_evidence_query(
        context,
        state,
        {
            "schema_version": 1,
            "request_id": "wrong-condition",
            "nonce": nonce,
            "evidence_snapshot_revision": 2,
            "query": "transition",
            "params": {"transition_indices": [0]},
        },
        expected_nonce=nonce,
        seen_request_ids=seen,
    )
    avatar_update = copy.deepcopy(reuse_update)
    avatar_update["used_item_ids"] = ["avatar-wall-up"]
    module._TLS.pending_update = avatar_update
    avatar_role = module._handle_evidence_query(
        context,
        state,
        {
            "schema_version": 1,
            "request_id": "model-only-avatar",
            "nonce": nonce,
            "evidence_snapshot_revision": 2,
            "query": "transition",
            "params": {"transition_indices": [0]},
        },
        expected_nonce=nonce,
        seen_request_ids=seen,
    )
    module._TLS.pending_update = reuse_update
    causal = module._handle_evidence_query(
        context,
        state,
        {
            "schema_version": 1,
            "request_id": "causal-transition",
            "nonce": nonce,
            "evidence_snapshot_revision": 2,
            "query": "transition",
            "params": {"transition_indices": [0]},
        },
        expected_nonce=nonce,
        seen_request_ids=seen,
    )
    module._TLS.pending_update = None
    module._TLS.attempt_index = None

    assert ritual["ok"] is True and ritual["receipt_id"] is None
    assert wrong_condition["ok"] is True and wrong_condition["receipt_id"] is None
    assert avatar_role["ok"] is True and avatar_role["receipt_id"] is None
    assert causal["ok"] is True and causal["receipt_id"]
    assert state.registry_path.exists(), "receipt must be durable before the action continuation"
    receipt = state.query_receipts[0]
    assert receipt["result_payload"]["effect"]["changed"] is False
    assert receipt["result_payload"]["role"] == "action"
    assert "verifier" not in json.dumps(causal).lower()
    registry_bytes = state.registry_path.read_bytes()
    assert test_secret not in registry_bytes
    assert test_secret.hex().encode() not in registry_bytes

    def attempt(turn_id, attempt_index, request, response):
        return {
            "schema_version": 1,
            "event_type": "model_attempt",
            "session_id": state.session_id,
            "game_id": state.game_id,
            "turn_id": turn_id,
            "attempt_index": attempt_index,
            "attempt_kind": "initial" if attempt_index == 0 else "tool_continuation",
            "request_sequence": request,
            "response_sequence": response,
            "raw_response_present": True,
            "status": "valid_tool_call",
            "call_source": "native",
        }

    def turn(turn_id, *, update, accepted, action_attempt, actions, receipt_ids, final, first, complete):
        return {
            "schema_version": 1,
            "event_type": "finalized_turn",
            "session_id": state.session_id,
            "game_id": state.game_id,
            "turn_id": turn_id,
            "terminal": False,
            "accepted_attempt_index": accepted,
            "action_attempt_index": action_attempt,
            "observed_through_transition": 0,
            "accepted_update": update,
            "receipt_ids": receipt_ids,
            "executed_actions": actions,
            "finalization_sequence": final,
            "first_action_sequence": first,
            "completion_sequence": complete,
            "lifecycle_events": [],
            "action_outcome_ids": [f"outcome-{state.session_id}-{turn_id}-0"] if actions else [],
        }

    turn0 = turn(0, update=None, accepted=None, action_attempt=0, actions=[{"action": "UP"}], receipt_ids=[], final=3, first=4, complete=6)
    turn1 = turn(1, update=create_update, accepted=0, action_attempt=0, actions=[{"action": "UP"}], receipt_ids=[], final=12, first=13, complete=15)
    turn2 = turn(2, update=reuse_update, accepted=0, action_attempt=1, actions=[{"action": "UP"}], receipt_ids=[causal["receipt_id"]], final=26, first=27, complete=29)
    turn2["observed_through_transition"] = 1

    def outcome(bound_turn, transition_index, sequence):
        payload = {
            "action": {"action": "UP"},
            "transition_index": transition_index,
            "reset": False,
            "level_completed": False,
            "terminal": {"done": False, "game_over": False, "run_complete": False},
        }
        return {
            "schema_version": 1,
            "authority": "stage1_evidence_store",
            "authority_version": 1,
            "outcome_id": bound_turn["action_outcome_ids"][0],
            "session_id": state.session_id,
            "game_id": state.game_id,
            "turn_id": bound_turn["turn_id"],
            "attempt_index": bound_turn["action_attempt_index"],
            "action_index": 0,
            "issued_sequence": sequence,
            "result_digest": module._digest(payload),
            "result_payload": payload,
        }

    state.action_outcomes = [
        outcome(turn0, 0, 5),
        outcome(turn1, 1, 14),
        outcome(turn2, 2, 28),
    ]
    registry = module._registry_value(state)
    attempts = [
        attempt(0, 0, 1, 2),
        attempt(1, 0, 10, 11),
        attempt(2, 0, 20, 21),
        attempt(2, 1, 24, 25),
    ]
    owners = [
        {"transition_index": 0, "session_id": state.session_id, "game_id": state.game_id},
        {"transition_index": 1, "session_id": state.session_id, "game_id": state.game_id},
        {"transition_index": 2, "session_id": state.session_id, "game_id": state.game_id},
    ]
    seal_payload = {"schema_version": 1, "artifacts": []}
    seal = state.authority.seal_session(seal_payload)
    assert state.authority.verify_session_seal(seal_payload, seal)
    session_seal_sha256 = hashlib.sha256(b"isolated-session-seal").hexdigest()
    assert (
        state.authority.verify_registry(registry, session_seal_sha256)
        == session_seal_sha256
    )
    registry_verifier = module._RegistryVerifier(
        hashlib.sha256(module._json_bytes(registry)).hexdigest(),
        session_seal_sha256,
        module._REGISTRY_VERIFIER_GUARD,
    )
    report = evaluate_candidate_adoption(
        attempts,
        [turn0, turn1, turn2],
        registry,
        owners,
        registry_verifier,
    )

    assert report.valid, report.validation_errors
    assert report.direct_useful_turn_ids == (f"{state.session_id}:2",)
    assert report.retrospective_useful_turn_ids == (f"{state.session_id}:1",)


def test_live_pinned_adapter_seals_reachable_action_role_receipt_and_scores_it(
    tmp_path: Path, monkeypatch
) -> None:
    """Exercise model response -> child query -> continuation action -> sealed replay."""

    source_root = (
        Path(__file__).parents[2]
        / "scratchpad"
        / "taaf_scored_ref"
        / "src"
        / "ARC3-Inference"
    )
    monkeypatch.syspath_prepend(str(source_root))
    sandbox = importlib.import_module("inference.agent.python_tool_sandbox")
    module = _module()
    create_update = {
        "schema_version": 1,
        "base_revision": 0,
        "observed_through_transition": 0,
        "operations": [
            {
                "operation": "add",
                "item": {
                    "item_id": "blocked-up",
                    "item_kind": "confirmed_rule",
                    "scope": "level",
                    "statement": "the recorded up action made no progress",
                    "evidence_indices": [0],
                    "subject_role": "action",
                    "relation": "blocks",
                    "condition": "up",
                },
            }
        ],
        "used_item_ids": [],
        "planned_action_prefix": [{"action": "UP"}],
        "predicted_effect": "confirm that up remains blocked",
    }
    reuse_update = {
        "schema_version": 1,
        "base_revision": 1,
        "observed_through_transition": 1,
        "operations": [],
        "used_item_ids": ["blocked-up"],
        "planned_action_prefix": [{"action": "UP"}],
        "predicted_effect": "up remains blocked",
    }
    create_reset_update = {
        "schema_version": 1,
        "base_revision": 3,
        "observed_through_transition": 3,
        "operations": [
            {
                "operation": "add",
                "item": {
                    "item_id": "blocked-reset",
                    "item_kind": "failed_plan",
                    "scope": "game",
                    "statement": "the recorded reset action made no progress",
                    "evidence_indices": [3],
                    "subject_role": "action",
                    "relation": "blocks",
                    "condition": "reset",
                },
            }
        ],
        "used_item_ids": [],
        "planned_action_prefix": [{"action": "UP"}],
        "predicted_effect": "continue after recording reset",
    }
    reuse_reset_update = {
        "schema_version": 1,
        "base_revision": 4,
        "observed_through_transition": 4,
        "operations": [],
        "used_item_ids": ["blocked-reset"],
        "planned_action_prefix": [{"action": "RESET"}],
        "predicted_effect": "reset remains blocked",
    }
    scripts = {
        (0, 0): {"code": "action('UP')"},
        (1, 0): {"code": "action('UP')", "state_update": create_update},
        (2, 0): {
            "code": (
                "query_result = evidence_query('transition', {'transition_indices': [0]})\n"
                "result = {'ok': query_result['ok'], 'receipt_id': query_result['receipt_id']}"
            ),
            "state_update": reuse_update,
        },
        (2, 1): {"code": "action('UP')"},
        (3, 0): {"code": "action('RESET')"},
        (4, 0): {"code": "action('UP')", "state_update": create_reset_update},
        (5, 0): {
            "code": (
                "query_result = evidence_query('transition', {'transition_indices': [3]})\n"
                "result = {'ok': query_result['ok'], 'receipt_id': query_result['receipt_id']}"
            ),
            "state_update": reuse_reset_update,
        },
        (5, 1): {"code": "action('RESET')"},
    }

    class BaseAgent:
        def __init__(self):
            self._summarized_knowledge = {}
            self._history_messages = []
            self._session_total_tokens = 0
            self._session_generated_tokens = 0
            self._last_step_summary = None
            self._last_action_result = None
            self._base_turn = 0
            self._base_completion = 0
            self.tool_payloads = []

        def _ensure_session(self, state_path):
            self._base_state_path = state_path

        def _tools(self, state_path):
            return [{"type": "function", "function": {"name": "python", "description": "pinned"}}]

        def _build_user_prompt(self, *args, **kwargs):
            return "Only tool: `python`. It receives `current_frame` and `action(actions)`."

        def _build_user_message(self, user_prompt, current_frame):
            return {"role": "user", "content": str(user_prompt)}

        def _persistent_history_messages(self, messages, **kwargs):
            return []

        def _chat_completion(self, messages, **kwargs):
            arguments = scripts[(self._base_turn, self._base_completion)]
            call = {
                "id": f"turn-{self._base_turn}-attempt-{self._base_completion}",
                "type": "function",
                "function": {
                    "name": "python",
                    "arguments": json.dumps(arguments, separators=(",", ":")),
                },
            }
            self._base_completion += 1
            return SimpleNamespace(
                message={"tool_calls": [call]},
                finish_reason="tool_calls",
                usage={},
            )

        def _run_python_tool(self, state_path, arguments):
            result = tool_agent.run_sandboxed_python(
                code=arguments["code"],
                timeout_seconds=5,
                initial_state=self._state_provider(),
                action_handler=self._action_handler,
            )
            self.tool_payloads.append(copy.deepcopy(result))
            return _Dispatch(
                json.dumps(result, sort_keys=True),
                step_executed=any(
                    type(item) is dict and item.get("executed") is True
                    for item in result.get("action_results", [])
                ),
            )

        def _dispatch_tool(self, state_path, name, arguments):
            if name != "python":
                return _Dispatch(json.dumps({"error": "unknown"}))
            return self._run_python_tool(state_path, arguments)

        def analyze(self, state_path, *args, **kwargs):
            self._ensure_session(state_path)
            self._base_completion = 0
            messages = [
                {"role": "system", "content": "system"},
                self._build_user_message(f"turn {self._base_turn}", None),
            ]
            executed = False
            attempt_total = 2 if self._base_turn in {2, 5} else 1
            for _ in range(attempt_total):
                response = self._chat_completion(messages, tools=self._tools(state_path))
                calls = response.message["tool_calls"]
                messages.append({"role": "assistant", "tool_calls": copy.deepcopy(calls)})
                for call in calls:
                    dispatched = self._dispatch_tool(
                        state_path,
                        call["function"]["name"],
                        json.loads(call["function"]["arguments"]),
                    )
                    executed = executed or dispatched.step_executed
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": dispatched.content,
                        }
                    )
            self._base_turn += 1
            return SimpleNamespace(step_executed=executed, retryable_failure=False)

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[1]]
            self.analyzer = tool_agent.ToolAgent()
            self.analyzer._action_handler = self._handle_action
            self.analyzer._state_provider = self._sandbox_state

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def _sandbox_state(self):
            return {
                "current_frame": {
                    "ascii": "1",
                    "step": self.analyzer._base_turn,
                    "level": 1,
                    "shape": [1, 1],
                    "grid": self.grid,
                },
                "history": [],
                "valid_actions": ["UP", "ACTION7", "RESET"],
                "last_action_result": {},
            }

        def play(self):
            for _ in range(6):
                self.analyzer.analyze(self.state_path, 0)

        def _handle_action(self, actions):
            assert len(actions) == 1 and actions[0]["action"] in {"UP", "RESET"}
            engine_name = "ACTION1" if actions[0]["action"] == "UP" else "RESET"
            action = SimpleNamespace(id=SimpleNamespace(name=engine_name), data={})
            payload = self._execute_action(action, batch_index=1, batch_size=1)
            return {"action_result": payload, "state": self._sandbox_state()}

        def _execute_action(self, action, **kwargs):
            return {
                "executed": True,
                "action_name": action.id.name,
                "action_data": {},
                "level": 1,
                "score": 0,
                "reward": 0.0,
                "valid_actions": ["UP", "ACTION7", "RESET"],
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
            return {}

    tool_agent = SimpleNamespace(
        ToolAgent=BaseAgent,
        run_sandboxed_python=sandbox.run_sandboxed_python,
        _ToolDispatchResult=_Dispatch,
        current_grid_image_enabled=lambda: False,
    )
    solver = SimpleNamespace(ToolAgent=BaseAgent, _HarnessGameSession=Session)
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=solver,
        sandbox_module=sandbox,
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "live-receipt.json")

    session.play()

    root = session._stage1_artifact_dir
    loaded = module.load_sealed_adoption_artifacts(root)
    projection = Session._qwen38_stage1_context_holder.project_sealed_sessions(
        CandidateAdoptionEvaluator()
    )
    query_payload = session.analyzer.tool_payloads[2]["result"]
    reset_query_payload = session.analyzer.tool_payloads[6]["result"]

    assert query_payload["ok"] is True and query_payload["receipt_id"]
    assert reset_query_payload["ok"] is True and reset_query_payload["receipt_id"] is None
    assert loaded["registry"]["query_receipts"][0]["result_payload"]["role"] == "action"
    session_id = session.analyzer._stage1_session_state.session_id
    assert projection["useful_turn_ids"]["direct"] == [f"{session_id}:2"]
    assert projection["useful_turn_ids"]["retrospective"] == [f"{session_id}:1"]


def test_game_over_and_engine_auto_reset_transitions_stay_public_but_noncausal(
    tmp_path: Path,
) -> None:
    module = _module()
    context = module._Context(tmp_path)
    state = context.session(tmp_path / "lifecycle.json")
    state.evidence = module.EvidenceStore(tmp_path / "evidence", state.session_id)
    state.evidence.record_initial_frame(
        [[1]],
        {
            "level": 1,
            "score": 0,
            "valid_actions": ["UP", "RESET"],
            "done": False,
            "game_over": False,
            "run_complete": False,
        },
    )
    game_over = {
        "schema_version": 1,
        "action": "UP",
        "action_origin": "model",
        "data": {},
        "level": 1,
        "score": 0,
        "reward": 0.0,
        "board_changed": False,
        "valid_actions": [],
        "done": False,
        "game_over": True,
        "level_completed": False,
        "run_complete": False,
        "batch_position": {"index": 1, "size": 1},
    }
    auto_reset = {
        **game_over,
        "action": "RESET",
        "action_origin": "engine_auto_reset",
        "valid_actions": ["UP", "RESET"],
        "game_over": False,
    }
    assert state.evidence.append_transition(game_over, [[1]]).accepted
    assert state.evidence.append_transition(auto_reset, [[1]]).accepted
    state.initialized = True
    state.transition_count = 2
    state.current_transition = 1
    state.evidence_owners = {0: state.session_id, 1: state.session_id}
    items = [
        {
            "item_id": "game-over-up",
            "item_kind": "failed_plan",
            "scope": "game",
            "statement": "up ended the game",
            "evidence_indices": [0],
            "subject_role": "action",
            "relation": "blocks",
            "condition": "up",
        },
        {
            "item_id": "auto-reset",
            "item_kind": "failed_plan",
            "scope": "game",
            "statement": "engine reset after game over",
            "evidence_indices": [1],
            "subject_role": "action",
            "relation": "blocks",
            "condition": "reset",
        },
    ]
    assert state.ledger.apply_update(
        {
            "schema_version": 1,
            "base_revision": 0,
            "observed_through_transition": 1,
            "operations": [{"operation": "add", "item": item} for item in items],
            "used_item_ids": [],
            "planned_action_prefix": [],
            "predicted_effect": "",
        },
        current_transition=1,
        evidence_owners=state.evidence_owners,
    ).accepted
    state.current_turn = module._new_turn(state)
    nonce = "1" * 32
    seen: set[str] = set()

    def query(item_id: str, action: str, transition_index: int):
        module._TLS.pending_update = {
            "schema_version": 1,
            "base_revision": 1,
            "observed_through_transition": 1,
            "operations": [],
            "used_item_ids": [item_id],
            "planned_action_prefix": [{"action": action}],
            "predicted_effect": "no lifecycle credit",
        }
        module._TLS.attempt_index = transition_index
        return module._handle_evidence_query(
            context,
            state,
            {
                "schema_version": 1,
                "request_id": f"lifecycle-{transition_index}",
                "nonce": nonce,
                "evidence_snapshot_revision": 2,
                "query": "transition",
                "params": {"transition_indices": [transition_index]},
            },
            expected_nonce=nonce,
            seen_request_ids=seen,
        )

    try:
        terminal_result = query("game-over-up", "UP", 0)
        reset_result = query("auto-reset", "RESET", 1)
    finally:
        module._TLS.pending_update = None
        module._TLS.attempt_index = None

    assert terminal_result["ok"] is True and terminal_result["receipt_id"] is None
    assert terminal_result["data"][0]["game_over"] is True
    assert reset_result["ok"] is True and reset_result["receipt_id"] is None
    assert reset_result["data"][0]["action_origin"] == "engine_auto_reset"
    assert state.query_receipts == []


@pytest.mark.parametrize(
    ("stored", "typed", "condition"),
    [
        ({"action": "ACTION7", "data": {}}, {"action": "ACTION7"}, "action7"),
        ({"action": "SPACE", "data": {}}, {"action": "SPACE"}, "space"),
        (
            {"action": "MOUSE", "data": {"row": 2, "col": 3}},
            {"action": "MOUSE", "row": 2, "col": 3},
            "mouse:2:3",
        ),
    ],
)
def test_non_lifecycle_special_actions_keep_exact_action_and_condition_rules(
    stored: dict[str, object], typed: dict[str, object], condition: str
) -> None:
    module = _module()
    assert module._typed_action_from_transition(stored) == typed
    assert module._action_condition(typed) == condition


def test_evidence_response_accepts_exact_256k_and_replaces_one_byte_overflow() -> None:
    module = _module()
    response = {
        "schema_version": 1,
        "request_id": "edge",
        "nonce": "n" * 32,
        "ok": True,
        "evidence_snapshot_revision": 1,
        "data": "",
        "error": None,
        "receipt_id": None,
    }
    response["data"] = "x" * (
        module.MAX_RESPONSE_BYTES - len(module._json_bytes(response))
    )
    assert len(module._json_bytes(response)) == module.MAX_RESPONSE_BYTES
    assert module._bounded_evidence_response(response) is response

    oversized = copy.deepcopy(response)
    oversized["data"] += "x"
    rejected = module._bounded_evidence_response(oversized)
    assert rejected["ok"] is False
    assert rejected["data"] is None
    assert "256 KiB" in rejected["error"]
    assert len(module._json_bytes(rejected)) < module.MAX_RESPONSE_BYTES


def test_evidence_bridge_allows_one_maximum_grid_below_response_ceiling(tmp_path: Path) -> None:
    module = _module()
    context = module._Context(tmp_path)
    state = context.session(tmp_path / "large-frame.json")
    state.evidence = module.EvidenceStore(tmp_path / "evidence", state.session_id)
    grid = [[column % 16 for column in range(256)] for _ in range(256)]
    assert state.evidence.record_initial_frame(
        grid,
        {
            "level": 1,
            "score": 0,
            "valid_actions": ["UP"],
            "done": False,
            "game_over": False,
            "run_complete": False,
        },
    ).accepted
    state.initialized = True
    nonce = "e" * 32
    response = module._handle_evidence_query(
        context,
        state,
        {
            "schema_version": 1,
            "request_id": "maximum-grid",
            "nonce": nonce,
            "evidence_snapshot_revision": 0,
            "query": "frame",
            "params": {"frame_indices": [0]},
        },
        expected_nonce=nonce,
        seen_request_ids=set(),
    )

    assert response["ok"] is True
    assert response["data"][0]["grid"] == grid
    assert len(module._json_bytes(response)) <= module.MAX_RESPONSE_BYTES


def test_concurrent_evidence_queries_remain_session_and_nonce_isolated(tmp_path: Path) -> None:
    module = _module()

    def query(spec):
        name, cell, index = spec
        context = module._Context(tmp_path / name)
        state = context.session(tmp_path / f"{name}.json")
        state.evidence = module.EvidenceStore(tmp_path / name / "evidence", state.session_id)
        state.evidence.record_initial_frame(
            [[cell]],
            {
                "level": 1,
                "score": 0,
                "valid_actions": ["UP"],
                "done": False,
                "game_over": False,
                "run_complete": False,
            },
        )
        state.initialized = True
        nonce = str(index) * 32
        return module._handle_evidence_query(
            context,
            state,
            {
                "schema_version": 1,
                "request_id": "same-id",
                "nonce": nonce,
                "evidence_snapshot_revision": 0,
                "query": "frame",
                "params": {"frame_indices": [0]},
            },
            expected_nonce=nonce,
            seen_request_ids=set(),
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        left, right = list(executor.map(query, [("left", 1, 0), ("right", 2, 1)]))

    assert left["data"][0]["grid"] == [[1]]
    assert right["data"][0]["grid"] == [[2]]
    assert left["nonce"] != right["nonce"]


def test_evidence_query_rejects_oversized_request_and_wrong_nonce_total(tmp_path: Path) -> None:
    module = _module()
    context = module._Context(tmp_path)
    state = context.session(tmp_path / "oversized.json")
    state.evidence = module.EvidenceStore(tmp_path / "evidence", state.session_id)
    state.evidence.record_initial_frame(
        [[1]],
        {
            "level": 1,
            "score": 0,
            "valid_actions": ["UP"],
            "done": False,
            "game_over": False,
            "run_complete": False,
        },
    )
    state.initialized = True
    nonce = "c" * 32
    request = {
        "schema_version": 1,
        "request_id": "oversized",
        "nonce": nonce,
        "evidence_snapshot_revision": 0,
        "query": "frame",
        "params": {"frame_indices": [0], "padding": ["x" * 8_000] * 3},
    }
    oversized = module._handle_evidence_query(
        context, state, request, expected_nonce=nonce, seen_request_ids=set()
    )
    wrong_nonce = copy.deepcopy(request)
    wrong_nonce["request_id"] = "wrong-nonce"
    wrong_nonce["nonce"] = "d" * 32
    wrong_nonce["params"] = {"frame_indices": [0]}
    rejected_nonce = module._handle_evidence_query(
        context, state, wrong_nonce, expected_nonce=nonce, seen_request_ids=set()
    )

    assert oversized["ok"] is False and "16 KiB" in oversized["error"]
    assert rejected_nonce["ok"] is False and "nonce" in rejected_nonce["error"]


@pytest.mark.parametrize(
    "malformed_nonce",
    ["é" * 16, "\ud800", None, 7, "a" * 31, "a" * 33, "g" * 32, "A" * 32],
    ids=["unicode", "surrogate", "none", "wrong-type", "short", "long", "alphabet", "uppercase"],
)
def test_malformed_nonce_is_an_ordinary_rejection_without_session_invalidation(
    tmp_path: Path, malformed_nonce: object
) -> None:
    module = _module()
    context = module._Context(tmp_path)
    state = context.session(tmp_path / "nonce.json")
    state.evidence = module.EvidenceStore(tmp_path / "evidence", state.session_id)
    state.evidence.record_initial_frame(
        [[1]],
        {
            "level": 1,
            "score": 0,
            "valid_actions": ["UP"],
            "done": False,
            "game_over": False,
            "run_complete": False,
        },
    )
    state.initialized = True
    request = {
        "schema_version": 1,
        "request_id": "bad-nonce",
        "nonce": malformed_nonce,
        "evidence_snapshot_revision": 0,
        "query": "frame",
        "params": {"frame_indices": [0]},
    }

    response = module._handle_evidence_query(
        context,
        state,
        request,
        expected_nonce="a" * 32,
        seen_request_ids=set(),
    )

    assert response["ok"] is False
    assert response["error"] == "evidence query nonce is invalid"
    assert state.invalid is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("action_origin", "engine_auto_reset"),
        ("after_level", 2),
        ("after_score", 1),
        ("reward", 1.0),
        ("valid_actions", ["LEFT"]),
        ("done", True),
        ("game_over", True),
        ("level_completed", True),
        ("run_complete", True),
    ],
)
def test_receipt_never_treats_nonvisual_or_engine_change_as_exactly_unchanged(
    field: str, value: object
) -> None:
    module = _module()
    transition = {
        "action_origin": "model",
        "board_changed": False,
        "before_frame_hash": "a" * 64,
        "after_frame_hash": "a" * 64,
        "before_level": 1,
        "after_level": 1,
        "before_score": 0,
        "after_score": 0,
        "reward": 0.0,
        "before_valid_actions": ["UP"],
        "valid_actions": ["UP"],
        "done": False,
        "game_over": False,
        "level_completed": False,
        "run_complete": False,
    }
    assert module._is_exact_unchanged_transition(transition)
    transition[field] = value
    assert not module._is_exact_unchanged_transition(transition)


def test_unexpected_host_query_failure_is_fixed_text_and_never_leaks_path(tmp_path: Path) -> None:
    module = _module()

    class FailingEvidence:
        revision = 0

        def query(self, request):
            raise OSError("failed opening /private/host/issued_receipt_registry.json")

    context = module._Context(tmp_path)
    state = context.session(tmp_path / "failure.json")
    state.evidence = FailingEvidence()
    state.initialized = True
    nonce = "f" * 32
    response = module._handle_evidence_query(
        context,
        state,
        {
            "schema_version": 1,
            "request_id": "host-failure",
            "nonce": nonce,
            "evidence_snapshot_revision": 0,
            "query": "frame",
            "params": {"frame_indices": [0]},
        },
        expected_nonce=nonce,
        seen_request_ids=set(),
    )

    assert response["ok"] is False
    assert response["error"] == "evidence query failed inside the host"
    assert "/private/host" not in json.dumps(response)
    assert state.invalid is True


def test_real_pinned_frame_tuple_is_canonicalized_at_every_evidence_boundary(
    tmp_path: Path, monkeypatch
) -> None:
    source_root = (
        Path(__file__).parents[2]
        / "scratchpad"
        / "taaf_scored_ref"
        / "src"
        / "ARC3-Inference"
    )
    monkeypatch.syspath_prepend(str(source_root))
    Frame = importlib.import_module("inference.agent.runtime_state").Frame
    module = _module()
    holder = _transaction_modules()

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = ((0, 1), (2, 3))

        def current_frame(self):
            return Frame(grid=self.grid, step=0, level=1)

        def play(self):
            action = SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            self._execute_action(action, batch_index=1, batch_size=1)

        def _execute_action(self, action, **kwargs):
            self.grid = ((0, 1), (2, 4))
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
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "pinned-frame.json")

    session.play()

    manifest = json.loads((session._stage1_artifact_dir / "manifest.json").read_text())
    assert manifest["status"] == "sealed"
    with sqlite3.connect(
        session._stage1_artifact_dir / "evidence" / "evidence.sqlite3"
    ) as connection:
        assert connection.execute("SELECT COUNT(*) FROM transitions").fetchone()[0] == 1
    with pytest.raises(ValueError):
        module._canonical_grid(([0, 1], [2, 3]))
    with pytest.raises(ValueError):
        module._canonical_grid([(0, 1), (2, 3)])


@pytest.mark.parametrize(
    "grid",
    [
        ((0, 1), (2,)),
        ((0, True), (2, 3)),
        ((0, 16), (2, 3)),
        ((0, 1.0), (2, 3)),
        (),
    ],
)
def test_grid_canonicalizer_rejects_nonexact_or_ragged_pinned_frames(grid) -> None:
    with pytest.raises(ValueError):
        _module()._canonical_grid(grid)


def test_reasoning_content_duplicate_update_markup_poisons_recovered_dispatch(
    tmp_path: Path,
) -> None:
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
    update = json.dumps(_empty_update(), separators=(",", ":"))
    holder["chat_message"] = {
        "reasoning_content": (
            "<tool_call><function=python><parameter=code>pass</parameter>"
            f"<parameter=state_update>{update}</parameter>"
            f"<parameter=state_update>{update}</parameter>"
            "</function></tool_call>"
        ),
        "content": "",
        "tool_calls": [],
    }
    agent = tool_agent.ToolAgent()

    response = agent._chat_completion([], tools=[])
    recovered, _ = module._markup_calls(response.message["reasoning_content"])
    function = recovered[0]["function"]
    dispatched = agent._dispatch_tool(
        tmp_path / "reasoning-poison.json",
        function["name"],
        json.loads(function["arguments"]),
    )

    assert holder["sandbox_calls"] == 0
    assert "rejected before dispatch" in dispatched.content
    assert agent._stage1_update_seen is True


def test_unknown_or_malformed_native_call_poisons_later_python_action(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules("action_error")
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
                "id": "unknown-first",
                "type": "function",
                "function": {"name": "shell", "arguments": "{}"},
            },
            {
                "id": "python-second",
                "type": "function",
                "function": {"name": "python", "arguments": '{"code":"pass"}'},
            },
        ]
    }
    agent = tool_agent.ToolAgent()

    response = agent._chat_completion([], tools=[])
    results = []
    for call in response.message["tool_calls"]:
        function = call["function"]
        results.append(
            agent._dispatch_tool(
                tmp_path / "whole-response-poison.json",
                function["name"],
                json.loads(function["arguments"]),
            )
        )

    assert holder["sandbox_calls"] == 0
    assert all("rejected before dispatch" in result.content for result in results)
    assert module.prepare_tool_calls({"tool_calls": {"not": "a list"}}).poisoned

    holder["chat_message"] = {
        "tool_calls": [
            {
                "id": "syntax-first",
                "type": "function",
                "function": {"name": "python", "arguments": '{"code":"if"}'},
            },
            {
                "id": "action-second",
                "type": "function",
                "function": {"name": "python", "arguments": '{"code":"pass"}'},
            },
        ]
    }
    second_agent = tool_agent.ToolAgent()
    second = second_agent._chat_completion([], tools=[])
    for call in second.message["tool_calls"]:
        function = call["function"]
        second_agent._dispatch_tool(
            tmp_path / "invalid-python-poison.json",
            function["name"],
            json.loads(function["arguments"]),
        )
    assert holder["sandbox_calls"] == 0


def test_all_text_channels_are_scanned_independently_and_split_updates_poison() -> None:
    module = _module()
    update = json.dumps(_empty_update(), separators=(",", ":"))
    call = lambda code: (
        "<tool_call><function=python>"
        f"<parameter=code>{code}</parameter>"
        f"<parameter=state_update>{update}</parameter>"
        "</function></tool_call>"
    )

    prepared = module.prepare_tool_calls(
        {
            "reasoning": call("pass"),
            "reasoning_content": call("result = 1"),
            "content": "",
            "tool_calls": [],
        }
    )

    assert prepared.poisoned
    assert prepared.update_count == 2
    assert len(prepared.tool_calls) == 2


def test_append_jsonl_retries_short_writes_and_rejects_zero_progress(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module()
    original_write = os.write

    def partial_write(descriptor, data):
        chunk = bytes(data[: max(1, len(data) // 2)])
        return original_write(descriptor, chunk)

    monkeypatch.setattr(os, "write", partial_write)
    path = tmp_path / "short-write.jsonl"
    module._append_jsonl(path, {"value": "complete"})
    assert json.loads(path.read_text()) == {"value": "complete"}

    monkeypatch.setattr(os, "write", lambda descriptor, data: 0)
    with pytest.raises(OSError, match="zero|progress"):
        module._append_jsonl(tmp_path / "zero-write.jsonl", {"value": 1})


def test_initialization_write_failure_can_only_publish_invalid_artifact(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module()
    holder = _transaction_modules()

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            return None

        def _execute_action(self, action, **kwargs):
            return {}

        def _execute_auto_reset(self):
            return None

        def step_env(self, arguments):
            return {}

    holder["solver"]._HarnessGameSession = Session
    original = module._Context.append_event

    def fail_start(self, state, event_type, payload):
        if event_type == "session_start":
            raise OSError("session-start fsync failed")
        return original(self, state, event_type, payload)

    monkeypatch.setattr(module._Context, "append_event", fail_start)
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "init-write.json")

    with pytest.raises(OSError, match="session-start"):
        session.play()

    root = session._stage1_artifact_dir
    if (root / "manifest.json").exists():
        assert json.loads((root / "manifest.json").read_text())["status"] == "invalid"
    else:
        assert (root / "INVALID").exists()


def test_manifest_parent_fsync_failure_leaves_rejecting_invalid_marker(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module()
    holder = _transaction_modules()
    original_fsync_parent = module._fsync_parent

    def fail_manifest_parent(path):
        if Path(path).name == "manifest.json":
            raise OSError("manifest parent fsync failed")
        return original_fsync_parent(path)

    monkeypatch.setattr(module, "_fsync_parent", fail_manifest_parent)
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )

    # Wrappers are installed on the original class, so use that exact class.
    session_cls = holder["solver"]._HarnessGameSession
    session = session_cls()
    session.state_path = tmp_path / "manifest-fsync.json"
    session.grid = [[0]]
    session.current_frame = lambda: SimpleNamespace(grid=session.grid, level=1)
    session.play()

    root = session._stage1_artifact_dir
    assert (root / "INVALID").exists()
    with pytest.raises(ValueError, match="invalid"):
        module.load_sealed_adoption_artifacts(root)


def test_first_prompt_suppresses_all_legacy_goal_action_plan_prose(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    tool_agent = holder["tool_agent"]
    base = tool_agent.ToolAgent

    def rendered_prompt(self, *args, **kwargs):
        return "\n".join(
            [
                "Working world model carried from earlier turns:",
                "- Goal model: reach the red object",
                "- Action model: RIGHT moves the avatar",
                "- Plan: move right three times",
                "old world prose",
                "Only tool: `python`. It receives `current_frame` and `action(actions)`.",
            ]
        )

    rendered_prompt._compact12_patched = True
    base._build_user_prompt = rendered_prompt
    base._run_python_tool._verify_patched = True
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path,
    )
    agent = tool_agent.ToolAgent()
    agent._summarized_knowledge = {
        "goal_model": "reach the red object",
        "action_model": "RIGHT moves the avatar",
        "current_plan": "move right three times",
    }
    agent._ensure_session(tmp_path / "prompt.json")

    prompt = agent._build_user_prompt(0, valid_actions=["UP"])

    assert "Goal model" not in prompt
    assert "Action model" not in prompt
    assert "Plan:" not in prompt
    assert "old world prose" not in prompt
    assert agent._summarized_knowledge == {}
    assert tool_agent.ToolAgent._build_user_prompt._compact12_patched is True
    assert tool_agent.ToolAgent._run_python_tool._verify_patched is True


def test_batch_finalization_event_oserror_forces_invalid_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module()
    holder = _transaction_modules()

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            try:
                self.step_env({"actions": [{"action": "UP"}] * 3})
            except OSError:
                pass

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
                "batch_index": 1,
                "batch_size": 3,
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
    original_append = module._Context.append_event

    def failing_append(self, state, event_type, payload):
        if event_type == "batch_finalization":
            raise OSError("batch event fsync failed")
        return original_append(self, state, event_type, payload)

    monkeypatch.setattr(module._Context, "append_event", failing_append)
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "batch-event-failure.json")

    session.play()

    assert json.loads((session._stage1_artifact_dir / "INVALID").read_text())["status"] == "invalid"


def test_sealed_adoption_artifacts_are_exact_and_evaluator_consumable(tmp_path: Path) -> None:
    """A sealed real adapter trace must replay without reconstructing missing fields."""

    module = _module()
    holder = _transaction_modules("action_error")
    tool_agent = holder["tool_agent"]
    update = _empty_update()
    update["planned_action_prefix"] = [{"action": "UP"}]
    update["predicted_effect"] = "avatar moves"
    holder["chat_message"] = {
        "tool_calls": [{
            "id": "decision",
            "type": "function",
            "function": {
                "name": "python",
                "arguments": json.dumps({"code": "pass", "state_update": update}),
            },
        }]
    }

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]
            self.analyzer = tool_agent.ToolAgent()
            self.analyzer._action_handler = self._handle_action

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            self.analyzer.analyze(self.state_path, 0)

        def _handle_action(self, actions):
            action = SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            payload = self._execute_action(action, batch_index=1, batch_size=1)
            return {
                "action_result": payload,
                "state": {"current_frame": self.grid, "history": [], "valid_actions": ["UP"]},
            }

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
            return {}

    holder["solver"]._HarnessGameSession = Session
    module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "evaluator.json")
    session.play()
    root = session._stage1_artifact_dir
    attempts = [json.loads(line) for line in (root / "attempts.jsonl").read_text().splitlines()]
    turns = [json.loads(line) for line in (root / "turns.jsonl").read_text().splitlines()]
    registry = json.loads((root / "issued_receipt_registry.json").read_text())
    owners = json.loads((root / "evidence_owners.json").read_text())

    assert turns[0]["accepted_update"] == update
    assert turns[0]["accepted_attempt_index"] == 0
    assert turns[0]["action_attempt_index"] == 0
    assert turns[0]["executed_actions"] == [{"action": "UP"}]
    assert len(turns[0]["action_outcome_ids"]) == 1
    assert owners == [{
        "transition_index": 0,
        "session_id": turns[0]["session_id"],
        "game_id": turns[0]["game_id"],
    }]
    assert turns[0]["terminal"] is False
    assert registry["query_receipts"] == []
    assert len(registry["action_outcomes"]) == 1
    assert "verifier" not in json.dumps(json.loads((root / "manifest.json").read_text())).lower()

    distinct = json.loads(json.dumps(update))
    distinct["planned_action_prefix"] = [{"action": "LEFT"}]
    distinct["predicted_effect"] = "avatar moves left"
    holder["chat_message"]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"code": "pass", "state_update": distinct}
    )
    second = Session(tmp_path / "evaluator-distinct.json")
    second.play()
    second_root = second._stage1_artifact_dir
    second_turns = [
        json.loads(line) for line in (second_root / "turns.jsonl").read_text().splitlines()
    ]
    assert second_turns[0]["accepted_update"] == distinct
    assert turns[0]["accepted_update"] != second_turns[0]["accepted_update"]

    projection = Session._qwen38_stage1_context_holder.project_sealed_sessions(
        CandidateAdoptionEvaluator()
    )
    assert len(projection["sessions"]) == 2
    assert projection["useful_turn_ids"]["direct"] == []

    loaded = module.load_sealed_adoption_artifacts(root)
    assert loaded["turns"] == turns
    with (root / "attempts.jsonl").open("ab") as handle:
        handle.write(b"{}\n")
    with pytest.raises(ValueError, match="digest|size|count|sealed"):
        module.load_sealed_adoption_artifacts(root)


def test_game_over_turn_waits_for_real_auto_reset_and_sealed_trace_replays(
    tmp_path: Path,
) -> None:
    module = _module()
    holder = _transaction_modules("action_error")
    tool_agent = holder["tool_agent"]
    update = _empty_update()
    update["planned_action_prefix"] = [{"action": "UP"}]
    holder["chat_message"] = {
        "tool_calls": [{
            "id": "fatal-move",
            "type": "function",
            "function": {
                "name": "python",
                "arguments": json.dumps({"code": "pass", "state_update": update}),
            },
        }]
    }

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]
            self.analyzer = tool_agent.ToolAgent()
            self.analyzer._action_handler = self._handle_action
            self.reset_count = 0

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            self.analyzer.analyze(self.state_path, 0)
            state = self.analyzer._stage1_session_state
            assert state.finalized_turns == []
            assert state.pending_terminal_turn is not None
            self._execute_auto_reset()

        def _handle_action(self, actions):
            action = SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            payload = self._execute_action(action, batch_index=1, batch_size=1)
            return {
                "action_result": payload,
                "state": {"current_frame": self.grid, "history": [], "valid_actions": []},
            }

        def _execute_action(self, action, **kwargs):
            reset = action.id.name == "RESET"
            self.grid = [[0 if reset else 1]]
            self.reset_count += reset
            return {
                "executed": True,
                "action_name": action.id.name,
                "action_data": {},
                "level": 1,
                "score": 0,
                "reward": 0.0,
                "valid_actions": ["UP"] if reset else [],
                "done": False,
                "game_over": not reset,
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
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "game-over.json")
    session.play()
    root = session._stage1_artifact_dir
    attempts = [json.loads(line) for line in (root / "attempts.jsonl").read_text().splitlines()]
    turns = [json.loads(line) for line in (root / "turns.jsonl").read_text().splitlines()]
    registry = json.loads((root / "issued_receipt_registry.json").read_text())
    owners = json.loads((root / "evidence_owners.json").read_text())

    projection = Session._qwen38_stage1_context_holder.project_sealed_sessions(
        CandidateAdoptionEvaluator()
    )

    assert len(projection["sessions"]) == 1
    assert session.reset_count == 1
    assert turns[0]["terminal"] is True
    assert turns[0]["lifecycle_events"][0]["reason"] == "engine_auto_reset"
    assert len(registry["engine_events"]) == 1
    assert len(registry["action_outcomes"]) == 1


def test_reinstall_after_base_reexposure_keeps_solver_and_agent_on_one_context(
    tmp_path: Path,
) -> None:
    module = _module()
    holder = _transaction_modules()
    tool_agent = holder["tool_agent"]
    solver = holder["solver"]
    original_base = tool_agent.ToolAgent
    assert module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=solver,
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "first",
    )
    first_stage = tool_agent.ToolAgent
    tool_agent.ToolAgent = original_base
    solver.ToolAgent = original_base

    assert module.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=solver,
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "second",
    )

    assert tool_agent.ToolAgent is not first_stage
    context_holder = solver._HarnessGameSession._qwen38_stage1_context_holder
    agent = tool_agent.ToolAgent()
    path = tmp_path / "reinstalled.json"
    agent._ensure_session(path)
    assert context_holder.context.session(path) is agent._stage1_session_state


def test_action_then_sandbox_raise_commits_shadow_and_records_exact_failure(
    tmp_path: Path,
) -> None:
    module = _module()
    holder = _transaction_modules()
    tool_agent = holder["tool_agent"]
    propagating_analyze = tool_agent.ToolAgent.analyze

    def pinned_swallowing_analyze(self, *args, **kwargs):
        try:
            return propagating_analyze(self, *args, **kwargs)
        except RuntimeError:
            return None

    tool_agent.ToolAgent.analyze = pinned_swallowing_analyze

    def raising_sandbox(*, code, timeout_seconds, initial_state, action_handler):
        action_handler([{"action": "UP"}])
        raise RuntimeError("sandbox transport failed after action")

    tool_agent.run_sandboxed_python = raising_sandbox
    holder["sandbox"].run_sandboxed_python = raising_sandbox
    update = _empty_update()
    update["planned_action_prefix"] = [{"action": "UP"}]
    holder["chat_message"] = {
        "tool_calls": [{
            "id": "raise-after-action",
            "type": "function",
            "function": {
                "name": "python",
                "arguments": json.dumps({"code": "pass", "state_update": update}),
            },
        }]
    }

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]
            self.analyzer = tool_agent.ToolAgent()
            self.analyzer._action_handler = self._handle_action

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            assert self.analyzer.analyze(self.state_path, 0) is None

        def _handle_action(self, actions):
            action = SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            payload = self._execute_action(action, batch_index=1, batch_size=1)
            return {"action_result": payload, "state": {"current_frame": self.grid}}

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
                "batch_index": 1,
                "batch_size": 1,
            }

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
    session = Session(tmp_path / "raise-after-action.json")
    session.play()
    state = session.analyzer._stage1_session_state

    assert state.ledger.revision == 1
    assert len(state.action_outcomes) == 1
    attempts = [json.loads(line) for line in (state.attempt_path).read_text().splitlines()]
    assert attempts[0]["status"] == "valid_tool_call"
    events = [json.loads(line) for line in state.event_path.read_text().splitlines()]
    assert any(event["event_type"] == "execution_failure" for event in events)
    root = session._stage1_artifact_dir
    assert json.loads((root / "INVALID").read_text())["status"] == "invalid"


def _sealed_projection_fixture(module, tmp_path: Path):
    holder = _transaction_modules()

    class Session:
        def __init__(self, state_path: Path) -> None:
            self.state_path = state_path
            self.grid = [[0]]

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            return "played"

        def _execute_action(self, action, **kwargs):
            raise AssertionError("fixture executes no actions")

        def _execute_auto_reset(self):
            raise AssertionError("fixture executes no reset")

        def step_env(self, arguments):
            raise AssertionError("fixture executes no batch")

    holder["solver"]._HarnessGameSession = Session
    module.install(
        enabled=True,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=tmp_path / "artifacts",
    )
    session = Session(tmp_path / "projection.json")
    session.play()
    context_holder = Session._qwen38_stage1_context_holder
    state = next(iter(context_holder.context.sessions.values()))
    return session, context_holder, state


class _ProjectionAdapter:
    def __init__(self) -> None:
        self.calls = 0
        self.session_seal_sha256 = None

    def evaluate_candidate_adoption(
        self, attempts, turns, registry, evidence_owners, registry_verifier
    ):
        self.calls += 1
        assert not any(
            hasattr(registry_verifier, name)
            for name in ("issue_registry_mac", "seal_session", "destroy", "state", "key")
        )
        slots = {
            name: getattr(registry_verifier, name)
            for name in type(registry_verifier).__slots__
        }
        assert all(type(value) in {str, bool} for value in slots.values())
        self.session_seal_sha256 = registry_verifier.verify_registry(registry)
        assert type(self.session_seal_sha256) is str
        assert len(self.session_seal_sha256) == 64
        return {
            "session_id": registry.get("query_receipts", []) and "unexpected" or "session",
            "attempt_count": len(attempts),
            "turn_count": len(turns),
            "owner_count": len(evidence_owners),
        }

    def aggregate_candidate_reports(self, reports):
        return {"schema_version": 1, "reports": reports}


def test_live_session_seal_projects_once_and_destroys_authority(tmp_path: Path) -> None:
    module = _module()
    session, holder, state = _sealed_projection_fixture(module, tmp_path)
    manifest = json.loads((session._stage1_artifact_dir / "manifest.json").read_text())

    assert set(manifest) == {
        "schema_version", "status", "session_seal_payload", "session_seal"
    }
    assert [record["relative_path"] for record in manifest["session_seal_payload"]["artifacts"]] == [
        "attempts.jsonl",
        "turns.jsonl",
        "issued_receipt_registry.json",
        "evidence_owners.json",
        "events.jsonl",
        "evidence/evidence.sqlite3",
        "evidence/evidence.seal.json",
    ]
    owned = state.authority._secret
    adapter = _ProjectionAdapter()

    projection = holder.project_sealed_sessions(adapter)

    assert projection == {
        "schema_version": 1,
        "reports": [{"session_id": "session", "attempt_count": 0, "turn_count": 0, "owner_count": 0}],
    }
    assert adapter.calls == 1
    assert adapter.session_seal_sha256 == hashlib.sha256(
        (session._stage1_artifact_dir / "manifest.json").read_bytes()
    ).hexdigest()
    assert owned == bytearray(32)
    assert state.authority.state == module.LiveHmacAuthority.DESTROYED
    assert holder.context.lifecycle == "PROJECTED"
    with pytest.raises(module.ProjectionUnavailable):
        holder.project_sealed_sessions(_ProjectionAdapter())


def test_projection_not_ready_is_nonconsuming(tmp_path: Path) -> None:
    module = _module()
    context = module._Context(tmp_path)
    state = context.session(tmp_path / "open.json")

    with pytest.raises(module.ProjectionNotReady):
        context.project_sealed_sessions(_ProjectionAdapter())

    assert context.lifecycle == "OPEN"
    assert state.authority is None
    assert context.session(tmp_path / "second.json") is not None


@pytest.mark.parametrize(
    "relative_path",
    [
        "attempts.jsonl",
        "turns.jsonl",
        "issued_receipt_registry.json",
        "evidence_owners.json",
        "events.jsonl",
        "evidence/evidence.sqlite3",
        "evidence/evidence.seal.json",
    ],
)
def test_projection_rejects_mutation_of_every_sealed_authority(
    tmp_path: Path, relative_path: str
) -> None:
    module = _module()
    session, holder, state = _sealed_projection_fixture(module, tmp_path)
    path = session._stage1_artifact_dir / relative_path
    path.write_bytes(path.read_bytes() + b" ")
    owned = state.authority._secret

    with pytest.raises(module.ProjectionUnavailable):
        holder.project_sealed_sessions(_ProjectionAdapter())

    assert holder.context.lifecycle == "FAILED"
    assert owned == bytearray(32)


def test_authority_is_domain_fixed_one_use_and_secret_free() -> None:
    module = _module()
    authority = module.LiveHmacAuthority(b"s" * 32)
    body = {
        "schema_version": 1,
        "authority": "stage1_evidence_store",
        "authority_version": 1,
        "query_receipts": [],
        "action_outcomes": [],
        "engine_events": [],
    }
    registry = {**body, "registry_mac": authority.issue_registry_mac(body)}
    payload = {"schema_version": 1, "artifacts": []}
    seal = authority.seal_session(payload)
    manifest_sha256 = hashlib.sha256(b"canonical-manifest").hexdigest()

    assert "73" * 32 not in repr(authority)
    assert authority.verify_session_seal(payload, seal) is True
    assert authority.verify_registry(registry, manifest_sha256) == manifest_sha256
    with pytest.raises(RuntimeError):
        authority.verify_registry(registry, manifest_sha256)
    with pytest.raises((TypeError, AttributeError)):
        copy.copy(authority)
    authority.destroy()
    assert authority.state == module.LiveHmacAuthority.DESTROYED


def test_projection_concurrency_runs_evaluator_exactly_once(tmp_path: Path) -> None:
    module = _module()
    _, holder, _ = _sealed_projection_fixture(module, tmp_path)
    entered = threading.Event()
    release = threading.Event()

    class BlockingAdapter(_ProjectionAdapter):
        def evaluate_candidate_adoption(self, *args):
            result = super().evaluate_candidate_adoption(*args)
            entered.set()
            assert release.wait(5)
            return result

    adapter = BlockingAdapter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(holder.project_sealed_sessions, adapter)
        assert entered.wait(5)
        second = pool.submit(holder.project_sealed_sessions, adapter)
        with pytest.raises(module.ProjectionUnavailable):
            second.result(timeout=2)
        release.set()
        assert first.result(timeout=5)["schema_version"] == 1

    assert adapter.calls == 1


@pytest.mark.parametrize("failure_kind", ["backend_base_exception", "wipe_failure", "skipped_verify"])
def test_projection_failure_is_generic_terminal_and_consumes_authority(
    tmp_path: Path, monkeypatch, failure_kind: str
) -> None:
    module = _module()
    _, holder, state = _sealed_projection_fixture(module, tmp_path)
    owned = state.authority._secret

    class FailingAdapter(_ProjectionAdapter):
        def evaluate_candidate_adoption(self, *args):
            if failure_kind == "skipped_verify":
                return {"unverified": True}
            args[-1].verify_registry(args[2])
            raise KeyboardInterrupt("backend-secret-text")

    adapter = _ProjectionAdapter() if failure_kind == "wipe_failure" else FailingAdapter()
    if failure_kind == "wipe_failure":
        monkeypatch.setattr(
            module.LiveHmacAuthority,
            "destroy",
            lambda self: (_ for _ in ()).throw(RuntimeError("wipe-secret-text")),
        )

    with pytest.raises(module.ProjectionUnavailable) as captured:
        holder.project_sealed_sessions(adapter)

    assert str(captured.value) == "Stage 1 projection is unavailable"
    assert captured.value.__cause__ is None
    assert holder.context.lifecycle == "FAILED"
    assert owned == bytearray(32)
    assert state.authority.state == module.LiveHmacAuthority.DESTROYED


@pytest.mark.parametrize(
    "attack",
    ["extra", "hardlink", "symlink", "repointed_root", "oversized", "during_read"],
)
def test_projection_rejects_nonexact_posix_artifact_graph(
    tmp_path: Path, monkeypatch, attack: str
) -> None:
    module = _module()
    session, holder, _ = _sealed_projection_fixture(module, tmp_path)
    root = session._stage1_artifact_dir
    if attack == "extra":
        (root / "unexpected.tmp").write_bytes(b"x")
    elif attack == "hardlink":
        os.link(root / "attempts.jsonl", tmp_path / "shared-attempts")
    elif attack == "symlink":
        original = tmp_path / "original-attempts"
        (root / "attempts.jsonl").rename(original)
        (root / "attempts.jsonl").symlink_to(original)
    elif attack == "repointed_root":
        import shutil

        retained = root.with_name(root.name + "-retained")
        root.rename(retained)
        shutil.copytree(retained, root)
    elif attack == "during_read":
        original_read = module._read_descriptor_bounded
        replaced = False

        def replace_after_read(descriptor, expected_size):
            nonlocal replaced
            raw = original_read(descriptor, expected_size)
            if not replaced:
                replaced = True
                path = root / "attempts.jsonl"
                path.rename(tmp_path / "opened-attempts")
                path.write_bytes(raw)
            return raw

        monkeypatch.setattr(module, "_read_descriptor_bounded", replace_after_read)
    else:
        monkeypatch.setattr(module, "MAX_SEALED_GRAPH_BYTES", 1)

    with pytest.raises(module.ProjectionUnavailable):
        holder.project_sealed_sessions(_ProjectionAdapter())

    assert holder.context.lifecycle == "FAILED"


def test_projection_rechecks_bindings_after_evaluator_and_aggregator(tmp_path: Path) -> None:
    module = _module()
    session, holder, _ = _sealed_projection_fixture(module, tmp_path)
    registry_path = session._stage1_artifact_dir / "issued_receipt_registry.json"

    class MutatingAdapter(_ProjectionAdapter):
        def evaluate_candidate_adoption(self, *args):
            report = super().evaluate_candidate_adoption(*args)
            registry_path.write_bytes(registry_path.read_bytes() + b" ")
            return report

    with pytest.raises(module.ProjectionUnavailable):
        holder.project_sealed_sessions(MutatingAdapter())

    assert holder.context.lifecycle == "FAILED"


def test_registry_verifier_contains_only_digests_and_rejects_swap_or_malformed() -> None:
    module = _module()
    registry = {"schema_version": 1, "registry_mac": "a" * 64}
    registry_sha256 = hashlib.sha256(module._json_bytes(registry)).hexdigest()
    manifest_sha256 = hashlib.sha256(b"manifest").hexdigest()

    verifier = module._RegistryVerifier(
        registry_sha256, manifest_sha256, module._REGISTRY_VERIFIER_GUARD
    )
    assert verifier.verify_registry(registry) == manifest_sha256
    assert all(
        type(getattr(verifier, name)) in {str, bool}
        for name in type(verifier).__slots__
    )
    with pytest.raises(RuntimeError):
        verifier.verify_registry(registry)

    swapped = module._RegistryVerifier(
        registry_sha256, manifest_sha256, module._REGISTRY_VERIFIER_GUARD
    )
    assert swapped.verify_registry({**registry, "registry_mac": "b" * 64}) is None
    malformed = module._RegistryVerifier(
        registry_sha256, manifest_sha256, module._REGISTRY_VERIFIER_GUARD
    )
    assert malformed.verify_registry({"schema_version": 1, "registry_mac": float("nan")}) is None


def test_projection_rejects_evidence_directory_replacement_during_evaluation(
    tmp_path: Path,
) -> None:
    import shutil

    module = _module()
    session, holder, _ = _sealed_projection_fixture(module, tmp_path)
    evidence = session._stage1_artifact_dir / "evidence"

    class ReplacingAdapter(_ProjectionAdapter):
        def evaluate_candidate_adoption(self, *args):
            self.calls += 1
            assert args[-1].verify_registry(args[2])
            report = {"session_id": "session"}
            retained = tmp_path / "evidence-retained"
            evidence.rename(retained)
            shutil.copytree(retained, evidence)
            return report

    with pytest.raises(module.ProjectionUnavailable):
        holder.project_sealed_sessions(ReplacingAdapter())
    assert holder.context.lifecycle == "FAILED"


def test_root_descriptor_close_error_forces_generic_failed_projection(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module()
    _, holder, state = _sealed_projection_fixture(module, tmp_path)
    root_descriptor = state.root_descriptor
    original_close = module.os.close

    def fail_root_close(descriptor):
        if descriptor == root_descriptor:
            raise OSError("close-secret-text")
        return original_close(descriptor)

    monkeypatch.setattr(module.os, "close", fail_root_close)
    class LegacyCompatibleAdapter(_ProjectionAdapter):
        def evaluate_candidate_adoption(self, *args):
            self.calls += 1
            assert args[-1].verify_registry(args[2])
            return {"session_id": "session"}

    with pytest.raises(module.ProjectionUnavailable) as captured:
        holder.project_sealed_sessions(LegacyCompatibleAdapter())
    assert str(captured.value) == "Stage 1 projection is unavailable"
    assert captured.value.__cause__ is None
    assert holder.context.lifecycle == "FAILED"


def test_initialize_artifacts_wipes_state_recovery_key_when_store_construction_fails(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module()
    context = module._Context(tmp_path / "artifacts")
    state = context.session(tmp_path / "failed-store.json")
    captured: dict[str, bytearray] = {}

    class FailingStore:
        def __init__(self, root, session_id, *, recovery_key):
            captured["key"] = recovery_key
            raise ValueError("store construction failed")

    monkeypatch.setattr(module, "EvidenceStore", FailingStore)
    session = SimpleNamespace(
        state_path=state.state_path,
        current_frame=lambda: SimpleNamespace(grid=[[0]], level=1),
        game=None,
    )

    with pytest.raises(ValueError, match="store construction failed"):
        module._initialize_artifacts(context, state, session, SimpleNamespace())

    assert captured["key"] == bytearray(32)
    assert state.recovery_key is None


def test_live_graph_evidence_descriptor_is_closed_when_post_open_stat_fails(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module()
    _, holder, _ = _sealed_projection_fixture(module, tmp_path)
    original_open = module.os.open
    original_fstat = module.os.fstat
    evidence_descriptor: int | None = None

    def tracking_open(path, *args, **kwargs):
        nonlocal evidence_descriptor
        descriptor = original_open(path, *args, **kwargs)
        if path == "evidence" and "dir_fd" in kwargs:
            evidence_descriptor = descriptor
        return descriptor

    def failing_fstat(descriptor):
        if descriptor == evidence_descriptor:
            raise OSError("evidence fstat failed")
        return original_fstat(descriptor)

    monkeypatch.setattr(module.os, "open", tracking_open)
    monkeypatch.setattr(module.os, "fstat", failing_fstat)
    monkeypatch.setattr(module, "_require_posix_artifact_support", lambda: None)

    with pytest.raises(module.ProjectionUnavailable):
        holder.project_sealed_sessions(_ProjectionAdapter())

    assert evidence_descriptor is not None
    with pytest.raises(OSError):
        original_fstat(evidence_descriptor)


@pytest.mark.parametrize("continuation", ["native_tool", "markup_recovery", "context_retry"])
def test_outbound_image_guard_preserves_real_pinned_message_pairings(continuation) -> None:
    module = _module()
    old_text = {"type": "text", "text": "historic text must remain byte exact\nline 2"}
    old_image = _pinned_image_part("old-frame")
    historical = {"role": "user", "content": [old_text, old_image]}
    active = {
        "role": "user",
        "content": [
            {"type": "text", "text": "current turn\n\nCurrent grid image:"},
            _pinned_image_part("active-frame"),
        ],
    }
    marked_active = module._ActiveUserMessage(active, "turn-token")
    assistant = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "python", "arguments": '{"code":"pass"}'},
        }],
    }
    tool = {"role": "tool", "tool_call_id": "call-1", "content": "result"}
    messages = [
        {"role": "system", "content": "system"},
        historical,
        {"role": "assistant", "content": "completed history"},
        marked_active,
    ]
    if continuation == "native_tool":
        messages.extend([assistant, tool])
    elif continuation == "markup_recovery":
        assistant = {
            "role": "assistant",
            "reasoning": "<tool_call>not parsed</tool_call>",
            "content": "",
        }
        messages.extend([assistant, {"role": "user", "content": "retry exactly"}])

    before = json.loads(json.dumps(messages))
    outbound = module._canonical_outbound_messages(
        messages, active_turn_token="turn-token", expected_images=1
    )
    if continuation == "context_retry":
        outbound = module._canonical_outbound_messages(
            messages, active_turn_token="turn-token", expected_images=1
        )

    assert json.loads(json.dumps(messages)) == before
    assert _image_count(outbound) == 1
    assert historical["content"] == [old_text, old_image]
    assert outbound[1]["content"] == old_text["text"]
    assert outbound[3] == active
    assert all(type(message) is dict for message in outbound)
    if continuation == "native_tool":
        assert outbound[-2] == assistant
        assert outbound[-1] == tool


@pytest.mark.parametrize(
    "active_content",
    [
        "no image",
        [_pinned_image_part("a"), _pinned_image_part("b")],
        {"type": "image_url"},
    ],
)
def test_outbound_image_guard_fails_closed_on_zero_multiple_or_malformed_content(
    active_content,
) -> None:
    module = _module()
    active = module._ActiveUserMessage(
        {"role": "user", "content": active_content}, "turn-token"
    )
    with pytest.raises(ValueError, match="image|content"):
        module._canonical_outbound_messages(
            [active], active_turn_token="turn-token", expected_images=1
        )


def test_history_image_strip_accepts_non_list_text_but_rejects_malformed_content() -> None:
    module = _module()
    string_history = {"role": "user", "content": "unchanged historical text"}
    active = {
        "role": "user",
        "content": [{"type": "text", "text": "now"}, _pinned_image_part()],
    }
    marked_active = module._ActiveUserMessage(active, "turn-token")
    outbound = module._canonical_outbound_messages(
        [
            {"role": "system", "content": "system"},
            string_history,
            {"role": "assistant", "content": "completed history"},
            marked_active,
        ],
        active_turn_token="turn-token",
        expected_images=1,
    )
    assert string_history["content"] == "unchanged historical text"
    assert outbound[1] == string_history

    malformed_history = {"role": "user", "content": {"text": "ambiguous"}}
    with pytest.raises(ValueError, match="content"):
        module._canonical_outbound_messages(
            [
                {"role": "system", "content": "system"},
                malformed_history,
                {"role": "assistant", "content": "completed history"},
                marked_active,
            ],
            active_turn_token="turn-token",
            expected_images=1,
        )


@pytest.mark.parametrize(
    "malformed",
    [
        42,
        {"role": "user", "content": [{"type": "vendor_blob", "data": "x"}]},
        {"role": "user", "content": [{"type": "text", "text": 7}]},
        {"role": "user", "content": [{"type": "input_image", "image_url": "x"}]},
        {
            "role": "user",
            "content": [{
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": "eA=="},
            }],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "old"},
                {"type": "image_url", "image_url": {"url": "data:image/"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "old"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,/x=="},
                },
            ],
        },
        {"role": "user", "content": [{"type": "text", "text": "x", "extra": 1}]},
        {"role": "unknown", "content": "x"},
        {"role": "tool", "tool_call_id": "call", "content": "x", "extra": 1},
    ],
)
def test_noncanonical_message_tree_fails_before_outbound_build(malformed) -> None:
    module = _module()
    active = module._ActiveUserMessage(
        {
            "role": "user",
            "content": [{"type": "text", "text": "now"}, _pinned_image_part()],
        },
        "turn-token",
    )
    messages = [malformed, active]

    with pytest.raises(ValueError):
        module._canonical_outbound_messages(
            messages, active_turn_token="turn-token", expected_images=1
        )


def test_noncanonical_messages_never_reach_underlying_http_seam(tmp_path: Path) -> None:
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
    agent._ensure_session(tmp_path / "preflight.json")
    agent._stage1_session_state.initialized = True
    agent._stage1_session_state.current_turn = {}
    agent._stage1_active_user_token = "turn-token"
    active = agent._build_user_message("turn", None)
    malformed_messages = [
        42,
        {"role": "user", "content": [{"type": "vendor_blob", "data": "x"}]},
        {"role": "user", "content": [{"type": "text", "text": 7}]},
        {"role": "user", "content": [{"type": "input_image", "image_url": "x"}]},
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/"}}],
        },
    ]

    for malformed in malformed_messages:
        with pytest.raises(ValueError):
            agent._chat_completion(
                [malformed, active], tools=[{"type": "function"}]
            )

    system = {"role": "system", "content": "system"}
    invalid_sequences = [
        [system, active, {"role": "tool", "tool_call_id": "orphan", "content": "x"}],
        [
            system,
            active,
            {"role": "assistant", "tool_calls": [{
                "id": "call-a", "type": "function",
                "function": {"name": "python", "arguments": '{"code":"pass"}'},
            }]},
            {"role": "tool", "tool_call_id": "call-b", "content": "x"},
        ],
        [system, active, {"role": "user", "content": "consecutive"}],
        [
            system,
            active,
            {"role": "assistant", "tool_calls": [{
                "id": "call-shell", "type": "function",
                "function": {"name": "shell", "arguments": "{}"},
            }]},
        ],
    ]
    invalid_active_contents = [
        [_pinned_image_part("image-only")],
        [_pinned_image_part("reversed"), {"type": "text", "text": "late"}],
        [
            {"type": "text", "text": "jpeg"},
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64,"
                    + base64.b64encode(b"jpeg").decode("ascii")
                },
            },
        ],
        [
            {"type": "text", "text": "fake png"},
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(b"not a png header at all").decode("ascii")
                },
            },
        ],
    ]
    invalid_sequences.extend(
        [
            system,
            module._ActiveUserMessage(
                {"role": "user", "content": content}, "turn-token"
            ),
        ]
        for content in invalid_active_contents
    )
    for invalid in invalid_sequences:
        with pytest.raises(ValueError):
            agent._chat_completion(invalid, tools=[{"type": "function"}])

    assert holder.get("request_messages", []) == []


def test_private_active_marker_survives_deepcopy_and_lost_marker_fails_closed() -> None:
    module = _module()
    old_visual = {
        "role": "user",
        "content": [{"type": "text", "text": "old"}, _pinned_image_part("old")],
    }
    active = module._ActiveUserMessage(
        {
            "role": "user",
            "content": [{"type": "text", "text": "now"}, _pinned_image_part("now")],
        },
        "turn-token",
    )
    copied_messages = copy.deepcopy([
        {"role": "system", "content": "system"},
        old_visual,
        {"role": "assistant", "content": "completed history"},
        active,
    ])
    assert "turn-token" not in json.dumps(copied_messages)

    outbound = module._canonical_outbound_messages(
        copied_messages, active_turn_token="turn-token", expected_images=1
    )

    assert _image_count(outbound) == 1
    assert _image_count(copied_messages) == 2
    assert all(type(message) is dict for message in outbound)
    assert outbound[1] is not copied_messages[1]
    assert outbound[3] is not copied_messages[3]
    stale_plus_recovery = [copy.deepcopy(old_visual), {"role": "user", "content": "retry"}]
    with pytest.raises(ValueError, match="marked current user"):
        module._canonical_outbound_messages(
            stale_plus_recovery,
            active_turn_token="turn-token",
            expected_images=1,
        )

    text_only_active = module._ActiveUserMessage(
        {"role": "user", "content": "current text only"}, "turn-token"
    )
    image_bearing_retry = {
        "role": "user",
        "content": [{"type": "text", "text": "retry"}, _pinned_image_part("late")],
    }
    with pytest.raises(ValueError, match="non-active|expected 1 images"):
        module._canonical_outbound_messages(
            [text_only_active, image_bearing_retry],
            active_turn_token="turn-token",
            expected_images=1,
        )


def test_outbound_build_is_nonmutating_under_concurrent_shared_aliases() -> None:
    module = _module()
    old_visual = {
        "role": "user",
        "content": [{"type": "text", "text": "shared"}, _pinned_image_part("old")],
    }
    before = copy.deepcopy(old_visual)

    def build(index: int):
        token = f"turn-{index}"
        active = module._ActiveUserMessage(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"current-{index}"},
                    _pinned_image_part(f"frame-{index}"),
                ],
            },
            token,
        )
        return module._canonical_outbound_messages(
            [
                {"role": "system", "content": "system"},
                old_visual,
                {"role": "assistant", "content": "completed history"},
                active,
            ],
            active_turn_token=token,
            expected_images=1,
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        outputs = list(executor.map(build, range(16)))

    assert old_visual == before
    assert all(_image_count(output) == 1 for output in outputs)
    assert all(output[1]["content"] == "shared" for output in outputs)


def test_enabled_and_disabled_outbound_match_actual_stage0_message_contract() -> None:
    module = _module()
    enabled = module._ActiveUserMessage(
        {
            "role": "user",
            "content": [{"type": "text", "text": "current"}, _pinned_image_part()],
        },
        "enabled-turn",
    )
    enabled_outbound = module._canonical_outbound_messages(
        [{"role": "system", "content": "system"}, enabled],
        active_turn_token="enabled-turn",
        expected_images=1,
    )
    enabled_contract = _stage0_message_contract(enabled_outbound)
    assert enabled_contract["content_kinds"] == ["text", "text+image_url"]
    assert enabled_contract["image_count"] == 1

    historical_visual = {
        "role": "user",
        "content": [{"type": "text", "text": "historical exact text"}, _pinned_image_part("old")],
    }
    disabled = module._ActiveUserMessage(
        {"role": "user", "content": "current text only"}, "disabled-turn"
    )
    disabled_messages = [
        {"role": "system", "content": "system"},
        historical_visual,
        {"role": "assistant", "content": "completed"},
        disabled,
    ]
    before = copy.deepcopy(disabled_messages)
    disabled_outbound = module._canonical_outbound_messages(
        disabled_messages,
        active_turn_token="disabled-turn",
        expected_images=0,
    )
    disabled_contract = _stage0_message_contract(disabled_outbound)
    assert disabled_contract["content_kinds"] == ["text", "text", "text", "text"]
    assert disabled_contract["image_count"] == 0
    assert disabled_outbound[1]["content"] == "historical exact text"
    assert disabled_messages == before


@pytest.mark.parametrize(
    "content",
    [
        [_pinned_image_part()],
        [_pinned_image_part(), {"type": "text", "text": "reversed"}],
        [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}, _pinned_image_part()],
        [{"type": "text", "text": "a"}, _pinned_image_part("one"), _pinned_image_part("two")],
        [{"type": "text", "text": "a"}, _pinned_image_part(), {"type": "text", "text": "extra"}],
        [
            {"type": "text", "text": "jpeg"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b"jpeg").decode("ascii")},
            },
        ],
        [
            {"type": "text", "text": "webp"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/webp;base64," + base64.b64encode(b"webp").decode("ascii")},
            },
        ],
    ],
)
def test_stage0_rejected_multipart_shapes_are_rejected_by_stage1(content) -> None:
    module = _module()
    plain = {"role": "user", "content": content}
    marked = module._ActiveUserMessage(copy.deepcopy(plain), "turn-token")
    messages = [{"role": "system", "content": "system"}, marked]

    with pytest.raises(RuntimeError, match="immutable request contract"):
        _stage0_message_contract([
            {"role": "system", "content": "system"}, plain
        ])
    with pytest.raises(ValueError):
        module._canonical_outbound_messages(
            messages, active_turn_token="turn-token", expected_images=1
        )


@pytest.mark.parametrize(
    "suffix",
    [
        [{"role": "tool", "tool_call_id": "orphan", "content": "result"}],
        [
            {"role": "assistant", "tool_calls": [{
                "id": "call-a", "type": "function",
                "function": {"name": "python", "arguments": '{"code":"pass"}'},
            }]},
            {"role": "tool", "tool_call_id": "call-b", "content": "result"},
        ],
        [{"role": "assistant", "tool_calls": [
            {
                "id": "same", "type": "function",
                "function": {"name": "python", "arguments": '{"code":"a"}'},
            },
            {
                "id": "same", "type": "function",
                "function": {"name": "python", "arguments": '{"code":"b"}'},
            },
        ]}],
        [{"role": "assistant", "tool_calls": [{
            "id": "", "type": "function",
            "function": {"name": "python", "arguments": '{"code":"pass"}'},
        }]}],
        [{"role": "assistant", "tool_calls": [{
            "id": "call-shell", "type": "function",
            "function": {"name": "shell", "arguments": "{}"},
        }]}],
        [{"role": "user", "content": "illegal consecutive user"}],
    ],
)
def test_stage0_rejected_transitions_and_tool_pairs_fail_stage1_preflight(suffix) -> None:
    module = _module()
    active = module._ActiveUserMessage(
        {
            "role": "user",
            "content": [{"type": "text", "text": "current"}, _pinned_image_part()],
        },
        "turn-token",
    )
    messages = [{"role": "system", "content": "system"}, active, *suffix]
    plain = json.loads(json.dumps(messages))

    with pytest.raises(RuntimeError, match="immutable request contract"):
        _stage0_message_contract(plain)
    with pytest.raises(ValueError):
        module._canonical_outbound_messages(
            messages, active_turn_token="turn-token", expected_images=1
        )


@pytest.mark.parametrize(
    "additions",
    [
        [],
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "native-1",
                    "type": "function",
                    "function": {"name": "python", "arguments": '{"code":"pass"}'},
                }],
            },
            {"role": "tool", "tool_call_id": "native-1", "content": "result"},
        ],
        [
            {
                "role": "assistant",
                "reasoning": "<tool_call>markup recovery</tool_call>",
                "content": "",
            },
            {"role": "user", "content": "retry exactly"},
        ],
    ],
    ids=["context-retry", "native-tool-continuation", "markup-recovery"],
)
def test_every_same_turn_http_dispatch_keeps_exactly_one_image(
    tmp_path: Path, additions
) -> None:
    module = _module()
    holder = _transaction_modules()
    holder["validate_stage0"] = True
    holder["same_turn_continuations"] = [additions]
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

    Session(tmp_path / "same-turn.json").play()

    assert len(holder["request_messages"]) == 2
    assert [_image_count(request) for request in holder["request_messages"]] == [1, 1]
    if additions:
        assert holder["request_messages"][1][-len(additions):] == additions


def test_active_stage1_request_fails_before_http_when_image_is_missing(
    tmp_path: Path,
) -> None:
    module = _module()
    holder = _transaction_modules()
    holder["active_content"] = "text-only current turn"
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

    with pytest.raises(ValueError, match="expected 1 images"):
        Session(tmp_path / "missing-image.json").play()

    assert holder.get("request_messages", []) == []


def test_image_disabled_stage1_two_turns_and_retries_send_zero_images(
    tmp_path: Path,
) -> None:
    module = _module()
    holder = _transaction_modules()
    holder["validate_stage0"] = True
    holder["multimodal_enabled"] = False
    holder["active_content"] = "text-only current turn"
    holder["same_turn_continuations"] = [[
        {"role": "assistant", "content": "no action yet"},
        {"role": "user", "content": "retry exactly"},
    ]]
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
            self.analyzer.analyze(self.state_path, 1)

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
    session = Session(tmp_path / "text-only-stage1.json")

    session.play()

    assert len(holder["request_messages"]) == 4
    assert [_image_count(request) for request in holder["request_messages"]] == [0] * 4
    assert _image_count(session.analyzer._history_messages) == 0
    assert session.analyzer._history_messages[0]["content"] == "text-only current turn"


def test_image_disabled_stage1_rejects_unexpected_image_before_http(
    tmp_path: Path,
) -> None:
    module = _module()
    holder = _transaction_modules()
    holder["multimodal_enabled"] = False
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

    with pytest.raises(ValueError, match="expected 0 images"):
        Session(tmp_path / "unexpected-image.json").play()

    assert holder.get("request_messages", []) == []


def test_two_analyzer_turns_keep_one_image_and_payload_size_constant(tmp_path: Path) -> None:
    module = _module()
    holder = _transaction_modules()
    holder["validate_stage0"] = True
    holder["image_payload"] = "A" * 100_000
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
            self.analyzer.analyze(self.state_path, 1)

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
    session = Session(tmp_path / "image-history.json")
    session.play()

    requests = holder["request_messages"]
    assert len(requests) == 2
    assert [_image_count(request) for request in requests] == [1, 1]
    sizes = [len(json.dumps(request, separators=(",", ":"))) for request in requests]
    assert sizes[1] < sizes[0] + 1_000
    assert _image_count(session.analyzer._history_messages) == 0


def test_disabled_control_does_not_strip_or_validate_images() -> None:
    module = _module()
    holder = _transaction_modules()
    original = holder["tool_agent"].ToolAgent
    assert module.install(
        enabled=False,
        tool_agent_module=holder["tool_agent"],
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
    ) is False
    agent = original()
    agent._history_messages = [{
        "role": "user",
        "content": [{"type": "text", "text": "old"}, _pinned_image_part("old")],
    }]
    expected_request = [
        {"role": "system", "content": "system"},
        *json.loads(json.dumps(agent._history_messages)),
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "turn text\n\nCurrent grid image:"},
                _pinned_image_part("pinned-frame"),
            ],
        },
    ]

    agent.analyze(Path("control.json"), 0)

    assert holder["request_messages"][0] == expected_request
    assert _image_count(expected_request) == 2
