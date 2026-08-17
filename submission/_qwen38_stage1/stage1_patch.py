"""Opt-in Qwen3.8 Stage 1 adapter for the pinned ARC harness.

Importing this module is inert.  :func:`install` mutates harness seams only
when explicitly enabled, so the scored control arm never observes the patch.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import threading
from typing import Any

from submission._qwen38_stage1.evidence_store import EvidenceStore
from submission._qwen38_stage1.typed_state import TypedStateLedger


Stage1ToolAgent: type[Any] | None = None

_TOOL_BLOCK_RE = re.compile(
    r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    flags=re.DOTALL | re.IGNORECASE,
)
_PARAMETER_RE = re.compile(
    r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>",
    flags=re.DOTALL | re.IGNORECASE,
)
_TLS = threading.local()


_STATE_UPDATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "schema_version": {"type": "integer", "const": 1},
        "base_revision": {"type": "integer", "minimum": 0},
        "observed_through_transition": {"type": "integer", "minimum": -1},
        "operations": {"type": "array", "maxItems": 6},
        "used_item_ids": {"type": "array", "maxItems": 6},
        "planned_action_prefix": {"type": "array", "maxItems": 8},
        "predicted_effect": {"type": "string", "maxLength": 240},
    },
    "required": [
        "schema_version",
        "base_revision",
        "observed_through_transition",
        "operations",
        "used_item_ids",
        "planned_action_prefix",
        "predicted_effect",
    ],
    "additionalProperties": False,
}


def _python_tools(base_tools: object) -> list[dict[str, Any]]:
    description = "Run one ephemeral Python snippet against the current game state."
    if type(base_tools) is list and len(base_tools) == 1:
        candidate = base_tools[0]
        if type(candidate) is dict and type(candidate.get("function")) is dict:
            inherited = candidate["function"].get("description")
            if type(inherited) is str and inherited:
                description = inherited
    return [
        {
            "type": "function",
            "function": {
                "name": "python",
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "minLength": 1,
                            "description": (
                                "Python code to run. The snippet is ephemeral and is not saved across tool calls."
                            ),
                        },
                        "state_update": copy.deepcopy(_STATE_UPDATE_SCHEMA),
                    },
                    "required": ["code"],
                    "additionalProperties": False,
                },
            },
        }
    ]


class _DuplicateKey(ValueError):
    pass


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_json_object(raw: object) -> dict[str, Any]:
    if type(raw) is dict:
        value = copy.deepcopy(raw)
    elif type(raw) is str:
        value = json.loads(raw, object_pairs_hook=_strict_object)
    else:
        raise ValueError("tool arguments must be an object")
    if type(value) is not dict:
        raise ValueError("tool arguments must be an object")
    return value


@dataclass(frozen=True, slots=True)
class PreparedToolCalls:
    tool_calls: tuple[dict[str, Any], ...]
    source: str
    poisoned: bool
    errors: tuple[str, ...] = ()
    update_count: int = 0


def _markup_calls(content: str) -> tuple[list[dict[str, Any]], list[str]]:
    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    for match in _TOOL_BLOCK_RE.finditer(content):
        name = str(match.group(1) or "").strip()
        arguments: dict[str, Any] = {}
        for raw_name, raw_value in _PARAMETER_RE.findall(str(match.group(2) or "")):
            parameter = str(raw_name).strip()
            if not parameter:
                errors.append("empty markup parameter")
                continue
            if parameter in arguments:
                errors.append(f"duplicate markup parameter: {parameter}")
                continue
            if parameter == "state_update":
                try:
                    arguments[parameter] = _strict_json_object(raw_value)
                except Exception:
                    errors.append("state_update markup is not exact JSON")
                    arguments[parameter] = None
            else:
                arguments[parameter] = raw_value
        calls.append(
            {
                "id": f"markup-call-{len(calls) + 1}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=True, separators=(",", ":")),
                },
            }
        )
    return calls, errors


def prepare_tool_calls(
    message: object, *, update_already_seen: bool = False
) -> PreparedToolCalls:
    """Strictly normalize one raw native or markup response before dispatch."""

    if type(message) is not dict:
        return PreparedToolCalls((), "none", True, ("response message is not an object",))
    raw_calls = message.get("tool_calls")
    source = "native"
    markup_errors: list[str] = []
    if not raw_calls:
        source = "markup"
        content = message.get("content", "")
        raw_calls, markup_errors = _markup_calls(content if type(content) is str else "")
    if type(raw_calls) is not list or not raw_calls:
        return PreparedToolCalls((), "none", False)

    normalized: list[dict[str, Any]] = []
    errors = list(markup_errors)
    update_count = 0
    for index, raw_call in enumerate(raw_calls):
        if type(raw_call) is not dict or type(raw_call.get("function")) is not dict:
            errors.append(f"call {index} is malformed")
            continue
        function = raw_call["function"]
        name = function.get("name")
        if type(name) is not str or not name.strip():
            errors.append(f"call {index} has no exact tool name")
            name = "unknown"
        try:
            arguments = _strict_json_object(function.get("arguments", "{}"))
            if name.strip() == "python":
                if set(arguments) - {"code", "state_update"} or "code" not in arguments:
                    raise ValueError("python arguments have missing or unknown keys")
                if type(arguments["code"]) is not str:
                    raise ValueError("python code must be an exact string")
                if "state_update" in arguments:
                    update_count += 1
                    if type(arguments["state_update"]) is not dict:
                        raise ValueError("state_update must be an exact object")
        except Exception as error:
            errors.append(f"call {index}: {error}")
            arguments = {"code": ""}
        normalized.append(
            {
                "id": str(raw_call.get("id") or f"stage1-call-{index + 1}"),
                "type": "function",
                "function": {
                    "name": str(name).strip(),
                    "arguments": json.dumps(arguments, ensure_ascii=True, separators=(",", ":")),
                },
            }
        )
    if update_count > 1:
        errors.append("more than one update-bearing call")
    if update_already_seen and update_count:
        errors.append("an earlier update-bearing call already exists in this turn")
    if not normalized:
        normalized = [{
            "id": "stage1-poisoned-call",
            "type": "function",
            "function": {"name": "python", "arguments": '{"code":""}'},
        }]
    return PreparedToolCalls(
        tuple(normalized), source, bool(errors), tuple(errors), update_count
    )


@dataclass(slots=True)
class _SessionState:
    state_path: Path
    session_id: str
    ledger: TypedStateLedger
    current_transition: int = 0
    evidence_owners: dict[int, str] = field(default_factory=dict)
    provisional: TypedStateLedger | None = None
    artifact_dir: Path | None = None
    event_path: Path | None = None
    evidence: EvidenceStore | None = None
    recovery_key: bytes | None = field(default=None, repr=False)
    batch_capability: object | None = field(default=None, repr=False)
    transition_count: int = 0
    event_count: int = 0
    initialized: bool = False
    invalid: bool = False
    sealed: bool = False


class _Context:
    def __init__(self, artifact_root: Path | None) -> None:
        self.artifact_root = artifact_root
        self.lock = threading.RLock()
        self.sessions: dict[Path, _SessionState] = {}
        self.sequence = 0

    def session(self, state_path: Path) -> _SessionState:
        key = Path(state_path).resolve(strict=False)
        with self.lock:
            state = self.sessions.get(key)
            if state is None:
                # The path-derived identifier is authority only inside this
                # process. It is not included in the model-visible projection.
                session_id = f"stage1-{secrets.token_hex(16)}"
                state = _SessionState(key, session_id, TypedStateLedger(session_id))
                self.sessions[key] = state
            return state

    def append_event(self, state: _SessionState, event_type: str, payload: dict[str, Any]) -> None:
        if state.event_path is None:
            raise RuntimeError("Stage 1 session artifacts are not initialized")
        with self.lock:
            self.sequence += 1
            event = {
                "schema_version": 1,
                "sequence": self.sequence,
                "session_id": state.session_id,
                "event_type": event_type,
                "payload": payload,
            }
            encoded = (
                json.dumps(event, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8")
            descriptor = os.open(
                state.event_path,
                os.O_APPEND | os.O_CREAT | os.O_WRONLY,
                0o600,
            )
            try:
                os.write(descriptor, encoded)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            state.event_count += 1


def _public_state(ledger: TypedStateLedger) -> dict[str, Any]:
    items = []
    for item in sorted(ledger.items, key=lambda value: value.item_id):
        rendered = {
            "item_id": item.item_id,
            "item_kind": item.item_kind,
            "scope": item.scope,
            "statement": item.statement,
            "evidence_indices": list(item.evidence_indices),
        }
        for name in ("subject_role", "relation", "condition"):
            value = getattr(item, name)
            if value is not None:
                rendered[name] = value
        items.append(rendered)
    return {
        "schema_version": 1,
        "revision": ledger.revision,
        "observed_through_transition": max(0, ledger.last_observed_transition),
        "items": items,
    }


def _forward_markers(wrapper: Any, original: Any) -> None:
    for name, value in getattr(original, "__dict__", {}).items():
        if name not in {"__wrapped__"}:
            setattr(wrapper, name, value)


def _patch_bootstrap(sandbox_module: Any) -> None:
    bootstrap = getattr(sandbox_module, "_SANDBOX_BOOTSTRAP", None)
    if type(bootstrap) is not str or "qwen38_stage1_freeze_v1" in bootstrap:
        return
    bootstrap = "from types import MappingProxyType\n" + bootstrap
    match = re.search(r'(?m)^(\s*)def _refresh_state\(state_payload\):', bootstrap)
    if match is None:
        raise RuntimeError("Stage 1 sandbox refresh anchor is unavailable")
    indent = match.group(1)
    body = indent + "    "
    helper = (
        f"{indent}# qwen38_stage1_freeze_v1\n"
        f"{indent}def _stage1_freeze(value):\n"
        f"{body}if type(value) is dict:\n"
        f"{body}    return MappingProxyType({{str(k): _stage1_freeze(v) for k, v in value.items()}})\n"
        f"{body}if type(value) is list:\n"
        f"{body}    return tuple(_stage1_freeze(v) for v in value)\n"
        f"{body}return value\n\n"
    )
    anchor = match.group(0)
    bootstrap = bootstrap.replace(anchor, helper + anchor, 1)
    refresh = f'{body}runtime_globals["last_action_result"] = action_result'
    if refresh not in bootstrap:
        raise RuntimeError("Stage 1 sandbox result anchor is unavailable")
    bootstrap = bootstrap.replace(
        refresh,
        refresh
        + f'\n{body}runtime_globals["agent_state"] = _stage1_freeze(state_payload.get("agent_state") or {{}})',
        1,
    )
    sandbox_module._SANDBOX_BOOTSTRAP = bootstrap


def _wrap_sandbox(tool_agent_module: Any, sandbox_module: Any) -> None:
    original = sandbox_module.run_sandboxed_python
    if getattr(original, "_qwen38_stage1_sandbox", False):
        tool_agent_module.run_sandboxed_python = original
        return

    def run_sandboxed_python(*, code: str, timeout_seconds: int, initial_state: dict[str, Any], action_handler: Any):
        state = dict(initial_state or {})
        transaction = getattr(_TLS, "transaction", None)
        if transaction is not None:
            state["agent_state"] = _public_state(transaction.provisional or transaction.ledger)

        def handler(actions: Any) -> Any:
            output = action_handler(actions)
            if transaction is not None and type(output) is dict:
                action_result = output.get("action_result")
                if type(action_result) is dict and action_result.get("executed") is True:
                    _TLS.action_seen = True
                refreshed = output.get("state")
                if type(refreshed) is dict:
                    refreshed["agent_state"] = _public_state(
                        transaction.provisional or transaction.ledger
                    )
            return output

        return original(
            code=code,
            timeout_seconds=timeout_seconds,
            initial_state=state,
            action_handler=handler,
        )

    _forward_markers(run_sandboxed_python, original)
    run_sandboxed_python._qwen38_stage1_sandbox = True
    sandbox_module.run_sandboxed_python = run_sandboxed_python
    tool_agent_module.run_sandboxed_python = run_sandboxed_python


def _model_action(name: object) -> str:
    normalized = str(name or "").strip().upper()
    return {
        "ACTION1": "UP",
        "ACTION2": "DOWN",
        "ACTION3": "LEFT",
        "ACTION4": "RIGHT",
        "ACTION5": "SPACE",
        "ACTION6": "MOUSE",
    }.get(normalized, normalized)


def _grid(session: Any) -> object:
    frame = session.current_frame()
    return copy.deepcopy(getattr(frame, "grid"))


def _initial_metadata(session: Any, solver_module: Any) -> dict[str, Any]:
    frame = session.current_frame()
    valid_actions: list[str] = []
    engine_names = getattr(solver_module, "_engine_action_names", None)
    if callable(engine_names) and getattr(session, "game", None) is not None:
        try:
            valid_actions = [_model_action(name) for name in engine_names(session.game)]
        except Exception:
            valid_actions = []
    if not valid_actions:
        valid_actions = ["UP", "ACTION7", "RESET"]
    score = 0
    game = getattr(session, "game", None)
    current = getattr(game, "current_state", None)
    try:
        score = int(getattr(current, "levels_completed", 0))
    except Exception:
        score = 0
    return {
        "level": max(1, int(getattr(frame, "level", 1))),
        "score": max(0, score),
        "valid_actions": list(dict.fromkeys(valid_actions)),
        "done": False,
        "game_over": False,
        "run_complete": False,
    }


def _initialize_artifacts(
    context: _Context,
    state: _SessionState,
    session: Any,
    solver_module: Any,
) -> None:
    if state.initialized:
        session._stage1_artifact_dir = state.artifact_dir
        return
    base = context.artifact_root or state.state_path.parent
    root = Path(base) / f"{state.state_path.stem}.stage1-{secrets.token_hex(16)}"
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    state.artifact_dir = root
    state.event_path = root / "events.jsonl"
    state.recovery_key = secrets.token_bytes(32)
    state.evidence = EvidenceStore(
        root / "evidence",
        state.session_id,
        recovery_key=state.recovery_key,
    )
    recorded = state.evidence.record_initial_frame(
        _grid(session), _initial_metadata(session, solver_module)
    )
    if not recorded.accepted:
        state.invalid = True
        raise RuntimeError("Stage 1 initial evidence could not be recorded")
    state.initialized = True
    session._stage1_artifact_dir = root
    context.append_event(
        state,
        "session_start",
        {"typed_state_revision": 0, "evidence_snapshot_revision": recorded.revision},
    )


def _mark_invalid(context: _Context, state: _SessionState, phase: str) -> None:
    state.invalid = True
    if state.initialized and state.event_path is not None:
        try:
            context.append_event(state, "session_invalid", {"phase": phase})
        except Exception:
            pass


def _write_manifest(context: _Context, state: _SessionState) -> None:
    if state.artifact_dir is None or state.event_path is None:
        return
    evidence_receipt: dict[str, Any] | None = None
    if state.evidence is not None:
        try:
            evidence_receipt = state.evidence.seal_and_close()
        except Exception:
            state.invalid = True
            try:
                state.evidence.close()
            except Exception:
                pass
    if not state.invalid:
        context.append_event(
            state,
            "session_seal",
            {
                "transition_count": state.transition_count,
                "typed_state_revision": state.ledger.revision,
            },
        )
    event_bytes = state.event_path.read_bytes() if state.event_path.exists() else b""
    manifest = {
        "schema_version": 1,
        "status": "invalid" if state.invalid else "sealed",
        "session_id": state.session_id,
        "transition_count": state.transition_count,
        "event_count": state.event_count,
        "events": {
            "size": len(event_bytes),
            "sha256": hashlib.sha256(event_bytes).hexdigest(),
        },
        "evidence": evidence_receipt,
    }
    temporary = state.artifact_dir / ".manifest.json.tmp"
    encoded = json.dumps(
        manifest, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, state.artifact_dir / "manifest.json")
    state.sealed = True


def _install_solver_wrappers(context: _Context, solver_module: Any) -> None:
    session_cls = solver_module._HarnessGameSession
    if getattr(session_cls.play, "_qwen38_stage1_play", False):
        return
    original_play = session_cls.play
    original_action = session_cls._execute_action
    original_auto_reset = session_cls._execute_auto_reset
    original_step_env = session_cls.step_env

    def play(session: Any, *args: Any, **kwargs: Any) -> Any:
        state = context.session(session.state_path)
        _initialize_artifacts(context, state, session, solver_module)
        try:
            return original_play(session, *args, **kwargs)
        except Exception:
            _mark_invalid(context, state, "play")
            raise
        finally:
            if not state.sealed:
                _write_manifest(context, state)

    def execute_action(session: Any, action: Any, *args: Any, **kwargs: Any) -> Any:
        state = context.session(session.state_path)
        analyzer = getattr(session, "analyzer", None)
        if (
            getattr(type(analyzer), "_qwen38_stage1_agent", False)
            and not bool(getattr(session, "_stage1_auto_reset_active", False))
            and getattr(_TLS, "transaction", None) is not state
        ):
            raise RuntimeError("Stage 1 rejected a model-free direct action")
        before = _grid(session)
        payload = original_action(session, action, *args, **kwargs)
        after = _grid(session)
        if not state.initialized or state.evidence is None:
            _mark_invalid(context, state, "post_action_uninitialized")
            return payload
        action_name = _model_action(
            payload.get("action_name")
            if type(payload) is dict
            else getattr(getattr(action, "id", None), "name", "")
        )
        if type(payload) is not dict:
            _mark_invalid(context, state, "post_action_payload")
            return payload
        batch_index = int(payload.get("batch_index", kwargs.get("batch_index", 1)))
        batch_size = int(payload.get("batch_size", kwargs.get("batch_size", 1)))
        metadata = {
            "schema_version": 1,
            "action": action_name,
            "action_origin": (
                "engine_auto_reset"
                if bool(getattr(session, "_stage1_auto_reset_active", False))
                else "model"
            ),
            "data": dict(payload.get("action_data") or {}),
            "level": int(payload.get("level", 1)),
            "score": int(payload.get("score", 0)),
            "reward": float(payload.get("reward", 0.0)),
            "board_changed": before != after,
            "valid_actions": [_model_action(item) for item in payload.get("valid_actions", [])],
            "done": bool(payload.get("done")),
            "game_over": bool(payload.get("game_over")),
            "level_completed": bool(payload.get("level_completed")),
            "run_complete": bool(payload.get("run_complete")),
            "batch_position": {"index": batch_index, "size": batch_size},
        }
        appended = state.evidence.append_transition(metadata, after)
        if not appended.accepted:
            _mark_invalid(context, state, "post_action_evidence")
            return payload
        transition_index = state.transition_count
        state.transition_count += 1
        state.current_transition = transition_index
        state.evidence_owners[transition_index] = state.session_id
        state.batch_capability = appended.batch_capability or state.batch_capability
        if batch_index >= batch_size or any(
            metadata[name] for name in ("done", "game_over", "level_completed", "run_complete")
        ):
            state.batch_capability = None
        try:
            context.append_event(
                state,
                "action_outcome",
                {
                    "transition_index": transition_index,
                    "action": action_name,
                    "action_origin": metadata["action_origin"],
                    "batch_index": batch_index,
                    "batch_size": batch_size,
                    "done": metadata["done"],
                    "game_over": metadata["game_over"],
                    "level_completed": metadata["level_completed"],
                    "run_complete": metadata["run_complete"],
                },
            )
        except Exception:
            _mark_invalid(context, state, "post_action_event")
            raise
        if action_name == "RESET" or metadata["level_completed"]:
            active = state.provisional or state.ledger
            base_revision = active.revision
            cleared = active.clear_level_local()
            try:
                context.append_event(
                    state,
                    "clear_level",
                    {
                        "reason": (
                            "engine_auto_reset"
                            if metadata["action_origin"] == "engine_auto_reset"
                            else "reset" if action_name == "RESET" else "level_transition"
                        ),
                        "base_revision": base_revision,
                        "new_revision": cleared.revision,
                    },
                )
            except Exception:
                _mark_invalid(context, state, "post_action_lifecycle_event")
                raise
        return payload

    def execute_auto_reset(session: Any, *args: Any, **kwargs: Any) -> Any:
        session._stage1_auto_reset_active = True
        try:
            return original_auto_reset(session, *args, **kwargs)
        finally:
            session._stage1_auto_reset_active = False

    def step_env(session: Any, arguments: dict[str, Any]) -> Any:
        raw_actions = arguments.get("actions") if type(arguments) is dict else None
        count = len(raw_actions) if type(raw_actions) is list else 1
        if count > 32:
            return {
                "executed": False,
                "error": "Stage 1 action batches are limited to 32 actions.",
                "requested_count": count,
                "executed_count": 0,
                "stopped_early": True,
            }
        result = original_step_env(session, arguments)
        state = context.session(session.state_path) if hasattr(session, "state_path") else None
        if (
            state is not None
            and state.evidence is not None
            and state.batch_capability is not None
            and type(result) is dict
            and result.get("stopped_early") is True
        ):
            executed = int(result.get("executed_count", 0))
            declared = int(result.get("requested_count", count))
            reason = {
                "invalid_action": "legality_change",
                "stopped": "should_stop",
                "action_error": "action_error",
            }.get(str(result.get("stop_reason", "")))
            if reason is not None and 0 < executed < declared:
                request = {
                    "schema_version": 1,
                    "snapshot_revision": state.evidence.revision,
                    "batch_capability": state.batch_capability,
                    "batch_start_transition": state.transition_count - executed,
                    "declared_size": declared,
                    "executed_count": executed,
                    "reason": reason,
                }
                try:
                    receipt = state.evidence.authorize_batch_finalization(request)
                    finalized = state.evidence.finalize_batch(
                        {
                            "schema_version": 1,
                            "snapshot_revision": request["snapshot_revision"],
                            "capability": receipt,
                            "batch_start_transition": request["batch_start_transition"],
                            "declared_size": declared,
                            "executed_count": executed,
                            "reason": reason,
                        }
                    )
                except Exception:
                    finalized = None
                if finalized is None or not finalized.accepted:
                    _mark_invalid(context, state, "batch_finalization")
                else:
                    state.batch_capability = None
                    context.append_event(
                        state,
                        "batch_finalization",
                        {
                            "declared_size": declared,
                            "executed_count": executed,
                            "reason": reason,
                        },
                    )
        return result

    for wrapper, original in (
        (play, original_play),
        (execute_action, original_action),
        (execute_auto_reset, original_auto_reset),
        (step_env, original_step_env),
    ):
        _forward_markers(wrapper, original)
    play._qwen38_stage1_play = True
    execute_action._qwen38_stage1_action = True
    execute_auto_reset._qwen38_stage1_auto_reset = True
    step_env._qwen38_stage1_step_env = True
    session_cls.play = play
    session_cls._execute_action = execute_action
    session_cls._execute_auto_reset = execute_auto_reset
    session_cls.step_env = step_env


def install(
    *,
    enabled: bool,
    tool_agent_module: Any = None,
    solver_module: Any = None,
    sandbox_module: Any = None,
    artifact_root: Path | None = None,
) -> bool:
    """Install the Stage 1 adapter once; disabled mode is an exact no-op."""

    if not enabled:
        return False
    if tool_agent_module is None or solver_module is None or sandbox_module is None:
        from inference.agent import python_tool_sandbox as sandbox_module
        from inference.agent import tool_agent as tool_agent_module
        from inference.framework import solver as solver_module

    base_agent = tool_agent_module.ToolAgent
    if getattr(base_agent, "_qwen38_stage1_agent", False):
        return False

    context = _Context(Path(artifact_root) if artifact_root is not None else None)
    dispatch_type = getattr(tool_agent_module, "_ToolDispatchResult")

    def dispatch_error(message: str) -> Any:
        return dispatch_type(
            json.dumps({"error": message}, ensure_ascii=True, sort_keys=True),
            step_executed=False,
        )

    class _Stage1ToolAgent(base_agent):
        _qwen38_stage1_agent = True

        def _ensure_session(self, state_path: Path) -> None:
            exact_path = Path(state_path).resolve(strict=False)
            prior_path = getattr(self, "_stage1_exact_state_path", None)
            super()._ensure_session(state_path)
            if prior_path is not None and prior_path != exact_path:
                self._history_messages = []
                self._session_total_tokens = 0
                self._session_generated_tokens = 0
                self._last_step_summary = None
                self._last_action_result = None
                self._summarized_knowledge = {}
            self._stage1_exact_state_path = exact_path
            self._stage1_session_state = context.session(state_path)

        def _stage1_public_state(self, state_path: Path) -> dict[str, Any]:
            self._ensure_session(state_path)
            state = self._stage1_session_state
            return _public_state(state.provisional or state.ledger)

        def _tools(self, state_path: Path) -> list[dict[str, Any]]:
            return _python_tools(super()._tools(state_path))

        def _chat_completion(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            try:
                result = super()._chat_completion(messages, **kwargs)
            except Exception:
                state = getattr(self, "_stage1_session_state", None)
                if state is not None and state.initialized:
                    context.append_event(
                        state,
                        "model_attempt",
                        {
                            "attempt_index": int(getattr(self, "_stage1_attempt_index", 0)),
                            "call_source": "none",
                            "raw_response_present": False,
                            "status": "request_error",
                            "update_count": 0,
                        },
                    )
                    self._stage1_attempt_index = int(getattr(self, "_stage1_attempt_index", 0)) + 1
                raise
            if kwargs.get("tools") is None:
                return result
            prepared = prepare_tool_calls(
                getattr(result, "message", None),
                update_already_seen=bool(getattr(self, "_stage1_update_seen", False)),
            )
            if prepared.source != "none":
                message = dict(getattr(result, "message", {}) or {})
                message["tool_calls"] = [copy.deepcopy(call) for call in prepared.tool_calls]
                result.message = message
                self._stage1_dispatch_queue = [not prepared.poisoned] * len(prepared.tool_calls)
                self._stage1_last_call_source = prepared.source
                self._stage1_last_prepare_errors = prepared.errors
                if prepared.update_count:
                    self._stage1_update_seen = True
            state = getattr(self, "_stage1_session_state", None)
            if state is not None and state.initialized:
                status = (
                    "schema_rejected"
                    if prepared.poisoned
                    else "missing_tool_call"
                    if prepared.source == "none"
                    else "valid_tool_call"
                )
                context.append_event(
                    state,
                    "model_attempt",
                    {
                        "attempt_index": int(getattr(self, "_stage1_attempt_index", 0)),
                        "call_source": prepared.source,
                        "raw_response_present": True,
                        "status": status,
                        "update_count": prepared.update_count,
                    },
                )
                self._stage1_attempt_index = int(getattr(self, "_stage1_attempt_index", 0)) + 1
            return result

        def _dispatch_tool(self, state_path: Path, name: str, arguments: dict[str, Any]) -> Any:
            queue = getattr(self, "_stage1_dispatch_queue", None)
            if type(queue) is list and queue:
                allowed = bool(queue.pop(0))
                if not allowed:
                    return dispatch_error("Stage 1 response rejected before dispatch")
            return super()._dispatch_tool(state_path, name, arguments)

        def analyze(self, *args: Any, **kwargs: Any) -> Any:
            self._stage1_dispatch_queue = []
            self._stage1_update_seen = False
            self._stage1_last_call_source = "none"
            self._stage1_last_prepare_errors = ()
            self._stage1_attempt_index = 0
            result = super().analyze(*args, **kwargs)
            state = getattr(self, "_stage1_session_state", None)
            if state is not None and state.initialized:
                context.append_event(
                    state,
                    "finalized_turn",
                    {
                        "attempt_count": self._stage1_attempt_index,
                        "step_executed": bool(getattr(result, "step_executed", False)),
                        "typed_state_revision": state.ledger.revision,
                        "observed_through_transition": state.current_transition,
                    },
                )
            return result

        def _build_user_prompt(self, *args: Any, **kwargs: Any) -> str:
            prompt = super()._build_user_prompt(*args, **kwargs)
            lines = [
                line
                for line in str(prompt).splitlines()
                if "world model" not in line.lower()
                and "helpful optional prefixes" not in line.lower()
            ]
            lines = [
                line.replace(
                    "`current_frame` and `action(actions)`",
                    "`current_frame`, read-only `agent_state`, and `action(actions)`",
                )
                for line in lines
            ]
            state = getattr(self, "_stage1_session_state", None)
            public = _public_state(state.provisional or state.ledger) if state is not None else {
                "schema_version": 1,
                "revision": 0,
                "observed_through_transition": 0,
                "items": [],
            }
            block = json.dumps(public, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
            lines.extend(
                [
                    "Read-only `agent_state` is the authoritative compact memory available inside Python.",
                    f"STAGE1_AGENT_STATE {block}",
                ]
            )
            self._summarized_knowledge = {}
            return "\n".join(lines)

        def _run_python_tool(self, state_path: Path, arguments: dict[str, Any]) -> Any:
            self._ensure_session(state_path)
            if type(arguments) is not dict or set(arguments) - {"code", "state_update"} or "code" not in arguments:
                return dispatch_error("python arguments must contain exact `code` and optional `state_update` fields")
            code = arguments["code"]
            if type(code) is not str or not code.rstrip():
                return dispatch_error("python requires a non-empty exact `code` string")
            try:
                compile(code.rstrip(), "<python_tool>", "exec")
            except SyntaxError as error:
                return dispatch_error(f"Python syntax error: {error}")

            state = self._stage1_session_state
            update = arguments.get("state_update")
            shadow: TypedStateLedger | None = None
            if "state_update" in arguments:
                if type(update) is not dict:
                    return dispatch_error("state_update must be an exact object")
                shadow = copy.deepcopy(state.ledger)
                applied = shadow.apply_update(
                    update,
                    current_transition=state.current_transition,
                    evidence_owners=dict(state.evidence_owners),
                )
                if not applied.accepted:
                    return dispatch_error(f"state_update rejected: {'; '.join(applied.errors)}")
                state.provisional = shadow

            _TLS.transaction = state
            _TLS.action_seen = False
            try:
                dispatched = super()._run_python_tool(state_path, {"code": code})
                action_seen = bool(getattr(_TLS, "action_seen", False)) or bool(
                    getattr(dispatched, "step_executed", False)
                )
                try:
                    payload = json.loads(dispatched.content)
                except Exception:
                    payload = {"tool_result": str(dispatched.content)}
                pre_action_failure = bool(payload.get("error")) and not action_seen
                if shadow is not None and not pre_action_failure:
                    state.ledger = shadow
                if shadow is not None:
                    payload["state_update"] = {
                        "accepted": not pre_action_failure,
                        "revision": state.ledger.revision,
                    }
                return dispatch_type(
                    json.dumps(payload, ensure_ascii=True, sort_keys=True),
                    step_executed=bool(getattr(dispatched, "step_executed", False)),
                )
            finally:
                state.provisional = None
                _TLS.transaction = None
                _TLS.action_seen = False

    _Stage1ToolAgent.__name__ = "Stage1ToolAgent"
    _Stage1ToolAgent.__qualname__ = "Stage1ToolAgent"
    global Stage1ToolAgent
    Stage1ToolAgent = _Stage1ToolAgent
    tool_agent_module.ToolAgent = _Stage1ToolAgent
    solver_module.ToolAgent = _Stage1ToolAgent
    _patch_bootstrap(sandbox_module)
    _wrap_sandbox(tool_agent_module, sandbox_module)
    _install_solver_wrappers(context, solver_module)
    return True


__all__ = ["PreparedToolCalls", "Stage1ToolAgent", "install", "prepare_tool_calls"]
