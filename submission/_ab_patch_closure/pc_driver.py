# ============================================================================
# Patch-closure single-arm driver.
#
# ONE competition-sim wave at the submission-shaped eval geometry (28 clones of
# the 25 official games, 7920s per game, concurrency 28 — submission/_rig's
# measured regime), for ONE arm whose environment the hook cell pinned before
# apply_all(). Writes /kaggle/working/patch_closure_result.json incrementally
# (rig law: an ERRORed kernel has no retrievable log, but working-dir files
# survive) with the frozen schema patch_closure_config.classify_result reads.
#
# This file is BOTH inlined into each arm's run cell by build_patch_closure.py
# AND imported by dry_run.py for the GPU-free local test. Edit here, rebuild.
#
# The arm delta under test (candidate vs byte-reconstructed v7 base):
#   TAAF_WATCHDOG_STALL_S 900 -> 600   (heartbeat beats the 15-min stale close)
#   TAAF_ANIMATION        0   -> 1    (patch15 last_animation into the sandbox)
#   TAAF_GRAPH            0   -> 1    (patch11 veto + level-age grinder/narration)
# Everything else — including the f0ec605 refill-aware HUD unmask guard — is
# SHARED BASE, byte-identical in both arms.
# ============================================================================
import glob as _pc_glob
import base64 as _pc_base64
import hashlib as _pc_hashlib
import json as _pc_json
import os as _pc_os
import pathlib as _pc_pathlib
import posixpath as _pc_posixpath
import secrets as _pc_secrets
import struct as _pc_struct
import sys as _pc_sys
import threading as _pc_threading
import time as _pc_time
import urllib.request as _pc_urlreq
import urllib.parse as _pc_urlparse

PC_SESSIONS = []                 # (run_token, session) — filled by the registry
_PC_RUN = {"token": None}
PC_ANIMATION_UPTAKE = {"payload_deliveries": 0, "frames_delivered": 0}
PC_LLM_TURNS = {"analyze_calls": 0}   # deliberations — the adoption denominator


def _pc_patch_module():
    """The namespace holding duck_patches' module-level objects: __main__ when
    the patch layer is inlined into the notebook, the synthetic 'duck_patches'
    module in the dry run (same resolution _ab_wmr uses)."""
    mod = _pc_sys.modules.get("duck_patches")
    if mod is not None and hasattr(mod, "ANTIFREEZE_DIAGNOSTICS"):
        return mod
    main = _pc_sys.modules.get("__main__")
    if main is not None and hasattr(main, "ANTIFREEZE_DIAGNOSTICS"):
        return main
    return None


# --- toggle semantics: EXACTLY duck_patches.py's readers ------------------------


def _pc_toggles():
    def default_on(name):
        return _pc_os.environ.get(name, "1").strip() not in {"0", "false", "False"}

    def opt_in(name):  # grid burner only
        return _pc_os.environ.get(name, "0").strip() in {"1", "true", "True"}

    return {
        "TAAF_WATCHDOG": default_on("TAAF_WATCHDOG"),
        "TAAF_HUD_MASK": default_on("TAAF_HUD_MASK"),
        "TAAF_WIN_REPLAY": default_on("TAAF_WIN_REPLAY"),
        "TAAF_ANTIFREEZE": default_on("TAAF_ANTIFREEZE"),
        "TAAF_ANIMATION": default_on("TAAF_ANIMATION"),
        "TAAF_GRAPH": default_on("TAAF_GRAPH"),
        "TAAF_COMPACT": default_on("TAAF_COMPACT"),
        "TAAF_PLAYBOOK": default_on("TAAF_PLAYBOOK"),
        "TAAF_GRID_BURNER": opt_in("TAAF_GRID_BURNER"),
    }


def _pc_verify_arm_env(arm, arm_env):
    """Realized env + realized toggle semantics vs the frozen arm mapping.
    Raises on any mismatch — a mis-pinned arm must abort before play."""
    env_realized = {k: _pc_os.environ.get(k) for k in arm_env}
    env_drift = {k: (arm_env[k], env_realized[k])
                 for k in arm_env if env_realized[k] != arm_env[k]}
    toggles = _pc_toggles()
    expected = {k: arm_env[k] == "1" for k in toggles if k in arm_env}
    toggle_drift = {k: (expected[k], toggles[k])
                    for k in expected if toggles[k] != expected[k]}
    ok = not env_drift and not toggle_drift
    if not ok:
        raise RuntimeError(
            f"[pc] arm {arm} environment drifted: env={env_drift} toggles={toggle_drift}")
    return {"env_realized": env_realized, "toggles_realized": toggles,
            "toggles_expected": expected, "toggles_ok": ok}


# --- patch-layer identity -------------------------------------------------------


def _pc_patch_proof():
    """Positive markers on the live classes for every patched surface this
    experiment relies on (the _ab_wmr proof + the two animation seams)."""
    from inference.agent import python_tool_sandbox as _ptx
    from inference.agent import tool_agent as _ta
    from inference.framework import solver as _sv

    cls = _sv._HarnessGameSession
    agent_cls = _ta.ToolAgent
    return {
        "watchdog_should_stop_patched": bool(getattr(cls.should_stop, "_watchdog_patched", False)),
        "graph_should_stop_patched": bool(getattr(cls.should_stop, "_graph_patched", False)),
        "graph_step_env_patched": bool(getattr(cls.step_env, "_graph_patched", False)),
        "hud_or_outer_execute_patched": bool(getattr(cls._execute_action, "_hud_patched", False)
                                             or getattr(cls._execute_action, "_win_replay_patched", False)
                                             or getattr(cls._execute_action, "_graph_patched", False)
                                             or getattr(cls._execute_action, "_animation_sandbox_patched", False)
                                             or getattr(cls._execute_action, "_behav", False)),
        "play_patched": bool(getattr(cls.play, "_win_replay_patched", False)
                             or getattr(cls.play, "_watchdog_play_patched", False)
                             or getattr(cls.play, "_animation_sandbox_play_patched", False)),
        "animation_sandbox_patched": bool(
            getattr(_ptx.run_sandboxed_python, "_animation_sandbox_patched", False)),
        "animation_prompt_patched": bool(
            getattr(_ta._build_system_prompt, "_animation_prompt_patched", False)),
        "antifreeze_user_prompt_patched": bool(
            getattr(agent_cls._build_user_prompt, "_antifreeze_patched", False)),
        "playbook_system_prompt_patched": bool(
            getattr(_ta._build_system_prompt, "_playbook_patched", False)),
        "execute_chain_repr": repr(cls._execute_action),
        "play_chain_repr": repr(cls.play),
    }


def _pc_animation_probe(arm, arm_env):
    """Toggle-proof (the _ab_wmr playbook-probe law): build ONE real system
    prompt through the patched builder and hard-assert the patch15 announcing
    line matches the arm BEFORE any GPU minute is spent."""
    import hashlib as _hl

    from inference.agent import tool_agent as _ta

    prompt = _ta._build_system_prompt(tool_output_tokens=2000)
    present = "last_animation" in prompt
    expected = arm_env.get("TAAF_ANIMATION") == "1"
    if present != expected:
        raise RuntimeError(
            f"[pc] arm {arm} animation prompt probe mismatch: present={present} "
            f"expected={expected}")
    return {"marker": "last_animation", "present": present, "expected": expected,
            "prompt_sha256": _hl.sha256(prompt.encode()).hexdigest(),
            "prompt_chars": len(prompt)}


# --- registry + mechanism counters ---------------------------------------------


def _pc_install_registry():
    """Outermost play wrapper: record sessions per run token."""
    from inference.framework import solver as _sv

    cls = _sv._HarnessGameSession
    if getattr(cls.play, "_pc_registered", False):
        return
    orig_play = cls.play

    def play(self):
        PC_SESSIONS.append((_PC_RUN["token"], self))
        return orig_play(self)

    for k, v in vars(orig_play).items():
        if k.endswith("_patched"):
            setattr(play, k, v)
    play._pc_registered = True
    cls.play = play


def _pc_install_turn_counter():
    """Count LLM DELIBERATIONS (ToolAgent.analyze calls) — the denominator of
    the adoption metric. The behavioural probe's `turns` cannot serve here:
    under TAAF_STRUCT every plan step executes as its own single-action batch
    (patch 18's one-action-per-handler-call pattern), so batch_index==1 fires
    per STEP and probe actions_per_turn reads 1.0 by construction. cfeb92a's
    adoption dry run used mock-brain POSTs; analyze calls are the kernel-side
    equivalent (the mock makes exactly one POST per analyze)."""
    from inference.agent import tool_agent as _ta

    agent_cls = _ta.ToolAgent
    if getattr(agent_cls.analyze, "_pc_turns_counted", False):
        return True
    orig = agent_cls.analyze

    def analyze(self, *args, **kwargs):
        PC_LLM_TURNS["analyze_calls"] += 1
        return orig(self, *args, **kwargs)

    for k, v in vars(orig).items():
        if k.endswith("_patched"):
            setattr(analyze, k, v)
    analyze._pc_turns_counted = True
    agent_cls.analyze = analyze
    return True


def _pc_install_animation_counter():
    """Wrap the patch module's _animation_current_payload (which patch15's
    sandbox route resolves at call time) so every non-empty animation payload
    DELIVERY into the sandbox is counted. Observational only."""
    mod = _pc_patch_module()
    if mod is None or not callable(getattr(mod, "_animation_current_payload", None)):
        return False
    orig = mod._animation_current_payload
    if getattr(orig, "_pc_counted", False):
        return True

    def _animation_current_payload():
        frames = orig()
        if frames:
            PC_ANIMATION_UPTAKE["payload_deliveries"] += 1
            PC_ANIMATION_UPTAKE["frames_delivered"] += len(frames)
        return frames

    _animation_current_payload._pc_counted = True
    mod._animation_current_payload = _animation_current_payload
    return True


def _pc_antifreeze_snapshot():
    mod = _pc_patch_module()
    diag = getattr(mod, "ANTIFREEZE_DIAGNOSTICS", None) if mod else None
    return {"triggers": int(diag.get("triggers", 0) or 0)} if isinstance(diag, dict) else None


# Patches 16-22 (probe-infrastructure package + structural channel) module
# counters, snapshotted as deltas like antifreeze/compact. Absent attrs (older
# patch bytes) are simply omitted. Values are ints or one level of int->int
# histogram (STRUCT_DIAGNOSTICS["plan_lengths"]).
_PC_PACKAGE_DIAG_ATTRS = {
    "diff_lines": "DIFF_LINES_DIAGNOSTICS",
    "wiggle": "WIGGLE_DIAGNOSTICS",
    "run_probe": "RUN_PROBE_DIAGNOSTICS",
    "dispatch": "DISPATCH_DIAGNOSTICS",
    "struct": "STRUCT_DIAGNOSTICS",
}


def _pc_package_snapshot():
    mod = _pc_patch_module()
    if mod is None:
        return None
    out = {}
    for key, attr in _PC_PACKAGE_DIAG_ATTRS.items():
        diag = getattr(mod, attr, None)
        if not isinstance(diag, dict):
            continue
        snap = {}
        for k, v in diag.items():
            if isinstance(v, (int, float)):
                snap[k] = int(v or 0)
            elif isinstance(v, dict):  # histogram (e.g. plan_lengths)
                snap[k] = {str(hk): int(hv or 0) for hk, hv in v.items()
                           if isinstance(hv, (int, float))}
        out[key] = snap
    return out or None


def _pc_package_delta(before, after):
    if before is None or after is None:
        return None
    out = {}
    for key in after:
        b, a = before.get(key, {}), after[key]
        d = {}
        for k, v in a.items():
            if isinstance(v, dict):
                bh = b.get(k, {}) if isinstance(b.get(k), dict) else {}
                d[k] = {hk: v.get(hk, 0) - bh.get(hk, 0)
                        for hk in set(v) | set(bh)
                        if v.get(hk, 0) - bh.get(hk, 0)}
            else:
                d[k] = v - (b.get(k, 0) if isinstance(b.get(k), (int, float)) else 0)
        out[key] = d
    return out


def _pc_compact_snapshot():
    mod = _pc_patch_module()
    diag = getattr(mod, "COMPACT_DIAGNOSTICS", None) if mod else None
    if not isinstance(diag, dict):
        return None
    return {k: int(v or 0) for k, v in diag.items() if isinstance(v, (int, float))}


# --- serving probe --------------------------------------------------------------


def _pc_effective_config(tool_agent_module, solver, upscale, server_identity_v1=None):
    """Snapshot values from imported analyzer objects, not intended env text."""
    max_output = int(getattr(tool_agent_module, "_LOCAL_ANALYZER_MAX_OUTPUT", 0))
    tool_steps = int(getattr(tool_agent_module, "_LOCAL_ANALYZER_TOOL_STEPS", 0))
    model = str(getattr(getattr(solver, "analyzer_model", None), "model_id", ""))
    system_prompt = tool_agent_module._build_system_prompt(
        tool_output_tokens=int(tool_agent_module._LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS))
    image_mode_probe = getattr(tool_agent_module, "current_grid_image_enabled", None)
    image_enabled = image_mode_probe() if callable(image_mode_probe) else True
    if type(image_enabled) is not bool:
        raise RuntimeError("[pc] current_grid_image_enabled must return an exact boolean")
    installation = getattr(tool_agent_module, "_QWEN38_STAGE1_INSTALLATION", None)
    runtime_schema = None
    if type(installation) is dict:
        runtime_schema = installation.get("tool_schema")
        if type(runtime_schema) is not list:
            raise RuntimeError("[pc] Stage 1 installed schema marker is invalid")
    config = {
        "temperature": float(tool_agent_module._LOCAL_ANALYZER_TEMPERATURE),
        "top_p": float(tool_agent_module._LOCAL_ANALYZER_TOP_P),
        "top_k": int(tool_agent_module._LOCAL_ANALYZER_TOP_K),
        "seed": int(tool_agent_module._LOCAL_ANALYZER_SEED),
        "context_window": int(tool_agent_module._LOCAL_ANALYZER_CONTEXT_WINDOW),
        "max_output_tokens": None if max_output <= 0 else max_output,
        "stop_tokens": [],
        "thinking": bool(tool_agent_module._LOCAL_ANALYZER_ENABLE_THINKING),
        "multimodal_upscale": int(upscale),
        "tool_steps": None if tool_steps <= 0 else tool_steps,
        "tool_timeout_s": int(tool_agent_module._LOCAL_ANALYZER_TOOL_TIMEOUT),
        "tool_output_tokens": int(tool_agent_module._LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS),
        "yield_seconds": float(tool_agent_module._LOCAL_ANALYZER_YIELD_SECONDS),
        "request_timeout_s": float(getattr(solver, "analyzer_timeout")),
        "per_game_s": float(getattr(solver, "max_runtime_s_per_game")),
        "max_actions_per_game": getattr(solver, "max_actions_per_game"),
        "concurrency": int(getattr(solver, "concurrency")),
        "model": model,
        "tool_schema_sha256": (
            _pc_tool_schema_sha256(runtime_schema)
            if runtime_schema is not None
            else _pc_expected_tool_schema_sha256(tool_agent_module)
        ),
        "system_prompt_sha256": _pc_hashlib.sha256(
            system_prompt.encode("utf-8")).hexdigest(),
        "request_schema_version": 1,
        "message_schema_version": 1,
        "image_schema_version": 1,
        "image_count": 1 if image_enabled else 0,
        "request_payload_keys": [
            "chat_template_kwargs", "messages", "model", "seed", "stream",
            "temperature", "tool_choice", "tools", "top_k", "top_p",
        ],
        "stream": False,
        "tool_choice": "auto",
    }
    control_json = _pc_os.environ.get("LOCAL_ANALYZER_REQUEST_CONTROLS_V1")
    if control_json is not None:
        control = _pc_runtime_request_controls_v1(control_json)
        exact_trace = control["token_trace"] == "exact_vllm_token_ids_v1"
        config.update({
            "request_schema_version": 3 if exact_trace else 2,
            "max_output_tokens": control["max_output_tokens"],
            "request_payload_keys": [
                "chat_template_kwargs",
                *(["max_tokens"] if control["max_output_tokens"] is not None else []),
                "messages", "model", *(["return_token_ids"] if exact_trace else []),
                "seed", "stream", "temperature", "tool_choice", "tools", "top_k", "top_p",
            ],
            "request_controls_v1": control,
        })
    if type(installation) is dict:
        config.update({
            "stage1_enabled": True,
            "stage1_schema_version": installation.get("schema_version"),
            "stage1_source_sha256": installation.get("source_sha256"),
        })
    if server_identity_v1 is not None:
        config["server_identity_v1"] = _pc_validated_server_identity(
            server_identity_v1)
    return config


def _pc_runtime_request_controls_v1(raw):
    """Parse the frozen runtime control without accepting a loose environment value."""
    try:
        control = _pc_json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("[pc] immutable request contract drifted: request_controls") from exc
    required = {
        "enabled", "reasoning_effort", "max_output_tokens", "token_trace",
        "prompt_reply_reserve_tokens",
    }
    if (type(control) is not dict or set(control) != required
            or not _pc_builtin_json_tree(control)
            or control.get("enabled") is not True
            or control.get("reasoning_effort") not in {"inherit", "xhigh", "medium", "low"}
            or (control.get("max_output_tokens") is not None
                and (type(control.get("max_output_tokens")) is not int
                     or control["max_output_tokens"] not in {4096, 8192}))
            or control.get("token_trace") not in {
                "disabled", "exact_vllm_token_ids_v1"}
            or type(control.get("prompt_reply_reserve_tokens")) is not int
            or control.get("prompt_reply_reserve_tokens") != 512):
        raise RuntimeError("[pc] immutable request contract drifted: request_controls")
    return control


def _pc_code_names(code):
    names = set(getattr(code, "co_names", ()))
    for const in getattr(code, "co_consts", ()):
        if hasattr(const, "co_names"):
            names.update(_pc_code_names(const))
    return names


def _pc_observe_retry_policy(tool_agent_module):
    analyze = getattr(getattr(tool_agent_module, "ToolAgent", None), "analyze", None)
    names = _pc_code_names(getattr(analyze, "__code__", None))
    if {"_is_context_length_error", "_trim_messages_for_context"}.issubset(names):
        return "context_overflow_trim_retry"
    return "unknown_local_retry_policy"


def _pc_observe_cleanup_policy(server):
    api = getattr(server, "_api", None)
    if api is not None and getattr(api, "on_scorecard_close", None) is None:
        return "local_server_no_cleanup_loop"
    return "unknown_local_cleanup_policy"


def _pc_sanitized_endpoint(url, expected_path=None):
    raw = str(url)
    if any(char.isspace() for char in raw):
        raise ValueError("unsafe endpoint")
    parsed = _pc_urlparse.urlsplit(raw)
    if (parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        raise ValueError("unsafe endpoint")
    authority = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("unsafe endpoint") from exc
    if port is not None and port != {"http": 80, "https": 443}[parsed.scheme.lower()]:
        authority = f"{authority}:{port}"
    path = "/" + _pc_posixpath.normpath("/" + parsed.path.lstrip("/")).lstrip("/")
    while "//" in path:
        path = path.replace("//", "/")
    path = path.rstrip("/") or "/"
    if expected_path is not None and path != expected_path:
        raise ValueError("unexpected endpoint path")
    return {
        "scheme": parsed.scheme.lower(),
        "path": path,
        "authority_sha256": _pc_hashlib.sha256(authority.encode()).hexdigest(),
    }


def _pc_png_dimensions(data_url):
    prefix = "data:image/png;base64,"
    if not isinstance(data_url, str) or not data_url.startswith(prefix):
        return None
    raw = _pc_base64.b64decode(data_url[len(prefix):], validate=True)
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("request image is not a valid PNG data URL")
    width, height = _pc_struct.unpack(">II", raw[16:24])
    return {"width": width, "height": height, "png_bytes": len(raw)}


def _pc_tool_schema_sha256(tools):
    return _pc_hashlib.sha256(_pc_json.dumps(
        tools, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")).hexdigest()


def _pc_exact_contract_value(observed, expected):
    """Compare contract values without Python's bool/int/float coercion."""
    if type(observed) is not type(expected):
        return False
    if type(expected) is dict:
        return (set(observed) == set(expected)
                and all(_pc_exact_contract_value(observed[key], value)
                        for key, value in expected.items()))
    if type(expected) is list:
        return (len(observed) == len(expected)
                and all(_pc_exact_contract_value(item, expected_item)
                        for item, expected_item in zip(observed, expected)))
    return observed == expected


def _pc_builtin_json_tree(value):
    """Reject scalar/container subclasses before serialization erases their type."""
    if value is None or type(value) in {str, int, float, bool}:
        return True
    if type(value) is list:
        return all(_pc_builtin_json_tree(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _pc_builtin_json_tree(item)
                   for key, item in value.items())
    return False


def _pc_expected_tool_schema_sha256(tool_agent_module=None):
    description = getattr(tool_agent_module, "_PYTHON_TOOL_DESCRIPTION", None)
    if description is None:
        description = (
            "Run one ephemeral Python snippet against preloaded ASCII game state. Available globals: "
            "`current_frame`, `previous_frame`, `history`, `transitions`, `last_transition`, "
            "`valid_actions`, `last_action_result`, "
            "and `action(actions)` for executing one or more real environment actions. "
            "`current_frame` and each `history[*].frame` expose only `.ascii`, `.segmentation`, `.step`, and `.level`; "
            "`history[-1].frame` is the current post-action frame, not the previous frame. "
            "For before/after diffs, compare `previous_frame` to `current_frame` or use `last_transition.before_frame` and `.after_frame`. "
            "For MOUSE, pass `row` and `col` integer fields; legacy x/y fields are rejected. "
            "The raw numeric grid is not available. Use `.segmentation` as the primary view; use `.ascii` only to read a small, specific region. "
            "Use `print(...)` for compact output or assign final data to `result`."
        )
    return _pc_tool_schema_sha256([{
        "type": "function",
        "function": {
            "name": "python",
            "description": description,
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
    }])


def _pc_message_contract(messages):
    if not isinstance(messages, list) or len(messages) < 2:
        raise RuntimeError("[pc] immutable request contract drifted: messages")
    roles = []
    content_kinds = []
    nested_schema = []
    system_prompt = None
    image_count = 0
    pending_tool_calls = []
    next_tool_ref = 0
    state = "expect_system"
    missing = object()
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise RuntimeError("[pc] immutable request contract drifted: messages")
        role = message.get("role")
        allowed_keys = {"system", "user", "assistant", "tool"}
        if role not in allowed_keys:
            raise RuntimeError("[pc] immutable request contract drifted: message_schema")
        legal_roles = {
            "expect_system": {"system"},
            "expect_initial_user": {"user"},
            "await_assistant": {"assistant"},
            "completed_assistant": {"user"},
            "pending_tools": {"tool"},
            "completed_tools": {"assistant", "user"},
        }[state]
        if role not in legal_roles:
            raise RuntimeError("[pc] immutable request contract drifted: message_transition")
        keys = sorted(message)
        if role == "system":
            if index != 0 or set(message) != {"role", "content"}:
                raise RuntimeError("[pc] immutable request contract drifted: system_message")
            system_prompt = message.get("content")
            if not isinstance(system_prompt, str) or not system_prompt:
                raise RuntimeError("[pc] immutable request contract drifted: system_message")
            content_kinds.append("text")
            nested_schema.append({
                "role": "system", "keys": keys, "content": {"kind": "text"},
            })
            state = "expect_initial_user"
        elif role == "user":
            if set(message) != {"role", "content"}:
                raise RuntimeError("[pc] immutable request contract drifted: user_message")
            content = message["content"]
            if isinstance(content, str):
                content_kinds.append("text")
                nested_schema.append({
                    "role": "user", "keys": keys, "content": {"kind": "text"},
                })
            elif isinstance(content, list) and content:
                part_kinds = []
                part_schema = []
                for part in content:
                    if not isinstance(part, dict) or part.get("type") not in {
                        "text", "image_url",
                    }:
                        raise RuntimeError(
                            "[pc] immutable request contract drifted: message_content")
                    if part["type"] == "text":
                        if (set(part) != {"type", "text"}
                                or not isinstance(part.get("text"), str)):
                            raise RuntimeError(
                                "[pc] immutable request contract drifted: message_content")
                        part_schema.append({
                            "type": "text", "keys": sorted(part), "text": "text",
                        })
                    else:
                        image_url = part.get("image_url")
                        if (set(part) != {"type", "image_url"}
                                or not isinstance(image_url, dict)
                                or set(image_url) != {"url"}
                                or _pc_png_dimensions(image_url.get("url")) is None):
                            raise RuntimeError(
                                "[pc] immutable request contract drifted: image_schema")
                        image_count += 1
                        part_schema.append({
                            "type": "image_url", "keys": sorted(part),
                            "image_url": {"keys": sorted(image_url), "url": "png_data_url"},
                        })
                    part_kinds.append(part["type"])
                if part_kinds != ["text", "image_url"]:
                    raise RuntimeError(
                        "[pc] immutable request contract drifted: message_content_order")
                content_kinds.append("+".join(part_kinds))
                nested_schema.append({
                    "role": "user", "keys": keys,
                    "content": {"kind": "parts", "parts": part_schema},
                })
            else:
                raise RuntimeError("[pc] immutable request contract drifted: user_content")
            state = "await_assistant"
        elif role == "assistant":
            if (not set(message).issubset({"role", "content", "reasoning", "tool_calls"})
                    or len(message) < 2):
                raise RuntimeError("[pc] immutable request contract drifted: assistant_message")
            content = message.get("content", missing)
            if content is missing:
                content_kind = "absent"
            elif content is None:
                content_kind = "none"
            elif isinstance(content, str):
                content_kind = "text"
            else:
                raise RuntimeError("[pc] immutable request contract drifted: assistant_content")
            reasoning = message.get("reasoning", missing)
            if reasoning is missing:
                reasoning_kind = "absent"
            elif isinstance(reasoning, str):
                reasoning_kind = "text"
            else:
                raise RuntimeError("[pc] immutable request contract drifted: assistant_reasoning")
            raw_tool_calls = message.get("tool_calls", missing)
            tool_call_schema = {"kind": "absent"}
            if raw_tool_calls is not missing:
                if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
                    raise RuntimeError("[pc] immutable request contract drifted: tool_calls")
                items = []
                current_tool_call_ids = set()
                for tool_call in raw_tool_calls:
                    if (not isinstance(tool_call, dict)
                            or set(tool_call) != {"id", "type", "function"}
                            or not isinstance(tool_call.get("id"), str)
                            or not tool_call["id"]
                            or tool_call.get("type") != "function"):
                        raise RuntimeError("[pc] immutable request contract drifted: tool_call")
                    function = tool_call.get("function")
                    if (not isinstance(function, dict)
                            or set(function) != {"name", "arguments"}
                            or function.get("name") != "python"
                            or not isinstance(function.get("arguments"), str)):
                        raise RuntimeError(
                            "[pc] immutable request contract drifted: tool_call_function")
                    if tool_call["id"] in current_tool_call_ids:
                        raise RuntimeError(
                            "[pc] immutable request contract drifted: duplicate_tool_call_id")
                    current_tool_call_ids.add(tool_call["id"])
                    call_ref = f"call_{next_tool_ref}"
                    next_tool_ref += 1
                    pending_tool_calls.append((tool_call["id"], call_ref))
                    items.append({
                        "keys": sorted(tool_call), "id": call_ref,
                        "type": "function", "function": {
                            "keys": sorted(function), "name": "python", "arguments": "text",
                        },
                    })
                tool_call_schema = {"kind": "list", "count": len(items), "items": items}
            if (content_kind == "absent" and reasoning_kind == "absent"
                    and tool_call_schema["kind"] == "absent"):
                raise RuntimeError("[pc] immutable request contract drifted: assistant_message")
            content_kinds.append(content_kind)
            nested_schema.append({
                "role": "assistant", "keys": keys,
                "content": {"kind": content_kind},
                "reasoning": {"kind": reasoning_kind},
                "tool_calls": tool_call_schema,
            })
            state = ("pending_tools" if pending_tool_calls else "completed_assistant")
        else:
            if (set(message) != {"role", "tool_call_id", "content"}
                    or not isinstance(message.get("tool_call_id"), str)
                    or not message["tool_call_id"]
                    or not isinstance(message.get("content"), str)):
                raise RuntimeError("[pc] immutable request contract drifted: tool_message")
            if (not pending_tool_calls
                    or message["tool_call_id"] != pending_tool_calls[0][0]):
                raise RuntimeError("[pc] immutable request contract drifted: tool_call_id")
            _, call_ref = pending_tool_calls.pop(0)
            content_kinds.append("text")
            nested_schema.append({
                "role": "tool", "keys": keys,
                "tool_call_id": call_ref,
                "function_name": "python", "content": {"kind": "text"},
            })
            state = "pending_tools" if pending_tool_calls else "completed_tools"
        roles.append(role)
    if roles[1] != "user" or roles.count("system") != 1:
        raise RuntimeError("[pc] immutable request contract drifted: message_roles")
    if pending_tool_calls:
        raise RuntimeError("[pc] immutable request contract drifted: unresolved_tool_calls")
    nested_digest = _pc_hashlib.sha256(_pc_json.dumps(
        nested_schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")).hexdigest()
    return {
        "message_schema_version": 1,
        "message_roles": roles,
        "content_kinds": content_kinds,
        "nested_schema": nested_schema,
        "nested_schema_sha256": nested_digest,
        "system_prompt_sha256": _pc_hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "image_count": image_count,
    }


def _pc_v2_control_evidence(payload):
    """Extract the only control forms permitted by the schema-v2 wire contract."""
    if type(payload) is not dict:
        raise RuntimeError("[pc] immutable request contract drifted: payload")
    if "reasoning_effort" in payload:
        raise RuntimeError("[pc] immutable request contract drifted: top_level_reasoning_effort")
    if any(name in payload for name in (
            "min_p", "presence_penalty", "repetition_penalty")):
        raise RuntimeError("[pc] immutable request contract drifted: sampling_controls")
    nested = payload.get("chat_template_kwargs")
    if (type(nested) is not dict or set(nested) not in (
            {"enable_thinking"}, {"enable_thinking", "reasoning_effort"})
            or type(nested.get("enable_thinking")) is not bool):
        raise RuntimeError("[pc] immutable request contract drifted: chat_template_kwargs")
    effort = nested.get("reasoning_effort", "inherit")
    if type(effort) is not str or effort not in {"inherit", "xhigh", "medium", "low"}:
        raise RuntimeError("[pc] immutable request contract drifted: reasoning_effort")
    cap_present = "max_tokens" in payload
    cap = payload.get("max_tokens")
    if cap_present and (type(cap) is not int or cap not in {4096, 8192}):
        raise RuntimeError("[pc] immutable request contract drifted: max_tokens")
    return {
        "reasoning_effort": effort,
        "max_tokens_present": cap_present,
        "max_tokens": cap if cap_present else None,
        "enable_thinking": nested["enable_thinking"],
        "enable_thinking_source": "preserved_base_request",
        "prompt_reply_reserve_tokens": 512,
        "omitted_sampling_controls": [
            "min_p", "presence_penalty", "repetition_penalty",
        ],
    }


def _pc_sanitize_request_sample(
    url, headers, payload, usage, strict=False, request_schema_version=1,
):
    """Retain request controls and accounting while dropping all secret/content data."""
    endpoint = _pc_sanitized_endpoint(url, "/v1/chat/completions")
    if strict and not _pc_builtin_json_tree(payload):
        raise RuntimeError("[pc] immutable request contract drifted: payload_scalar_types")
    try:
        message_contract = _pc_message_contract(payload.get("messages"))
    except RuntimeError:
        if strict:
            raise
        messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        roles = [item.get("role") for item in messages if isinstance(item, dict)]
        message_contract = {
            "message_schema_version": 0, "message_roles": roles,
            "content_kinds": [], "nested_schema": [],
            "nested_schema_sha256": _pc_hashlib.sha256(b"[]").hexdigest(),
            "system_prompt_sha256": None, "image_count": 0,
        }
    images = []
    for message in payload.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else []:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image_url = part.get("image_url") or {}
            dimensions = _pc_png_dimensions(image_url.get("url"))
            if dimensions is not None:
                images.append(dimensions)
    tools = payload.get("tools") or []
    safe_headers = (["Content-Type"] if any(
        str(name).lower() == "content-type" for name in headers) else [])
    chat_template = payload.get("chat_template_kwargs")
    v2_controls = None
    if request_schema_version in {2, 3}:
        v2_controls = _pc_v2_control_evidence(payload)
    elif (strict and (type(chat_template) is not dict
                      or set(chat_template) != {"enable_thinking"}
                      or type(chat_template.get("enable_thinking")) is not bool)):
        raise RuntimeError("[pc] immutable request contract drifted: chat_template_kwargs")
    if not isinstance(chat_template, dict):
        chat_template = {}
    safe_payload = {
        "raw_keys": sorted(payload),
        "model": payload.get("model"),
        "stream": payload.get("stream"),
        "temperature": payload.get("temperature"),
        "top_p": payload.get("top_p"),
        "top_k": payload.get("top_k"),
        "seed": payload.get("seed"),
        "max_tokens": payload.get("max_tokens"),
        "thinking": chat_template.get("enable_thinking"),
        "tool_choice": (payload.get("tool_choice")
                        if payload.get("tool_choice") in {None, "auto", "none", "required"}
                        else "invalid"),
        "message_schema_version": message_contract["message_schema_version"],
        "message_roles": message_contract["message_roles"],
        "message_content_kinds": message_contract["content_kinds"],
        "message_nested_schema": message_contract["nested_schema"],
        "message_nested_schema_sha256": message_contract["nested_schema_sha256"],
        "system_prompt_sha256": message_contract["system_prompt_sha256"],
        "tool_names": [
            ("python" if (tool.get("function") or {}).get("name") == "python" else "invalid")
            for tool in tools
            if isinstance(tool, dict)
        ],
        "tool_schema_sha256": _pc_tool_schema_sha256(tools),
    }
    if v2_controls is not None:
        safe_payload.update(v2_controls)
    if request_schema_version == 3:
        if payload.get("return_token_ids") is not True:
            raise RuntimeError(
                "[pc] immutable request contract drifted: return_token_ids")
        safe_payload["return_token_ids"] = True
    usage = usage if isinstance(usage, dict) else {}
    visual = usage.get("visual_tokens")
    return {
        "request_schema_version": request_schema_version,
        "endpoint": endpoint,
        "authorization_present": any(str(name).lower() == "authorization" for name in headers),
        "header_names": safe_headers,
        "payload": safe_payload,
        "image_schema_version": 1,
        "images": images,
        "tokens": {
            "input": usage.get("prompt_tokens", usage.get("input_tokens")),
            "visual": visual,
            "output": usage.get("completion_tokens", usage.get("output_tokens")),
            "total": usage.get("total_tokens"),
            "visual_status": ("reported" if visual is not None
                              else "unknown_not_reported_by_endpoint"),
        },
    }


def _pc_request_contract_record(
    url, headers, payload, timeout, strict=True, request_schema_version=1,
):
    if strict and type(url) is not str:
        raise RuntimeError("[pc] immutable request contract drifted: endpoint_scalar_type")
    if (strict and (type(headers) is not dict
                    or any(type(name) is not str or type(value) is not str
                           for name, value in headers.items()))):
        raise RuntimeError("[pc] immutable request contract drifted: header_scalar_types")
    sample = _pc_sanitize_request_sample(
        url, headers, payload, {}, strict=strict,
        request_schema_version=request_schema_version,
    )
    return {
        "request_schema_version": sample["request_schema_version"],
        "endpoint": sample["endpoint"],
        "authorization_present": sample["authorization_present"],
        "header_names": sample["header_names"],
        "transport_header_names": sorted(str(name).lower() for name in headers),
        "content_type_json": any(
            str(name).lower() == "content-type" and value == "application/json"
            for name, value in headers.items()),
        "authorization_bearer": any(
            str(name).lower() == "authorization"
            and isinstance(value, str) and value.startswith("Bearer ") and len(value) > 7
            for name, value in headers.items()),
        "payload": sample["payload"],
        "image_schema_version": sample["image_schema_version"],
        "images": sample["images"],
        "request_timeout_s": timeout,
    }


def _pc_validate_request_contract(observed, expected):
    mismatches = []
    if not _pc_exact_contract_value(
            observed.get("request_schema_version"), expected.get("request_schema_version")):
        mismatches.append("request_schema_version")
    if not _pc_exact_contract_value(observed.get("endpoint"), expected.get("endpoint")):
        mismatches.append("endpoint")
    if observed.get("authorization_present") is not True:
        mismatches.append("authorization")
    if not _pc_exact_contract_value(observed.get("header_names"), ["Content-Type"]):
        mismatches.append("headers")
    if not _pc_exact_contract_value(
            observed.get("transport_header_names"), ["authorization", "content-type"]):
        mismatches.append("transport_headers")
    if observed.get("content_type_json") is not True:
        mismatches.append("content_type")
    if observed.get("authorization_bearer") is not True:
        mismatches.append("authorization_scheme")
    if not _pc_exact_contract_value(
            observed.get("request_timeout_s"), expected.get("request_timeout_s")):
        mismatches.append("request_timeout_s")
    if not _pc_exact_contract_value(
            observed.get("image_schema_version"), expected.get("image_schema_version")):
        mismatches.append("image_schema_version")
    images = observed.get("images")
    if (type(images) is not list
            or not _pc_exact_contract_value(len(images), expected.get("image_count"))):
        mismatches.append("image_count")
    payload = observed.get("payload") or {}
    for name in (
        "model", "temperature", "top_p", "top_k", "seed", "max_tokens", "thinking",
        "stream", "tool_choice", "tool_names", "tool_schema_sha256",
        "system_prompt_sha256", "message_schema_version",
    ):
        if (name in expected
                and not _pc_exact_contract_value(payload.get(name), expected.get(name))):
            mismatches.append(name)
    if not _pc_exact_contract_value(payload.get("raw_keys"), expected.get("payload_keys")):
        mismatches.append("payload_keys")
    if expected.get("stop_tokens") == [] and "stop" in payload.get("raw_keys", []):
        mismatches.append("stop")
    if expected.get("request_schema_version") in {2, 3}:
        try:
            controls = _pc_runtime_request_controls_v1(
                _pc_json.dumps(expected.get("request_controls_v1"), sort_keys=True,
                               separators=(",", ":"), ensure_ascii=True))
        except RuntimeError:
            mismatches.append("request_controls")
        else:
            expected_v2 = {
                "reasoning_effort": controls["reasoning_effort"],
                "max_tokens_present": controls["max_output_tokens"] is not None,
                "max_tokens": controls["max_output_tokens"],
                "enable_thinking": expected.get("thinking"),
                "enable_thinking_source": "preserved_base_request",
                "prompt_reply_reserve_tokens": controls["prompt_reply_reserve_tokens"],
                "omitted_sampling_controls": [
                    "min_p", "presence_penalty", "repetition_penalty",
                ],
            }
            for name, value in expected_v2.items():
                if not _pc_exact_contract_value(payload.get(name), value):
                    mismatches.append(name)
        if (expected.get("request_schema_version") == 3
                and payload.get("return_token_ids") is not True):
            mismatches.append("return_token_ids")
    if mismatches:
        raise RuntimeError(
            "[pc] immutable request contract drifted: " + ",".join(sorted(mismatches)))


def _pc_validate_stage1_installation(tool_agent_module, expected):
    """Fail before transport if the candidate installation marker has drifted."""
    if expected.get("stage1_enabled") is not True:
        return
    marker = getattr(tool_agent_module, "_QWEN38_STAGE1_INSTALLATION", None)
    if type(marker) is not dict:
        raise RuntimeError("[pc] immutable request contract drifted: stage1_marker")
    schema = marker.get("tool_schema")
    checks = {
        "schema_version": expected.get("stage1_schema_version"),
        "source_sha256": expected.get("stage1_source_sha256"),
        "patch_order": ["duck_patches", "behavior_probe", "stage1", "pc_driver"],
        "transfer_explorer_allowed": False,
        "plan_queue_direct_actions_allowed": False,
        "plan_queue_wrapper_observed": True,
    }
    mismatches = [
        name for name, value in checks.items()
        if not _pc_exact_contract_value(marker.get(name), value)
    ]
    if (type(schema) is not list
            or _pc_tool_schema_sha256(schema) != expected.get("tool_schema_sha256")):
        mismatches.append("tool_schema_sha256")
    if mismatches:
        raise RuntimeError(
            "[pc] immutable request contract drifted: "
            + ",".join(sorted(set("stage1_" + name for name in mismatches))))


def _pc_append_request_record(sink, request):
    with sink["lock"]:
        sequence = int(sink.get("count", 0))
        record = {"request": request, "sequence": sequence}
        line = (_pc_json.dumps(
            record, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        ) + "\n").encode("ascii")
        path = _pc_pathlib.Path(sink["log_path"])
        with path.open("ab") as handle:
            handle.write(line)
            handle.flush()
            _pc_os.fsync(handle.fileno())
        digest = _pc_hashlib.sha256(path.read_bytes()).hexdigest()
        sink["count"] = sequence + 1
        sink["rolling_sha256"] = digest
        sink["log_sha256"] = digest


def _pc_install_request_recorder(tool_agent_module, sink):
    """Validate and attest every analyzer request while retaining no content/secret data."""
    if "log_path" in sink:
        log_path = _pc_pathlib.Path(sink["log_path"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("xb"):
            pass
        empty_digest = _pc_hashlib.sha256(b"").hexdigest()
        sink.update({"count": 0, "rolling_sha256": empty_digest,
                     "log_sha256": empty_digest, "lock": _pc_threading.Lock()})
    original = tool_agent_module.requests.post
    if getattr(original, "_pc_identity_recorder", False):
        state = original._pc_identity_recorder_state
        previous_sink = state["sink"]
        state["sink"] = sink

        def restore_binding():
            if (tool_agent_module.requests.post is original
                    and state.get("sink") is sink):
                state["sink"] = previous_sink

        return restore_binding

    state = {"sink": sink}

    def post(url, *args, **kwargs):
        strict = isinstance(state["sink"].get("expected"), dict)
        if strict:
            _pc_validate_stage1_installation(
                tool_agent_module, state["sink"]["expected"])
        schema_version = (
            state["sink"].get("expected", {}).get("request_schema_version", 1)
            if isinstance(state["sink"].get("expected"), dict) else 1
        )
        observed_request = _pc_request_contract_record(
            url, kwargs.get("headers") or {}, kwargs.get("json") or {},
            kwargs.get("timeout"), strict=strict,
            request_schema_version=schema_version,
        )
        if isinstance(state["sink"].get("expected"), dict):
            _pc_validate_request_contract(observed_request, state["sink"]["expected"])
        if "log_path" in state["sink"]:
            _pc_append_request_record(state["sink"], observed_request)
        response = original(url, *args, **kwargs)
        current_sink = state["sink"]
        if current_sink.get("sample") is None:
            try:
                response_payload = response.json()
                usage = response_payload.get("usage") if isinstance(response_payload, dict) else None
            except Exception:  # noqa: BLE001
                usage = None
            current_sink["sample"] = _pc_sanitize_request_sample(
                url,
                kwargs.get("headers") or {},
                kwargs.get("json") or {},
                usage,
                request_schema_version=schema_version,
            )
        return response

    post._pc_identity_recorder = True
    post._pc_identity_recorder_state = state
    tool_agent_module.requests.post = post
    def restore_wrapper():
        if (tool_agent_module.requests.post is post and state.get("sink") is sink):
            tool_agent_module.requests.post = original

    return restore_wrapper


def _pc_validated_server_identity(value):
    """Return an exact, secret-free server identity or fail generically."""
    keys = {
        "model_revision", "tokenizer_sha256", "chat_template_sha256",
        "runtime_versions", "reasoning_parser", "tool_parser",
        "default_chat_template_kwargs", "max_model_len", "kv_cache_dtype", "mtp",
    }
    valid = (type(value) is dict and set(value) == keys
             and all(type(key) is str for key in value))
    if valid:
        digest = lambda item: (type(item) is str and len(item) == 64
                               and all(char in "0123456789abcdef" for char in item))
        revision = value.get("model_revision")
        valid = (type(revision) is str and len(revision) == 40
                 and all(char in "0123456789abcdef" for char in revision)
                 and digest(value.get("tokenizer_sha256"))
                 and digest(value.get("chat_template_sha256"))
                 and type(value.get("runtime_versions")) is dict
                 and set(value["runtime_versions"]) == {"vllm", "torch", "flashinfer"}
                 and all(type(key) is str for key in value["runtime_versions"])
                 and all(type(item) is str and item
                         for item in value["runtime_versions"].values())
                 and type(value.get("reasoning_parser")) is str
                 and bool(value["reasoning_parser"])
                 and type(value.get("tool_parser")) is str
                 and bool(value["tool_parser"])
                 and type(value.get("default_chat_template_kwargs")) is dict
                 and all(type(key) is str
                         for key in value["default_chat_template_kwargs"])
                 and value["default_chat_template_kwargs"] == {
                     "preserve_thinking": True}
                 and type(value.get("max_model_len")) is int
                 and value["max_model_len"] > 0
                 and type(value.get("kv_cache_dtype")) is str
                 and bool(value["kv_cache_dtype"])
                 and type(value.get("mtp")) is dict
                 and set(value["mtp"]) == {"enabled", "num_speculative_tokens"}
                 and all(type(key) is str for key in value["mtp"])
                 and type(value["mtp"].get("enabled")) is bool
                 and type(value["mtp"].get("num_speculative_tokens")) is int
                 and value["mtp"]["num_speculative_tokens"] >= 0)
    if not valid:
        raise ValueError("server identity is invalid")
    return {
        "model_revision": value["model_revision"],
        "tokenizer_sha256": value["tokenizer_sha256"],
        "chat_template_sha256": value["chat_template_sha256"],
        "runtime_versions": dict(value["runtime_versions"]),
        "reasoning_parser": value["reasoning_parser"],
        "tool_parser": value["tool_parser"],
        "default_chat_template_kwargs": dict(value["default_chat_template_kwargs"]),
        "max_model_len": value["max_model_len"],
        "kv_cache_dtype": value["kv_cache_dtype"],
        "mtp": dict(value["mtp"]),
    }


def _pc_serving_probe(expected_server_identity=None):
    """Both arms serve the SAME base weights, so a light identity probe
    suffices: endpoint configured + /models answers with the expected alias.
    Raises on failure — two hours of a dead endpoint measure nothing."""
    base_url = (_pc_os.environ.get("LOCAL_ANALYZER_BASE_URL")
                or _pc_os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
    expected_id = _pc_os.environ.get("LOCAL_ANALYZER_MODEL_ID", "")
    if not base_url:
        raise RuntimeError("[pc] no analyzer base URL configured")
    endpoint = _pc_sanitized_endpoint(base_url, "/v1")
    try:
        with _pc_urlreq.urlopen(base_url + "/models", timeout=30) as r:
            models = _pc_json.loads(r.read().decode()).get("data", [])
            ids = [m.get("id", "") for m in models]
    except Exception:  # noqa: BLE001
        raise RuntimeError("[pc] serving probe failed") from None
    if not ids or (expected_id and expected_id not in ids):
        raise RuntimeError("[pc] serving identity mismatch")
    ids_digest = _pc_hashlib.sha256(
        _pc_json.dumps(ids, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    legacy = {
        "endpoint": endpoint,
        "configured": {"model": expected_id},
        "observed": {
            "expected_model_present": True,
            "served_id_count": len(ids),
            "served_ids_sha256": ids_digest,
        },
        "unknown": {
            "fields": [
                "chat_template_sha256", "dtype", "launch_flags", "processor_sha256",
                "quantization", "reasoning_parser", "runtime_versions",
                "tokenizer_sha256", "tool_parser",
            ],
            "status": "ineligible_unknown_remote_runtime",
        },
    }
    if expected_server_identity is None:
        return legacy
    expected = _pc_validated_server_identity(expected_server_identity)
    token = _pc_os.environ.get("LOCAL_ANALYZER_API_KEY", "")
    if not token:
        raise RuntimeError("[pc] server identity probe failed")
    request = _pc_urlreq.Request(
        base_url + "/identity", method="GET",
        headers={"Authorization": "Bearer " + token, "Accept": "application/json"},
    )
    try:
        with _pc_urlreq.urlopen(request, timeout=30) as response:
            realized = _pc_validated_server_identity(
                _pc_json.loads(response.read().decode("utf-8")))
    except Exception:  # noqa: BLE001
        raise RuntimeError("[pc] server identity probe failed") from None
    if not _pc_exact_contract_value(realized, expected):
        raise RuntimeError("[pc] server identity differs from immutable manifest")
    return {
        "endpoint": endpoint,
        "configured": {"model": expected_id},
        "realized": realized,
    }


# --- per-session diagnostics (the _ab_wmr collector, compact section dropped) ---


def _pc_session_diag(session):
    d = {}
    wd = getattr(session, "_watchdog_state", None)
    if isinstance(wd, dict):
        d["watchdog"] = {"stall_s": wd.get("stall_s"),
                         "resets_done": wd.get("resets_done"),
                         "killed": wd.get("killed")}
    tr = getattr(session, "_hud_tracker", None)
    if tr is not None:
        try:
            confirmed = tr._apply_stack_rule(tr._confirmed_lines())
            d["hud"] = {
                "segments": int(getattr(tr, "_segment_id", 0)),
                "mask_cells": len(tr.mask_cells()),
                "confirmed_lines": len(confirmed),
                "guard_dead_lines": len(getattr(tr, "_dead_lines", []) or []),
            }
        except Exception as e:  # noqa: BLE001
            d["hud"] = {"error_code": "diagnostic_failed",
                        "exception_class": type(e).__name__}
    rp = getattr(session, "_win_replay_result", None)
    if rp is not None:
        d["replay"] = rp
    ws = getattr(session, "_wiggle_state", None)
    if ws is not None:  # patch17 per-game controllability record
        try:
            d["wiggle"] = {
                "mode": str(getattr(ws, "mode", "UNCLEAR")),
                "battery_done": bool(getattr(ws, "battery_done", False)),
                "battery_presses": int(getattr(ws, "battery_presses", 0) or 0),
                "reprobe_presses": int(getattr(ws, "reprobe_presses", 0) or 0),
            }
        except Exception as e:  # noqa: BLE001
            d["wiggle"] = {"error_code": "diagnostic_failed",
                           "exception_class": type(e).__name__}
    if getattr(session, "_graph_state", None) is not None:
        mod = _pc_patch_module()
        try:
            if mod is not None and hasattr(mod, "graph_diagnostics"):
                d["graph"] = dict(mod.graph_diagnostics(session))
            else:
                gs = session._graph_state
                d["graph"] = {**gs["diag"], **gs["graph"].diagnostics()}
        except Exception as e:  # noqa: BLE001
            d["graph"] = {"error_code": "diagnostic_failed",
                          "exception_class": type(e).__name__}
    an = getattr(session, "analyzer", None)
    if an is not None:
        try:
            d["analyzer_tokens"] = {
                "generated": int(getattr(an, "generated_tokens", 0) or 0),
                "total": int(getattr(an, "total_tokens", 0) or 0),
            }
        except Exception as e:  # noqa: BLE001
            d["analyzer_tokens"] = {"error_code": "diagnostic_failed",
                                    "exception_class": type(e).__name__}
        try:
            af = an.__dict__.get("_antifreeze14") or {}
            d["antifreeze"] = {"last_streak": af.get("streak")}
        except Exception as e:  # noqa: BLE001
            d["antifreeze"] = {"error_code": "diagnostic_failed",
                               "exception_class": type(e).__name__}
    d["trace_len"] = len(getattr(session, "_replay_trace", None) or [])
    return d


_PC_GRAPH_DIAG_KEYS = (
    "vetoes_issued", "vetoes_capped", "grinder_engagements", "grinder_age_triggers",
    "grinder_actions", "levels_unlocked_by_grinder", "narrations_injected",
)


def collect_patch_diagnostics(sessions, animation_delta, antifreeze_delta, compact_delta,
                              package_delta=None):
    """The arm's mechanism-level diagnostics block, frozen shape (the closure
    classifier reads animation.payload_deliveries, graph.grinder_*,
    watchdog.stall_kills; the package screen additionally reads diff_lines /
    wiggle / run_probe / dispatch and the per-session mode histogram)."""
    graph = {k: 0 for k in _PC_GRAPH_DIAG_KEYS}
    graph["sessions_with_graph_state"] = 0
    stall_kills = wall_kills = resets = 0
    stall_s_observed = set()
    wiggle_modes = {}
    for sess in sessions:
        gs = getattr(sess, "_graph_state", None)
        if gs is not None:
            graph["sessions_with_graph_state"] += 1
            for k in _PC_GRAPH_DIAG_KEYS:
                graph[k] += int(gs["diag"].get(k, 0) or 0)
        wd = getattr(sess, "_watchdog_state", None)
        if isinstance(wd, dict):
            stall_kills += int(wd.get("killed") == "stall")
            wall_kills += int(wd.get("killed") == "wall_cap")
            resets += int(wd.get("resets_done", 0) or 0)
            if wd.get("stall_s") is not None:
                stall_s_observed.add(float(wd["stall_s"]))
        ws = getattr(sess, "_wiggle_state", None)
        if ws is not None:
            mode = str(getattr(ws, "mode", "UNCLEAR"))
            wiggle_modes[mode] = wiggle_modes.get(mode, 0) + 1
    out = {
        "animation": dict(animation_delta),
        "graph": graph,
        "watchdog": {"stall_kills": stall_kills, "wall_cap_kills": wall_kills,
                     "recovery_resets": resets,
                     "stall_s_observed": sorted(stall_s_observed)},
        "antifreeze": antifreeze_delta,
        "compact": compact_delta,
    }
    if package_delta is not None:
        out.update(package_delta)  # diff_lines / wiggle / run_probe / dispatch
    if wiggle_modes:
        out["wiggle_modes_assigned"] = wiggle_modes
    return out


def _pc_row_tokens(gr):
    """Per-action generated tokens live on run.history entries (the _ab_wmr
    round-1 finding: final_generated_tokens is never populated here)."""
    total = 0
    for rec in (getattr(gr, "history", None) or []):
        try:
            total += max(0, int(getattr(rec, "generated_tokens", 0) or 0))
        except (TypeError, ValueError):
            continue
    try:
        total += max(0, int(getattr(gr, "final_generated_tokens", 0) or 0))
    except (TypeError, ValueError):
        pass
    return total


# --- offline scoring (informative only; the classifier reads levels) ------------


def pc_env_score(levels_completed, actions_per_level, n_levels, baselines):
    if not n_levels or len(baselines) != n_levels:
        return None
    total_w, total_score, max_w = 0, 0.0, 0
    for i in range(n_levels):
        w = i + 1
        total_w += w
        a = actions_per_level[i] if i < len(actions_per_level) else 0
        completed = i < (levels_completed or 0)
        s = min(115.0, (baselines[i] / a) ** 2 * 100.0) if (completed and a > 0) else 0.0
        if s > 0:
            max_w += w
        total_score += s * w
    return round(min(total_score / total_w, max_w / total_w * 100.0), 4)


def pc_load_baselines(env_dir):
    out = {}
    for meta in (_pc_glob.glob(f"{env_dir}/*/metadata.json")
                 + _pc_glob.glob(f"{env_dir}/*/*/metadata.json")):
        try:
            d = _pc_json.loads(open(meta).read())
        except Exception:  # noqa: BLE001
            continue
        if d.get("game_id") and d.get("baseline_actions"):
            out[d["game_id"]] = list(d["baseline_actions"])
    return out


def _pc_make_wave_benchmark(benchmark_module, bm, games, arm):
    """Carry the caller's isolated artifact root into the played benchmark."""
    job_dir = getattr(bm.solver, "job_dir", None)
    if job_dir is None:
        raise RuntimeError("[pc] solver job_dir missing before wave construction")
    wave_bm = benchmark_module.Benchmark(
        label=f"pc_{arm}", games=games, solver=bm.solver, n_passes=1,
        job_dir=job_dir)
    if wave_bm.job_dir != job_dir:
        raise RuntimeError(
            f"[pc] wave benchmark dropped isolated job_dir: "
            f"expected={job_dir} actual={wave_bm.job_dir}")
    effective_solver_root = getattr(wave_bm.solver, "job_dir", None)
    expected = _pc_pathlib.Path(job_dir)
    if effective_solver_root is None:
        raise RuntimeError("[pc] effective wave solver job_dir is missing")
    effective = _pc_pathlib.Path(effective_solver_root)
    if (effective != expected or effective.is_symlink()
            or effective.resolve(strict=False) != expected.resolve(strict=False)):
        raise RuntimeError(
            f"[pc] effective wave solver replaced isolated job_dir: "
            f"expected={expected} actual={effective}")
    return wave_bm


def _pc_path_under(path, root, label):
    if path is None:
        raise RuntimeError(f"[pc] {label} path is missing")
    candidate = _pc_pathlib.Path(path)
    resolved_root = _pc_pathlib.Path(root).resolve(strict=False)
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise RuntimeError(
            f"[pc] {label} escapes arm root: path={candidate} root={root}") from exc
    current = candidate
    while current != _pc_pathlib.Path(root) and current != current.parent:
        if current.is_symlink():
            raise RuntimeError(f"[pc] {label} uses a symlink: {current}")
        current = current.parent
    return resolved


def _pc_attest_sessions(sessions, arm_root, request_log_resolver):
    """Prove played solver/session paths and persist unique re-read nonces."""
    attestations = []
    seen = set()
    for index, session in enumerate(sessions):
        played_root = getattr(getattr(session, "solver", None), "job_dir", None)
        _pc_path_under(played_root, arm_root, f"session[{index}] played solver")
        state_path = getattr(session, "state_path", None)
        runtime_state = _pc_path_under(
            state_path, arm_root, f"session[{index}] runtime state")
        transcript = _pc_path_under(
            getattr(session, "transcript_path", None), arm_root,
            f"session[{index}] transcript")
        viewer = _pc_path_under(
            getattr(session, "viewer_data_path", None), arm_root,
            f"session[{index}] viewer")
        request_log = _pc_path_under(
            request_log_resolver(_pc_pathlib.Path(state_path)), arm_root,
            f"session[{index}] request log")
        nonce = _pc_secrets.token_hex(32)
        if nonce in seen:
            raise RuntimeError("[pc] duplicate session run nonce generated")
        seen.add(nonce)
        nonce_path = _pc_pathlib.Path(state_path).parent / (
            f"{_pc_pathlib.Path(state_path).stem}.run-nonce")
        _pc_path_under(nonce_path, arm_root, f"session[{index}] nonce")
        with nonce_path.open("x", encoding="ascii") as handle:
            handle.write(nonce)
        reread = nonce_path.read_text(encoding="ascii")
        if reread != nonce:
            raise RuntimeError(f"[pc] session[{index}] nonce did not re-read exactly")
        attestations.append({
            "played_solver_root": str(_pc_pathlib.Path(played_root).resolve(strict=False)),
            "runtime_state_path": str(runtime_state),
            "transcript_path": str(transcript),
            "viewer_path": str(viewer),
            "request_log_path": str(request_log),
            "nonce_path": str(nonce_path.resolve(strict=False)),
            "nonce": nonce,
            "nonce_reread": True,
        })
    return attestations


# --- main -----------------------------------------------------------------------


def _pc_verified_attestation(callback, expected, phase):
    observed = dict(callback())
    if observed != expected:
        raise RuntimeError(f"[pc] identity drift at {phase}")
    return observed


async def _pc_main_impl(bm, target, working_dir, arm, arm_env, hypothesis, geometry,
                  source_base_sha256, patch_sha256,
                  behav_report=None, behav_assert=None,
                  dry_run=False, dry_exercise=None, reading=None, provenance=None,
                  identity_re_attest=None, sign_projection=None,
                  _request_restore_holder=None):
    """Run ONE arm at the given geometry and write patch_closure_result.json.

    `dry_exercise(sessions)` is a dry-run-only seam invoked after the wave and
    before diagnostics collection (deterministic mechanism exercises); the GPU
    kernels never pass it.

    `sign_projection` is an optional runner-owned one-shot callback. Slice B2
    accepts and retains the seam without invoking or serializing it; the signed
    projection lifecycle is implemented by the later result-finalization slice.
    """
    from pathlib import Path

    working_dir = Path(working_dir)
    t0 = _pc_time.time()
    monotonic_start = _pc_time.monotonic()
    started_utc = _pc_time.strftime("%Y-%m-%dT%H:%M:%SZ", _pc_time.gmtime())
    if not dry_run and not isinstance(provenance, dict):
        raise RuntimeError("[pc] external manifest provenance is required")
    if not dry_run and not callable(identity_re_attest):
        raise RuntimeError("[pc] identity re-attestation callback is required")
    if sign_projection is not None and not callable(sign_projection):
        raise RuntimeError("[pc] signing callback must be callable")
    provenance = dict(provenance or {})
    if provenance:
        _pc_path_under(working_dir, provenance["arm_root"], "result working directory")
    stage = {"s": "init"}
    request_restore = None
    result = {
        "schema_version": provenance.get("schema_version", 1),
        "block_id": provenance.get("block_id"),
        "block_contract_sha256": provenance.get("block_contract_sha256"),
        "run_id": provenance.get("run_id"),
        "experimental_arm": provenance.get("experimental_arm"),
        "runner_arm": provenance.get("runner_arm", arm),
        "contract_sha256": provenance.get("contract_sha256"),
        "started_utc": started_utc,
        "started_monotonic_s": monotonic_start,
        "ended_utc": None,
        "ended_monotonic_s": None,
        "hypothesis": hypothesis,
        "arm": arm,
        "arm_env": dict(arm_env),
        "source_base_sha256": source_base_sha256,
        "patch_sha256": patch_sha256,
        "geometry": dict(geometry),
        "identity": {},
        "hashes": dict(provenance.get("actual_hashes") or {}),
        "rows": [],
        "rows_by_source": {},
        "behavior": None,
        "patch_diagnostics": None,
        "dry_run": bool(dry_run),
        "stage": "init",
        "error": None,
    }
    if reading is not None:
        # Pre-registered reading contract, written verbatim into the artifact
        # header so the analysis cannot quietly move the goalposts afterwards
        # (the _ab_wmr precedent).
        result["pre_registered_reading"] = reading

    def dump():
        result["stage"] = stage["s"]
        result["elapsed_s"] = round(_pc_time.time() - t0, 1)
        (working_dir / "patch_closure_result.json").write_text(
            _pc_json.dumps(result, indent=1, default=str))

    try:
        # -- arm identity: env pins, patch markers, animation prompt probe ------
        stage["s"] = "verify_arm_env"
        identity = {"arm": arm}
        identity.update(_pc_verify_arm_env(arm, arm_env))
        identity["patch_proof"] = _pc_patch_proof()
        bad_markers = [k for k, v in identity["patch_proof"].items()
                       if isinstance(v, bool) and not v]
        if bad_markers:
            raise RuntimeError(f"[pc] patch layer incomplete on live classes: {bad_markers}")
        identity["animation_prompt_probe"] = _pc_animation_probe(arm, arm_env)
        identity["model"] = provenance.get("expected_model")
        identity["code"] = {
            "pre_setup": dict(provenance.get("actual_hashes") or {}),
            "post_construction": None,
            "post_run": None,
        }
        identity["environment"] = dict(provenance.get("actual_environment") or {})
        result["identity"] = identity
        print(f"[pc] arm={arm} env verified; patch markers all present; "
              f"animation prompt {'PRESENT' if identity['animation_prompt_probe']['present'] else 'absent'}",
              flush=True)

        stage["s"] = "config_snapshot"
        from inference.agent import tool_agent as _ta
        from inference.agent import vision_context as _vision
        configured_policy = dict((provenance.get("expected_config") or {}).get("policy") or {})
        identity["policy"] = {
            "configured": configured_policy,
            "observed": {
                "retry_policy": _pc_observe_retry_policy(_ta),
                "cancellation_policy": None,
                "scorecard_cleanup_mode": None,
            },
        }
        expected_config = dict(provenance.get("expected_config") or {})
        expected_endpoint = dict(provenance.get("endpoint_fingerprint") or {})
        expected_endpoint["path"] = expected_endpoint.get("path", "").rstrip(
            "/") + "/chat/completions"
        request_evidence = {
            "sample": None,
            "log_path": working_dir / "request-attestation.jsonl",
            "expected": {
                "endpoint": expected_endpoint,
                "model": expected_config.get("model"),
                "temperature": expected_config.get("temperature"),
                "top_p": expected_config.get("top_p"),
                "top_k": expected_config.get("top_k"),
                "seed": expected_config.get("seed"),
                "max_tokens": expected_config.get("max_output_tokens"),
                "thinking": expected_config.get("thinking"),
                "request_timeout_s": expected_config.get("request_timeout_s"),
                "stream": expected_config.get("stream"),
                "request_schema_version": expected_config.get("request_schema_version"),
                "tool_choice": expected_config.get("tool_choice"),
                "stop_tokens": expected_config.get("stop_tokens"),
                "system_prompt_sha256": expected_config.get("system_prompt_sha256"),
                "message_schema_version": expected_config.get("message_schema_version"),
                "image_schema_version": expected_config.get("image_schema_version"),
                "image_count": expected_config.get("image_count"),
                "payload_keys": expected_config.get("request_payload_keys"),
                "tool_names": ["python"],
                "tool_schema_sha256": expected_config.get("tool_schema_sha256"),
                "stage1_enabled": expected_config.get("stage1_enabled", False),
                "stage1_schema_version": expected_config.get("stage1_schema_version"),
                "stage1_source_sha256": expected_config.get("stage1_source_sha256"),
            },
        }
        request_restore = _pc_install_request_recorder(_ta, request_evidence)
        if _request_restore_holder is not None:
            _request_restore_holder["restore"] = request_restore

        stage["s"] = "serving_probe"
        expected_server_identity = expected_config.get("server_identity_v1")
        identity["serving"] = (
            _pc_serving_probe()
            if expected_server_identity is None
            else _pc_serving_probe(expected_server_identity)
        )

        stage["s"] = "install_instruments"
        _pc_install_registry()
        if not _pc_install_turn_counter():
            raise RuntimeError("[pc] LLM-turn counter could not install")
        if not _pc_install_animation_counter():
            raise RuntimeError("[pc] animation uptake counter could not install "
                               "(_animation_current_payload missing from the patch module)")
        turns_before = dict(PC_LLM_TURNS)
        anim_before = dict(PC_ANIMATION_UPTAKE)
        antifreeze_before = _pc_antifreeze_snapshot()
        compact_before = _pc_compact_snapshot()
        package_before = _pc_package_snapshot()
        dump()

        # -- official ids + competition server (the _rig mechanism) -------------
        stage["s"] = "official_ids"
        import arc_agi
        import taaf.benchmark
        import taaf.competition_arcade as _ca
        import taaf.game_api
        env_dir = _pc_os.environ.get(
            "ARC_ENVIRONMENTS_DIR", "/kaggle/input/arc-prize-2026-arc-agi-3/environment_files")
        if not _pc_os.path.isdir(env_dir):
            cands = _pc_glob.glob("/kaggle/input/**/environment_files", recursive=True)
            if not cands:
                raise RuntimeError("no environment_files directory found")
            env_dir = cands[0]
        arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,
                                environments_dir=env_dir)
        official = sorted(e.game_id for e in arcade.available_environments)
        if len(official) != 25:
            raise RuntimeError(f"expected 25 official environments, got {len(official)}")
        # Optional FOCUS SUBSET. The clone map is round-robin over `official`
        # (see `recon` below), so a full 25-game wave gives n=1 per game — which
        # is why every per-game verdict in this rig's history rests on a single
        # clone. Naming fewer games here spreads the same 28 clones over them,
        # turning n=1 into n=28 on one game. The 25-environment assert above
        # still runs, so a broken env_dir is caught before any filtering.
        focus = tuple(geometry.get("games") or ())
        if focus:
            # Official ids are "<stem>-<hash>" (e.g. ft09-7fbdac44), so focus is
            # matched on the STEM using the same rule as the row writer below
            # (`stem = src.split("-")[0]`). Matching full ids would require
            # knowing a hash that changes between environment versions.
            # 2026-08-09: the first version of this compared bare stems against
            # full ids and matched nothing — both arms died at this guard.
            stems = {g.split("-")[0]: g for g in official}
            missing = [g for g in focus if g not in stems]
            if missing:
                raise RuntimeError(
                    f"geometry.games not in the official set: {missing}; "
                    f"available stems: {sorted(stems)}")
            official = [stems[g] for g in focus]
            print(f"[pc] FOCUS SUBSET: {len(official)} game(s) {official} "
                  f"across {geometry['clones']} clones", flush=True)
        result["env_dir"] = env_dir
        baselines = pc_load_baselines(env_dir)

        stage["s"] = "start_arcade_server"
        clones_n = int(geometry["clones"])
        srv = _ca.CompetitionArcadeServer(
            game_ids=tuple(official), total_runs=clones_n,
            environments_dir=env_dir).start()
        try:
            clones = list(srv.exposed_game_ids)
            if len(clones) != clones_n:
                raise RuntimeError(f"expected {clones_n} clones, got {len(clones)}")
            identity["policy"]["observed"]["scorecard_cleanup_mode"] = (
                _pc_observe_cleanup_policy(srv))
            cmap = {}
            for ei in srv._arcade.available_environments:
                src = None
                for tag in (getattr(ei, "private_tags", None) or []):
                    if str(tag).startswith("taaf_source_game:"):
                        src = str(tag).split(":", 1)[1]
                cmap[ei.game_id] = src
            recon = {f"k{i:03d}": official[i % len(official)] for i in range(len(clones))}
            mismatch = {k: (v, recon.get(k)) for k, v in cmap.items() if v != recon.get(k)}
            if mismatch or any(v is None for v in cmap.values()):
                raise RuntimeError(f"clone->source mapping broken: {mismatch or cmap}")
            result["clone_map"] = cmap

            stage["s"] = "run"
            games = [taaf.game_api.GameAPI(env_name=c, arcade_spec=srv.arcade_spec)
                     for c in clones]
            wave_bm = _pc_make_wave_benchmark(
                taaf.benchmark, bm, games, arm)
            for attr in ("max_runtime_s_per_game", "max_runtime_s"):
                if hasattr(wave_bm.solver, attr):
                    setattr(wave_bm.solver, attr, float(geometry["per_game_s"]))
            if hasattr(wave_bm.solver, "concurrency"):
                wave_bm.solver.concurrency = int(geometry["concurrency"])
            identity["config"] = _pc_effective_config(
                _ta, wave_bm.solver, _vision.current_grid_image_upscale(),
                identity["serving"].get("realized"))
            identity["model"] = identity["config"]["model"]
            arm_root = provenance.get("arm_root", working_dir)
            identity["runtime"] = {
                "start_monotonic_s": monotonic_start,
                "post_construction": {
                    "outer_solver_root": str(_pc_path_under(
                        getattr(bm.solver, "job_dir", None), arm_root, "outer solver")),
                    "wave_benchmark_root": str(_pc_path_under(
                        wave_bm.job_dir, arm_root, "wave benchmark")),
                    "wave_solver_root": str(_pc_path_under(
                        getattr(wave_bm.solver, "job_dir", None), arm_root, "wave solver")),
                },
                "post_run": None,
            }
            if callable(identity_re_attest):
                identity["code"]["post_construction"] = _pc_verified_attestation(
                    identity_re_attest, provenance.get("expected_hashes"),
                    "post-construction")
            print(f"[pc] config {identity['config']}", flush=True)
            _PC_RUN["token"] = f"pc_{arm}_{int(t0)}"
            print(f"[pc] arm {arm}: {len(games)} clones @ {geometry['per_game_s']}s "
                  f"concurrency={getattr(wave_bm.solver, 'concurrency', None)} "
                  f"arcade={srv.base_url}", flush=True)
            soft_end_time = None
            identity["policy"]["observed"]["cancellation_policy"] = (
                "benchmark_no_soft_end_time" if soft_end_time is None
                else "benchmark_soft_end_time")
            await wave_bm.run(soft_end_time=soft_end_time, runtime_environment=target,
                              minimal_diagnostics=False)

            stage["s"] = "collect"
            sessions = [s for tok, s in PC_SESSIONS if tok == _PC_RUN["token"]]
            if sessions:
                played_solver = sessions[0].solver
                identity["config"] = _pc_effective_config(
                    _ta, played_solver, _vision.current_grid_image_upscale(),
                    identity["serving"].get("realized"))
                effective_model = getattr(
                    getattr(sessions[0].analyzer, "_model", None), "model_id", None)
                if effective_model:
                    identity["config"]["model"] = str(effective_model)
                    identity["model"] = str(effective_model)
                expected_config = {
                    key: value for key, value in (provenance.get("expected_config") or {}).items()
                    if key != "policy"
                }
                if provenance and identity["config"] != expected_config:
                    raise RuntimeError(
                        "[pc] effective imported runtime config drifted from immutable manifest")
            session_paths = _pc_attest_sessions(
                sessions, arm_root, _ta._resolve_request_log_path)
            identity["runtime"]["post_run"] = {
                "wave_benchmark_root": str(_pc_path_under(
                    wave_bm.job_dir, arm_root, "post-run wave benchmark")),
                "wave_solver_root": str(_pc_path_under(
                    getattr(wave_bm.solver, "job_dir", None), arm_root,
                    "post-run wave solver")),
                "sessions": session_paths,
            }
            if request_evidence["sample"] is None:
                raise RuntimeError("[pc] no analyzer request was observed for identity sampling")
            identity["request_sample"] = request_evidence["sample"]
            request_log_path = _pc_pathlib.Path(request_evidence["log_path"]).resolve()
            request_log_stat = request_log_path.stat()
            identity["requests"] = {
                "count": request_evidence["count"],
                "rolling_sha256": request_evidence["rolling_sha256"],
                "log_path": str(request_log_path),
                "log_sha256": request_evidence["log_sha256"],
                "log_device": request_log_stat.st_dev,
                "log_inode": request_log_stat.st_ino,
                "log_size": request_log_stat.st_size,
                "log_mtime_ns": request_log_stat.st_mtime_ns,
                "log_ctime_ns": request_log_stat.st_ctime_ns,
                "log_nlink": request_log_stat.st_nlink,
            }
            if callable(identity_re_attest):
                identity["code"]["post_run"] = _pc_verified_attestation(
                    identity_re_attest, provenance.get("expected_hashes"), "post-run")
            if callable(dry_exercise):
                dry_exercise(sessions)
            diag_by_run = {}
            for sess in sessions:
                run = getattr(sess.game, "game_run", None)
                if run is not None:
                    diag_by_run[id(run)] = _pc_session_diag(sess)
            rows = []
            rows_by_source = {}
            for gr in (getattr(wave_bm, "game_runs", None) or []):
                apl = list(getattr(gr, "actions_per_level", []) or [])
                hist = len(getattr(gr, "history", []) or [])
                src = cmap.get(getattr(gr, "game_id", None))
                stem = (src or "?").split("-")[0]
                lv = int(getattr(gr, "levels_completed", 0) or 0)
                nl = int(getattr(gr, "number_of_levels", 0) or 0)
                row = {
                    "clone_id": getattr(gr, "game_id", None),
                    "source_id": src,
                    "source_game": stem,
                    "levels_completed": lv,
                    "levels_total": nl,
                    "actions_per_level": apl,
                    "actions_total": hist,
                    "action_count": hist,
                    "apl_sum_matches_history": (sum(apl) == hist),
                    "state": str(getattr(gr, "state", None)),
                    "wallclock_s": getattr(gr, "final_wallclock_seconds", None),
                    "gen_tokens": _pc_row_tokens(gr),
                    "score": (pc_env_score(lv, apl, nl, baselines[src])
                              if src in baselines else None),
                }
                row.update(diag_by_run.get(id(gr), {}))
                rows.append(row)
                slot = rows_by_source.setdefault(
                    src, {"levels": 0, "levels_total": nl, "n_clones": 0,
                           "actions_total": 0, "clone_ids": []})
                slot["levels"] = max(slot["levels"], lv)
                slot["n_clones"] += 1
                slot["actions_total"] += hist
                slot["clone_ids"].append(row["clone_id"])
                print(f"[pc] {arm} {stem}: levels={lv}/{nl} actions={hist} "
                      f"tok={row['gen_tokens']} score={row['score']} "
                      f"wd={row.get('watchdog')} graph={'yes' if 'graph' in row else 'no'}",
                      flush=True)
            result["rows"] = rows
            result["rows_by_source"] = rows_by_source

            stage["s"] = "diagnostics"
            anim_after = dict(PC_ANIMATION_UPTAKE)
            anim_delta = {k: anim_after[k] - anim_before[k] for k in anim_after}
            antifreeze_after = _pc_antifreeze_snapshot()
            antifreeze_delta = (
                {k: antifreeze_after[k] - antifreeze_before[k] for k in antifreeze_after}
                if antifreeze_before is not None and antifreeze_after is not None else None)
            compact_after = _pc_compact_snapshot()
            compact_delta = (
                {k: compact_after.get(k, 0) - compact_before.get(k, 0) for k in compact_after}
                if compact_before is not None and compact_after is not None else None)
            package_delta = _pc_package_delta(package_before, _pc_package_snapshot())
            result["patch_diagnostics"] = collect_patch_diagnostics(
                sessions, anim_delta, antifreeze_delta, compact_delta,
                package_delta=package_delta)

            # -- ADOPTION: real env actions per LLM deliberation ---------------
            llm_turns = PC_LLM_TURNS["analyze_calls"] - turns_before["analyze_calls"]
            actions_total_run = sum(int(r.get("actions_total") or 0) for r in rows)
            struct_d = (package_delta or {}).get("struct") or {}
            result["adoption"] = {
                "llm_turns": llm_turns,
                "actions_total": actions_total_run,
                "actions_per_llm_turn": (
                    round(actions_total_run / llm_turns, 2) if llm_turns else None),
                "plan_actions": int(struct_d.get("plan_actions", 0) or 0),
                "plan_actions_per_llm_turn": (
                    round(int(struct_d.get("plan_actions", 0) or 0) / llm_turns, 2)
                    if llm_turns else None),
            }
            print(f"[pc] adoption: {result['adoption']}", flush=True)
            stalls = result["patch_diagnostics"]["watchdog"]["stall_s_observed"]
            identity["watchdog_stall_s_observed"] = stalls
            expected_stall = float(arm_env.get("TAAF_WATCHDOG_STALL_S", "600"))
            if stalls and set(stalls) != {expected_stall}:
                raise RuntimeError(
                    f"[pc] arm {arm} sessions ran with watchdog stall {stalls}, "
                    f"expected {expected_stall} — env pin did not reach the sessions")

            stage["s"] = "behavior"
            if callable(behav_report):
                try:
                    result["behavior"] = behav_report()
                    print(f"[pc] behav corpus: {result['behavior']['corpus']}", flush=True)
                except Exception as e:  # noqa: BLE001
                    result["behavior"] = {
                        "error_code": "behavior_report_failed",
                        "exception_class": type(e).__name__,
                    }
            if callable(behav_assert):
                behav_assert()
        finally:
            try:
                srv.stop()
            except Exception:  # noqa: BLE001
                pass
        stage["s"] = "done"
    except Exception as exc:  # noqa: BLE001
        result["error"] = {
            "code": "pc_stage_failed",
            "stage": stage["s"],
            "exception_class": type(exc).__name__,
        }
        print(
            f"[pc] FAILED stage={stage['s']} exception_class={type(exc).__name__}",
            flush=True,
        )

    result["ended_utc"] = _pc_time.strftime("%Y-%m-%dT%H:%M:%SZ", _pc_time.gmtime())
    result["ended_monotonic_s"] = _pc_time.monotonic()
    if callable(request_restore) and _request_restore_holder is None:
        request_restore()
    dump()
    lvl = [r.get("levels_completed") or 0 for r in result["rows"]]
    pd = result.get("patch_diagnostics") or {}
    grinder = {k: v for k, v in (pd.get("graph") or {}).items() if "grind" in k}
    print(f"[pc] RESULT arm={arm} games={len(lvl)} "
          f"levels_sum={sum(lvl)} games_with_level={sum(1 for x in lvl if x > 0)} "
          f"animation={pd.get('animation')} grinder={grinder} "
          f"stale_closes={(pd.get('watchdog') or {}).get('stall_kills')}", flush=True)
    print(f"[pc] DONE stage={stage['s']} in {round(_pc_time.time() - t0, 1)}s", flush=True)
    return result


async def pc_main(*args, **kwargs):
    """Ownership-safe public wrapper around the single-arm implementation."""
    holder = {}
    try:
        return await _pc_main_impl(*args, **kwargs, _request_restore_holder=holder)
    finally:
        restore = holder.pop("restore", None)
        if callable(restore):
            restore()
