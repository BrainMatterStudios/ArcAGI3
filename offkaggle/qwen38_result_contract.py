"""Fail-closed provenance contract for Qwen3.8 experiment blocks.

The manifest is the authority.  Result files only attest to it; none of their
echoed values are used to construct the contract hash or relax validation.
"""
from __future__ import annotations

from collections import Counter
import builtins
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import posixpath
import stat as stat_module
import sys
from types import ModuleType
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit


RESULT_SCHEMA_VERSION = 2
BLOCK_CONTRACT_SCHEMA_VERSION = 1
SUMMARY_PROVENANCE_SCHEMA_VERSION = 2
RUNNING_STATUS = "running/incomplete"
COMPLETE_VALID_STATUS = "complete_valid"
INELIGIBLE_STATUS = "ineligible"
INELIGIBLE_PREFIX = "INELIGIBLE:"
REMOTE_UNKNOWN_FIELDS = (
    "chat_template_sha256", "dtype", "launch_flags", "processor_sha256",
    "quantization", "reasoning_parser", "runtime_versions", "tokenizer_sha256",
    "tool_parser",
)
SCREEN_TYPE = "seven-game-subset-not-certification"
REMAINING_GLOBAL_GATES = (
    "one-use finalist evaluation",
    "protected holdout decision",
    "GPU saturation and runtime attestation",
    "competition submission evidence",
)
REGISTERED_PROMOTION_PURPOSE = "quality"


def strict_json_loads(data: str | bytes | bytearray) -> Any:
    """Decode standards-compliant JSON and reject Python's NaN/Infinity extension."""
    def reject_constant(value: str) -> None:
        raise ValueError(f"nonstandard JSON numeric constant: {value}")

    return json.loads(data, parse_constant=reject_constant)


def _exact_contract_value(observed: Any, expected: Any) -> bool:
    """Compare JSON contract values without bool/int/float cross-equality."""
    if type(observed) is not type(expected):
        return False
    if type(expected) is dict:
        return (set(observed) == set(expected)
                and all(_exact_contract_value(observed[key], value)
                        for key, value in expected.items()))
    if type(expected) is list:
        return (len(observed) == len(expected)
                and all(_exact_contract_value(item, expected_item)
                        for item, expected_item in zip(observed, expected)))
    return observed == expected


def _valid_server_identity_v1(value: Any) -> bool:
    keys = {
        "model_revision", "tokenizer_sha256", "chat_template_sha256",
        "runtime_versions", "reasoning_parser", "tool_parser",
        "default_chat_template_kwargs", "max_model_len", "kv_cache_dtype", "mtp",
    }
    if (type(value) is not dict or set(value) != keys
            or any(type(key) is not str for key in value)):
        return False
    digest = lambda item: (type(item) is str and len(item) == 64
                           and all(char in "0123456789abcdef" for char in item))
    runtime = value.get("runtime_versions")
    kwargs = value.get("default_chat_template_kwargs")
    mtp = value.get("mtp")
    return bool(
        type(value.get("model_revision")) is str
        and value.get("model_revision")
        == "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
        and digest(value.get("tokenizer_sha256"))
        and digest(value.get("chat_template_sha256"))
        and type(runtime) is dict
        and all(type(key) is str for key in runtime)
        and all(type(item) is str for item in runtime.values())
        and runtime == {
            "vllm": "0.19.0", "torch": "2.10.0", "flashinfer": "0.6.6"}
        and type(value.get("reasoning_parser")) is str
        and value.get("reasoning_parser") == "qwen3"
        and type(value.get("tool_parser")) is str
        and value.get("tool_parser") == "qwen3_coder"
        and type(kwargs) is dict
        and all(type(key) is str for key in kwargs)
        and set(kwargs) == {"preserve_thinking"}
        and kwargs.get("preserve_thinking") is True
        and type(value.get("max_model_len")) is int
        and value.get("max_model_len") == 65536
        and type(value.get("kv_cache_dtype")) is str
        and value.get("kv_cache_dtype") == "auto"
        and type(mtp) is dict
        and all(type(key) is str for key in mtp)
        and set(mtp) == {"enabled", "num_speculative_tokens"}
        and mtp.get("enabled") is False
        and type(mtp.get("num_speculative_tokens")) is int
        and mtp.get("num_speculative_tokens") == 0
    )


def _promotion_purpose_violations(block: "BlockExpectation") -> list[str]:
    if block.promotion_mode and block.purpose != REGISTERED_PROMOTION_PURPOSE:
        return ["promotion mode requires the registered quality purpose"]
    return []


def _message_schema_evidence_violations(
    payload: Mapping[str, Any], prefix: str, *, expected_image_count: int | None = None,
) -> list[str]:
    """Validate the canonical content-free v1 conversation state machine."""
    violations: list[str] = []
    schema = payload.get("message_nested_schema")
    digest = payload.get("message_nested_schema_sha256")
    if not isinstance(schema, list) or len(schema) < 2:
        return [f"{prefix}.message_nested_schema is invalid"]
    try:
        canonical = json.dumps(
            schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError):
        return [f"{prefix}.message_nested_schema is not canonicalizable"]
    if (not isinstance(digest, str) or len(digest) != 64
            or hashlib.sha256(canonical).hexdigest() != digest):
        violations.append(f"{prefix}.message_nested_schema_sha256 differs")
    derived_roles: list[str] = []
    derived_kinds: list[str] = []
    derived_image_count = 0
    pending_tools: list[str] = []
    next_tool_ref = 0
    state = "expect_system"
    for index, item in enumerate(schema):
        item_prefix = f"{prefix}.message_nested_schema[{index}]"
        if not isinstance(item, Mapping):
            violations.append(f"{item_prefix} is not an object")
            continue
        role = item.get("role")
        role_is_text = type(role) is str
        derived_roles.append(role if role_is_text else "invalid")
        legal_roles = {
            "expect_system": {"system"},
            "expect_initial_user": {"user"},
            "await_assistant": {"assistant"},
            "completed_assistant": {"user"},
            "pending_tools": {"tool"},
            "completed_tools": {"assistant", "user"},
        }.get(state, set())
        if not role_is_text or role not in legal_roles:
            violations.append(f"{item_prefix} role transition is invalid")
        if role == "system":
            if (index != 0 or set(item) != {"role", "keys", "content"}
                    or item.get("keys") != ["content", "role"]
                    or item.get("content") != {"kind": "text"}):
                violations.append(f"{item_prefix} system schema is invalid")
            derived_kinds.append("text")
            state = "expect_initial_user"
        elif role == "user":
            content = item.get("content")
            if (set(item) != {"role", "keys", "content"}
                    or item.get("keys") != ["content", "role"]
                    or not isinstance(content, Mapping)):
                violations.append(f"{item_prefix} user schema is invalid")
                derived_kinds.append("invalid")
                continue
            if content == {"kind": "text"}:
                derived_kinds.append("text")
                state = "await_assistant"
                continue
            parts = content.get("parts")
            if set(content) != {"kind", "parts"} or content.get("kind") != "parts" or (
                not isinstance(parts, list) or not parts
            ):
                violations.append(f"{item_prefix} user content schema is invalid")
                derived_kinds.append("invalid")
                continue
            part_kinds: list[str] = []
            for part in parts:
                if part == {"type": "text", "keys": ["text", "type"], "text": "text"}:
                    part_kinds.append("text")
                elif part == {
                    "type": "image_url", "keys": ["image_url", "type"],
                    "image_url": {"keys": ["url"], "url": "png_data_url"},
                }:
                    part_kinds.append("image_url")
                    derived_image_count += 1
                else:
                    violations.append(f"{item_prefix} content part schema is invalid")
                    part_kinds.append("invalid")
            if part_kinds != ["text", "image_url"]:
                violations.append(f"{item_prefix} content part order is not canonical v1")
            derived_kinds.append("+".join(part_kinds))
            state = "await_assistant"
        elif role == "assistant":
            if set(item) != {"role", "keys", "content", "reasoning", "tool_calls"}:
                violations.append(f"{item_prefix} assistant schema is not exact")
                derived_kinds.append("invalid")
                continue
            keys = item.get("keys")
            if (not isinstance(keys, list)
                    or any(type(key) is not str for key in keys)
                    or "role" not in keys
                    or keys != sorted(keys)
                    or not set(keys).issubset({"role", "content", "reasoning", "tool_calls"})):
                violations.append(f"{item_prefix} assistant keys are invalid")
            content = item.get("content")
            reasoning = item.get("reasoning")
            tool_calls = item.get("tool_calls")
            content_kind = content.get("kind") if isinstance(content, Mapping) else None
            reasoning_kind = reasoning.get("kind") if isinstance(reasoning, Mapping) else None
            if (content not in ({"kind": "absent"}, {"kind": "none"}, {"kind": "text"})
                    or (content_kind == "absent") != ("content" not in (keys or []))):
                violations.append(f"{item_prefix} assistant content is invalid")
            if (reasoning not in ({"kind": "absent"}, {"kind": "text"})
                    or (reasoning_kind == "absent") != ("reasoning" not in (keys or []))):
                violations.append(f"{item_prefix} assistant reasoning is invalid")
            if tool_calls == {"kind": "absent"}:
                if "tool_calls" in (keys or []):
                    violations.append(f"{item_prefix} assistant tool_calls key differs")
            elif isinstance(tool_calls, Mapping):
                items = tool_calls.get("items")
                count = tool_calls.get("count")
                if (set(tool_calls) != {"kind", "count", "items"}
                        or tool_calls.get("kind") != "list"
                        or type(count) is not int or count <= 0
                        or not isinstance(items, list) or len(items) != count
                        or "tool_calls" not in (keys or [])):
                    violations.append(f"{item_prefix} assistant tool_calls is invalid")
                else:
                    for call in items:
                        call_ref = f"call_{next_tool_ref}"
                        next_tool_ref += 1
                        expected_call = {
                            "keys": ["function", "id", "type"], "id": call_ref,
                            "type": "function", "function": {
                                "keys": ["arguments", "name"], "name": "python",
                                "arguments": "text",
                            },
                        }
                        if call != expected_call:
                            violations.append(
                                f"{item_prefix} nested tool call schema is invalid")
                        pending_tools.append(call_ref)
            else:
                violations.append(f"{item_prefix} assistant tool_calls is invalid")
            derived_kinds.append(content_kind if isinstance(content_kind, str) else "invalid")
            state = "pending_tools" if pending_tools else "completed_assistant"
        elif role == "tool":
            expected_ref = pending_tools[0] if pending_tools else None
            if item != {
                "role": "tool", "keys": ["content", "role", "tool_call_id"],
                "tool_call_id": expected_ref, "function_name": "python",
                "content": {"kind": "text"},
            } or not pending_tools:
                violations.append(f"{item_prefix} tool schema is invalid")
            else:
                pending_tools.pop(0)
            derived_kinds.append("text")
            state = "pending_tools" if pending_tools else "completed_tools"
        else:
            violations.append(f"{item_prefix} role is invalid")
            derived_kinds.append("invalid")
    if pending_tools:
        violations.append(f"{prefix}.message_nested_schema has unresolved tool calls")
    if derived_roles != payload.get("message_roles"):
        violations.append(f"{prefix}.message_roles differs from nested evidence")
    if derived_kinds != payload.get("message_content_kinds"):
        violations.append(f"{prefix}.message_content_kinds differs from nested evidence")
    if expected_image_count is not None and derived_image_count != expected_image_count:
        violations.append(f"{prefix}.image count differs from nested evidence")
    return violations


def _request_controls_v2_violations(
    payload: Mapping[str, Any], config: Mapping[str, Any], prefix: str,
) -> list[str]:
    """Validate the closed v2 derivation evidence against its frozen manifest arm."""
    violations: list[str] = []
    controls = config.get("request_controls_v1")
    required = {
        "enabled", "reasoning_effort", "max_output_tokens", "token_trace",
        "prompt_reply_reserve_tokens",
    }
    if (type(controls) is not dict or set(controls) != required
            or any(type(key) is not str for key in controls)
            or controls.get("enabled") is not True
            or type(controls.get("reasoning_effort")) is not str
            or controls.get("reasoning_effort") not in {"inherit", "xhigh", "medium", "low"}
            or (controls.get("max_output_tokens") is not None
                and (type(controls.get("max_output_tokens")) is not int
                     or controls.get("max_output_tokens") not in {4096, 8192}))
            or controls.get("token_trace") != (
                "exact_vllm_token_ids_v1"
                if config.get("request_schema_version") == 3 else "disabled")
            or type(controls.get("prompt_reply_reserve_tokens")) is not int
            or controls.get("prompt_reply_reserve_tokens") != 512):
        return [f"{prefix}.request_controls_v1 is invalid"]
    cap = controls["max_output_tokens"]
    expected = {
        "reasoning_effort": controls["reasoning_effort"],
        "max_tokens_present": cap is not None,
        "max_tokens": cap,
        "enable_thinking": config.get("thinking"),
        "enable_thinking_source": "preserved_base_request",
        "prompt_reply_reserve_tokens": 512,
        "omitted_sampling_controls": [
            "min_p", "presence_penalty", "repetition_penalty",
        ],
    }
    for key, value in expected.items():
        if not _exact_contract_value(payload.get(key), value):
            violations.append(f"{prefix}.{key} does not match manifest")
    if not _exact_contract_value(config.get("max_output_tokens"), cap):
        violations.append(f"{prefix}.manifest max_output_tokens does not match controls")
    expected_keys = list(config.get("request_payload_keys", []))
    if cap is None:
        if "max_tokens" in expected_keys:
            violations.append(f"{prefix}.manifest max_tokens presence is invalid")
    elif "max_tokens" not in expected_keys:
        violations.append(f"{prefix}.manifest max_tokens presence is invalid")
    return violations


def canonical_endpoint_fingerprint(url: str) -> dict[str, str]:
    """Return a credential-free endpoint identity suitable for immutable manifests."""
    raw = str(url)
    if any(char.isspace() for char in raw):
        raise ValueError("endpoint contains whitespace")
    parsed = urlsplit(raw)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("endpoint must be an absolute HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("endpoint must not contain credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("endpoint must not contain query or fragment data")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("endpoint has malformed authority") from exc
    authority = parsed.hostname.lower()
    if port is not None and port != {"http": 80, "https": 443}[parsed.scheme.lower()]:
        authority = f"{authority}:{port}"
    path = "/" + posixpath.normpath("/" + parsed.path.lstrip("/")).lstrip("/")
    while "//" in path:
        path = path.replace("//", "/")
    return {
        "scheme": parsed.scheme.lower(),
        "path": path.rstrip("/") or "/",
        "authority_sha256": hashlib.sha256(authority.encode("utf-8")).hexdigest(),
    }


@dataclass(frozen=True)
class ArmExpectation:
    experimental_arm: str
    runner_arm: str
    block_id: str
    run_id: str
    source_ids: tuple[str, ...]
    environment_ids: tuple[str, ...]
    clone_map: tuple[tuple[str, str], ...]
    geometry: Mapping[str, Any]
    model: str
    config: Mapping[str, Any]
    mandatory_hashes: Mapping[str, str]
    arm_root: Path
    result_root: Path
    endpoint: str
    endpoint_fingerprint: Mapping[str, str]
    endpoint_policy: str
    run_start_utc: str
    run_end_utc: str


@dataclass(frozen=True)
class BlockExpectation:
    block_id: str
    purpose: str
    created_utc: str
    block_root: Path
    arm_roots: Mapping[str, Path]
    environment_ids: tuple[str, ...]
    arms: tuple[ArmExpectation, ...]
    allow_deadline_cancellation: bool = False
    promotion_mode: bool = False


_STAGE1_DOMAIN = "arcagi3.qwen38.arm-projection.v1"
_STAGE1_GRAPH_LIMIT = 512 * 1024 * 1024
_STAGE1_ROOT_NAMES = frozenset({
    "attempts.jsonl", "turns.jsonl", "issued_receipt_registry.json",
    "evidence_owners.json", "events.jsonl", "evidence", "manifest.json",
})
_STAGE1_EVIDENCE_NAMES = frozenset({"evidence.sqlite3", "evidence.seal.json"})
_STAGE1_ARTIFACTS = (
    ("attempts.jsonl", "jsonl", True),
    ("turns.jsonl", "jsonl", True),
    ("issued_receipt_registry.json", "json", False),
    ("evidence_owners.json", "json", False),
    ("events.jsonl", "jsonl", True),
    ("evidence/evidence.sqlite3", "sqlite3", False),
    ("evidence/evidence.seal.json", "json", False),
)
_CANDIDATE_COUNTERS = frozenset({
    "raw_responses", "missing_tool_calls", "malformed_args", "invalid_python",
    "unknown_tools", "markup_recoveries", "invalid_markup_calls",
    "schema_rejections", "request_errors", "context_retries", "actionless_turns",
})


def _strict_json_external(raw: bytes) -> object:
    def exact_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if type(key) is not str or key in result:
                raise ValueError("duplicate or invalid JSON key")
            result[key] = value
        return result

    return json.loads(
        raw.decode("utf-8"), object_pairs_hook=exact_object,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"invalid JSON constant: {value}")
        ),
    )


def _canonical_signature_bytes(value: object) -> bytes:
    def check(item: object, depth: int = 0) -> None:
        if depth > 64:
            raise ValueError("JSON tree is too deep")
        if item is None or type(item) in {str, int, bool}:
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is list:
            for child in item:
                check(child, depth + 1)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                check(child, depth + 1)
            return
        raise ValueError("value is not an exact JSON tree")

    check(value)
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _stable_tuple(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
        info.st_mtime_ns, info.st_ctime_ns,
    )


def _read_regular_at(
    directory_fd: int, name: str, identities: set[tuple[int, int]], total: list[int],
) -> tuple[bytes, int, tuple[int, ...]]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    descriptor = os.open(name, flags, dir_fd=directory_fd)
    try:
        before = os.fstat(descriptor)
        identity = (before.st_dev, before.st_ino)
        if (not stat_module.S_ISREG(before.st_mode) or before.st_nlink != 1
                or identity in identities):
            raise ValueError("sealed authority is aliased")
        identities.add(identity)
        total[0] += before.st_size
        if total[0] > _STAGE1_GRAPH_LIMIT:
            raise ValueError("sealed graph is oversized")
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError("sealed authority was truncated")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            raise ValueError("sealed authority grew")
        after = os.fstat(descriptor)
        entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if (_stable_tuple(before) != _stable_tuple(after)
                or (entry.st_dev, entry.st_ino) != identity):
            raise ValueError("sealed authority changed during read")
        return b"".join(chunks), descriptor, _stable_tuple(before)
    except BaseException:
        os.close(descriptor)
        raise


_GraphBinding = tuple[
    int | None, str, int, tuple[int, ...], frozenset[str] | None,
]


def _open_bound_directory(
    parent_fd: int | None,
    name: str,
    identities: set[tuple[int, int]],
    *,
    exact_entries: frozenset[str] | None = None,
) -> tuple[int, _GraphBinding]:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    descriptor = os.open(name, flags) if parent_fd is None else os.open(
        name, flags, dir_fd=parent_fd,
    )
    try:
        info = os.fstat(descriptor)
        entry = (
            os.stat(name, follow_symlinks=False)
            if parent_fd is None
            else os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        )
        identity = (info.st_dev, info.st_ino)
        if (not stat_module.S_ISDIR(info.st_mode)
                or identity != (entry.st_dev, entry.st_ino)
                or identity in identities
                or (exact_entries is not None
                    and frozenset(os.listdir(descriptor)) != exact_entries)):
            raise ValueError("sealed directory binding is invalid")
        identities.add(identity)
        stable = _stable_tuple(info)
        return descriptor, (parent_fd, name, descriptor, stable, exact_entries)
    except BaseException:
        os.close(descriptor)
        raise


def _revalidate_graph_binding(binding: _GraphBinding) -> None:
    parent_fd, name, descriptor, stable, exact_entries = binding
    entry = (
        os.stat(name, follow_symlinks=False)
        if parent_fd is None
        else os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    )
    if (_stable_tuple(os.fstat(descriptor)) != stable
            or (entry.st_dev, entry.st_ino) != (stable[0], stable[1])
            or (exact_entries is not None
                and frozenset(os.listdir(descriptor)) != exact_entries)):
        raise ValueError("sealed graph changed after evaluation")


def _canonical_stage1_bytes(value: object) -> bytes:
    _canonical_signature_bytes(value)
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _parse_stage1_json(raw: bytes) -> object:
    value = _strict_json_external(raw)
    _canonical_signature_bytes(value)
    if _canonical_stage1_bytes(value) != raw:
        raise ValueError("Stage1 authority is not canonically encoded")
    return value


def _parse_stage1_jsonl(raw: bytes) -> list[object]:
    if raw and not raw.endswith(b"\n"):
        raise ValueError("Stage1 JSONL has a partial final line")
    lines = raw[:-1].split(b"\n") if raw else []
    if any(not line for line in lines):
        raise ValueError("Stage1 JSONL contains a blank line")
    values = [_parse_stage1_json(line) for line in lines]
    if b"".join(_canonical_stage1_bytes(value) + b"\n" for value in values) != raw:
        raise ValueError("Stage1 JSONL is not canonically encoded")
    return values


def _load_verified_adoption(
    result_parent: Path,
    arm: ArmExpectation,
    identities: set[tuple[int, int]],
) -> tuple[Callable[..., object], Callable[..., dict[str, object]], list[int], list[_GraphBinding]]:
    descriptors: list[int] = []
    bindings: list[_GraphBinding] = []
    try:
        result_fd, result_binding = _open_bound_directory(
            None, str(result_parent), identities,
        )
        descriptors.append(result_fd)
        bindings.append(result_binding)
        snapshot_fd, snapshot_binding = _open_bound_directory(
            result_fd, ".verified_source_snapshot", identities,
        )
        descriptors.append(snapshot_fd)
        bindings.append(snapshot_binding)
        offkaggle_fd, offkaggle_binding = _open_bound_directory(
            snapshot_fd, "offkaggle", identities,
        )
        descriptors.append(offkaggle_fd)
        bindings.append(offkaggle_binding)
        submission_fd, submission_binding = _open_bound_directory(
            snapshot_fd, "submission", identities,
        )
        descriptors.append(submission_fd)
        bindings.append(submission_binding)
        stage1_fd, stage1_binding = _open_bound_directory(
            submission_fd, "_qwen38_stage1", identities,
        )
        descriptors.append(stage1_fd)
        bindings.append(stage1_binding)
        total = [0]
        adoption_raw, adoption_fd, adoption_stable = _read_regular_at(
            offkaggle_fd, "stage1_adoption.py", identities, total,
        )
        descriptors.append(adoption_fd)
        bindings.append((
            offkaggle_fd, "stage1_adoption.py", adoption_fd, adoption_stable, None,
        ))
        typed_raw, typed_fd, typed_stable = _read_regular_at(
            stage1_fd, "typed_state.py", identities, total,
        )
        descriptors.append(typed_fd)
        bindings.append((stage1_fd, "typed_state.py", typed_fd, typed_stable, None))
        if (hashlib.sha256(adoption_raw).hexdigest()
                != arm.mandatory_hashes.get("stage1_adoption")
                or hashlib.sha256(typed_raw).hexdigest()
                != arm.mandatory_hashes.get("stage1_typed_state")):
            raise ValueError("verified adoption snapshot does not match manifest")

        suffix = hashlib.sha256(adoption_raw + typed_raw).hexdigest()
        typed_name = f"_qwen38_verified_typed_state_{suffix}"
        adoption_name = f"_qwen38_verified_adoption_{suffix}"
        typed_module = ModuleType(typed_name)
        typed_module.__file__ = "<verified-stage1-typed-state>"
        adoption_module = ModuleType(adoption_name)
        adoption_module.__file__ = "<verified-stage1-adoption>"
        original_import = builtins.__import__

        def verified_import(
            name: str, globals: object = None, locals: object = None,
            fromlist: tuple[str, ...] = (), level: int = 0,
        ) -> object:
            if name == "submission._qwen38_stage1.typed_state" and level == 0:
                return typed_module
            return original_import(name, globals, locals, fromlist, level)

        verified_builtins = dict(vars(builtins))
        verified_builtins["__import__"] = verified_import
        typed_module.__dict__["__builtins__"] = dict(vars(builtins))
        adoption_module.__dict__["__builtins__"] = verified_builtins
        sys.modules[typed_name] = typed_module
        sys.modules[adoption_name] = adoption_module
        try:
            exec(compile(
                typed_raw, "<verified-stage1-typed-state>", "exec",
            ), typed_module.__dict__)
            exec(compile(
                adoption_raw, "<verified-stage1-adoption>", "exec",
            ), adoption_module.__dict__)
        finally:
            sys.modules.pop(adoption_name, None)
            sys.modules.pop(typed_name, None)
        evaluate = adoption_module.__dict__.get("evaluate_candidate_adoption")
        aggregate = adoption_module.__dict__.get("aggregate_candidate_reports")
        if not callable(evaluate) or not callable(aggregate):
            raise ValueError("verified adoption snapshot lacks required API")
        return evaluate, aggregate, descriptors, bindings
    except BaseException:
        for descriptor in reversed(descriptors):
            try:
                os.close(descriptor)
            except OSError:
                pass
        raise


class _OfflineRegistryVerifier:
    __slots__ = ("_registry_sha256", "_seal_sha256", "_used")

    def __init__(self, registry_raw: bytes, seal_sha256: str) -> None:
        self._registry_sha256 = hashlib.sha256(registry_raw).hexdigest()
        self._seal_sha256 = seal_sha256
        self._used = False

    def verify_registry(self, registry: object) -> str | None:
        if self._used:
            return None
        self._used = True
        try:
            observed = hashlib.sha256(_canonical_stage1_bytes(registry)).hexdigest()
        except BaseException:
            return None
        return self._seal_sha256 if observed == self._registry_sha256 else None


def _exact_candidate_projection(value: object) -> None:
    if (type(value) is not dict or set(value) != {
        "schema_version", "projection_type", "sessions", "games", "totals",
        "useful_turn_ids", "local_gates",
    } or value.get("schema_version") != 1
            or value.get("projection_type") != "candidate_local"):
        raise ValueError("candidate projection schema is invalid")
    sessions, games, totals = value["sessions"], value["games"], value["totals"]
    if type(sessions) is not list or type(games) is not list or type(totals) is not dict:
        raise ValueError("candidate projection schema is invalid")
    if any(
        type(item) is not dict
        or set(item) != {"session_id", "game_id", "session_seal_sha256"}
        or any(type(item[key]) is not str for key in ("session_id", "game_id"))
        or not _is_digest(item["session_seal_sha256"])
        for item in sessions
    ):
        raise ValueError("candidate projection session schema is invalid")
    if any(
        type(item) is not dict
        or set(item) != {"game_id", "eligible_turns", "useful_turns", "local_gates"}
        or type(item["game_id"]) is not str
        or type(item["eligible_turns"]) is not int
        or type(item["useful_turns"]) is not int
        or type(item["local_gates"]) is not dict
        or set(item["local_gates"]) != {"per_game_usefulness", "early_usefulness"}
        or any(type(gate) is not bool for gate in item["local_gates"].values())
        for item in games
    ):
        raise ValueError("candidate projection game schema is invalid")
    if set(totals) != {
        "attempts", "finalized_turns", "eligible_turns", "useful_turns", "counters"
    } or any(type(totals[key]) is not int for key in (
        "attempts", "finalized_turns", "eligible_turns", "useful_turns"
    )) or type(totals["counters"]) is not dict or set(totals["counters"]) != _CANDIDATE_COUNTERS:
        raise ValueError("candidate projection totals schema is invalid")
    if any(type(count) is not int for count in totals["counters"].values()):
        raise ValueError("candidate projection counters are invalid")
    useful = value["useful_turn_ids"]
    gates = value["local_gates"]
    if (type(useful) is not dict or set(useful) != {"direct", "retrospective", "union"}
            or any(type(items) is not list or any(type(item) is not str for item in items)
                   for items in useful.values())
            or type(gates) is not dict
            or set(gates) != {"overall_usefulness", "per_game_usefulness", "early_usefulness"}
            or any(type(gate) is not bool for gate in gates.values())):
        raise ValueError("candidate projection gate schema is invalid")
    _canonical_signature_bytes(value)


def _mapped_path(path: Path, relocations: Mapping[str, str]) -> Path:
    original = path.absolute()
    matches: list[tuple[int, Path]] = []
    for old, new in relocations.items():
        old_path = Path(old).absolute()
        try:
            relative = original.relative_to(old_path)
        except ValueError:
            continue
        matches.append((len(old_path.parts), Path(new).absolute() / relative))
    return max(matches, default=(0, original), key=lambda item: item[0])[1]


def _relocated_validation_view(
    block: BlockExpectation,
    original_root: Path,
    relocated_root: Path,
    result: object,
) -> tuple[BlockExpectation, object]:
    def mapped(path: Path) -> Path:
        relative = path.absolute().relative_to(original_root.absolute())
        return relocated_root.absolute() / relative

    relocated_arms = tuple(replace(
        arm, arm_root=mapped(arm.arm_root), result_root=mapped(arm.result_root),
    ) for arm in block.arms)
    relocated_block = replace(
        block,
        block_root=relocated_root.absolute(),
        arm_roots={name: mapped(path) for name, path in block.arm_roots.items()},
        arms=relocated_arms,
    )

    def map_json(value: object) -> object:
        if type(value) is str and Path(value).is_absolute():
            try:
                relative = Path(value).absolute().relative_to(original_root.absolute())
            except ValueError:
                return value
            return str(relocated_root.absolute() / relative)
        if type(value) is list:
            return [map_json(item) for item in value]
        if type(value) is dict:
            return {key: map_json(item) for key, item in value.items()}
        return value

    relocated_result = map_json(result)
    if type(result) is dict and type(relocated_result) is dict:
        original_identity = result.get("identity")
        relocated_identity = relocated_result.get("identity")
        original_requests = (
            original_identity.get("requests")
            if type(original_identity) is dict else None
        )
        relocated_requests = (
            relocated_identity.get("requests")
            if type(relocated_identity) is dict else None
        )
        physical_fields = (
            "log_device", "log_inode", "log_size", "log_mtime_ns",
            "log_ctime_ns", "log_nlink",
        )
        if (type(original_requests) is not dict
                or type(relocated_requests) is not dict
                or any(type(original_requests.get(key)) is not int
                       or original_requests[key] < 0 for key in physical_fields)
                or original_requests.get("log_nlink") != 1
                or type(relocated_requests.get("log_path")) is not str):
            raise ValueError("relocated request identity is invalid")
        observed = Path(relocated_requests["log_path"]).stat()
        if (not stat_module.S_ISREG(observed.st_mode) or observed.st_nlink != 1
                or original_requests.get("log_size") != observed.st_size):
            raise ValueError("relocated request identity is invalid")
        relocated_requests.update({
            "log_device": observed.st_dev,
            "log_inode": observed.st_ino,
            "log_size": observed.st_size,
            "log_mtime_ns": observed.st_mtime_ns,
            "log_ctime_ns": observed.st_ctime_ns,
            "log_nlink": observed.st_nlink,
        })
    return relocated_block, relocated_result


def _load_offline_session(
    root: Path, expected_clone: str, global_identities: set[tuple[int, int]],
    evaluate_candidate_adoption: Callable[..., object],
) -> tuple[object, list[int], list[_GraphBinding]]:
    root_fd, root_binding = _open_bound_directory(
        None, str(root), global_identities, exact_entries=_STAGE1_ROOT_NAMES,
    )
    descriptors = [root_fd]
    bindings: list[_GraphBinding] = [root_binding]
    try:
        evidence_fd, evidence_binding = _open_bound_directory(
            root_fd, "evidence", global_identities,
            exact_entries=_STAGE1_EVIDENCE_NAMES,
        )
        descriptors.append(evidence_fd)
        bindings.append(evidence_binding)
        total = [0]
        raw_by_path: dict[str, bytes] = {}
        parsed: dict[str, object] = {}
        records: list[dict[str, object]] = []
        for relative, kind, counted in _STAGE1_ARTIFACTS:
            directory = evidence_fd if relative.startswith("evidence/") else root_fd
            name = relative.rsplit("/", 1)[-1]
            raw, descriptor, stable = _read_regular_at(
                directory, name, global_identities, total,
            )
            descriptors.append(descriptor)
            bindings.append((directory, name, descriptor, stable, None))
            raw_by_path[relative] = raw
            record_count = None
            if kind == "jsonl":
                parsed[relative] = _parse_stage1_jsonl(raw)
                record_count = len(parsed[relative])
            elif kind == "json":
                parsed[relative] = _parse_stage1_json(raw)
            record = {
                "relative_path": relative, "kind": kind, "byte_size": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            if counted:
                record["record_count"] = record_count
            records.append(record)
        manifest_raw, manifest_fd, manifest_stable = _read_regular_at(
            root_fd, "manifest.json", global_identities, total,
        )
        descriptors.append(manifest_fd)
        bindings.append((root_fd, "manifest.json", manifest_fd, manifest_stable, None))
        manifest = _parse_stage1_json(manifest_raw)
        if (type(manifest) is not dict or set(manifest) != {
            "schema_version", "status", "session_seal_payload", "session_seal"
        } or manifest.get("schema_version") != 1 or manifest.get("status") != "sealed"):
            raise ValueError("Stage1 manifest schema is invalid")
        payload, seal = manifest["session_seal_payload"], manifest["session_seal"]
        if (type(payload) is not dict or set(payload) != {
            "schema_version", "session_id", "game_id", "artifact_root_basename",
            "transition_count", "event_count", "artifacts",
        } or type(payload.get("schema_version")) is not int
                or payload.get("schema_version") != 1
                or type(payload.get("session_id")) is not str
                or not payload.get("session_id")
                or type(payload.get("game_id")) is not str
                or payload.get("game_id") != expected_clone
                or type(payload.get("artifact_root_basename")) is not str
                or payload.get("artifact_root_basename") != root.name
                or type(payload.get("transition_count")) is not int
                or payload.get("transition_count") < 0
                or type(payload.get("event_count")) is not int
                or payload.get("event_count") < 0
                or payload.get("artifacts") != records
                or type(seal) is not dict
                or set(seal) != {"schema_version", "algorithm", "mac"}
                or seal.get("schema_version") != 1
                or seal.get("algorithm") != "hmac-sha256"
                or not _is_digest(seal.get("mac"))):
            raise ValueError("Stage1 manifest does not bind the graph")
        evidence_receipt = parsed["evidence/evidence.seal.json"]
        database = raw_by_path["evidence/evidence.sqlite3"]
        if (type(evidence_receipt) is not dict or set(evidence_receipt) != {
            "schema_version", "path", "size", "sha256", "wal"
        } or evidence_receipt != {
            "schema_version": 1, "path": "evidence.sqlite3", "size": len(database),
            "sha256": hashlib.sha256(database).hexdigest(), "wal": {"present": False},
        } or len(parsed["events.jsonl"]) != payload.get("event_count")):
            raise ValueError("Stage1 evidence receipt is invalid")
        seal_sha256 = hashlib.sha256(manifest_raw).hexdigest()
        verifier = _OfflineRegistryVerifier(
            raw_by_path["issued_receipt_registry.json"], seal_sha256,
        )
        report = evaluate_candidate_adoption(
            parsed["attempts.jsonl"], parsed["turns.jsonl"],
            parsed["issued_receipt_registry.json"], parsed["evidence_owners.json"],
            verifier,
        )
        if (not verifier._used
                or type(getattr(report, "session_id", None)) is not str
                or report.session_id != payload["session_id"]
                or type(getattr(report, "game_id", None)) is not str
                or report.game_id != payload["game_id"]
                or type(getattr(report, "session_seal_sha256", None)) is not str
                or report.session_seal_sha256 != seal_sha256):
            raise ValueError("candidate evaluator did not consume its verifier")
        return report, descriptors, bindings
    except BaseException:
        for descriptor in reversed(descriptors):
            try:
                os.close(descriptor)
            except OSError:
                pass
        raise


def verify_stage1_result_bundle(
    manifest_path: Path, result_path: Path, *,
    trusted_relocations: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Recompute and verify one signed Stage1 result using only path authorities."""
    descriptors: list[int] = []
    bindings: list[_GraphBinding] = []
    try:
        if trusted_relocations is None:
            relocations: dict[str, str] = {}
        elif type(trusted_relocations) is not dict:
            raise ValueError("trusted relocation authority is invalid")
        else:
            relocations = dict(trusted_relocations)
            normalized: set[str] = set()
            for old, new in relocations.items():
                if (type(old) is not str or type(new) is not str
                        or not old or not new
                        or not Path(old).is_absolute() or not Path(new).is_absolute()
                        or str(Path(old)) != old or str(Path(new)) != new
                        or old == new or new in normalized):
                    raise ValueError("trusted relocation authority is invalid")
                normalized.add(new)
        manifest_raw = _stable_file_identity(Path(manifest_path))[0]
        result_raw = _stable_file_identity(Path(result_path))[0]
        manifest_outer = _strict_json_external(manifest_raw)
        result = _strict_json_external(result_raw)
        if type(manifest_outer) is not dict or type(result) is not dict:
            raise ValueError("external artifact is not an object")
        block = block_expectation_from_dict(manifest_outer["contract"])
        if (manifest_outer.get("schema_version") != 2
                or manifest_outer.get("block_contract_schema_version") != 1
                or manifest_outer.get("block_contract_sha256")
                != canonical_block_contract_sha256(block)):
            raise ValueError("immutable manifest is invalid")
        original_block_root = block.block_root.absolute()
        if relocations:
            if len(relocations) != 1:
                raise ValueError("trusted relocation authority is invalid")
            old, new = next(iter(relocations.items()))
            if old != str(original_block_root):
                raise ValueError("trusted relocation must name the manifest block root")
            active_block_root = Path(new).absolute()
        else:
            active_block_root = original_block_root
        if Path(manifest_path).absolute() != active_block_root / "screen_manifest.json":
            raise ValueError("manifest path does not preserve the block-relative location")
        candidates = [
            arm for arm in block.arms
            if _under(Path(result_path), _mapped_path(arm.result_root, relocations))
        ]
        if len(candidates) != 1:
            raise ValueError("result path does not identify one manifest arm")
        arm = candidates[0]
        if (arm.runner_arm != "stage1" or result.get("schema_version") != 2
                or result.get("stage") != "done" or result.get("error") is not None
                or result.get("block_id") != block.block_id
                or result.get("block_contract_sha256") != canonical_block_contract_sha256(block)
                or result.get("run_id") != arm.run_id
                or result.get("experimental_arm") != arm.experimental_arm
                or result.get("runner_arm") != "stage1"
                or result.get("contract_sha256") != canonical_contract_sha256(arm)):
            raise ValueError("result identity is invalid")
        if relocations:
            validation_block, validation_result = _relocated_validation_view(
                block, original_block_root, active_block_root, result,
            )
            validation_arms = [
                item for item in validation_block.arms
                if item.experimental_arm == arm.experimental_arm
            ]
            if len(validation_arms) != 1:
                raise ValueError("relocated arm identity is invalid")
            validation_arm = validation_arms[0]
        else:
            validation_block, validation_arm, validation_result = block, arm, result
        if _stage1_final_structural_violations(
            validation_block,
            validation_arm,
            validation_result,
            Path(result_path),
            contract_block=block,
            contract_arm=arm,
        ):
            raise ValueError("full final result semantics are invalid")
        adoption = arm.config.get("stage1_adoption_v1")
        if type(adoption) is not dict or set(adoption) != {"attestation_public_contract"}:
            raise ValueError("manifest public contract is invalid")
        identity = result.get("identity")
        runtime = identity.get("runtime") if type(identity) is dict else None
        post_run = runtime.get("post_run") if type(runtime) is dict else None
        sessions = post_run.get("sessions") if type(post_run) is dict else None
        expected_clones = {clone_id for clone_id, _ in arm.clone_map}
        if type(sessions) is not list or len(sessions) != len(expected_clones):
            raise ValueError("runtime session locator set is invalid")
        locators: dict[str, Path] = {}
        for session in sessions:
            if type(session) is not dict:
                raise ValueError("runtime session locator is invalid")
            clone_id, raw_root = session.get("clone_id"), session.get("stage1_artifact_root")
            if (type(clone_id) is not str or clone_id in locators
                    or type(raw_root) is not str):
                raise ValueError("runtime session locator is invalid")
            root = _mapped_path(Path(raw_root), relocations)
            if not _under(root, _mapped_path(arm.arm_root, relocations)):
                raise ValueError("runtime session locator escapes the arm")
            locators[clone_id] = root
        if set(locators) != expected_clones or len(set(locators.values())) != len(locators):
            raise ValueError("runtime session clone/root bijection is invalid")
        reports = []
        identities: set[tuple[int, int]] = set()
        evaluate, aggregate, opened, observed_bindings = _load_verified_adoption(
            Path(result_path).parent, arm, identities,
        )
        descriptors.extend(opened)
        bindings.extend(observed_bindings)
        for clone_id in sorted(locators):
            report, opened, observed_bindings = _load_offline_session(
                locators[clone_id], clone_id, identities, evaluate,
            )
            reports.append(report)
            descriptors.extend(opened)
            bindings.extend(observed_bindings)
        projection = aggregate(reports)
        _exact_candidate_projection(projection)
        unsigned = {key: value for key, value in result.items()
                    if key != "authenticated_projection"}
        expected_payload = {
            "schema_version": 1, "domain": _STAGE1_DOMAIN,
            "block_id": block.block_id,
            "block_contract_sha256": canonical_block_contract_sha256(block),
            "run_id": arm.run_id, "experimental_arm": arm.experimental_arm,
            "runner_arm": arm.runner_arm,
            "arm_contract_sha256": canonical_contract_sha256(arm),
            "unsigned_result_sha256": hashlib.sha256(
                _canonical_signature_bytes(unsigned)
            ).hexdigest(),
            "projection": projection,
        }
        from offkaggle.qwen38_attestation import verify_signed_payload
        violations = verify_signed_payload(
            result.get("authenticated_projection"),
            adoption["attestation_public_contract"], expected_payload,
        )
        if violations:
            raise ValueError("signed projection is invalid")
        for binding in bindings:
            _revalidate_graph_binding(binding)
        return projection
    except BaseException:
        raise ValueError("Stage1 result bundle is invalid") from None
    finally:
        for descriptor in reversed(descriptors):
            try:
                os.close(descriptor)
            except OSError:
                pass


TEST_ONLY_REPLAY_AUTHORITY = object()
_PRODUCTION_REPLAY_AUTHORITY = object()


@dataclass(frozen=True)
class ReplayAuthority:
    """Inputs from trusted local runtime state used to re-derive replay authority."""

    environments_dir: Path
    environment_manifest_sha256: str
    toolkit_revision: str
    replay_code_path: Path
    arcengine_version: str
    replay_validator: Callable[..., Any] | None = None
    dependency_resolver: Callable[..., Mapping[str, Path]] | None = None
    test_authority: object | None = None

    def __post_init__(self) -> None:
        if (self.test_authority is not TEST_ONLY_REPLAY_AUTHORITY
                and self.test_authority is not _PRODUCTION_REPLAY_AUTHORITY):
            raise ValueError("replay authority requires a trusted factory or test authority")
        if self.test_authority is _PRODUCTION_REPLAY_AUTHORITY and (
            self.replay_validator is not None or self.dependency_resolver is not None
        ):
            raise ValueError("replay adapters require explicit test authority")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def expectation_to_dict(expectation: ArmExpectation | BlockExpectation) -> dict[str, Any]:
    return _jsonable(asdict(expectation))


def block_expectation_from_dict(payload: Mapping[str, Any]) -> BlockExpectation:
    """Deserialize an on-disk manifest without deriving values from results."""
    arms = tuple(
        ArmExpectation(
            experimental_arm=item["experimental_arm"], runner_arm=item["runner_arm"],
            block_id=item["block_id"], run_id=item["run_id"],
            source_ids=tuple(item["source_ids"]),
            environment_ids=tuple(item["environment_ids"]),
            clone_map=tuple(tuple(pair) for pair in item["clone_map"]),
            geometry=dict(item["geometry"]), model=item["model"],
            config=dict(item["config"]), mandatory_hashes=dict(item["mandatory_hashes"]),
            arm_root=Path(item["arm_root"]), result_root=Path(item["result_root"]),
            endpoint=item["endpoint"], endpoint_policy=item["endpoint_policy"],
            endpoint_fingerprint=dict(item["endpoint_fingerprint"]),
            run_start_utc=item["run_start_utc"], run_end_utc=item["run_end_utc"],
        )
        for item in payload["arms"]
    )
    block = BlockExpectation(
        block_id=payload["block_id"], purpose=payload["purpose"],
        created_utc=payload["created_utc"], block_root=Path(payload["block_root"]),
        arm_roots={name: Path(root) for name, root in payload["arm_roots"].items()},
        environment_ids=tuple(payload["environment_ids"]),
        arms=arms, allow_deadline_cancellation=payload.get("allow_deadline_cancellation", False),
        promotion_mode=payload.get("promotion_mode", False),
    )
    mismatched = [arm.experimental_arm for arm in block.arms if arm.block_id != block.block_id]
    if mismatched:
        raise ValueError(
            f"manifest arm block_id differs from block block_id for {sorted(mismatched)}")
    return block


def canonical_contract_sha256(expectation: ArmExpectation) -> str:
    """Hash canonical JSON from the external ArmExpectation, never a result."""
    payload = json.dumps(
        expectation_to_dict(expectation), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def block_contract_digest_payload(expectation: BlockExpectation) -> dict[str, Any]:
    """Return the explicit non-recursive payload for the immutable block digest."""
    return {
        "block_contract_schema_version": BLOCK_CONTRACT_SCHEMA_VERSION,
        "manifest_schema_version": 2,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "block_id": expectation.block_id,
        "purpose": expectation.purpose,
        "created_utc": expectation.created_utc,
        "block_root": str(expectation.block_root),
        "arm_roots": [
            [name, str(expectation.arm_roots[name])]
            for name in sorted(expectation.arm_roots)
        ],
        "environment_ids": list(expectation.environment_ids),
        "allow_deadline_cancellation": expectation.allow_deadline_cancellation,
        "promotion_mode": expectation.promotion_mode,
        "arms": [
            {
                "arm_contract_schema_version": 1,
                "arm_contract_sha256": canonical_contract_sha256(arm),
                "expectation": expectation_to_dict(arm),
            }
            for arm in expectation.arms
        ],
    }


def canonical_block_contract_sha256(expectation: BlockExpectation) -> str:
    payload = json.dumps(
        block_contract_digest_payload(expectation), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_digest(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _utc(value: Any, label: str, violations: list[str]) -> datetime | None:
    if not isinstance(value, str):
        violations.append(f"{label} must be an RFC3339 UTC string")
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        violations.append(f"{label} is not RFC3339: {value!r}")
        return None
    if parsed.tzinfo is None:
        violations.append(f"{label} lacks timezone: {value!r}")
        return None
    return parsed.astimezone(timezone.utc)


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
    except ValueError:
        return False
    return True


def _path_has_symlink(path: Path, root: Path) -> bool:
    """Inspect the lexical path from the declared root; resolution alone hides aliases."""
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError:
        return True
    current = root.absolute()
    if current.is_symlink():
        return True
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _quarantine_violations(block: BlockExpectation, arm: ArmExpectation, result_path: Path) -> list[str]:
    """Check only the bounded ancestry from result directory to block root."""
    violations: list[str] = []
    block_root = block.block_root.resolve(strict=False)
    arm_root = arm.arm_root.resolve(strict=False)
    result_root = arm.result_root.resolve(strict=False)
    if not _under(result_root, arm_root):
        return [f"{arm.experimental_arm}: result_root escapes arm_root"]
    if not _under(result_root, block_root):
        return [f"{arm.experimental_arm}: result_root escapes block_root"]
    current = result_path.parent.resolve(strict=False)
    if not _under(result_path, arm_root):
        return [f"{arm.experimental_arm}: result path escapes arm_root"]
    if not _under(current, block_root):
        return [f"{arm.experimental_arm}: result path escapes block_root"]
    while True:
        marker = current / "INVALID.md"
        if marker.is_file():
            violations.append(f"{arm.experimental_arm}: quarantined by {marker}")
        if current == block_root:
            break
        parent = current.parent
        if parent == current or not _under(parent, block_root):
            violations.append(f"{arm.experimental_arm}: cannot reach bounded block_root")
            break
        current = parent
    return violations


def _derived_rows_by_source(rows: list[Any]) -> dict[str, dict[str, Any]]:
    derived: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        source_id = row.get("source_id")
        if not isinstance(source_id, str):
            continue
        slot = derived.setdefault(source_id, {
            "levels": 0, "levels_total": 0, "n_clones": 0,
            "actions_total": 0, "clone_ids": [],
        })
        levels = row.get("levels_completed")
        total = row.get("levels_total")
        actions = row.get("actions_total")
        clone_id = row.get("clone_id")
        if _integer(levels):
            slot["levels"] = max(slot["levels"], levels)
        if _integer(total):
            slot["levels_total"] = max(slot["levels_total"], total)
        if _integer(actions):
            slot["actions_total"] += actions
        slot["n_clones"] += 1
        slot["clone_ids"].append(clone_id)
    return derived


def _validate_row(
    block: BlockExpectation, arm: ArmExpectation, row: Any, index: int
) -> list[str]:
    prefix = f"{arm.experimental_arm}: rows[{index}]"
    violations: list[str] = []
    if not isinstance(row, Mapping):
        return [f"{prefix} is not an object"]
    for field in ("clone_id", "source_id"):
        if not isinstance(row.get(field), str) or not row[field]:
            violations.append(f"{prefix}.{field} must be a nonempty string")
    score = row.get("score")
    if not _finite_number(score) or not 0 <= score <= 100:
        violations.append(f"{prefix}.score must be finite and in [0, 100]")
    wallclock = row.get("wallclock_s")
    if not _finite_number(wallclock) or wallclock < 0:
        violations.append(f"{prefix}.wallclock_s must be finite and nonnegative")
    levels = row.get("levels_completed")
    levels_total = row.get("levels_total")
    if not _integer(levels) or levels < 0:
        violations.append(f"{prefix}.levels_completed must be a nonnegative integer")
    if not _integer(levels_total) or levels_total < 0:
        violations.append(f"{prefix}.levels_total must be a nonnegative integer")
    if _integer(levels) and _integer(levels_total) and levels > levels_total:
        violations.append(f"{prefix}.levels_completed exceeds levels_total")
    apl = row.get("actions_per_level")
    if not isinstance(apl, list) or any(not _integer(value) or value < 0 for value in apl):
        violations.append(f"{prefix}.actions_per_level must contain nonnegative integers")
    elif _integer(levels_total) and len(apl) != levels_total:
        violations.append(f"{prefix}.actions_per_level length does not equal levels_total")
    actions_total = row.get("actions_total")
    action_count = row.get("action_count")
    if not _integer(actions_total) or actions_total < 0:
        violations.append(f"{prefix}.actions_total must be a nonnegative integer")
    if not _integer(action_count) or action_count < 0:
        violations.append(f"{prefix}.action_count must be a nonnegative integer")
    if isinstance(apl, list) and all(_integer(value) and value >= 0 for value in apl):
        if _integer(actions_total) and sum(apl) != actions_total:
            violations.append(f"{prefix}.actions_total does not equal actions_per_level sum")
    if _integer(actions_total) and _integer(action_count) and actions_total != action_count:
        violations.append(f"{prefix}.action_count does not equal actions_total")
    if row.get("apl_sum_matches_history") is not True:
        violations.append(f"{prefix}.apl_sum_matches_history is not literal True")
    state = row.get("state")
    if type(state) is str and state in {"crashed", "cancelled"}:
        if not (state == "cancelled" and block.purpose == "queue_stress"
                and block.allow_deadline_cancellation and not block.promotion_mode):
            violations.append(f"{prefix}.state {state!r} is not permitted")
    elif state != "completed":
        violations.append(f"{prefix}.state must be 'completed'")
    return violations


def _validate_effective_identity(
    arm: ArmExpectation, identity: Mapping[str, Any]
) -> list[str]:
    prefix = f"{arm.experimental_arm}: identity"
    violations: list[str] = []
    for section in (
        "config", "policy", "serving", "request_sample", "requests", "runtime", "code",
        "environment"
    ):
        if not isinstance(identity.get(section), Mapping):
            violations.append(f"{prefix}.{section} is missing")

    serving = identity.get("serving")
    if isinstance(serving, Mapping):
        expected_server_identity = arm.config.get("server_identity_v1")
        if "server_identity_v1" in arm.config:
            if not _valid_server_identity_v1(expected_server_identity):
                violations.append(f"{prefix}.manifest server identity is invalid")
            if type(serving) is not dict or set(serving) != {
                "endpoint", "configured", "realized",
            }:
                violations.append(f"{prefix}.serving schema is not exact")
            endpoint = serving.get("endpoint")
            if not _exact_contract_value(endpoint, dict(arm.endpoint_fingerprint)):
                violations.append(f"{prefix}.serving.endpoint does not match manifest")
            configured = serving.get("configured")
            if not _exact_contract_value(configured, {"model": arm.model}):
                violations.append(f"{prefix}.serving.configured does not match manifest")
            realized = serving.get("realized")
            if not _exact_contract_value(realized, expected_server_identity):
                violations.append(
                    f"{prefix}.serving.realized does not match manifest")
        else:
            if set(serving) != {"endpoint", "configured", "observed", "unknown"}:
                violations.append(f"{prefix}.serving schema is not exact")
            endpoint = serving.get("endpoint")
            if endpoint != dict(arm.endpoint_fingerprint):
                violations.append(f"{prefix}.serving.endpoint does not match manifest")
            configured = serving.get("configured")
            if not isinstance(configured, Mapping) or set(configured) != {"model"}:
                violations.append(f"{prefix}.serving.configured schema is not exact")
            elif configured.get("model") != arm.model:
                violations.append(f"{prefix}.serving.configured.model does not match manifest")
            observed = serving.get("observed")
            if not isinstance(observed, Mapping) or set(observed) != {
                "expected_model_present", "served_id_count", "served_ids_sha256"
            }:
                violations.append(f"{prefix}.serving.observed schema is not exact")
            else:
                if observed.get("expected_model_present") is not True:
                    violations.append(
                        f"{prefix}.serving.observed.expected_model_present is not literal True")
                if (not _integer(observed.get("served_id_count"))
                        or observed["served_id_count"] < 1):
                    violations.append(f"{prefix}.serving.observed.served_id_count is invalid")
                digest = observed.get("served_ids_sha256")
                if (not isinstance(digest, str) or len(digest) != 64
                        or any(char not in "0123456789abcdef" for char in digest)):
                    violations.append(f"{prefix}.serving.observed.served_ids_sha256 is invalid")
            unknown = serving.get("unknown")
            if not isinstance(unknown, Mapping) or set(unknown) != {"fields", "status"}:
                violations.append(f"{prefix}.serving.unknown schema is not exact")
            else:
                if unknown.get("fields") != list(REMOTE_UNKNOWN_FIELDS):
                    violations.append(f"{prefix}.serving.unknown.fields is not the mandatory set")
                if unknown.get("status") != "ineligible_unknown_remote_runtime":
                    violations.append(f"{prefix}.serving.unknown.status is invalid")
                violations.append(
                    f"{INELIGIBLE_PREFIX} {arm.experimental_arm}: mandatory remote identity is unknown")

    request = identity.get("request_sample")
    config = {key: value for key, value in arm.config.items() if key != "policy"}
    policy = identity.get("policy")
    expected_policy = arm.config.get("policy")
    if isinstance(policy, Mapping):
        if set(policy) != {"configured", "observed"}:
            violations.append(f"{prefix}.policy schema is not exact")
        configured = policy.get("configured")
        observed = policy.get("observed")
        if configured != expected_policy:
            violations.append(f"{prefix}.policy.configured does not match manifest")
        if not isinstance(observed, Mapping) or set(observed) != set(expected_policy or {}):
            violations.append(f"{prefix}.policy.observed schema is not exact")
        elif isinstance(expected_policy, Mapping):
            for name, expected in expected_policy.items():
                if observed.get(name) != expected:
                    violations.append(
                        f"{prefix}.policy.observed.{name} does not match configured policy")
    if isinstance(request, Mapping):
        if set(request) != {
            "request_schema_version", "endpoint", "authorization_present", "header_names", "payload",
            "image_schema_version", "images", "tokens"
        }:
            violations.append(f"{prefix}.request_sample schema is not exact")
        if not _exact_contract_value(
                request.get("request_schema_version"), arm.config.get("request_schema_version")):
            violations.append(f"{prefix}.request_sample.request_schema_version does not match")
        expected_request_endpoint = dict(arm.endpoint_fingerprint)
        expected_request_endpoint["path"] = (
            expected_request_endpoint["path"].rstrip("/") + "/chat/completions")
        if not _exact_contract_value(request.get("endpoint"), expected_request_endpoint):
            violations.append(f"{prefix}.request_sample.endpoint does not match manifest")
        if request.get("authorization_present") is not True:
            violations.append(f"{prefix}.request_sample.authorization_present is not literal True")
        payload = request.get("payload")
        if not isinstance(payload, Mapping):
            violations.append(f"{prefix}.request_sample.payload is missing")
        else:
            expected_payload_keys = {
                "raw_keys", "model", "stream", "temperature", "top_p", "top_k", "seed",
                "max_tokens", "thinking", "tool_choice", "message_schema_version",
                "message_roles", "message_content_kinds", "message_nested_schema",
                "message_nested_schema_sha256", "system_prompt_sha256",
                "tool_names", "tool_schema_sha256",
            }
            if config.get("request_schema_version") in {2, 3}:
                expected_payload_keys.update({
                    "reasoning_effort", "max_tokens_present", "enable_thinking",
                    "enable_thinking_source", "prompt_reply_reserve_tokens",
                    "omitted_sampling_controls",
                })
            if config.get("request_schema_version") == 3:
                expected_payload_keys.add("return_token_ids")
            if set(payload) != expected_payload_keys:
                violations.append(f"{prefix}.request_sample.payload schema is not exact")
            request_to_config = {
                "model": "model", "temperature": "temperature", "top_p": "top_p",
                "top_k": "top_k", "seed": "seed", "max_tokens": "max_output_tokens",
                "thinking": "thinking", "stream": "stream", "tool_choice": "tool_choice",
                "message_schema_version": "message_schema_version",
                "system_prompt_sha256": "system_prompt_sha256",
            }
            for request_key, config_key in request_to_config.items():
                if (config_key in config
                        and not _exact_contract_value(
                            payload.get(request_key), config[config_key])):
                    violations.append(
                        f"{prefix}.request_sample.payload.{request_key} does not match manifest")
            roles = payload.get("message_roles")
            if (not isinstance(roles, list) or len(roles) < 2 or roles[0] != "system"
                    or roles[1] != "user" or roles.count("system") != 1
                    or any(type(role) is not str or role not in {
                        "system", "user", "assistant", "tool"
                    } for role in roles)):
                violations.append(f"{prefix}.request_sample.payload.message_roles is invalid")
            raw_keys = payload.get("raw_keys")
            if not _exact_contract_value(raw_keys, arm.config.get("request_payload_keys")):
                violations.append(f"{prefix}.request_sample.payload.raw_keys does not match manifest")
            names = payload.get("tool_names")
            if not isinstance(names, list) or any(name != "python" for name in names):
                violations.append(f"{prefix}.request_sample.payload.tool_names is invalid")
            if not _exact_contract_value(
                    payload.get("tool_schema_sha256"), arm.config.get("tool_schema_sha256")):
                violations.append(
                    f"{prefix}.request_sample.payload.tool_schema_sha256 does not match manifest")
            sample_images = request.get("images")
            violations.extend(_message_schema_evidence_violations(
                payload, f"{prefix}.request_sample.payload",
                expected_image_count=(len(sample_images)
                                      if isinstance(sample_images, list) else None)))
            if (not isinstance(raw_keys, list)
                    or any(type(key) is not str for key in raw_keys)):
                violations.append(f"{prefix}.request_sample.payload.raw_keys is invalid")
            elif "stop" in raw_keys or arm.config.get("stop_tokens") != []:
                violations.append(f"{prefix}.request_sample.payload.stop contract is invalid")
            if config.get("request_schema_version") in {2, 3}:
                violations.extend(_request_controls_v2_violations(
                    payload, config, f"{prefix}.request_sample.payload"))
            if (config.get("request_schema_version") == 3
                    and payload.get("return_token_ids") is not True):
                violations.append(
                    f"{prefix}.request_sample.payload.return_token_ids is not literal True")
        if not _exact_contract_value(
                request.get("image_schema_version"), arm.config.get("image_schema_version")):
            violations.append(f"{prefix}.request_sample.image_schema_version does not match")
        images = request.get("images")
        if (not isinstance(images, list)
                or not _exact_contract_value(
                    len(images), arm.config.get("image_count"))):
            violations.append(f"{prefix}.request_sample.images has no encoded image evidence")
        else:
            for index, image in enumerate(images):
                if (not isinstance(image, Mapping) or set(image) != {"width", "height", "png_bytes"}
                        or any(not _integer(image.get(key)) or image[key] <= 0
                               for key in ("width", "height", "png_bytes"))):
                    violations.append(
                        f"{prefix}.request_sample.images[{index}] has invalid dimensions/accounting")
        tokens = request.get("tokens")
        if not isinstance(tokens, Mapping):
            violations.append(f"{prefix}.request_sample.tokens is missing")
        else:
            if set(tokens) != {"input", "visual", "output", "total", "visual_status"}:
                violations.append(f"{prefix}.request_sample.tokens schema is not exact")
            for key in ("input", "output", "total"):
                if not _integer(tokens.get(key)) or tokens[key] < 0:
                    violations.append(f"{prefix}.request_sample.tokens.{key} is invalid")
            visual = tokens.get("visual")
            if visual is not None and (not _integer(visual) or visual < 0):
                violations.append(f"{prefix}.request_sample.tokens.visual is invalid")
            visual_status = tokens.get("visual_status")
            if (type(visual_status) is not str or visual_status not in {
                    "reported", "unknown_not_reported_by_endpoint"}):
                violations.append(f"{prefix}.request_sample.tokens.visual_status is invalid")
        header_names = request.get("header_names")
        if header_names != ["Content-Type"]:
            violations.append(f"{prefix}.request_sample.header_names is not the exact allowlist")

    requests = identity.get("requests")
    if isinstance(requests, Mapping):
        expected_keys = {
            "count", "rolling_sha256", "log_path", "log_sha256", "log_device",
            "log_inode", "log_size", "log_mtime_ns", "log_ctime_ns", "log_nlink",
        }
        if set(requests) != expected_keys:
            violations.append(f"{prefix}.requests schema is not exact")
        count = requests.get("count")
        log_path_raw = requests.get("log_path")
        log_path = Path(log_path_raw) if isinstance(log_path_raw, str) else None
        if not _integer(count) or count < 1:
            violations.append(f"{prefix}.requests.count must be a positive integer")
        if (log_path is None or not _under(log_path, arm.arm_root)
                or _path_has_symlink(log_path, arm.arm_root)):
            violations.append(f"{prefix}.requests.log_path is unsafe or escapes arm root")
        log_digest = requests.get("log_sha256")
        rolling_digest = requests.get("rolling_sha256")
        if not _is_digest(log_digest) or not _is_digest(rolling_digest):
            violations.append(f"{prefix}.requests digest is invalid")
        raw_lines: list[bytes] = []
        if log_path is not None:
            try:
                raw, stable_identity = _stable_file_identity(log_path)
                raw_lines = raw.splitlines(keepends=True)
                actual_digest = hashlib.sha256(raw).hexdigest()
            except OSError:
                actual_digest = None
                stable_identity = None
            if actual_digest is None:
                violations.append(f"{prefix}.requests log is missing")
            elif actual_digest != log_digest or actual_digest != rolling_digest:
                violations.append(f"{prefix}.requests log digest differs")
            if stable_identity is not None:
                expected_identity = {
                    "device": requests.get("log_device"),
                    "inode": requests.get("log_inode"),
                    "size": requests.get("log_size"),
                    "mtime_ns": requests.get("log_mtime_ns"),
                    "ctime_ns": requests.get("log_ctime_ns"),
                    "nlink": requests.get("log_nlink"),
                }
                if any(stable_identity[key] != value for key, value in expected_identity.items()):
                    violations.append(f"{prefix}.requests log file identity differs")
        if _integer(count) and len(raw_lines) != count:
            violations.append(f"{prefix}.requests.count differs from request log")
        for index, raw_line in enumerate(raw_lines):
            try:
                record = strict_json_loads(raw_line)
            except (UnicodeDecodeError, ValueError):
                violations.append(f"{prefix}.requests[{index}] is not canonical JSON")
                continue
            if not isinstance(record, Mapping) or set(record) != {"request", "sequence"}:
                violations.append(f"{prefix}.requests[{index}] schema is not exact")
                continue
            canonical_line = (json.dumps(
                record, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                allow_nan=False,
            ) + "\n").encode("ascii")
            if canonical_line != raw_line:
                violations.append(f"{prefix}.requests[{index}] is not canonical JSONL")
            if not _exact_contract_value(record.get("sequence"), index):
                violations.append(f"{prefix}.requests[{index}].sequence is invalid")
            request_record = record.get("request")
            if not isinstance(request_record, Mapping):
                violations.append(f"{prefix}.requests[{index}].request is invalid")
                continue
            expected_record_keys = {
                "request_schema_version", "endpoint", "authorization_present", "header_names", "transport_header_names",
                "content_type_json", "authorization_bearer", "payload",
                "image_schema_version", "images", "request_timeout_s",
            }
            if set(request_record) != expected_record_keys:
                violations.append(f"{prefix}.requests[{index}].request schema is not exact")
            if not _exact_contract_value(
                    request_record.get("request_schema_version"),
                    arm.config.get("request_schema_version")):
                violations.append(f"{prefix}.requests[{index}].request_schema_version does not match")
            expected_endpoint = dict(arm.endpoint_fingerprint)
            expected_endpoint["path"] = expected_endpoint["path"].rstrip("/") + "/chat/completions"
            if not _exact_contract_value(request_record.get("endpoint"), expected_endpoint):
                violations.append(f"{prefix}.requests[{index}].endpoint does not match manifest")
            if request_record.get("authorization_present") is not True:
                violations.append(f"{prefix}.requests[{index}].authorization is missing")
            if request_record.get("header_names") != ["Content-Type"]:
                violations.append(f"{prefix}.requests[{index}].header_names is invalid")
            if request_record.get("transport_header_names") != ["authorization", "content-type"]:
                violations.append(f"{prefix}.requests[{index}].transport_header_names is invalid")
            if request_record.get("content_type_json") is not True:
                violations.append(f"{prefix}.requests[{index}].content_type_json is invalid")
            if request_record.get("authorization_bearer") is not True:
                violations.append(f"{prefix}.requests[{index}].authorization_bearer is invalid")
            if not _exact_contract_value(
                    request_record.get("request_timeout_s"),
                    arm.config.get("request_timeout_s")):
                violations.append(f"{prefix}.requests[{index}].request_timeout_s does not match")
            if not _exact_contract_value(
                    request_record.get("image_schema_version"),
                    arm.config.get("image_schema_version")):
                violations.append(f"{prefix}.requests[{index}].image_schema_version does not match")
            payload = request_record.get("payload")
            if not isinstance(payload, Mapping):
                violations.append(f"{prefix}.requests[{index}].payload is missing")
                continue
            expected_payload_keys = {
                "raw_keys", "model", "stream", "temperature", "top_p", "top_k", "seed",
                "max_tokens", "thinking", "tool_choice", "message_schema_version",
                "message_roles", "message_content_kinds", "message_nested_schema",
                "message_nested_schema_sha256", "system_prompt_sha256",
                "tool_names", "tool_schema_sha256",
            }
            if config.get("request_schema_version") in {2, 3}:
                expected_payload_keys.update({
                    "reasoning_effort", "max_tokens_present", "enable_thinking",
                    "enable_thinking_source", "prompt_reply_reserve_tokens",
                    "omitted_sampling_controls",
                })
            if config.get("request_schema_version") == 3:
                expected_payload_keys.add("return_token_ids")
            if set(payload) != expected_payload_keys:
                violations.append(f"{prefix}.requests[{index}].payload schema is not exact")
            for request_key, config_key in {
                "model": "model", "temperature": "temperature", "top_p": "top_p",
                "top_k": "top_k", "seed": "seed", "max_tokens": "max_output_tokens",
                "thinking": "thinking", "stream": "stream", "tool_choice": "tool_choice",
                "message_schema_version": "message_schema_version",
                "system_prompt_sha256": "system_prompt_sha256",
            }.items():
                if not _exact_contract_value(
                        payload.get(request_key), arm.config.get(config_key)):
                    violations.append(
                        f"{prefix}.requests[{index}].payload.{request_key} does not match")
            if payload.get("tool_names") != ["python"]:
                violations.append(f"{prefix}.requests[{index}].payload.tool_names is invalid")
            if not _exact_contract_value(
                    payload.get("tool_schema_sha256"), arm.config.get("tool_schema_sha256")):
                violations.append(
                    f"{prefix}.requests[{index}].payload.tool_schema_sha256 does not match")
            record_images = request_record.get("images")
            violations.extend(_message_schema_evidence_violations(
                payload, f"{prefix}.requests[{index}].payload",
                expected_image_count=(len(record_images)
                                      if isinstance(record_images, list) else None)))
            raw_keys = payload.get("raw_keys")
            if not _exact_contract_value(raw_keys, arm.config.get("request_payload_keys")):
                violations.append(f"{prefix}.requests[{index}].payload.raw_keys does not match")
            if (not isinstance(raw_keys, list)
                    or any(type(key) is not str for key in raw_keys)):
                violations.append(f"{prefix}.requests[{index}].payload.raw_keys is invalid")
            elif "stop" in raw_keys or arm.config.get("stop_tokens") != []:
                violations.append(f"{prefix}.requests[{index}].payload.stop contract is invalid")
            if config.get("request_schema_version") in {2, 3}:
                violations.extend(_request_controls_v2_violations(
                    payload, config, f"{prefix}.requests[{index}].payload"))
            if (config.get("request_schema_version") == 3
                    and payload.get("return_token_ids") is not True):
                violations.append(
                    f"{prefix}.requests[{index}].payload.return_token_ids is not literal True")
            roles = payload.get("message_roles")
            if (not isinstance(roles, list) or len(roles) < 2 or roles[0] != "system"
                    or roles[1] != "user" or roles.count("system") != 1
                    or any(type(role) is not str or role not in {
                        "system", "user", "assistant", "tool"
                    } for role in roles)):
                violations.append(f"{prefix}.requests[{index}].payload.message_roles is invalid")
            images = request_record.get("images")
            if (not isinstance(images, list)
                    or not _exact_contract_value(
                        len(images), arm.config.get("image_count"))):
                violations.append(f"{prefix}.requests[{index}].images has no evidence")
            elif any(
                not isinstance(image, Mapping) or set(image) != {"width", "height", "png_bytes"}
                or any(not _integer(image.get(key)) or image[key] <= 0
                       for key in ("width", "height", "png_bytes"))
                for image in images
            ):
                violations.append(f"{prefix}.requests[{index}].images is invalid")

    code = identity.get("code")
    if isinstance(code, Mapping):
        if set(code) != {"pre_setup", "post_construction", "post_run"} or any(
            code.get(phase) != dict(arm.mandatory_hashes)
            for phase in ("pre_setup", "post_construction", "post_run")
        ):
            violations.append(f"{prefix}.code does not match manifest mandatory_hashes")

    environment = identity.get("environment")
    if isinstance(environment, Mapping):
        expected_manifest = arm.mandatory_hashes.get("environment_manifest_sha256")
        if environment.get("manifest_sha256") != expected_manifest:
            violations.append(f"{prefix}.environment.manifest_sha256 does not match manifest")
        revision = environment.get("toolkit_revision")
        revision_digest = (
            hashlib.sha256(revision.encode("utf-8")).hexdigest()
            if isinstance(revision, str) else None
        )
        if revision_digest != arm.mandatory_hashes.get("toolkit_revision_sha256"):
            violations.append(f"{prefix}.environment.toolkit_revision does not match manifest")
        full_ids = environment.get("full_game_ids")
        if full_ids != list(arm.environment_ids):
            violations.append(f"{prefix}.environment.full_game_ids is not the exact ordered manifest sequence")

    runtime = identity.get("runtime")
    if isinstance(runtime, Mapping):
        for phase, required_paths in (
            ("post_construction", ("outer_solver_root", "wave_benchmark_root", "wave_solver_root")),
            ("post_run", ("wave_benchmark_root", "wave_solver_root")),
        ):
            snapshot = runtime.get(phase)
            if not isinstance(snapshot, Mapping):
                violations.append(f"{prefix}.runtime.{phase} is missing")
                continue
            for key in required_paths:
                raw_path = snapshot.get(key)
                if not isinstance(raw_path, str) or not _under(Path(raw_path), arm.arm_root):
                    violations.append(f"{prefix}.runtime.{phase}.{key} escapes arm root")
                else:
                    evidence_root = Path(raw_path)
                    if (not evidence_root.is_dir() or evidence_root.is_symlink()
                            or _path_has_symlink(evidence_root, arm.arm_root)):
                        violations.append(
                            f"{prefix}.runtime.{phase}.{key} is not a safe existing directory")
        post_run = runtime.get("post_run")
        sessions = post_run.get("sessions") if isinstance(post_run, Mapping) else None
        if not isinstance(sessions, list) or len(sessions) != arm.geometry.get("clones"):
            violations.append(f"{prefix}.runtime.post_run.sessions does not match clone count")
        else:
            nonces: list[str] = []
            for index, session in enumerate(sessions):
                if not isinstance(session, Mapping):
                    violations.append(f"{prefix}.runtime.post_run.sessions[{index}] is invalid")
                    continue
                for key in ("played_solver_root", "runtime_state_path", "transcript_path",
                            "viewer_path", "request_log_path", "nonce_path"):
                    raw_path = session.get(key)
                    if not isinstance(raw_path, str) or not _under(Path(raw_path), arm.arm_root):
                        violations.append(
                            f"{prefix}.runtime.post_run.sessions[{index}].{key} escapes arm root")
                        continue
                    evidence_path = Path(raw_path)
                    expected_kind = "directory" if key == "played_solver_root" else "file"
                    exists_as_expected = (
                        evidence_path.is_dir() if expected_kind == "directory"
                        else evidence_path.is_file()
                    )
                    if (not exists_as_expected or evidence_path.is_symlink()
                            or _path_has_symlink(evidence_path, arm.arm_root)):
                        violations.append(
                            f"{prefix}.runtime.post_run.sessions[{index}].{key} "
                            f"is not a safe existing {expected_kind}")
                    elif expected_kind == "file":
                        try:
                            _stable_file_identity(evidence_path)
                        except OSError:
                            violations.append(
                                f"{prefix}.runtime.post_run.sessions[{index}].{key} "
                                "cannot be reopened safely")
                nonce = session.get("nonce")
                nonce_path = session.get("nonce_path")
                if not isinstance(nonce, str) or not nonce:
                    violations.append(f"{prefix}.runtime.post_run.sessions[{index}].nonce is missing")
                else:
                    nonces.append(nonce)
                if session.get("nonce_reread") is not True:
                    violations.append(
                        f"{prefix}.runtime.post_run.sessions[{index}].nonce_reread is not true")
                try:
                    reread = _stable_file_identity(Path(nonce_path))[0].decode("ascii")
                except (OSError, TypeError, UnicodeDecodeError):
                    reread = None
                if reread != nonce:
                    violations.append(
                        f"{prefix}.runtime.post_run.sessions[{index}].nonce file differs")
            if len(nonces) != len(set(nonces)):
                violations.append(f"{prefix}.runtime.post_run.sessions has duplicate nonces")
    return violations


def validate_arm_result(
    block: BlockExpectation,
    arm: ArmExpectation,
    result: Any,
    result_path: Path,
    *,
    contract_block: BlockExpectation | None = None,
    contract_arm: ArmExpectation | None = None,
) -> list[str]:
    """Return every observed arm-contract violation without raising."""
    authority_block = contract_block or block
    authority_arm = contract_arm or arm
    violations = _quarantine_violations(block, arm, result_path)
    prefix = f"{arm.experimental_arm}:"
    if not isinstance(result, Mapping):
        return [*violations, f"{prefix} result is not an object"]
    required = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "block_id": authority_arm.block_id,
        "block_contract_sha256": canonical_block_contract_sha256(authority_block),
        "run_id": authority_arm.run_id,
        "experimental_arm": authority_arm.experimental_arm,
        "runner_arm": authority_arm.runner_arm,
        "contract_sha256": canonical_contract_sha256(authority_arm),
        "stage": "done",
        "error": None,
        "geometry": dict(arm.geometry),
    }
    for field, expected in required.items():
        if not _exact_contract_value(result.get(field), expected):
            violations.append(f"{prefix} {field} {result.get(field)!r} != {expected!r}")
    identity = result.get("identity")
    if not isinstance(identity, Mapping):
        violations.append(f"{prefix} identity is missing")
    else:
        if not _exact_contract_value(identity.get("model"), arm.model):
            violations.append(f"{prefix} identity.model does not match manifest")
        expected_config = {key: value for key, value in arm.config.items() if key != "policy"}
        if not _exact_contract_value(identity.get("config"), expected_config):
            violations.append(f"{prefix} identity.config does not match manifest")
        violations.extend(_validate_effective_identity(arm, identity))
    if result.get("hashes") != dict(arm.mandatory_hashes):
        violations.append(f"{prefix} hashes do not match manifest mandatory_hashes")
    created = _utc(block.created_utc, f"{prefix} manifest created_utc", violations)
    expected_start = _utc(arm.run_start_utc, f"{prefix} manifest run_start_utc", violations)
    expected_end = _utc(arm.run_end_utc, f"{prefix} manifest run_end_utc", violations)
    started = _utc(result.get("started_utc"), f"{prefix} started_utc", violations)
    ended = _utc(result.get("ended_utc"), f"{prefix} ended_utc", violations)
    if started is not None and ended is not None and ended < started:
        violations.append(f"{prefix} ended_utc precedes started_utc")
    started_monotonic = result.get("started_monotonic_s")
    ended_monotonic = result.get("ended_monotonic_s")
    if (not _finite_number(started_monotonic)
            or not _finite_number(ended_monotonic)
            or ended_monotonic < started_monotonic):
        violations.append(f"{prefix} monotonic start/end times are invalid")
    for label, observed in (("started_utc", started), ("ended_utc", ended)):
        if observed is not None and created is not None and observed < created:
            violations.append(f"{prefix} {label} precedes manifest created_utc")
        if observed is not None and expected_start is not None and observed < expected_start:
            violations.append(f"{prefix} {label} precedes declared run_start_utc")
        if observed is not None and expected_end is not None and observed > expected_end:
            violations.append(f"{prefix} {label} exceeds declared run_end_utc")
    rows = result.get("rows")
    if not isinstance(rows, list):
        violations.append(f"{prefix} rows must be a list")
        return violations
    expected_pairs = list(arm.clone_map)
    actual_pairs = [(row.get("clone_id"), row.get("source_id"))
                    for row in rows if isinstance(row, Mapping)]
    if actual_pairs != expected_pairs:
        violations.append(f"{prefix} rows do not exactly match manifest clone_map")
    clone_ids = [pair[0] for pair in actual_pairs]
    valid_clone_ids = all(type(clone_id) is str for clone_id in clone_ids)
    if valid_clone_ids and len(clone_ids) != len(set(clone_ids)):
        violations.append(f"{prefix} clone_id values are not unique")
    actual_sources = [pair[1] for pair in actual_pairs]
    valid_sources = all(type(source) is str for source in actual_sources)
    if (not valid_sources
            or Counter(actual_sources) != Counter(source for _, source in expected_pairs)):
        violations.append(f"{prefix} source_id multiplicities do not match clone_map")
    if tuple(actual_sources) != tuple(source for _, source in expected_pairs):
        violations.append(f"{prefix} source_id order does not match manifest clone_map")
    if valid_sources and set(actual_sources) != set(arm.source_ids):
        violations.append(f"{prefix} full source_id set does not match manifest")
    for index, row in enumerate(rows):
        violations.extend(_validate_row(block, arm, row, index))
    derived = _derived_rows_by_source(rows)
    if result.get("rows_by_source") != derived:
        violations.append(f"{prefix} rows_by_source is not independently derived from rows")
    adoption = result.get("adoption")
    expected_actions = sum(row.get("actions_total", 0) for row in rows if isinstance(row, Mapping)
                           and _integer(row.get("actions_total")))
    if not isinstance(adoption, Mapping) or adoption.get("actions_total") != expected_actions:
        violations.append(f"{prefix} adoption.actions_total does not equal row action totals")
    return violations


def _stage1_final_structural_violations(
    block: BlockExpectation,
    arm: ArmExpectation,
    result: Any,
    result_path: Path,
    *,
    contract_block: BlockExpectation,
    contract_arm: ArmExpectation,
) -> list[str]:
    """Keep promotion ineligibility distinct from Stage1 bundle invalidity."""
    return [
        violation for violation in validate_arm_result(
            block,
            arm,
            result,
            result_path,
            contract_block=contract_block,
            contract_arm=contract_arm,
        )
        if not violation.startswith(INELIGIBLE_PREFIX)
    ]


def _same_root(left: Path, right: Path) -> bool:
    try:
        if left.samefile(right):
            return True
    except FileNotFoundError:
        pass
    try:
        left_stat, right_stat = left.stat(), right.stat()
        return (left_stat.st_dev, left_stat.st_ino) == (right_stat.st_dev, right_stat.st_ino)
    except FileNotFoundError:
        return left.resolve(strict=False) == right.resolve(strict=False)


def _arm_evidence_paths(
    arm: ArmExpectation, result: Any, result_path: Path,
) -> list[tuple[str, Path]]:
    paths: list[tuple[str, Path]] = [
        ("arm_root", arm.arm_root), ("result_root", arm.result_root),
        ("result", result_path),
    ]
    if not isinstance(result, Mapping):
        return paths
    identity = result.get("identity")
    if not isinstance(identity, Mapping):
        return paths
    runtime = identity.get("runtime")
    if isinstance(runtime, Mapping):
        for phase in ("post_construction", "post_run"):
            snapshot = runtime.get(phase)
            if not isinstance(snapshot, Mapping):
                continue
            for key in ("outer_solver_root", "wave_benchmark_root", "wave_solver_root"):
                raw = snapshot.get(key)
                if isinstance(raw, str):
                    paths.append((f"runtime.{phase}.{key}", Path(raw)))
        post_run = runtime.get("post_run")
        sessions = post_run.get("sessions") if isinstance(post_run, Mapping) else None
        if isinstance(sessions, list):
            for index, session in enumerate(sessions):
                if not isinstance(session, Mapping):
                    continue
                for key in (
                    "played_solver_root", "runtime_state_path", "transcript_path",
                    "viewer_path", "request_log_path", "nonce_path",
                ):
                    raw = session.get(key)
                    if isinstance(raw, str):
                        paths.append((f"session[{index}].{key}", Path(raw)))
    requests = identity.get("requests")
    if isinstance(requests, Mapping) and isinstance(requests.get("log_path"), str):
        paths.append(("requests.log_path", Path(requests["log_path"])))
    return paths


def _cross_arm_artifact_violations(
    block: BlockExpectation, results: Mapping[str, Any], result_paths: Mapping[str, Path],
) -> list[str]:
    violations: list[str] = []
    owners_by_path: dict[Path, tuple[str, str]] = {}
    owners_by_inode: dict[tuple[int, int], tuple[str, str, Path]] = {}
    structural_roles = {
        "arm_root", "result_root",
        "runtime.post_construction.outer_solver_root",
        "runtime.post_construction.wave_benchmark_root",
        "runtime.post_construction.wave_solver_root",
        "runtime.post_run.outer_solver_root",
        "runtime.post_run.wave_benchmark_root",
        "runtime.post_run.wave_solver_root",
    }
    for arm in block.arms:
        arm_name = arm.experimental_arm
        path = result_paths.get(arm_name, arm.result_root / "result.json")
        for role, candidate in _arm_evidence_paths(arm, results.get(arm_name), path):
            if not _under(candidate, arm.arm_root):
                violations.append(f"{arm_name}: artifact {role} escapes exact arm root")
                continue
            if _path_has_symlink(candidate, arm.arm_root):
                violations.append(f"{arm_name}: artifact {role} uses a symlink")
            if role in structural_roles or role.endswith(".played_solver_root"):
                continue
            resolved = candidate.resolve(strict=False)
            prior = owners_by_path.get(resolved)
            if prior is not None:
                violations.append(
                    f"{prior[0]}/{arm_name}: artifact alias {prior[1]}/{role} shares {resolved}")
            else:
                owners_by_path.setdefault(resolved, (arm_name, role))
            try:
                stat = candidate.lstat()
            except OSError:
                continue
            if not stat_module.S_ISREG(stat.st_mode) or stat.st_nlink != 1:
                violations.append(f"{arm_name}: artifact {role} is not a unique regular file")
            inode = (stat.st_dev, stat.st_ino)
            prior_inode = owners_by_inode.get(inode)
            if prior_inode is not None:
                violations.append(
                    f"{prior_inode[0]}/{arm_name}: artifact inode/hard link alias "
                    f"{prior_inode[1]}/{role}")
            else:
                owners_by_inode.setdefault(inode, (arm_name, role, resolved))
    return violations


def validate_block_results(
    block: BlockExpectation,
    results: Mapping[str, Any],
    result_paths: Mapping[str, Path],
) -> list[str]:
    """Validate every arm and cross-arm isolation before calculating metrics."""
    violations: list[str] = []
    if block.purpose not in {"quality", "queue_stress"}:
        violations.append(f"block purpose {block.purpose!r} is invalid")
    violations.extend(_promotion_purpose_violations(block))
    arm_names = [arm.experimental_arm for arm in block.arms]
    expected_names = set(arm_names)
    if not arm_names:
        violations.append("block must contain at least one arm")
    if len(expected_names) != len(block.arms):
        violations.append("block has duplicate experimental arm names")
    if set(block.arm_roots) != expected_names:
        violations.append("block arm_roots set does not exactly match arms")
    if set(results) != expected_names:
        violations.append("result key set does not exactly match arms")
    if set(result_paths) != expected_names:
        violations.append("result path set does not exactly match arms")
    if len({arm.run_id for arm in block.arms}) != len(block.arms):
        violations.append("block has duplicate run IDs")
    block_root = block.block_root.resolve(strict=False)
    roots: list[tuple[ArmExpectation, Path]] = []
    canonical_endpoints: list[tuple[tuple[str, str], ...]] = []
    for arm in block.arms:
        if arm.block_id != block.block_id:
            violations.append(
                f"{arm.experimental_arm}: arm block_id {arm.block_id!r} != "
                f"block block_id {block.block_id!r}")
        if arm.environment_ids != block.environment_ids:
            violations.append(
                f"{arm.experimental_arm}: ordered environment_ids differ from block manifest")
        try:
            expected_endpoint = canonical_endpoint_fingerprint(arm.endpoint)
        except ValueError:
            violations.append(f"{arm.experimental_arm}: manifest endpoint is unsafe or invalid")
        else:
            canonical_endpoints.append(tuple(sorted(expected_endpoint.items())))
            if dict(arm.endpoint_fingerprint) != expected_endpoint:
                violations.append(
                    f"{arm.experimental_arm}: endpoint_fingerprint differs from manifest endpoint")
        declared_root = block.arm_roots.get(arm.experimental_arm)
        if declared_root != arm.arm_root:
            violations.append(f"{arm.experimental_arm}: block arm_roots disagrees with arm_root")
        if not _under(arm.arm_root, block_root) or not _under(arm.result_root, block_root):
            violations.append(f"{arm.experimental_arm}: arm/result root escapes block root")
        if not _under(arm.result_root, arm.arm_root):
            violations.append(f"{arm.experimental_arm}: result_root escapes arm_root")
        roots.append((arm, arm.arm_root))
        path = result_paths.get(arm.experimental_arm)
        if path is None:
            violations.append(f"{arm.experimental_arm}: explicit result path is missing")
            continue
        if not _under(path, arm.result_root):
            violations.append(f"{arm.experimental_arm}: result path escapes result_root")
        if arm.experimental_arm not in results:
            violations.append(f"{arm.experimental_arm}: result is missing")
            continue
        violations.extend(validate_arm_result(block, arm, results[arm.experimental_arm], path))
    for index, (left_arm, left_root) in enumerate(roots):
        for right_arm, right_root in roots[index + 1:]:
            if _same_root(left_root, right_root):
                violations.append(
                    f"{left_arm.experimental_arm}/{right_arm.experimental_arm}: shared root or alias")
                continue
            left_resolved = left_root.resolve(strict=False)
            right_resolved = right_root.resolve(strict=False)
            try:
                right_resolved.relative_to(left_resolved)
            except ValueError:
                pass
            else:
                violations.append(
                    f"{left_arm.experimental_arm}/{right_arm.experimental_arm}: nested arm roots")
            try:
                left_resolved.relative_to(right_resolved)
            except ValueError:
                pass
            else:
                violations.append(
                    f"{left_arm.experimental_arm}/{right_arm.experimental_arm}: nested arm roots")
    violations.extend(_cross_arm_artifact_violations(block, results, result_paths))
    if block.purpose == "quality":
        if any(arm.endpoint_policy != "unique" for arm in block.arms):
            violations.append("quality block requires endpoint_policy='unique'")
        if len(canonical_endpoints) != len(set(canonical_endpoints)):
            violations.append("quality block has shared endpoint")
        intervals: list[tuple[str, datetime, datetime]] = []
        for arm in block.arms:
            local: list[str] = []
            start = _utc(arm.run_start_utc, f"{arm.experimental_arm}: run_start_utc", local)
            end = _utc(arm.run_end_utc, f"{arm.experimental_arm}: run_end_utc", local)
            violations.extend(local)
            if start is not None and end is not None:
                intervals.append((arm.experimental_arm, start, end))
        for index, (left_name, left_start, left_end) in enumerate(intervals):
            for right_name, right_start, right_end in intervals[index + 1:]:
                if max(left_start, right_start) < min(left_end, right_end):
                    violations.append(f"{left_name}/{right_name}: quality run intervals overlap")
    elif any(arm.endpoint_policy not in {"unique", "shared_allowed"} for arm in block.arms):
        violations.append("queue_stress block has invalid endpoint policy")
    return violations


def validate_block_quarantine(
    block: BlockExpectation, result_paths: Mapping[str, Path]
) -> list[str]:
    """Bounded, metadata-only quarantine check used before opening result JSON."""
    violations: list[str] = []
    for arm in block.arms:
        path = result_paths.get(arm.experimental_arm)
        if path is None:
            violations.append(f"{arm.experimental_arm}: explicit result path is missing")
            continue
        violations.extend(_quarantine_violations(block, arm, path))
    return violations


def validate_manifest_contract(
    block: BlockExpectation, manifest_path: Path,
) -> list[str]:
    """Re-open the external manifest and bind the caller's block to its exact bytes."""
    expected_path = block.block_root / "screen_manifest.json"
    if manifest_path.resolve(strict=False) != expected_path.resolve(strict=False):
        return ["manifest path is not the declared block manifest"]
    if manifest_path.is_symlink() or _path_has_symlink(manifest_path, block.block_root):
        return ["manifest path uses a symlink"]
    try:
        payload = json.loads(_stable_file_identity(manifest_path)[0])
        loaded = block_expectation_from_dict(payload["contract"])
    except (
        KeyError, OSError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError,
    ) as exc:
        return [f"manifest cannot be revalidated:{type(exc).__name__}"]
    expected_digest = canonical_block_contract_sha256(loaded)
    violations: list[str] = []
    violations.extend(_promotion_purpose_violations(loaded))
    if payload.get("schema_version") != 2:
        violations.append("manifest schema version is invalid")
    if payload.get("block_contract_schema_version") != BLOCK_CONTRACT_SCHEMA_VERSION:
        violations.append("manifest block contract schema version is invalid")
    if payload.get("block_contract_sha256") != expected_digest:
        violations.append("manifest block contract digest differs from payload")
    if expectation_to_dict(loaded) != expectation_to_dict(block):
        violations.append("manifest block contract differs from supplied expectation")
    if canonical_block_contract_sha256(block) != expected_digest:
        violations.append("supplied block contract digest differs from manifest")
    return violations


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        json.dump(payload, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def create_running_state(block: BlockExpectation, state_path: Path) -> None:
    atomic_write_json(state_path, {"block_id": block.block_id, "status": RUNNING_STATUS})


def _arm_summary_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    rows = list(result.get("rows") or [])
    scores = [float(row.get("score") or 0.0) for row in rows]
    levels = [int(row.get("levels_completed") or 0) for row in rows]
    actions = [int(row.get("actions_total") or 0) for row in rows]
    generated = [
        int((row.get("analyzer_tokens") or {}).get("generated") or 0) for row in rows
    ]
    return {
        "mean_score": sum(scores) / len(scores) if scores else 0.0,
        "completed_levels": sum(levels),
        "nonzero_games": sum(score > 0 for score in scores),
        "games_l1": sum(depth >= 1 for depth in levels),
        "games_l2": sum(depth >= 2 for depth in levels),
        "actions_total": sum(actions),
        "generated_tokens": sum(generated),
        "llm_turns": int((result.get("adoption") or {}).get("llm_turns") or 0),
    }


def _per_game_summary(result: Mapping[str, Any]) -> dict[str, dict[str, float | int]]:
    return {
        str(row.get("source_id", row.get("source_game"))): {
            "score": float(row.get("score") or 0.0),
            "levels": int(row.get("levels_completed") or 0),
        }
        for row in result.get("rows") or []
    }


def complete_summary_projection(
    block: BlockExpectation,
    results: Mapping[str, Mapping[str, Any]],
    replay_sidecar_sha256: Mapping[str, str],
) -> dict[str, Any]:
    """Pure complete-status projection shared by the writer and consumer."""
    purpose_violations = _promotion_purpose_violations(block)
    if purpose_violations:
        raise ValueError(purpose_violations[0])
    names = {arm.experimental_arm for arm in block.arms}
    if (not names or len(names) != len(block.arms) or set(block.arm_roots) != names
            or set(results) != names):
        raise ValueError("complete summary requires a nonempty exact arm set")
    replay_digests = dict(sorted(replay_sidecar_sha256.items()))
    if block.promotion_mode and set(replay_digests) != names:
        raise ValueError("promotion summary requires exact replay digests")
    if replay_digests and set(replay_digests) != names:
        raise ValueError("complete summary replay digest set is not exact")
    metrics = {
        name: _arm_summary_metrics(results[name]) for name in sorted(names)
    }
    per_game = {name: _per_game_summary(results[name]) for name in sorted(names)}
    paired: dict[str, dict[str, Any]] = {}
    control = per_game.get("control", {})
    if control:
        for name in sorted(names - {"control"}):
            candidate = per_game[name]
            common = sorted(set(control) & set(candidate))
            score_deltas = [
                float(candidate[game]["score"]) - float(control[game]["score"])
                for game in common
            ]
            level_deltas = [
                int(candidate[game]["levels"]) - int(control[game]["levels"])
                for game in common
            ]
            paired[name] = {
                "n_games": len(common),
                "mean_score_delta": (
                    sum(score_deltas) / len(score_deltas) if score_deltas else 0.0),
                "completed_levels_delta": sum(level_deltas),
                "games_better_score": sum(delta > 0 for delta in score_deltas),
                "games_worse_score": sum(delta < 0 for delta in score_deltas),
            }
    return {
        "block_id": block.block_id,
        "block_contract_sha256": canonical_block_contract_sha256(block),
        "status": COMPLETE_VALID_STATUS,
        "promotion_ready": False,
        "replay_status": "complete" if block.promotion_mode else "not_run",
        "replay_sidecar_sha256": replay_digests,
        "remaining_global_gates": list(REMAINING_GLOBAL_GATES),
        "screen_type": SCREEN_TYPE,
        "arms": metrics,
        "per_game": per_game,
        "paired_vs_control": paired,
    }


def _stable_file_identity(path: Path) -> tuple[bytes, dict[str, Any]]:
    path = Path(path).absolute()
    current = path
    while current != current.parent:
        info = current.lstat()
        if stat_module.S_ISLNK(info.st_mode):
            raise OSError(f"evidence path has a symlink component: {current}")
        current = current.parent
    lexical = path.lstat()
    if not stat_module.S_ISREG(lexical.st_mode) or lexical.st_nlink != 1:
        raise OSError(f"evidence path is not a unique regular file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        before = os.fstat(descriptor)
        if (not stat_module.S_ISREG(before.st_mode) or before.st_nlink != 1
                or (lexical.st_dev, lexical.st_ino) != (before.st_dev, before.st_ino)):
            raise OSError(f"evidence path changed before read: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    identity_fields = (
        "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_nlink",
    )
    if (any(getattr(before, field) != getattr(after, field) for field in identity_fields)
            or any(getattr(after, field) != getattr(current, field)
                   for field in identity_fields)
            or not stat_module.S_ISREG(current.st_mode) or current.st_nlink != 1):
        raise OSError(f"evidence path changed during read: {path}")
    raw = b"".join(chunks)
    if len(raw) != after.st_size:
        raise OSError(f"evidence size changed during read: {path}")
    return raw, {
        "path": str(path.resolve(strict=True)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "device": after.st_dev,
        "inode": after.st_ino,
        "size": after.st_size,
        "mtime_ns": after.st_mtime_ns,
        "ctime_ns": after.st_ctime_ns,
        "nlink": after.st_nlink,
    }


def _file_identity(path: Path) -> dict[str, Any]:
    return _stable_file_identity(path)[1]


def _production_replay_functions() -> tuple[
    Callable[..., Any], Callable[..., Any], Callable[..., Any],
]:
    try:
        from replay_attestation import (  # type: ignore[import-not-found]
            authoritative_replay_dependency_paths,
            replay_facts_from_dict,
            revalidate_replay_sidecar_bound,
        )
    except ModuleNotFoundError:
        from offkaggle.replay_attestation import (
            authoritative_replay_dependency_paths,
            replay_facts_from_dict,
            revalidate_replay_sidecar_bound,
        )
    return (
        authoritative_replay_dependency_paths,
        revalidate_replay_sidecar_bound,
        replay_facts_from_dict,
    )


def production_replay_authority() -> ReplayAuthority:
    """Derive production replay roots and versions from the verified local checkout."""
    try:
        from run_wave import (  # type: ignore[import-not-found]
            REPO, _git_common_dir, environment_manifest_sha256,
            identity_code_paths, resolve_environment_files, toolkit_revision,
        )
    except ModuleNotFoundError:
        from offkaggle.run_wave import (
            REPO, _git_common_dir, environment_manifest_sha256,
            identity_code_paths, resolve_environment_files, toolkit_revision,
        )
    import arcengine

    environment_root = resolve_environment_files(REPO, _git_common_dir(REPO))
    paths = identity_code_paths(REPO / "offkaggle/run_wave.py")
    return ReplayAuthority(
        environments_dir=environment_root,
        environment_manifest_sha256=environment_manifest_sha256(environment_root),
        toolkit_revision=toolkit_revision(),
        replay_code_path=paths["replay_code"],
        arcengine_version=str(getattr(arcengine, "__version__", "unknown")),
        test_authority=_PRODUCTION_REPLAY_AUTHORITY,
    )


def _authoritative_replay_dependencies(
    block: BlockExpectation,
    result_paths: Mapping[str, Path],
    authority: ReplayAuthority,
) -> dict[str, Path]:
    resolver = authority.dependency_resolver or _production_replay_functions()[0]
    benchmark_paths = {
        arm.experimental_arm: (
            result_paths[arm.experimental_arm].parent
            / "taaf_harness_artifacts/benchmark.json"
        )
        for arm in block.arms
    }
    resolved = resolver(
        benchmark_paths=benchmark_paths,
        clone_maps={arm.experimental_arm: arm.clone_map for arm in block.arms},
        environments_dir=authority.environments_dir,
        replay_code_path=authority.replay_code_path,
    )
    if not isinstance(resolved, Mapping):
        raise ValueError("replay dependency resolver did not return a mapping")
    paths = {str(role): Path(path) for role, path in resolved.items()}
    source_ids = {source for arm in block.arms for _, source in arm.clone_map}
    required_roles = {
        *(f"benchmark:{arm.experimental_arm}" for arm in block.arms),
        *(f"environment:{source}:source" for source in source_ids),
        *(f"environment:{source}:metadata" for source in source_ids),
        "toolkit_scorecard", "replay_code", "replay_attestor",
    }
    arcengine_roles = {role for role in paths if role.startswith("arcengine:")}
    if (not arcengine_roles or set(paths) != required_roles | arcengine_roles
            or any(not role.removeprefix("arcengine:") for role in arcengine_roles)):
        raise ValueError("replay dependency role set is not exact")
    for name, benchmark in benchmark_paths.items():
        if paths[f"benchmark:{name}"].absolute() != benchmark.absolute():
            raise ValueError("replay benchmark dependency path was substituted")
    return dict(sorted(paths.items()))


def _declared_replay_fact_violations(
    block: BlockExpectation,
    *,
    result_paths: Mapping[str, Path],
    replay_paths: Mapping[str, Path],
) -> list[str]:
    """Bind production provenance roles to exact sidecar identities before hashing."""
    decode_fact = _production_replay_functions()[2]
    violations: list[str] = []
    for arm in block.arms:
        name = arm.experimental_arm
        try:
            sidecar = json.loads(_stable_file_identity(replay_paths[name])[0])
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            violations.append(f"{name}: replay sidecar cannot be decoded:{type(exc).__name__}")
            continue
        if (not isinstance(sidecar, Mapping)
                or set(sidecar) != {"schema_version", "facts"}
                or sidecar.get("schema_version") != 1
                or not isinstance(sidecar.get("facts"), list)):
            violations.append(f"{name}: replay sidecar fact schema is not exact")
            continue
        observed: list[tuple[str, str, str]] = []
        expected_result_sha256 = _file_identity(result_paths[name])["sha256"]
        for index, raw in enumerate(sidecar["facts"]):
            try:
                fact = decode_fact(raw)
            except (TypeError, ValueError) as exc:
                violations.append(f"{name}: facts[{index}] is invalid:{exc}")
                continue
            observed.append((fact.experimental_arm, fact.clone_id, fact.source_id))
            if fact.result_sha256 != expected_result_sha256:
                violations.append(f"{name}: facts[{index}] result digest differs")
        expected = [
            (name, clone_id, source_id) for clone_id, source_id in arm.clone_map
        ]
        if Counter(observed) != Counter(expected) or len(observed) != len(expected):
            violations.append(f"{name}: replay sidecar identities are not exact")
    return violations


def _promotion_replay_revalidation_violations(
    block: BlockExpectation,
    *,
    results: Mapping[str, Mapping[str, Any]],
    result_paths: Mapping[str, Path],
    replay_paths: Mapping[str, Path],
    authority: ReplayAuthority,
) -> list[str]:
    validator = authority.replay_validator or _production_replay_functions()[1]
    violations: list[str] = []
    for arm in block.arms:
        name = arm.experimental_arm
        result_identity = _file_identity(result_paths[name])
        replay_identity = _file_identity(replay_paths[name])
        validation = validator(
            replay_path=replay_paths[name],
            result_path=result_paths[name],
            benchmark_path=(result_paths[name].parent /
                            "taaf_harness_artifacts/benchmark.json"),
            arm_root=arm.arm_root,
            block_id=arm.block_id,
            run_id=arm.run_id,
            experimental_arm=name,
            clone_map=arm.clone_map,
            environments_dir=authority.environments_dir,
            environment_seed=int(arm.config["seed"]),
            environment_manifest_sha256=authority.environment_manifest_sha256,
            toolkit_revision=authority.toolkit_revision,
            replay_code_path=authority.replay_code_path,
            arcengine_version=authority.arcengine_version,
        )
        observed = tuple(getattr(validation, "violations", ("invalid adapter result",)))
        violations.extend(f"{name}: {item}" for item in observed)
        if getattr(validation, "result_payload", None) != results[name]:
            violations.append(f"{name}: replay result payload differs")
        if getattr(validation, "result_sha256", None) != result_identity["sha256"]:
            violations.append(f"{name}: replay result digest differs")
        if getattr(validation, "sidecar_sha256", None) != replay_identity["sha256"]:
            violations.append(f"{name}: replay sidecar digest differs")
    return violations


def build_summary_provenance(
    block: BlockExpectation,
    *,
    manifest_path: Path,
    result_paths: Mapping[str, Path],
    replay_paths: Mapping[str, Path] | None,
    dependency_paths: Mapping[str, Path] | None = None,
    replay_authority: ReplayAuthority | None = None,
    results: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind the exact re-openable evidence graph consumed after summarization."""
    purpose_violations = _promotion_purpose_violations(block)
    if purpose_violations:
        raise ValueError(purpose_violations[0])
    expected_names = {arm.experimental_arm for arm in block.arms}
    if not expected_names or len(expected_names) != len(block.arms):
        raise ValueError("expected arm set must be nonempty and unique")
    if set(block.arm_roots) != expected_names or set(results) != expected_names:
        raise ValueError("arm roots and result keys must exactly match expected arms")
    if set(result_paths) != expected_names:
        raise ValueError("result path set is not exact")
    if replay_paths is not None and set(replay_paths) != expected_names:
        raise ValueError("replay path set is not exact")
    if block.promotion_mode:
        if replay_paths is None:
            raise ValueError("promotion replay authority is required")
        if dependency_paths is not None:
            raise ValueError("promotion replay dependencies cannot be caller supplied")
        replay_authority = replay_authority or production_replay_authority()
        if replay_authority.test_authority is _PRODUCTION_REPLAY_AUTHORITY:
            fact_violations = _declared_replay_fact_violations(
                block, result_paths=result_paths, replay_paths=replay_paths)
            if fact_violations:
                raise ValueError("; ".join(fact_violations))
        dependency_paths = _authoritative_replay_dependencies(
            block, result_paths, replay_authority)
    elif replay_authority is not None:
        raise ValueError("replay authority is only valid for promotion mode")
    if manifest_path.resolve(strict=False) != (block.block_root / "screen_manifest.json").resolve(
        strict=False
    ):
        raise ValueError("manifest path is not the declared block manifest")
    if _path_has_symlink(manifest_path, block.block_root):
        raise ValueError("manifest path uses a symlink")
    if validate_manifest_contract(block, manifest_path):
        raise ValueError("manifest no longer matches supplied block")
    arm_results: dict[str, dict[str, Any]] = {}
    for name in sorted(expected_names):
        raw_result, identity = _stable_file_identity(result_paths[name])
        try:
            decoded = json.loads(raw_result)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("result file is not valid JSON") from exc
        if decoded != results.get(name):
            raise ValueError("result file differs from validated result payload")
        arm_results[name] = identity
    replay_sidecars = ({
        name: _file_identity(replay_paths[name]) for name in sorted(expected_names)
    } if replay_paths is not None else {})
    replay_dependencies = {
        role: _file_identity(path)
        for role, path in sorted((dependency_paths or {}).items())
    }
    artifacts: dict[str, list[dict[str, Any]]] = {}
    for arm in block.arms:
        entries: list[dict[str, Any]] = []
        for role, path in _arm_evidence_paths(
            arm, results.get(arm.experimental_arm), result_paths[arm.experimental_arm]
        ):
            if role in {"arm_root", "result_root", "result"} or not path.is_file():
                continue
            identity = _file_identity(path)
            entries.append({"role": role, **identity})
        artifacts[arm.experimental_arm] = sorted(
            entries, key=lambda item: (item["role"], item["path"])
        )
    path_owners: dict[str, str] = {}
    inode_owners: dict[tuple[int, int], str] = {}
    all_evidence: list[tuple[str, dict[str, Any]]] = [("manifest", _file_identity(manifest_path))]
    for arm_name in sorted(expected_names):
        owned = [arm_results[arm_name], *artifacts[arm_name]]
        if arm_name in replay_sidecars:
            owned.append(replay_sidecars[arm_name])
        for item in owned:
            all_evidence.append((arm_name, item))
    all_evidence.extend((f"dependency:{role}", item) for role, item in replay_dependencies.items())
    for owner, item in all_evidence:
        prior_path = path_owners.get(item["path"])
        if prior_path is not None:
            raise ValueError("global provenance path alias")
        path_owners[item["path"]] = owner
        inode = (item["device"], item["inode"])
        prior_inode = inode_owners.get(inode)
        if prior_inode is not None:
            raise ValueError("global provenance inode alias")
        inode_owners[inode] = owner
    return {
        "schema_version": SUMMARY_PROVENANCE_SCHEMA_VERSION,
        "block_contract_sha256": canonical_block_contract_sha256(block),
        "manifest": _file_identity(manifest_path),
        "arm_results": arm_results,
        "replay_sidecars": replay_sidecars,
        "replay_dependencies": replay_dependencies,
        "artifacts": dict(sorted(artifacts.items())),
        "quarantine": "clear_at_summary",
    }


def write_complete_valid_summary(
    state_path: Path, block_id: str, summary: Mapping[str, Any]
) -> None:
    payload = dict(summary)
    payload.update({
        "block_id": block_id,
        "status": COMPLETE_VALID_STATUS,
        "promotion_ready": False,
    })
    atomic_write_json(state_path, payload)


def is_consumable_summary(
    state_path: Path,
    block_id: str,
    *,
    manifest_path: Path | None = None,
    result_paths: Mapping[str, Path] | None = None,
    replay_paths: Mapping[str, Path] | None = None,
    dependency_paths: Mapping[str, Path] | None = None,
    replay_authority: ReplayAuthority | None = None,
) -> bool:
    if manifest_path is None or result_paths is None:
        return False
    try:
        summary = json.loads(_stable_file_identity(state_path)[0])
    except (FileNotFoundError, json.JSONDecodeError, OSError, UnicodeDecodeError):
        return False
    if (not isinstance(summary, Mapping) or summary.get("block_id") != block_id
            or summary.get("status") != COMPLETE_VALID_STATUS
            or summary.get("promotion_ready") is not False
            or not isinstance(summary.get("provenance"), Mapping)):
        return False
    try:
        manifest = json.loads(_stable_file_identity(manifest_path)[0])
        block = block_expectation_from_dict(manifest["contract"])
        if block.block_id != block_id:
            return False
        if manifest.get("schema_version") != 2:
            return False
        digest = canonical_block_contract_sha256(block)
        if manifest.get("block_contract_schema_version") != BLOCK_CONTRACT_SCHEMA_VERSION:
            return False
        if manifest.get("block_contract_sha256") != digest:
            return False
        names = {arm.experimental_arm for arm in block.arms}
        if (not names or len(names) != len(block.arms) or set(block.arm_roots) != names
                or set(result_paths) != names):
            return False
        results: dict[str, Any] = {}
        for name in names:
            results[name] = json.loads(_stable_file_identity(result_paths[name])[0])
        if validate_block_quarantine(block, result_paths):
            return False
        if validate_block_results(block, results, result_paths):
            return False
        recorded_replays = summary["provenance"].get("replay_sidecars")
        if not isinstance(recorded_replays, Mapping):
            return False
        if bool(recorded_replays) != (replay_paths is not None):
            return False
        recorded_dependencies = summary["provenance"].get("replay_dependencies")
        if not isinstance(recorded_dependencies, Mapping):
            return False
        if block.promotion_mode:
            if dependency_paths is not None or replay_paths is None or not recorded_dependencies:
                return False
            replay_authority = replay_authority or production_replay_authority()
            if _promotion_replay_revalidation_violations(
                block, results=results, result_paths=result_paths,
                replay_paths=replay_paths, authority=replay_authority,
            ):
                return False
        elif (replay_authority is not None
              or bool(recorded_dependencies) != bool(dependency_paths)):
            return False
        current = build_summary_provenance(
            block,
            manifest_path=manifest_path,
            result_paths=result_paths,
            replay_paths=replay_paths,
            dependency_paths=dependency_paths,
            replay_authority=replay_authority,
            results=results,
        )
    except (
        ArithmeticError, ImportError, KeyError, OSError, RuntimeError,
        TypeError, ValueError, json.JSONDecodeError,
    ):
        return False
    replay_digests = {
        name: identity["sha256"]
        for name, identity in current["replay_sidecars"].items()
    }
    try:
        expected = complete_summary_projection(block, results, replay_digests)
    except (TypeError, ValueError):
        return False
    expected["provenance"] = current
    return dict(summary) == expected
