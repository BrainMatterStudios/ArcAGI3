"""Opt-in Qwen3.8 Stage 1 adapter for the pinned ARC harness.

Importing this module is inert.  :func:`install` mutates harness seams only
when explicitly enabled, so the scored control arm never observes the patch.
"""

from __future__ import annotations

import base64
import copy
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import struct
import threading
import unicodedata
from typing import Any, Final

from submission._qwen38_stage1.evidence_store import (
    EvidenceStore,
    MAX_INITIAL_PAYLOAD_BYTES,
    MAX_RESPONSE_BYTES,
)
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

_EVIDENCE_QUERY_SENTINEL = "__QWEN38_STAGE1_EVIDENCE_QUERY_V1__"
_EVIDENCE_QUERY_NAMES = frozenset(
    {
        "frame",
        "transition",
        "repeated_states",
        "prior_actions",
        "changes",
        "ineffective_loops",
        "contradictions",
    }
)
_EVIDENCE_REQUEST_KEYS = frozenset(
    {
        "schema_version",
        "request_id",
        "nonce",
        "evidence_snapshot_revision",
        "query",
        "params",
    }
)
_EVIDENCE_RESPONSE_KEYS = frozenset(
    {
        "schema_version",
        "request_id",
        "nonce",
        "ok",
        "evidence_snapshot_revision",
        "data",
        "error",
        "receipt_id",
    }
)
_MAX_EVIDENCE_REQUEST_BYTES = 16 * 1024
_MAX_EVIDENCE_REQUESTS = 32
_MAX_COMPAT_HISTORY = 8
_MAX_COMPAT_ASCII = 4 * 1024
_MAX_QUERY_TREE_DEPTH = 8
_MAX_QUERY_TREE_NODES = 2_048
_MAX_RESULT_TREE_NODES = 131_072
MAX_SEALED_GRAPH_BYTES: Final = 512 * 1024 * 1024
_SESSION_SEAL_DOMAIN: Final = b"arcagi3.qwen38.stage1-session-seal.v1\x00"
_REGISTRY_VERIFIER_GUARD: Final = object()
_ROOT_ENTRIES: Final = frozenset(
    {
        "attempts.jsonl",
        "turns.jsonl",
        "issued_receipt_registry.json",
        "evidence_owners.json",
        "events.jsonl",
        "evidence",
        "manifest.json",
    }
)
_EVIDENCE_ENTRIES: Final = frozenset({"evidence.sqlite3", "evidence.seal.json"})
_SESSION_ARTIFACTS: Final = (
    ("attempts.jsonl", "jsonl", True),
    ("turns.jsonl", "jsonl", True),
    ("issued_receipt_registry.json", "json", False),
    ("evidence_owners.json", "json", False),
    ("events.jsonl", "jsonl", True),
    ("evidence/evidence.sqlite3", "sqlite3", False),
    ("evidence/evidence.seal.json", "json", False),
)


class ProjectionNotReady(RuntimeError):
    """No projection was consumed because at least one session is still open."""


class ProjectionUnavailable(RuntimeError):
    """A ready projection attempt failed and consumed all live authorities."""


class LiveHmacAuthority:
    """One-session, domain-restricted HMAC authority with mutable owned state."""

    __slots__ = (
        "_secret",
        "_state",
        "_seal_verified",
        "_registry_verified",
    )

    ISSUING = "ISSUING"
    SEALED = "SEALED"
    DESTROYED = "DESTROYED"

    def __init__(self, secret: bytes | bytearray) -> None:
        if type(secret) not in {bytes, bytearray} or len(secret) != 32:
            raise ValueError("HMAC authority requires exactly 32 bytes")
        object.__setattr__(self, "_secret", bytearray(secret))
        object.__setattr__(self, "_state", self.ISSUING)
        object.__setattr__(self, "_seal_verified", False)
        object.__setattr__(self, "_registry_verified", False)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("HMAC authority state is host-owned")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("HMAC authority state is host-owned")

    @classmethod
    def generate(cls) -> "LiveHmacAuthority":
        return cls(secrets.token_bytes(32))

    @property
    def state(self) -> str:
        return self._state

    def __repr__(self) -> str:
        return f"<LiveHmacAuthority state={self._state}>"

    def __copy__(self) -> object:
        raise TypeError("HMAC authority cannot be copied")

    def __deepcopy__(self, memo: object) -> object:
        raise TypeError("HMAC authority cannot be copied")

    def __reduce_ex__(self, protocol: int) -> object:
        raise TypeError("HMAC authority cannot be serialized")

    def _mac(self, domain: bytes, payload: bytes) -> str:
        secret = self._secret
        if type(secret) is not bytearray or self._state == self.DESTROYED:
            raise RuntimeError("HMAC authority is unavailable")
        return hmac.new(secret, domain + payload, hashlib.sha256).hexdigest()

    def issue_registry_mac(self, body: object) -> str:
        if self._state != self.ISSUING:
            raise RuntimeError("registry issuance is unavailable")
        return self._mac(b"arcagi3.qwen38.stage1-registry.v1\x00", _json_bytes(body))

    def seal_session(self, payload: object) -> dict[str, object]:
        if self._state != self.ISSUING:
            raise RuntimeError("session sealing is unavailable")
        mac = self._mac(_SESSION_SEAL_DOMAIN, _json_bytes(payload))
        object.__setattr__(self, "_state", self.SEALED)
        return {"schema_version": 1, "algorithm": "hmac-sha256", "mac": mac}

    def verify_session_seal(self, payload: object, seal: object) -> bool:
        if self._state != self.SEALED or self._seal_verified:
            raise RuntimeError("session-seal verification is unavailable")
        object.__setattr__(self, "_seal_verified", True)
        if (
            type(seal) is not dict
            or set(seal) != {"schema_version", "algorithm", "mac"}
            or seal.get("schema_version") != 1
            or seal.get("algorithm") != "hmac-sha256"
            or type(seal.get("mac")) is not str
            or re.fullmatch(r"[0-9a-f]{64}", seal["mac"]) is None
        ):
            return False
        expected = self._mac(_SESSION_SEAL_DOMAIN, _json_bytes(payload))
        return hmac.compare_digest(expected, seal["mac"])

    def verify_registry(
        self, registry: object, session_seal_sha256: object
    ) -> str | None:
        if self._state != self.SEALED or not self._seal_verified or self._registry_verified:
            raise RuntimeError("registry verification is unavailable")
        object.__setattr__(self, "_registry_verified", True)
        if (
            type(session_seal_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", session_seal_sha256) is None
            or type(registry) is not dict
            or set(registry)
            != {
                "schema_version",
                "authority",
                "authority_version",
                "query_receipts",
                "action_outcomes",
                "engine_events",
                "registry_mac",
            }
            or type(registry.get("registry_mac")) is not str
            or re.fullmatch(r"[0-9a-f]{64}", registry["registry_mac"]) is None
        ):
            return None
        body = {key: value for key, value in registry.items() if key != "registry_mac"}
        try:
            expected = self._mac(
                b"arcagi3.qwen38.stage1-registry.v1\x00", _json_bytes(body)
            )
        except Exception:
            return None
        return (
            session_seal_sha256
            if hmac.compare_digest(expected, registry["registry_mac"])
            else None
        )

    def destroy(self) -> None:
        secret = self._secret
        if type(secret) is bytearray:
            secret[:] = b"\x00" * len(secret)
        object.__setattr__(self, "_secret", None)
        object.__setattr__(self, "_state", self.DESTROYED)


class _RegistryVerifier:
    """Evaluator-facing capability exposing only one registry verification."""

    __slots__ = ("_expected_registry_sha256", "_session_seal_sha256", "_used")

    def __init__(
        self,
        expected_registry_sha256: str,
        session_seal_sha256: str,
        guard: object,
    ) -> None:
        if (
            guard is not _REGISTRY_VERIFIER_GUARD
            or type(expected_registry_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", expected_registry_sha256) is None
            or type(session_seal_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", session_seal_sha256) is None
        ):
            raise TypeError("registry verifier is host-constructed")
        object.__setattr__(self, "_expected_registry_sha256", expected_registry_sha256)
        object.__setattr__(self, "_session_seal_sha256", session_seal_sha256)
        object.__setattr__(self, "_used", False)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("registry verifier state is host-owned")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("registry verifier state is host-owned")

    def verify_registry(self, registry: object) -> str | None:
        if self._used:
            raise RuntimeError("registry verification is unavailable")
        object.__setattr__(self, "_used", True)
        try:
            _require_exact_json(registry)
            digest = hashlib.sha256(_json_bytes(registry)).hexdigest()
        except Exception:
            return None
        return (
            self._session_seal_sha256
            if hmac.compare_digest(digest, self._expected_registry_sha256)
            else None
        )

    def __repr__(self) -> str:
        return "<one-use Stage1 registry verifier>"

    def __copy__(self) -> object:
        raise TypeError("registry verifier cannot be copied")

    def __deepcopy__(self, memo: object) -> object:
        raise TypeError("registry verifier cannot be copied")

    def __reduce_ex__(self, protocol: int) -> object:
        raise TypeError("registry verifier cannot be serialized")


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


def tool_schema(base_tools: object) -> list[dict[str, Any]]:
    """Return the exact Stage 1 model-visible schema without installing it."""

    return _python_tools(base_tools)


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
    matches = list(_TOOL_BLOCK_RE.finditer(content))
    for match in matches:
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
    lowered = content.lower()
    if (
        lowered.count("<tool_call") != len(matches)
        or lowered.count("</tool_call>") != len(matches)
    ):
        errors.append("malformed tool-call markup")
    matched_parameters = sum(len(_PARAMETER_RE.findall(str(match.group(2) or ""))) for match in matches)
    if lowered.count("<parameter=") != matched_parameters:
        errors.append("malformed tool-call parameter markup")
    return calls, errors


def _message_text(value: object) -> str:
    if type(value) is str:
        return value
    if type(value) is list:
        return "\n".join(
            str(item.get("text", ""))
            for item in value
            if type(item) is dict and item.get("type") == "text"
        )
    return ""


class _ActiveUserMessage(dict[str, Any]):
    """Private turn marker retained by deepcopy but absent from JSON payloads."""

    def __init__(self, payload: dict[str, Any], turn_token: str) -> None:
        super().__init__(payload)
        self.turn_token = turn_token


_PNG_DATA_PREFIX = "data:image/png;base64,"
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")


def _canonical_image_part(part: object) -> dict[str, Any]:
    if type(part) is not dict or set(part) != {"type", "image_url"}:
        raise ValueError("image parts must use the exact pinned image_url schema")
    if part.get("type") != "image_url" or type(part.get("image_url")) is not dict:
        raise ValueError("image parts must use the exact pinned image_url schema")
    image_url = part["image_url"]
    if set(image_url) != {"url"} or type(image_url.get("url")) is not str:
        raise ValueError("image_url must contain exactly one string URL")
    url = image_url["url"]
    if not url.startswith(_PNG_DATA_PREFIX):
        raise ValueError("image_url must use the exact pinned PNG data URL prefix")
    encoded = url[len(_PNG_DATA_PREFIX):]
    if _BASE64_RE.fullmatch(encoded) is None:
        raise ValueError("image_url must contain canonical base64")
    try:
        decoded = base64.b64decode(encoded, validate=True)
        if len(decoded) < 24 or decoded[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError("image payload lacks the pinned PNG header")
        struct.unpack(">II", decoded[16:24])
        canonical = base64.b64encode(decoded).decode("ascii")
        if canonical != encoded:
            raise ValueError("noncanonical base64 image payload")
    except Exception as exc:
        raise ValueError("image_url contains malformed base64 image data") from exc
    return {"type": "image_url", "image_url": {"url": image_url["url"]}}


def _canonical_tool_call(value: object) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {"id", "type", "function"}:
        raise ValueError("assistant tool calls must use the exact pinned schema")
    function = value.get("function")
    if (
        type(value.get("id")) is not str
        or not value.get("id")
        or value.get("type") != "function"
        or type(function) is not dict
        or set(function) != {"name", "arguments"}
        or function.get("name") != "python"
        or type(function.get("arguments")) is not str
    ):
        raise ValueError("assistant tool calls must use the exact pinned schema")
    return {
        "id": value["id"],
        "type": "function",
        "function": {
            "name": function["name"],
            "arguments": function["arguments"],
        },
    }


def _canonical_message(
    message: object, *, strip_images: bool
) -> tuple[dict[str, Any], int]:
    if not isinstance(message, dict):
        raise ValueError("every message must be a dictionary")
    role = message.get("role")
    if role == "system":
        if (
            type(message) is not dict
            or set(message) != {"role", "content"}
            or type(message.get("content")) is not str
        ):
            raise ValueError("system messages must use the exact pinned schema")
        return {"role": "system", "content": message["content"]}, 0
    if role == "user":
        if set(message) != {"role", "content"}:
            raise ValueError("user messages must use the exact pinned schema")
        content = message.get("content")
        if type(content) is str:
            return {"role": "user", "content": content}, 0
        if type(content) is not list or len(content) != 2:
            raise ValueError("multipart user content must contain exactly two parts")
        text_part, raw_image = content
        if (
            type(text_part) is not dict
            or set(text_part) != {"type", "text"}
            or text_part.get("type") != "text"
            or type(text_part.get("text")) is not str
        ):
            raise ValueError("multipart user content must begin with exact text")
        image = _canonical_image_part(raw_image)
        if strip_images:
            return {"role": "user", "content": text_part["text"]}, 1
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": text_part["text"]},
                image,
            ],
        }, 1
    if role == "assistant":
        allowed = {"role", "content", "reasoning", "tool_calls"}
        if type(message) is not dict or not set(message) <= allowed or set(message) == {"role"}:
            raise ValueError("assistant messages must use the exact pinned schema")
        result: dict[str, Any] = {"role": "assistant"}
        if "reasoning" in message:
            if type(message["reasoning"]) is not str:
                raise ValueError("assistant reasoning must be exact text")
            result["reasoning"] = message["reasoning"]
        if "content" in message:
            if message["content"] is not None and type(message["content"]) is not str:
                raise ValueError("assistant content must be text or null")
            result["content"] = message["content"]
        if "tool_calls" in message:
            if type(message["tool_calls"]) is not list or not message["tool_calls"]:
                raise ValueError("assistant tool_calls must be a nonempty exact list")
            result["tool_calls"] = [
                _canonical_tool_call(call) for call in message["tool_calls"]
            ]
            call_ids = [call["id"] for call in result["tool_calls"]]
            if len(set(call_ids)) != len(call_ids):
                raise ValueError("assistant tool call IDs must be unique")
        return result, 0
    if role == "tool":
        if (
            type(message) is not dict
            or set(message) != {"role", "tool_call_id", "content"}
            or type(message.get("tool_call_id")) is not str
            or not message.get("tool_call_id")
            or type(message.get("content")) is not str
        ):
            raise ValueError("tool messages must use the exact pinned schema")
        return {
            "role": "tool",
            "tool_call_id": message["tool_call_id"],
            "content": message["content"],
        }, 0
    raise ValueError("message role is not part of the pinned schema")


def _validate_message_sequence(messages: list[dict[str, Any]]) -> None:
    """Mirror the Stage0 role-transition and assistant/tool pairing contract."""

    if len(messages) < 2:
        raise ValueError("the pinned message sequence requires system and user")
    state = "expect_system"
    pending_tool_ids: list[str] = []
    legal_roles = {
        "expect_system": {"system"},
        "expect_initial_user": {"user"},
        "await_assistant": {"assistant"},
        "completed_assistant": {"user"},
        "pending_tools": {"tool"},
        "completed_tools": {"assistant", "user"},
    }
    for index, message in enumerate(messages):
        role = message["role"]
        if role not in legal_roles[state]:
            raise ValueError("message role transition violates the pinned contract")
        if role == "system":
            if index != 0 or not message["content"]:
                raise ValueError("the pinned system message must be first and nonempty")
            state = "expect_initial_user"
        elif role == "user":
            state = "await_assistant"
        elif role == "assistant":
            pending_tool_ids = [call["id"] for call in message.get("tool_calls", [])]
            state = "pending_tools" if pending_tool_ids else "completed_assistant"
        else:
            if not pending_tool_ids or message["tool_call_id"] != pending_tool_ids[0]:
                raise ValueError("tool result does not match the pending assistant call")
            pending_tool_ids.pop(0)
            state = "pending_tools" if pending_tool_ids else "completed_tools"
    if pending_tool_ids:
        raise ValueError("assistant tool calls require ordered tool results")


def _canonical_outbound_messages(
    messages: object,
    *,
    active_turn_token: str,
    expected_images: int,
) -> list[dict[str, Any]]:
    if type(messages) is not list:
        raise ValueError("messages must be an exact list")
    if type(active_turn_token) is not str or not active_turn_token:
        raise ValueError("active user marker is unavailable")
    if type(expected_images) is not int or expected_images not in {0, 1}:
        raise ValueError("expected image count must be exactly zero or one")
    active_indexes = [
        index
        for index, message in enumerate(messages)
        if isinstance(message, _ActiveUserMessage)
        and getattr(message, "turn_token", None) == active_turn_token
    ]
    if len(active_indexes) != 1:
        raise ValueError("exactly one marked current user message is required")
    active_index = active_indexes[0]
    outbound: list[dict[str, Any]] = []
    active_image_count = 0
    for index, message in enumerate(messages):
        canonical, images = _canonical_message(
            message,
            strip_images=index < active_index,
        )
        outbound.append(canonical)
        if index == active_index:
            active_image_count = images
        elif index > active_index and images:
            raise ValueError("non-active current-turn messages cannot contain images")
    if active_image_count != expected_images:
        raise ValueError(
            "Stage 1 outbound request image count mismatch: "
            f"expected {expected_images} images; found {active_image_count}"
        )
    _validate_message_sequence(outbound)
    return outbound


def _canonical_persistent_history(messages: object) -> list[dict[str, Any]]:
    if type(messages) is not list:
        raise ValueError("messages must be an exact list")
    return [
        _canonical_message(message, strip_images=True)[0] for message in messages
    ]


def prepare_tool_calls(
    message: object, *, update_already_seen: bool = False
) -> PreparedToolCalls:
    """Strictly normalize one raw native or markup response before dispatch."""

    if type(message) is not dict:
        return PreparedToolCalls((), "none", True, ("response message is not an object",))
    native = message.get("tool_calls", [])
    markup_calls: list[dict[str, Any]] = []
    markup_errors: list[str] = []
    markup_update_mentions = 0
    for channel in ("reasoning", "reasoning_content", "content"):
        text = _message_text(message.get(channel, ""))
        markup_update_mentions += len(
            re.findall(
                r"<parameter\s*=\s*state_update\s*>", text, flags=re.IGNORECASE
            )
        )
        channel_calls, channel_errors = _markup_calls(text)
        markup_calls.extend(channel_calls)
        markup_errors.extend(f"{channel}: {error}" for error in channel_errors)

    native_errors: list[str] = []
    if type(native) is not list:
        native_errors.append("native tool_calls must be an exact list")
        native_calls: list[object] = []
    else:
        native_calls = native
    if native_calls and markup_calls:
        markup_errors.append("native and markup calls coexist")
    if native_calls:
        source = "native"
        raw_calls = native_calls
    elif markup_calls:
        source = "markup"
        raw_calls = markup_calls
    elif native_errors or markup_errors:
        source = "native" if native_errors else "markup"
        raw_calls = [{
            "id": "stage1-malformed-response",
            "type": "function",
            "function": {"name": "python", "arguments": '{"code":""}'},
        }]
    else:
        return PreparedToolCalls((), "none", False)

    normalized: list[dict[str, Any]] = []
    errors = [*native_errors, *markup_errors]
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
        elif name.strip() != "python":
            errors.append(f"call {index} has unknown tool: {name.strip()}")
        counted_update = False
        try:
            raw_arguments = function.get("arguments", "{}")
            update_mentioned = (
                "state_update" in raw_arguments
                if type(raw_arguments) is dict
                else bool(re.search(r'"state_update"\s*:', raw_arguments))
                if type(raw_arguments) is str
                else False
            )
            arguments = _strict_json_object(raw_arguments)
            if name.strip() == "python":
                if set(arguments) - {"code", "state_update"} or "code" not in arguments:
                    raise ValueError("python arguments have missing or unknown keys")
                if type(arguments["code"]) is not str or not arguments["code"].rstrip():
                    raise ValueError("python code must be a non-empty exact string")
                try:
                    compile(arguments["code"].rstrip(), "<python_tool>", "exec")
                except SyntaxError as error:
                    raise ValueError(f"invalid Python: {error}") from error
                if "state_update" in arguments:
                    update_count += 1
                    counted_update = True
                    if type(arguments["state_update"]) is not dict:
                        raise ValueError("state_update must be an exact object")
        except Exception as error:
            if str(name).strip() == "python" and update_mentioned and not counted_update:
                update_count += 1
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
    if source == "markup" and markup_update_mentions > update_count:
        update_count = markup_update_mentions
    elif source == "native" and markup_update_mentions:
        update_count += markup_update_mentions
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
    attempt_path: Path | None = None
    turn_path: Path | None = None
    registry_path: Path | None = None
    owners_path: Path | None = None
    evidence: EvidenceStore | None = None
    recovery_key: bytearray | None = field(default=None, repr=False)
    authority: LiveHmacAuthority | None = field(default=None, repr=False)
    root_descriptor: int | None = field(default=None, repr=False)
    root_identity: tuple[int, int] | None = field(default=None, repr=False)
    batch_capability: object | None = field(default=None, repr=False)
    game_id: str = "game-unbound"
    next_turn_id: int = 0
    current_turn: dict[str, Any] | None = field(default=None, repr=False)
    pending_terminal_turn: dict[str, Any] | None = field(default=None, repr=False)
    finalized_turns: list[dict[str, Any]] = field(default_factory=list, repr=False)
    query_receipts: list[dict[str, Any]] = field(default_factory=list, repr=False)
    action_outcomes: list[dict[str, Any]] = field(default_factory=list, repr=False)
    engine_events: list[dict[str, Any]] = field(default_factory=list, repr=False)
    last_terminal: bool = False
    transition_count: int = 0
    model_action_transition: int = -1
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
        self.event_sequence = 0
        self.lifecycle = "OPEN"

    def session(self, state_path: Path) -> _SessionState:
        key = Path(state_path).resolve(strict=False)
        with self.lock:
            if self.lifecycle != "OPEN":
                raise RuntimeError("Stage 1 context no longer accepts sessions")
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
            if self.lifecycle != "OPEN":
                raise RuntimeError("Stage 1 context no longer accepts events")
            self.event_sequence += 1
            event = {
                "schema_version": 1,
                "sequence": self.event_sequence,
                "session_id": state.session_id,
                "event_type": event_type,
                "payload": payload,
            }
            encoded = _json_bytes(event) + b"\n"
            descriptor = os.open(
                state.event_path,
                os.O_APPEND | os.O_CREAT | os.O_WRONLY,
                0o600,
            )
            try:
                _write_all(descriptor, encoded)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            state.event_count += 1

    def reserve_sequence(self) -> int:
        """Reserve one host-authored logical instant without serializing a secret."""

        with self.lock:
            if self.lifecycle != "OPEN":
                raise RuntimeError("Stage 1 context no longer accepts mutations")
            self.sequence += 1
            return self.sequence

    def _destroy_all(self) -> BaseException | None:
        first_error: BaseException | None = None
        for state in self.sessions.values():
            if state.authority is not None:
                try:
                    state.authority.destroy()
                except BaseException as error:
                    if first_error is None:
                        first_error = error
                    secret = getattr(state.authority, "_secret", None)
                    if type(secret) is bytearray:
                        secret[:] = b"\x00" * len(secret)
                    object.__setattr__(state.authority, "_secret", None)
                    object.__setattr__(
                        state.authority, "_state", LiveHmacAuthority.DESTROYED
                    )
            state.batch_capability = None
            if state.recovery_key is not None:
                state.recovery_key[:] = b"\x00" * len(state.recovery_key)
                state.recovery_key = None
            if state.root_descriptor is not None:
                try:
                    os.close(state.root_descriptor)
                except OSError as error:
                    if first_error is None:
                        first_error = error
                state.root_descriptor = None
        return first_error

    def project_sealed_sessions(self, evaluator: object) -> dict[str, object]:
        evaluate = getattr(evaluator, "evaluate_candidate_adoption", None)
        aggregate = getattr(evaluator, "aggregate_candidate_reports", None)
        if not callable(evaluate) or not callable(aggregate):
            raise TypeError("projection evaluator adapter is unavailable")
        with self.lock:
            if self.lifecycle != "OPEN":
                raise ProjectionUnavailable("Stage 1 projection is unavailable")
            if not self.sessions or any(not state.sealed for state in self.sessions.values()):
                raise ProjectionNotReady("Stage 1 sessions are not all sealed")
            self.lifecycle = "PROJECTING"
        opened: list[int] = []
        live_bindings: list[tuple[_SessionState, list[tuple[int, str, int, tuple[int, ...]]]]] = []
        reports: list[object] = []
        projection: dict[str, object] | None = None
        failure: BaseException | None = None
        try:
            identities: set[tuple[int, int]] = set()
            ordered = sorted(
                self.sessions.values(), key=lambda state: (state.game_id, state.session_id)
            )
            for state in ordered:
                loaded, descriptors, graph_identities, bindings = _load_live_sealed_graph(state)
                opened.extend(descriptors)
                live_bindings.append((state, bindings))
                if identities.intersection(graph_identities):
                    raise ValueError("sealed sessions share an inode")
                identities.update(graph_identities)
                session_seal_sha256 = loaded.pop("session_seal_sha256")
                if state.authority is None:
                    raise ValueError("live HMAC authority is unavailable")
                authenticated_digest = state.authority.verify_registry(
                    loaded["registry"], session_seal_sha256
                )
                if authenticated_digest is None:
                    raise ValueError("registry authentication failed")
                registry_sha256 = hashlib.sha256(
                    _json_bytes(loaded["registry"])
                ).hexdigest()
                registry_verifier = _RegistryVerifier(
                    registry_sha256,
                    authenticated_digest,
                    _REGISTRY_VERIFIER_GUARD,
                )
                report = evaluate(
                    loaded["attempts"],
                    loaded["turns"],
                    loaded["registry"],
                    loaded["evidence_owners"],
                    registry_verifier,
                )
                if not registry_verifier._used:
                    raise ValueError("candidate evaluator did not authenticate the registry")
                _revalidate_live_bindings(state, bindings)
                reports.append(report)
            projection = aggregate(reports)
            for state, bindings in live_bindings:
                _revalidate_live_bindings(state, bindings)
            _require_exact_json(projection)
            if type(projection) is not dict or _json_decode(_json_bytes(projection)) != projection:
                raise ValueError("candidate projection is not exact canonical JSON")
        except BaseException as error:
            failure = error
        finally:
            cleanup_error: BaseException | None = None
            for descriptor in reversed(opened):
                try:
                    os.close(descriptor)
                except OSError as error:
                    if cleanup_error is None:
                        cleanup_error = error
            with self.lock:
                destroy_error = self._destroy_all()
                if cleanup_error is None:
                    cleanup_error = destroy_error
                if failure is None:
                    failure = cleanup_error
                self.lifecycle = "FAILED" if failure is not None else "PROJECTED"
        if failure is not None:
            raise ProjectionUnavailable("Stage 1 projection is unavailable") from None
        if projection is None:
            raise ProjectionUnavailable("Stage 1 projection is unavailable")
        return projection


@dataclass(slots=True)
class _ContextHolder:
    context: _Context

    def session(self, state_path: Path) -> _SessionState:
        return self.context.session(state_path)

    def append_event(
        self, state: _SessionState, event_type: str, payload: dict[str, Any]
    ) -> None:
        self.context.append_event(state, event_type, payload)

    def reserve_sequence(self) -> int:
        return self.context.reserve_sequence()

    def project_sealed_sessions(self, evaluator: object) -> dict[str, object]:
        return self.context.project_sealed_sessions(evaluator)

    @property
    def artifact_root(self) -> Path | None:
        return self.context.artifact_root


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _require_exact_json(value: object, *, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("JSON tree is too deep")
    if value is None or type(value) in {str, int, bool}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("JSON number is not finite")
        return
    if type(value) is list:
        for item in value:
            _require_exact_json(item, depth=depth + 1)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _require_exact_json(item, depth=depth + 1)
        return
    raise ValueError("value is not made from exact built-in JSON types")


def _json_decode(raw: bytes) -> object:
    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"non-finite JSON constant: {value}")
        ),
    )


def _write_all(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        written = os.write(descriptor, view[offset:])
        if written <= 0:
            raise OSError("artifact write made zero progress")
        offset += written


def _fsync_parent(path: Path) -> None:
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _digest(value: object) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _append_jsonl(path: Path, value: object) -> None:
    encoded = _json_bytes(value) + b"\n"
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        _write_all(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        encoded = _json_bytes(value)
        _write_all(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, path)
    _fsync_parent(path)


def _publish_json_exclusive(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        _write_all(descriptor, _json_bytes(value))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    try:
        os.link(temporary, path, follow_symlinks=False)
    finally:
        temporary.unlink(missing_ok=True)
    _fsync_parent(path)


def _publish_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        encoded = b"".join(_json_bytes(value) + b"\n" for value in values)
        _write_all(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, path)
    _fsync_parent(path)


def _artifact_record(path: Path, *, count: int | None = None) -> dict[str, object]:
    raw = path.read_bytes()
    record: dict[str, object] = {
        "path": path.name,
        "size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    if count is not None:
        record["count"] = count
    return record


def _sealed_record(
    relative_path: str, kind: str, raw: bytes, *, record_count: int | None = None
) -> dict[str, object]:
    record: dict[str, object] = {
        "relative_path": relative_path,
        "kind": kind,
        "byte_size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    if record_count is not None:
        record["record_count"] = record_count
    return record


def _stat_identity(stat_result: os.stat_result) -> tuple[int, int]:
    return (stat_result.st_dev, stat_result.st_ino)


def _require_posix_artifact_support() -> None:
    required = ("O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC")
    if (
        os.name != "posix"
        or any(not hasattr(os, name) for name in required)
        or os.open not in os.supports_dir_fd
    ):
        raise RuntimeError("secure POSIX artifact descriptors are unavailable")


def _stable_stat_tuple(stat_result: os.stat_result) -> tuple[int, ...]:
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_mode,
        stat_result.st_nlink,
        stat_result.st_size,
        stat_result.st_mtime_ns,
        stat_result.st_ctime_ns,
    )


def _read_descriptor_bounded(descriptor: int, expected_size: int) -> bytes:
    if type(expected_size) is not int or not 0 <= expected_size <= MAX_SEALED_GRAPH_BYTES:
        raise ValueError("sealed artifact size is invalid")
    chunks: list[bytes] = []
    total = 0
    os.lseek(descriptor, 0, os.SEEK_SET)
    while True:
        chunk = os.read(descriptor, min(1024 * 1024, expected_size + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > expected_size or total > MAX_SEALED_GRAPH_BYTES:
            raise ValueError("sealed artifact changed size while reading")
    if total != expected_size:
        raise ValueError("sealed artifact size changed while reading")
    return b"".join(chunks)


def _parse_canonical_json(raw: bytes) -> object:
    value = _json_decode(raw)
    _require_exact_json(value)
    if _json_bytes(value) != raw:
        raise ValueError("JSON authority is not canonically encoded")
    return value


def _parse_canonical_jsonl(raw: bytes) -> list[object]:
    if raw and not raw.endswith(b"\n"):
        raise ValueError("JSONL authority has a partial final line")
    lines = raw[:-1].split(b"\n") if raw else []
    if any(not line for line in lines):
        raise ValueError("JSONL authority contains a blank line")
    values = [_parse_canonical_json(line) for line in lines]
    if b"".join(_json_bytes(value) + b"\n" for value in values) != raw:
        raise ValueError("JSONL authority is not canonically encoded")
    return values


def _open_regular_at(directory_fd: int, name: str) -> tuple[int, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(name, flags, dir_fd=directory_fd)
    stat_result = os.fstat(descriptor)
    if not __import__("stat").S_ISREG(stat_result.st_mode) or stat_result.st_nlink != 1:
        os.close(descriptor)
        raise ValueError("sealed authority is not a unique single-link regular file")
    return descriptor, stat_result


def _load_live_sealed_graph(
    state: _SessionState,
) -> tuple[
    dict[str, object],
    list[int],
    set[tuple[int, int]],
    list[tuple[int, str, int, tuple[int, ...]]],
]:
    _require_posix_artifact_support()
    root_fd = state.root_descriptor
    if root_fd is None or state.root_identity is None or state.authority is None:
        raise ValueError("live session authority is unavailable")
    root_stat = os.fstat(root_fd)
    if _stat_identity(root_stat) != state.root_identity:
        raise ValueError("artifact root identity changed")
    if state.artifact_dir is None:
        raise ValueError("artifact root path is unavailable")
    path_stat = os.stat(state.artifact_dir, follow_symlinks=False)
    if _stat_identity(path_stat) != state.root_identity:
        raise ValueError("artifact root path was copied or repointed")
    if frozenset(os.listdir(root_fd)) != _ROOT_ENTRIES:
        raise ValueError("artifact root entry set is not exact")

    directory_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    evidence_fd = os.open("evidence", directory_flags, dir_fd=root_fd)
    try:
        evidence_stat = os.fstat(evidence_fd)
        evidence_identity = _stat_identity(evidence_stat)
        evidence_entry = os.stat("evidence", dir_fd=root_fd, follow_symlinks=False)
        if _stat_identity(evidence_entry) != evidence_identity:
            raise ValueError("evidence directory entry changed while opening")
    except BaseException:
        os.close(evidence_fd)
        raise
    descriptors = [evidence_fd]
    bindings: list[tuple[int, str, int, tuple[int, ...]]] = [
        (root_fd, "evidence", evidence_fd, _stable_stat_tuple(evidence_stat))
    ]
    identities: set[tuple[int, int]] = {state.root_identity, evidence_identity}
    try:
        if frozenset(os.listdir(evidence_fd)) != _EVIDENCE_ENTRIES:
            raise ValueError("evidence directory entry set is not exact")
        raw_by_path: dict[str, bytes] = {}
        records: list[dict[str, object]] = []
        total_bytes = 0
        parsed: dict[str, object] = {}
        for relative_path, kind, counted in _SESSION_ARTIFACTS:
            directory = evidence_fd if relative_path.startswith("evidence/") else root_fd
            name = relative_path.rsplit("/", 1)[-1]
            descriptor, before = _open_regular_at(directory, name)
            descriptors.append(descriptor)
            bindings.append((directory, name, descriptor, _stable_stat_tuple(before)))
            identity = _stat_identity(before)
            if identity in identities:
                raise ValueError("sealed artifact graph reuses an inode")
            identities.add(identity)
            total_bytes += before.st_size
            if total_bytes > MAX_SEALED_GRAPH_BYTES:
                raise ValueError("sealed artifact graph exceeds its byte ceiling")
            raw = _read_descriptor_bounded(descriptor, before.st_size)
            after = os.fstat(descriptor)
            entry_after = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if (
                _stable_stat_tuple(before) != _stable_stat_tuple(after)
                or _stat_identity(entry_after) != identity
            ):
                raise ValueError("sealed authority changed while reading")
            raw_by_path[relative_path] = raw
            record_count: int | None = None
            if kind == "jsonl":
                value = _parse_canonical_jsonl(raw)
                record_count = len(value)
                parsed[relative_path] = value
            elif kind == "json":
                parsed[relative_path] = _parse_canonical_json(raw)
            records.append(
                _sealed_record(
                    relative_path,
                    kind,
                    raw,
                    record_count=record_count if counted else None,
                )
            )

        manifest_fd, manifest_before = _open_regular_at(root_fd, "manifest.json")
        descriptors.append(manifest_fd)
        bindings.append(
            (root_fd, "manifest.json", manifest_fd, _stable_stat_tuple(manifest_before))
        )
        manifest_identity = _stat_identity(manifest_before)
        if manifest_identity in identities:
            raise ValueError("sealed manifest reuses an inode")
        identities.add(manifest_identity)
        total_bytes += manifest_before.st_size
        if total_bytes > MAX_SEALED_GRAPH_BYTES:
            raise ValueError("sealed artifact graph exceeds its byte ceiling")
        manifest_raw = _read_descriptor_bounded(manifest_fd, manifest_before.st_size)
        manifest_entry_after = os.stat(
            "manifest.json", dir_fd=root_fd, follow_symlinks=False
        )
        if (
            _stable_stat_tuple(manifest_before) != _stable_stat_tuple(os.fstat(manifest_fd))
            or _stat_identity(manifest_entry_after) != manifest_identity
        ):
            raise ValueError("sealed manifest changed while reading")
        manifest = _parse_canonical_json(manifest_raw)
        if (
            type(manifest) is not dict
            or set(manifest)
            != {"schema_version", "status", "session_seal_payload", "session_seal"}
            or manifest.get("schema_version") != 1
            or manifest.get("status") != "sealed"
        ):
            raise ValueError("sealed manifest schema is invalid")
        payload = {
            "schema_version": 1,
            "session_id": state.session_id,
            "game_id": state.game_id,
            "artifact_root_basename": state.artifact_dir.name,
            "transition_count": state.transition_count,
            "event_count": state.event_count,
            "artifacts": records,
        }
        if manifest["session_seal_payload"] != payload:
            raise ValueError("session-seal payload does not match the artifact graph")
        if not state.authority.verify_session_seal(payload, manifest["session_seal"]):
            raise ValueError("session-seal authentication failed")
        session_seal_sha256 = hashlib.sha256(manifest_raw).hexdigest()

        receipt = parsed["evidence/evidence.seal.json"]
        database = raw_by_path["evidence/evidence.sqlite3"]
        if (
            type(receipt) is not dict
            or set(receipt) != {"schema_version", "path", "size", "sha256", "wal"}
            or receipt.get("schema_version") != 1
            or receipt.get("path") != "evidence.sqlite3"
            or receipt.get("size") != len(database)
            or receipt.get("sha256") != hashlib.sha256(database).hexdigest()
            or receipt.get("wal") != {"present": False}
        ):
            raise ValueError("evidence receipt does not match the database")
        events = parsed["events.jsonl"]
        if len(events) != state.event_count:
            raise ValueError("event count does not match the sealed payload")
        return (
            {
                "attempts": parsed["attempts.jsonl"],
                "turns": parsed["turns.jsonl"],
                "registry": parsed["issued_receipt_registry.json"],
                "evidence_owners": parsed["evidence_owners.json"],
                "session_seal_sha256": session_seal_sha256,
            },
            descriptors,
            identities,
            bindings,
        )
    except BaseException:
        for descriptor in reversed(descriptors):
            try:
                os.close(descriptor)
            except OSError:
                pass
        raise


def _revalidate_live_bindings(
    state: _SessionState, bindings: list[tuple[int, str, int, tuple[int, ...]]]
) -> None:
    root_fd = state.root_descriptor
    if root_fd is None or state.root_identity is None or state.artifact_dir is None:
        raise ValueError("live root binding is unavailable")
    if (
        _stat_identity(os.fstat(root_fd)) != state.root_identity
        or _stat_identity(os.stat(state.artifact_dir, follow_symlinks=False))
        != state.root_identity
        or frozenset(os.listdir(root_fd)) != _ROOT_ENTRIES
    ):
        raise ValueError("live root binding changed during evaluation")
    evidence_fd = next(
        (descriptor for _, name, descriptor, _ in bindings if name == "evidence"),
        None,
    )
    if evidence_fd is None or frozenset(os.listdir(evidence_fd)) != _EVIDENCE_ENTRIES:
        raise ValueError("live evidence binding changed during evaluation")
    for directory, name, descriptor, initial in bindings:
        current = os.fstat(descriptor)
        entry = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if (
            _stable_stat_tuple(current) != initial
            or _stat_identity(entry) != _stat_identity(current)
        ):
            raise ValueError("live file binding changed during evaluation")


def _publish_invalid_marker(root: Path, phase: str) -> None:
    marker = root / "INVALID"
    if marker.exists():
        return
    try:
        _publish_json(marker, {"schema_version": 1, "status": "invalid", "phase": phase})
    except Exception:
        pass


def load_sealed_adoption_artifacts(root: Path) -> dict[str, object]:
    """Structurally load a sealed bundle; live HMAC verification is context-only."""

    artifact_root = Path(root)
    if (artifact_root / "INVALID").exists():
        raise ValueError("sealed artifact has an invalid marker")
    if frozenset(path.name for path in artifact_root.iterdir()) != _ROOT_ENTRIES:
        raise ValueError("artifact root entry set is not exact")
    if frozenset(path.name for path in (artifact_root / "evidence").iterdir()) != _EVIDENCE_ENTRIES:
        raise ValueError("evidence directory entry set is not exact")
    manifest_raw = (artifact_root / "manifest.json").read_bytes()
    manifest = _parse_canonical_json(manifest_raw)
    if (
        type(manifest) is not dict
        or set(manifest)
        != {"schema_version", "status", "session_seal_payload", "session_seal"}
        or manifest.get("schema_version") != 1
        or manifest.get("status") != "sealed"
    ):
        raise ValueError("sealed manifest schema is invalid")
    payload = manifest["session_seal_payload"]
    if type(payload) is not dict or type(payload.get("artifacts")) is not list:
        raise ValueError("session-seal payload schema is invalid")
    records: list[dict[str, object]] = []
    parsed: dict[str, object] = {}
    for relative_path, kind, counted in _SESSION_ARTIFACTS:
        path = artifact_root / relative_path
        stat_result = path.stat(follow_symlinks=False)
        if not __import__("stat").S_ISREG(stat_result.st_mode) or stat_result.st_nlink != 1:
            raise ValueError("sealed authority is not a unique regular file")
        raw = path.read_bytes()
        if kind == "jsonl":
            value = _parse_canonical_jsonl(raw)
            parsed[relative_path] = value
            count = len(value)
        elif kind == "json":
            parsed[relative_path] = _parse_canonical_json(raw)
            count = None
        else:
            count = None
        records.append(
            _sealed_record(
                relative_path,
                kind,
                raw,
                record_count=count if counted else None,
            )
        )
    if payload.get("artifacts") != records:
        raise ValueError("sealed artifact digest, size, or count mismatch")
    return {
        "attempts": parsed["attempts.jsonl"],
        "turns": parsed["turns.jsonl"],
        "registry": parsed["issued_receipt_registry.json"],
        "evidence_owners": parsed["evidence_owners.json"],
    }


def _identifier(value: object, fallback: str) -> str:
    text = str(value or "").strip()
    text = re.sub(r"[^A-Za-z0-9._:-]", "-", text)[:128]
    return text if text and text[0].isalnum() else fallback


def _game_id(session: Any, state: _SessionState) -> str:
    game = getattr(session, "game", None)
    for value in (
        getattr(game, "game_id", None),
        getattr(game, "id", None),
        getattr(session, "game_id", None),
    ):
        parsed = _identifier(value, "")
        if parsed:
            return parsed
    return f"game-{hashlib.sha256(str(state.state_path).encode()).hexdigest()[:16]}"


def _normalized_action(name: object, data: object = None) -> dict[str, object]:
    action = _model_action(name)
    if action == "MOUSE":
        values = data if type(data) is dict else {}
        return {
            "action": "MOUSE",
            "row": int(values.get("row", 0)),
            "col": int(values.get("col", 0)),
        }
    return {"action": action}


def _attempt_kind(index: int, messages: object = None) -> str:
    if index == 0:
        return "initial"
    if type(messages) is list and messages:
        last = messages[-1]
        if type(last) is dict and last.get("role") == "tool":
            return "tool_continuation"
    return "context_retry"


def _new_turn(state: _SessionState) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "event_type": "finalized_turn",
        "session_id": state.session_id,
        "game_id": state.game_id,
        "turn_id": state.next_turn_id,
        "terminal": bool(state.last_terminal),
        "accepted_attempt_index": None,
        "action_attempt_index": None,
        "observed_through_transition": max(0, state.model_action_transition),
        "accepted_update": None,
        "receipt_ids": [],
        "executed_actions": [],
        "finalization_sequence": None,
        "first_action_sequence": None,
        "completion_sequence": None,
        "lifecycle_events": [],
        "action_outcome_ids": [],
        "_candidate_receipts": [],
        "_evidence_query_attempts": set(),
        "_action_request_attempts": set(),
    }


def _public_turn(turn: dict[str, Any]) -> dict[str, Any]:
    return {key: copy.deepcopy(value) for key, value in turn.items() if not key.startswith("_")}


def _finalize_turn_authority(
    context: _Context | _ContextHolder,
    state: _SessionState,
    turn: dict[str, Any],
) -> None:
    if turn["completion_sequence"] is None:
        turn["completion_sequence"] = context.reserve_sequence()
    public = _public_turn(turn)
    state.finalized_turns.append(public)
    state.next_turn_id += 1
    try:
        context.append_event(state, "finalized_turn", public)
    except Exception:
        state.finalized_turns.pop()
        state.next_turn_id -= 1
        _mark_invalid(context, state, "turn_finalization_event")
        raise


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


def _bounded_json_tree(
    value: object,
    *,
    max_nodes: int = _MAX_QUERY_TREE_NODES,
    max_depth: int = _MAX_QUERY_TREE_DEPTH,
) -> None:
    """Validate a small exact-built-in JSON tree without recursing."""

    stack: list[tuple[object, int, bool]] = [(value, 0, False)]
    active: set[int] = set()
    nodes = 0
    while stack:
        node, depth, leaving = stack.pop()
        if leaving:
            active.remove(id(node))
            continue
        nodes += 1
        if nodes > max_nodes or depth > max_depth:
            raise ValueError("evidence request exceeds the bounded tree contract")
        kind = type(node)
        if kind in {type(None), bool, int, float, str}:
            if kind is float and not math.isfinite(node):
                raise ValueError("evidence request contains a non-finite number")
            if kind is str and len(node) > 8_192:
                raise ValueError("evidence request string is too long")
            continue
        if kind not in {list, dict}:
            raise ValueError("evidence request contains a non-JSON built-in value")
        marker = id(node)
        if marker in active:
            raise ValueError("evidence request contains a cycle")
        active.add(marker)
        stack.append((node, depth, True))
        if kind is list:
            children = list(node)
        else:
            children = []
            for key, child in node.items():
                if type(key) is not str:
                    raise ValueError("evidence request keys must be built-in strings")
                children.append(child)
        stack.extend((child, depth + 1, False) for child in children)


def _compact_frame(value: object, *, retain_grid: bool) -> dict[str, object] | None:
    if type(value) is not dict:
        return None
    shape = value.get("shape")
    if type(shape) not in {list, tuple} or len(shape) != 2:
        shape = [0, 0]
    else:
        shape = [int(item) if type(item) is int and item >= 0 else 0 for item in shape]
    grid = copy.deepcopy(value.get("grid", [])) if retain_grid else []
    return {
        "ascii": str(value.get("ascii", ""))[:_MAX_COMPAT_ASCII],
        "step": int(value.get("step", 0)) if type(value.get("step", 0)) is int else 0,
        "level": int(value.get("level", 0)) if type(value.get("level", 0)) is int else 0,
        "shape": shape,
        "grid": grid,
    }


def _bounded_sandbox_state(
    initial_state: object,
    *,
    transaction: _SessionState | None,
    nonce: str,
) -> dict[str, object]:
    """Build the only child-visible state and keep legacy history grid-free."""

    source = initial_state if type(initial_state) is dict else {}
    history: list[dict[str, object]] = []
    raw_history = source.get("history")
    if type(raw_history) is list:
        for raw in raw_history[-_MAX_COMPAT_HISTORY:]:
            if type(raw) is not dict:
                continue
            history.append(
                {
                    "action": str(raw.get("action", ""))[:128],
                    "frame": _compact_frame(raw.get("frame"), retain_grid=False),
                }
            )
    valid_actions = source.get("valid_actions")
    if type(valid_actions) is not list:
        valid_actions = []
    state: dict[str, object] = {
        "current_frame": _compact_frame(source.get("current_frame"), retain_grid=True),
        "history": history,
        "valid_actions": [str(item)[:32] for item in valid_actions[:32]],
        "last_action_result": (
            copy.deepcopy(source.get("last_action_result"))
            if type(source.get("last_action_result")) is dict
            else {}
        ),
        "_stage1_evidence_nonce": nonce,
    }
    if transaction is not None:
        state["agent_state"] = _public_state(transaction.provisional or transaction.ledger)
        if transaction.evidence is not None and transaction.initialized:
            snapshot = transaction.evidence.initial_payload()
            state["evidence_snapshot"] = {
                key: copy.deepcopy(snapshot[key])
                for key in (
                    "schema_version",
                    "snapshot_revision",
                    "frame_count",
                    "transition_count",
                    "latest",
                )
            }
            state["evidence_snapshot_revision"] = snapshot["snapshot_revision"]
    elif type(source.get("agent_state")) is dict:
        # Preserve the pinned seam's direct-call behavior used by its own
        # validation tests; live Stage 1 transactions always replace this.
        state["agent_state"] = copy.deepcopy(source["agent_state"])
    encoded = _json_bytes(state)
    if len(encoded) >= MAX_INITIAL_PAYLOAD_BYTES:
        frame = state.get("current_frame")
        if type(frame) is dict:
            frame["grid"] = []
            frame["ascii"] = ""
        state["last_action_result"] = {}
        encoded = _json_bytes(state)
    if len(encoded) >= MAX_INITIAL_PAYLOAD_BYTES:
        raise ValueError("sandbox initial payload exceeds the 64 KiB ceiling")
    return state


def _evidence_error_response(
    request_id: str,
    nonce: str,
    revision: int,
    message: object,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "request_id": request_id[:128] or "invalid-request",
        "nonce": nonce,
        "ok": False,
        "evidence_snapshot_revision": max(0, revision),
        "data": None,
        "error": str(message or "malformed evidence query")[:1024],
        "receipt_id": None,
    }


def _bounded_evidence_response(response: dict[str, object]) -> dict[str, object]:
    if frozenset(response) != _EVIDENCE_RESPONSE_KEYS:
        raise ValueError("evidence response must match its exact schema")
    if len(_json_bytes(response)) <= MAX_RESPONSE_BYTES:
        return response
    request_id = response.get("request_id")
    nonce = response.get("nonce")
    revision = response.get("evidence_snapshot_revision")
    return _evidence_error_response(
        request_id if type(request_id) is str else "invalid-request",
        nonce if type(nonce) is str else "",
        revision if type(revision) is int else 0,
        "evidence response exceeds the 256 KiB ceiling",
    )


def _validate_evidence_request(request: object, expected_nonce: str) -> dict[str, object]:
    _bounded_json_tree(request)
    if type(request) is not dict or frozenset(request) != _EVIDENCE_REQUEST_KEYS:
        raise ValueError("evidence query must match its exact request schema")
    if type(request["schema_version"]) is not int or request["schema_version"] != 1:
        raise ValueError("evidence query schema_version is unsupported")
    request_id = request["request_id"]
    if (
        type(request_id) is not str
        or not request_id
        or len(request_id) > 128
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]*", request_id) is None
    ):
        raise ValueError("evidence query request_id is invalid")
    nonce = request["nonce"]
    if type(nonce) is not str or re.fullmatch(r"[0-9a-f]{32}", nonce) is None:
        raise ValueError("evidence query nonce is invalid")
    if not hmac.compare_digest(nonce, expected_nonce):
        raise ValueError("evidence query nonce is invalid")
    revision = request["evidence_snapshot_revision"]
    if type(revision) is not int or revision < 0:
        raise ValueError("evidence_snapshot_revision must be a nonnegative built-in integer")
    if type(request["query"]) is not str or request["query"] not in _EVIDENCE_QUERY_NAMES:
        raise ValueError("evidence query kind is unsupported")
    if type(request["params"]) is not dict:
        raise ValueError("evidence query params must be an exact object")
    if len(_json_bytes(request)) > _MAX_EVIDENCE_REQUEST_BYTES:
        raise ValueError("evidence query exceeds the 16 KiB request ceiling")
    return request


def _public_evidence_data(query: str, data: object) -> object:
    """Copy only the fixed EvidenceStore result vocabulary to the child."""

    schemas = {
        "frame": frozenset({"frame_index", "content_hash", "rows", "columns", "cell_type", "grid"}),
        "transition": frozenset(
            {
                "transition_index", "before_frame_index", "after_frame_index",
                "before_frame_hash", "after_frame_hash", "action", "action_origin",
                "before_level", "after_level", "before_score", "after_score", "reward",
                "board_changed", "before_valid_actions", "valid_actions", "done",
                "game_over", "level_completed", "run_complete", "batch_position",
                "snapshot_revision",
            }
        ),
        "changes": frozenset(
            {"transition_index", "score_changed", "level_changed", "before_score", "after_score", "before_level", "after_level"}
        ),
        "ineffective_loops": frozenset({"period", "repeats", "start_transition", "end_transition"}),
        "contradictions": frozenset({"left_transition", "right_transition"}),
    }
    if query == "repeated_states":
        if type(data) is not dict or frozenset(data) != {"content_hash", "frame_indices"}:
            raise ValueError("EvidenceStore returned a non-public repeated_states payload")
        result = copy.deepcopy(data)
    elif query == "prior_actions" and type(data) is dict:
        allowed = frozenset({"status", "reason"})
        if not frozenset(data) <= allowed or "status" not in data:
            # Ambiguous role bindings contain caller-controlled values; expose
            # only their status, never the underlying binding tree.
            result = {"status": str(data.get("status", "unavailable"))}
        else:
            result = copy.deepcopy(data)
    else:
        if type(data) is not list:
            raise ValueError("EvidenceStore returned a non-public list payload")
        schema_name = "transition" if query == "prior_actions" else query
        expected = schemas[schema_name]
        if any(type(item) is not dict or frozenset(item) != expected for item in data):
            raise ValueError("EvidenceStore returned fields outside the public query schema")
        result = copy.deepcopy(data)
    _bounded_json_tree(result, max_nodes=_MAX_RESULT_TREE_NODES)
    return result


def _canonical_text(value: str | None) -> str | None:
    if value is None:
        return None
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _item_identity(item: Any) -> dict[str, object]:
    return {
        "item_kind": item.item_kind,
        "scope": item.scope,
        "statement": _canonical_text(item.statement) or "",
        "subject_role": _canonical_text(item.subject_role),
        "relation": _canonical_text(item.relation),
        "condition": _canonical_text(item.condition),
    }


def _typed_action_from_transition(value: object) -> dict[str, object] | None:
    if type(value) is not dict or frozenset(value) != {"action", "data"}:
        return None
    name = value.get("action")
    data = value.get("data")
    if type(name) is not str or type(data) is not dict:
        return None
    if name == "MOUSE":
        if frozenset(data) != {"row", "col"}:
            return None
        return {"action": name, "row": data["row"], "col": data["col"]}
    if data:
        return None
    return {"action": name}


def _action_condition(action: dict[str, object]) -> str:
    if action.get("action") == "MOUSE":
        return f"mouse:{action.get('row')}:{action.get('col')}"
    return str(action.get("action", "")).casefold()


def _is_exact_unchanged_transition(transition: dict[str, object]) -> bool:
    return bool(
        transition.get("action_origin") == "model"
        and transition.get("board_changed") is False
        and transition.get("before_frame_hash") == transition.get("after_frame_hash")
        and transition.get("before_level") == transition.get("after_level")
        and transition.get("before_score") == transition.get("after_score")
        and transition.get("reward") == 0.0
        and transition.get("before_valid_actions") == transition.get("valid_actions")
        and transition.get("done") is False
        and transition.get("game_over") is False
        and transition.get("level_completed") is False
        and transition.get("run_complete") is False
    )


def _registry_value(state: _SessionState) -> dict[str, object]:
    if state.authority is None:
        raise RuntimeError("Stage 1 verifier authority is unavailable")
    body = {
        "schema_version": 1,
        "authority": "stage1_evidence_store",
        "authority_version": 1,
        "query_receipts": copy.deepcopy(state.query_receipts),
        "action_outcomes": copy.deepcopy(state.action_outcomes),
        "engine_events": copy.deepcopy(state.engine_events),
    }
    return {
        **body,
        "registry_mac": state.authority.issue_registry_mac(body),
    }


def _publish_registry(context: _Context | _ContextHolder, state: _SessionState) -> None:
    if state.registry_path is None:
        raise RuntimeError("Stage 1 registry path is unavailable")
    with context.context.lock if isinstance(context, _ContextHolder) else context.lock:
        _publish_json(state.registry_path, _registry_value(state))


def _maybe_issue_causal_receipt(
    context: _Context | _ContextHolder,
    state: _SessionState,
    *,
    query: str,
    params: dict[str, object],
    snapshot_revision: int,
    data: object,
) -> str | None:
    """Mint only a host-grounded unchanged-action precondition receipt."""

    turn = state.current_turn
    update = getattr(_TLS, "pending_update", None)
    attempt_index = getattr(_TLS, "attempt_index", None)
    if (
        query != "transition"
        or type(params.get("transition_indices")) is not list
        or len(params["transition_indices"]) != 1
        or type(data) is not list
        or len(data) != 1
        or type(turn) is not dict
        or type(update) is not dict
        or type(attempt_index) is not int
        or len(turn["receipt_ids"]) >= 12
        or update.get("base_revision") != state.ledger.revision
    ):
        return None
    used = update.get("used_item_ids")
    planned = update.get("planned_action_prefix")
    if type(used) is not list or type(planned) is not list or not planned:
        return None
    first_action = planned[0]
    if type(first_action) is not dict or first_action.get("action") == "RESET":
        # RESET is lifecycle control, never causal behavioral evidence.  This
        # exclusion is categorical even for model-origin, visually unchanged
        # reset transitions and model-authored `blocks/reset` items.
        return None
    transition = data[0]
    if type(transition) is not dict:
        return None
    transition_index = transition.get("transition_index")
    transition_action = _typed_action_from_transition(transition.get("action"))
    if (
        type(transition_index) is not int
        or params["transition_indices"] != [transition_index]
        or transition_action != first_action
        or not _is_exact_unchanged_transition(transition)
        or state.evidence is None
    ):
        return None
    prior = {item.item_id: item for item in state.ledger.items}
    active = {item.item_id: item for item in (state.provisional or state.ledger).items}
    candidates = []
    for item_id in used:
        item = prior.get(item_id)
        if (
            item is not None
            and active.get(item_id) == item
            and item.item_kind in {"confirmed_rule", "recent_effect", "contradiction", "failed_plan", "level_geometry"}
            and _canonical_text(item.relation) == "blocks"
            and _canonical_text(item.condition) == _action_condition(first_action)
            # `action` is a reserved host-derived role: the exact stored
            # transition action below is its identity and applicability proof.
            # Model-proposed scene roles (avatar/inventory/etc.) remain
            # non-crediting unless a future host authority grounds them.
            and _canonical_text(item.subject_role) == "action"
            and transition_index in item.evidence_indices
            and tuple(sorted(item.evidence_indices)) == item.evidence_indices
        ):
            candidates.append(item)
    if len(candidates) != 1:
        return None
    item = candidates[0]
    role = "action"
    receipt_key = (attempt_index, item.item_id, transition_index)
    if receipt_key in turn["_candidate_receipts"]:
        return None
    identity = _item_identity(item)
    predicted_signature = _digest(update.get("predicted_effect"))
    effect = {
        "transition_index": transition_index,
        "action": copy.deepcopy(first_action),
        "before_frame_digest": transition["before_frame_hash"],
        "after_frame_digest": transition["after_frame_hash"],
        "changed": False,
    }
    result_payload = {
        "derivation": "host_typed_query_v1",
        "item_id": item.item_id,
        "item_identity": identity,
        "evidence_indices": list(item.evidence_indices),
        "action": copy.deepcopy(first_action),
        "applicable_condition_action": copy.deepcopy(first_action),
        "role": role,
        "relation": "blocks",
        "predicted_effect_signature": predicted_signature,
        "effect": effect,
        "effect_signature": _digest(effect),
    }
    canonical_args = {
        "query_kind": "action_precondition",
        "item_id": item.item_id,
        "typed_state_revision": state.ledger.revision,
        "evidence_snapshot_revision": snapshot_revision,
        "evidence_indices": list(item.evidence_indices),
        "action": copy.deepcopy(first_action),
        "role": role,
        "relation": "blocks",
        "predicted_effect_signature": predicted_signature,
    }
    binding = {
        "item_identity": identity,
        "planned_action_prefix": copy.deepcopy(planned),
        "predicted_effect": update.get("predicted_effect"),
    }
    sequence = context.reserve_sequence()
    receipt_id = f"receipt-{state.session_id}-{turn['turn_id']}-{len(state.query_receipts)}"
    receipt = {
        "schema_version": 1,
        "authority": "stage1_evidence_store",
        "authority_version": 1,
        "receipt_id": receipt_id,
        "session_id": state.session_id,
        "game_id": state.game_id,
        "turn_id": turn["turn_id"],
        "attempt_index": attempt_index,
        "typed_state_revision": state.ledger.revision,
        "evidence_snapshot_revision": snapshot_revision,
        "query_kind": "action_precondition",
        "canonical_args_digest": _digest(canonical_args),
        "result_digest": _digest(result_payload),
        "result_payload": result_payload,
        "decision_binding_digest": _digest(binding),
        "issued_sequence": sequence,
        "item_id": item.item_id,
        "item_identity": identity,
        "evidence_indices": list(item.evidence_indices),
    }
    state.query_receipts.append(receipt)
    turn["receipt_ids"].append(receipt_id)
    turn["_candidate_receipts"].append(receipt_key)
    try:
        _publish_registry(context, state)
    except Exception:
        state.query_receipts.pop()
        turn["receipt_ids"].pop()
        turn["_candidate_receipts"].pop()
        state.invalid = True
        raise
    return receipt_id


def _handle_evidence_query(
    context: _Context | _ContextHolder,
    state: _SessionState,
    request: object,
    *,
    expected_nonce: str,
    seen_request_ids: set[str],
) -> dict[str, object]:
    request_id = request.get("request_id", "invalid-request") if type(request) is dict else "invalid-request"
    safe_id = request_id if type(request_id) is str else "invalid-request"
    revision = state.evidence.revision if state.evidence is not None else 0
    try:
        parsed = _validate_evidence_request(request, expected_nonce)
        if parsed["request_id"] in seen_request_ids:
            raise ValueError("evidence query request_id was already used")
        if len(seen_request_ids) >= _MAX_EVIDENCE_REQUESTS:
            raise ValueError("evidence query count exceeds the per-sandbox limit")
        seen_request_ids.add(parsed["request_id"])
        if state.evidence is None or not state.initialized or state.sealed:
            raise ValueError("evidence store is unavailable")
        store_response = state.evidence.query(
            {
                "schema_version": 1,
                "snapshot_revision": parsed["evidence_snapshot_revision"],
                "query": parsed["query"],
                "params": copy.deepcopy(parsed["params"]),
            }
        )
        revision = int(store_response.get("snapshot_revision", state.evidence.revision))
        if store_response.get("ok") is not True:
            raw_error = str(store_response.get("error") or "").casefold()
            public_error = (
                "evidence snapshot revision is stale"
                if "stale" in raw_error
                else "evidence store is sealed"
                if "sealed" in raw_error
                else "evidence response exceeds the 256 KiB ceiling"
                if "response" in raw_error and "256" in raw_error
                else "evidence query is malformed or out of range"
            )
            response = _evidence_error_response(
                parsed["request_id"], expected_nonce, revision, public_error
            )
        else:
            public_data = _public_evidence_data(parsed["query"], store_response.get("data"))
            receipt_id = _maybe_issue_causal_receipt(
                context,
                state,
                query=parsed["query"],
                params=parsed["params"],
                snapshot_revision=revision,
                data=public_data,
            )
            response = {
                "schema_version": 1,
                "request_id": parsed["request_id"],
                "nonce": expected_nonce,
                "ok": True,
                "evidence_snapshot_revision": revision,
                "data": public_data,
                "error": None,
                "receipt_id": receipt_id,
            }
        return _bounded_evidence_response(response)
    except ValueError as error:
        return _evidence_error_response(safe_id, expected_nonce, revision, error)
    except Exception:
        state.invalid = True
        return _evidence_error_response(
            safe_id,
            expected_nonce,
            revision,
            "evidence query failed inside the host",
        )


def _forward_markers(wrapper: Any, original: Any) -> None:
    for name, value in getattr(original, "__dict__", {}).items():
        if name not in {"__wrapped__"}:
            setattr(wrapper, name, value)


def _patch_bootstrap(sandbox_module: Any) -> None:
    bootstrap = getattr(sandbox_module, "_SANDBOX_BOOTSTRAP", None)
    if type(bootstrap) is not str or "qwen38_stage1_evidence_query_v1" in bootstrap:
        return
    if "qwen38_stage1_freeze_v1" not in bootstrap:
        bootstrap = "from types import MappingProxyType\n" + bootstrap
    match = re.search(r'(?m)^(\s*)def _refresh_state\(state_payload\):', bootstrap)
    if match is None:
        raise RuntimeError("Stage 1 sandbox refresh anchor is unavailable")
    indent = match.group(1)
    body = indent + "    "
    if "qwen38_stage1_freeze_v1" not in bootstrap:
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
    if 'runtime_globals["agent_state"] = _stage1_freeze' not in bootstrap:
        bootstrap = bootstrap.replace(
            refresh,
            refresh
            + f'\n{body}runtime_globals["agent_state"] = _stage1_freeze(state_payload.get("agent_state") or {{}})',
            1,
        )
    snapshot_refresh = (
        f'{body}runtime_globals["evidence_snapshot"] = _stage1_freeze(state_payload.get("evidence_snapshot") or {{}})\n'
        f'{body}runtime_globals["evidence_snapshot_revision"] = int(state_payload.get("evidence_snapshot_revision", 0))'
    )
    bootstrap = bootstrap.replace(refresh, refresh + "\n" + snapshot_refresh, 1)
    action_anchor = f'{indent}runtime_globals["action"] = action'
    if action_anchor in bootstrap:
        evidence_helper = (
            f"{indent}# qwen38_stage1_evidence_query_v1\n"
            f"{indent}_stage1_evidence_request_count = 0\n"
            f"{indent}def evidence_query(query, params):\n"
            f"{body}nonlocal _stage1_evidence_request_count\n"
            f"{body}if type(query) is not str or type(params) is not dict:\n"
            f"{body}    raise TypeError('evidence_query expects a query string and params dictionary.')\n"
            f"{body}_stage1_evidence_request_count += 1\n"
            f"{body}request_id = 'evidence-' + str(_stage1_evidence_request_count)\n"
            f"{body}nonce = str(initial.get('state', {{}}).get('_stage1_evidence_nonce', ''))\n"
            f"{body}request = {{\n"
            f"{body}    'schema_version': 1,\n"
            f"{body}    'request_id': request_id,\n"
            f"{body}    'nonce': nonce,\n"
            f"{body}    'evidence_snapshot_revision': int(runtime_globals.get('evidence_snapshot_revision', 0)),\n"
            f"{body}    'query': query,\n"
            f"{body}    'params': params,\n"
            f"{body}}}\n"
            f"{body}_send({{'type': 'action', 'actions': [{{'action': '{_EVIDENCE_QUERY_SENTINEL}', 'request': request}}]}})\n"
            f"{body}reply = _recv()\n"
            f"{body}if reply.get('type') == 'action_error':\n"
            f"{body}    raise RuntimeError('Evidence query failed in sandbox host.')\n"
            f"{body}if reply.get('type') != 'action_result':\n"
            f"{body}    raise RuntimeError('Invalid evidence response from sandbox host.')\n"
            f"{body}response = (reply.get('state') or {{}}).get('_stage1_evidence_response')\n"
            f"{body}expected = {{'schema_version','request_id','nonce','ok','evidence_snapshot_revision','data','error','receipt_id'}}\n"
            f"{body}if type(response) is not dict or set(response) != expected:\n"
            f"{body}    raise RuntimeError('Malformed evidence response from sandbox host.')\n"
            f"{body}if response.get('request_id') != request_id or response.get('nonce') != nonce:\n"
            f"{body}    raise RuntimeError('Mismatched evidence response from sandbox host.')\n"
            f"{body}runtime_globals['evidence_snapshot_revision'] = int(response.get('evidence_snapshot_revision', 0))\n"
            f"{body}return _stage1_freeze(response)\n\n"
            f"{indent}runtime_globals[\"evidence_query\"] = evidence_query\n"
        )
        bootstrap = bootstrap.replace(action_anchor, evidence_helper + action_anchor, 1)
    else:
        # Minimal fake harnesses used by validation tests do not carry the
        # action helper. Keep the patch observable without claiming execution.
        bootstrap += (
            f"\n# qwen38_stage1_evidence_query_v1 {_EVIDENCE_QUERY_SENTINEL}\n"
            "def evidence_query(query, params):\n"
            "    raise RuntimeError('evidence_query requires the pinned sandbox action channel')\n"
            "runtime_globals[\"evidence_query\"] = evidence_query\n"
        )
    sandbox_module._SANDBOX_BOOTSTRAP = bootstrap


def _wrap_sandbox(tool_agent_module: Any, sandbox_module: Any) -> None:
    original = sandbox_module.run_sandboxed_python
    if getattr(original, "_qwen38_stage1_sandbox", False):
        tool_agent_module.run_sandboxed_python = original
        return

    def run_sandboxed_python(*, code: str, timeout_seconds: int, initial_state: dict[str, Any], action_handler: Any):
        transaction = getattr(_TLS, "transaction", None)
        context = getattr(_TLS, "context", None)
        nonce = secrets.token_hex(16)
        state = _bounded_sandbox_state(
            initial_state,
            transaction=transaction,
            nonce=nonce,
        )
        seen_request_ids: set[str] = set()
        evidence_query_seen = False
        ordinary_action_seen = False

        def handler(actions: Any) -> Any:
            nonlocal evidence_query_seen, ordinary_action_seen
            turn = transaction.current_turn if transaction is not None else None
            attempt_index = getattr(_TLS, "attempt_index", None)
            if (
                transaction is not None
                and context is not None
                and type(actions) is list
                and len(actions) == 1
                and type(actions[0]) is dict
                and frozenset(actions[0]) == {"action", "request"}
                and actions[0].get("action") == _EVIDENCE_QUERY_SENTINEL
            ):
                evidence_query_seen = True
                action_already_requested = bool(
                    type(turn) is dict
                    and type(attempt_index) is int
                    and attempt_index in turn["_action_request_attempts"]
                )
                if type(turn) is dict and type(attempt_index) is int:
                    turn["_evidence_query_attempts"].add(attempt_index)
                if ordinary_action_seen or action_already_requested or bool(getattr(_TLS, "action_seen", False)):
                    request = actions[0].get("request")
                    request_id = (
                        request.get("request_id", "invalid-request")
                        if type(request) is dict
                        else "invalid-request"
                    )
                    revision = (
                        transaction.evidence.revision
                        if transaction.evidence is not None
                        else 0
                    )
                    response = _evidence_error_response(
                        request_id if type(request_id) is str else "invalid-request",
                        nonce,
                        revision,
                        "evidence_query must run before any action and in an inspection-only tool call",
                    )
                else:
                    response = _handle_evidence_query(
                        context,
                        transaction,
                        actions[0].get("request"),
                        expected_nonce=nonce,
                        seen_request_ids=seen_request_ids,
                    )
                return {
                    "action_result": {},
                    "state": {"_stage1_evidence_response": response},
                }
            query_seen_this_attempt = bool(
                type(turn) is dict
                and type(attempt_index) is int
                and attempt_index in turn["_evidence_query_attempts"]
            )
            if evidence_query_seen or query_seen_this_attempt:
                raise RuntimeError(
                    "action must be issued by a later tool-continuation attempt after evidence_query"
                )
            if type(turn) is dict and type(attempt_index) is int:
                turn["_action_request_attempts"].add(attempt_index)
            output = action_handler(actions)
            ordinary_action_seen = True
            if transaction is not None and type(output) is dict:
                action_result = output.get("action_result")
                if type(action_result) is dict and action_result.get("executed") is True:
                    _TLS.action_seen = True
                refreshed = output.get("state")
                if type(refreshed) is dict:
                    output = dict(output)
                    output["state"] = _bounded_sandbox_state(
                        refreshed,
                        transaction=transaction,
                        nonce=nonce,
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


def _canonical_grid(value: object) -> list[list[int]]:
    """Validate and copy the two exact host grid representations we support."""

    if type(value) not in {list, tuple} or not 1 <= len(value) <= 256:
        raise ValueError("grid must be a nonempty bounded exact list or tuple")
    row_type = type(value)
    columns: int | None = None
    result: list[list[int]] = []
    for row in value:
        if type(row) is not row_type or not row or len(row) > 256:
            raise ValueError("grid rows must be nonempty bounded exact lists or tuples")
        if columns is None:
            columns = len(row)
        elif len(row) != columns:
            raise ValueError("grid rows must be rectangular")
        copied: list[int] = []
        for cell in row:
            if type(cell) is not int or not 0 <= cell <= 15:
                raise ValueError("grid cells must be exact uint4 integers")
            copied.append(cell)
        result.append(copied)
    if columns is None or len(result) * columns > 65_536:
        raise ValueError("grid cell count is out of range")
    return result


def _grid(session: Any) -> list[list[int]]:
    frame = session.current_frame()
    return _canonical_grid(getattr(frame, "grid"))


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
    _require_posix_artifact_support()
    base = context.artifact_root or state.state_path.parent
    root = Path(base) / f"{state.state_path.stem}.stage1-{secrets.token_hex(16)}"
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    _fsync_parent(root)
    state.artifact_dir = root
    state.event_path = root / "events.jsonl"
    state.attempt_path = root / "attempts.jsonl"
    state.turn_path = root / "turns.jsonl"
    state.registry_path = root / "issued_receipt_registry.json"
    state.owners_path = root / "evidence_owners.json"
    directory_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    state.root_descriptor = os.open(root, directory_flags)
    root_stat = os.fstat(state.root_descriptor)
    state.root_identity = _stat_identity(root_stat)
    state.recovery_key = bytearray(secrets.token_bytes(32))
    state.authority = LiveHmacAuthority.generate()
    state.game_id = _game_id(session, state)
    _publish_jsonl(state.attempt_path, [])
    try:
        state.evidence = EvidenceStore(
            root / "evidence",
            state.session_id,
            recovery_key=state.recovery_key,
        )
    finally:
        if state.recovery_key is not None:
            state.recovery_key[:] = b"\x00" * len(state.recovery_key)
            state.recovery_key = None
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
    manifest_path = state.artifact_dir / "manifest.json"
    if state.sealed or manifest_path.exists():
        if not state.sealed:
            state.invalid = True
            _publish_invalid_marker(state.artifact_dir, "manifest_reentry")
            state.sealed = True
        return
    if state.pending_terminal_turn is not None:
        state.invalid = True
    evidence_receipt: dict[str, Any] | None = None
    try:
        if (
            state.turn_path is None
            or state.registry_path is None
            or state.owners_path is None
            or state.authority is None
        ):
            raise RuntimeError("Stage 1 adoption artifact authority is unavailable")
        _publish_jsonl(state.turn_path, [_public_turn(turn) for turn in state.finalized_turns])
        owners = [
            {
                "transition_index": transition,
                "session_id": state.session_id,
                "game_id": state.game_id,
            }
            for transition in sorted(state.evidence_owners)
        ]
        _publish_json(state.owners_path, owners)
        _publish_registry(context, state)
    except Exception:
        state.invalid = True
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
        try:
            context.append_event(
                state,
                "session_seal",
                {
                    "transition_count": state.transition_count,
                    "typed_state_revision": state.ledger.revision,
                },
            )
        except Exception:
            state.invalid = True
    if state.invalid:
        _publish_invalid_marker(state.artifact_dir, "session_finalization")
        if state.authority is not None:
            state.authority.destroy()
        state.batch_capability = None
        state.sealed = True
        return
    try:
        evidence_dir = state.artifact_dir / "evidence"
        for directory in (evidence_dir, state.artifact_dir):
            descriptor = os.open(
                directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            )
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        records: list[dict[str, object]] = []
        for relative_path, kind, counted in _SESSION_ARTIFACTS:
            raw = (state.artifact_dir / relative_path).read_bytes()
            count = len(_parse_canonical_jsonl(raw)) if kind == "jsonl" else None
            if kind == "json":
                _parse_canonical_json(raw)
            records.append(
                _sealed_record(
                    relative_path,
                    kind,
                    raw,
                    record_count=count if counted else None,
                )
            )
        payload = {
            "schema_version": 1,
            "session_id": state.session_id,
            "game_id": state.game_id,
            "artifact_root_basename": state.artifact_dir.name,
            "transition_count": state.transition_count,
            "event_count": state.event_count,
            "artifacts": records,
        }
        manifest = {
            "schema_version": 1,
            "status": "sealed",
            "session_seal_payload": payload,
            "session_seal": state.authority.seal_session(payload),
        }
        _publish_json_exclusive(manifest_path, manifest)
        state.batch_capability = None
        state.sealed = True
    except Exception:
        state.invalid = True
        if state.authority is not None:
            state.authority.destroy()
        state.batch_capability = None
        _publish_invalid_marker(state.artifact_dir, "manifest_write")
        state.sealed = True
        raise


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
        try:
            _initialize_artifacts(context, state, session, solver_module)
            return original_play(session, *args, **kwargs)
        except Exception:
            _mark_invalid(context, state, "play")
            raise
        finally:
            if not state.sealed:
                try:
                    _write_manifest(context, state)
                except Exception:
                    if state.artifact_dir is not None:
                        _publish_invalid_marker(state.artifact_dir, "play_finalization")

    def _execute_action_impl(session: Any, action: Any, *args: Any, **kwargs: Any) -> Any:
        state = context.session(session.state_path)
        analyzer = getattr(session, "analyzer", None)
        if (
            getattr(type(analyzer), "_qwen38_stage1_agent", False)
            and not bool(getattr(session, "_stage1_auto_reset_active", False))
            and getattr(_TLS, "transaction", None) is not state
        ):
            raise RuntimeError("Stage 1 rejected a model-free direct action")
        auto_reset = bool(getattr(session, "_stage1_auto_reset_active", False))
        turn = state.current_turn
        if not auto_reset and turn is not None and turn["first_action_sequence"] is None:
            turn["first_action_sequence"] = context.reserve_sequence()
        if not auto_reset and turn is not None:
            attempt_index = getattr(_TLS, "attempt_index", None)
            if type(attempt_index) is int:
                turn["action_attempt_index"] = attempt_index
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
        normalized_action = _normalized_action(action_name, payload.get("action_data") or {})
        outcome_id: str | None = None
        outcome_sequence: int | None = None
        if not auto_reset and turn is not None:
            outcome_id = f"outcome-{state.session_id}-{turn['turn_id']}-{len(turn['executed_actions'])}"
            outcome_sequence = context.reserve_sequence()
            outcome_payload = {
                "action": normalized_action,
                "transition_index": transition_index,
                "reset": action_name == "RESET",
                "level_completed": metadata["level_completed"],
                "terminal": {
                    "done": metadata["done"],
                    "game_over": metadata["game_over"],
                    "run_complete": metadata["run_complete"],
                },
            }
            state.action_outcomes.append(
                {
                    "schema_version": 1,
                    "authority": "stage1_evidence_store",
                    "authority_version": 1,
                    "outcome_id": outcome_id,
                    "session_id": state.session_id,
                    "game_id": state.game_id,
                    "turn_id": turn["turn_id"],
                    "attempt_index": turn["action_attempt_index"],
                    "action_index": len(turn["executed_actions"]),
                    "issued_sequence": outcome_sequence,
                    "result_digest": _digest(outcome_payload),
                    "result_payload": outcome_payload,
                }
            )
            turn["executed_actions"].append(normalized_action)
            turn["action_outcome_ids"].append(outcome_id)
            state.model_action_transition = transition_index
            turn["_terminal_after_action"] = any(
                (metadata["done"], metadata["game_over"], metadata["run_complete"])
            )
            turn["_game_over_after_action"] = metadata["game_over"]
        lifecycle_sequence = (
            context.reserve_sequence()
            if not auto_reset
            and turn is not None
            and (action_name == "RESET" or metadata["level_completed"])
            else None
        )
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
                    "outcome_id": outcome_id,
                },
            )
        except Exception:
            _mark_invalid(context, state, "post_action_event")
            raise
        if action_name == "RESET" or metadata["level_completed"]:
            active = state.provisional or state.ledger
            base_revision = active.revision
            cleared = active.clear_level_local()
            if not auto_reset and turn is not None and lifecycle_sequence is not None:
                turn["lifecycle_events"] = [
                    {
                        "event": "clear_level",
                        "reason": "reset" if action_name == "RESET" else "level_transition",
                        "base_revision": base_revision,
                        "new_revision": cleared.revision,
                        "applied_sequence": lifecycle_sequence,
                        "authority_event_id": None,
                    }
                ]
            elif auto_reset:
                pending = state.pending_terminal_turn
                if pending is None or not pending.get("_game_over_after_action"):
                    _mark_invalid(context, state, "unexpected_engine_auto_reset")
                    raise RuntimeError("Stage 1 auto-reset lacks a pending game-over turn")
                engine_sequence = context.reserve_sequence()
                engine_id = f"engine-reset-{state.session_id}-{pending['turn_id']}"
                engine_payload = {
                    "event": "engine_auto_reset",
                    "trigger": "engine_deadline_cleanup_v1",
                    "after_turn_id": pending["turn_id"],
                }
                state.engine_events.append(
                    {
                        "schema_version": 1,
                        "authority": "stage1_evidence_store",
                        "authority_version": 1,
                        "event_id": engine_id,
                        "session_id": state.session_id,
                        "game_id": state.game_id,
                        "issued_sequence": engine_sequence,
                        "result_digest": _digest(engine_payload),
                        "result_payload": engine_payload,
                    }
                )
                pending["lifecycle_events"] = [
                    {
                        "event": "clear_level",
                        "reason": "engine_auto_reset",
                        "base_revision": base_revision,
                        "new_revision": cleared.revision,
                        "applied_sequence": engine_sequence,
                        "authority_event_id": engine_id,
                    }
                ]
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
            if auto_reset:
                pending = state.pending_terminal_turn
                if pending is None:
                    _mark_invalid(context, state, "auto_reset_turn_lost")
                    raise RuntimeError("Stage 1 pending game-over turn was lost")
                _finalize_turn_authority(context, state, pending)
                state.pending_terminal_turn = None
                state.last_terminal = False
        return payload

    def _execute_auto_reset_impl(session: Any, *args: Any, **kwargs: Any) -> Any:
        state = context.session(session.state_path)
        if state.pending_terminal_turn is None:
            _mark_invalid(context, state, "auto_reset_without_game_over")
            raise RuntimeError("Stage 1 rejected an unauthenticated auto-reset")
        session._stage1_auto_reset_active = True
        try:
            result = original_auto_reset(session, *args, **kwargs)
            if state.pending_terminal_turn is not None:
                _mark_invalid(context, state, "auto_reset_did_not_finalize")
                raise RuntimeError("Stage 1 auto-reset did not finalize its game-over turn")
            return result
        except Exception:
            _mark_invalid(context, state, "auto_reset")
            raise
        finally:
            session._stage1_auto_reset_active = False

    def _step_env_impl(session: Any, arguments: dict[str, Any]) -> Any:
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
                    try:
                        context.append_event(
                            state,
                            "batch_finalization",
                            {
                                "declared_size": declared,
                                "executed_count": executed,
                                "reason": reason,
                            },
                        )
                    except Exception:
                        _mark_invalid(context, state, "batch_finalization_event")
                        raise
        return result

    def execute_action(session: Any, action: Any, *args: Any, **kwargs: Any) -> Any:
        with context.context.lock:
            if context.context.lifecycle != "OPEN":
                raise RuntimeError("Stage 1 context no longer accepts actions")
            return _execute_action_impl(session, action, *args, **kwargs)

    def execute_auto_reset(session: Any, *args: Any, **kwargs: Any) -> Any:
        with context.context.lock:
            if context.context.lifecycle != "OPEN":
                raise RuntimeError("Stage 1 context no longer accepts resets")
            return _execute_auto_reset_impl(session, *args, **kwargs)

    def step_env(session: Any, arguments: dict[str, Any]) -> Any:
        with context.context.lock:
            if context.context.lifecycle != "OPEN":
                raise RuntimeError("Stage 1 context no longer accepts action batches")
            return _step_env_impl(session, arguments)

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
    source_sha256: str | None = None,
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
    if source_sha256 is None:
        source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if type(source_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("Stage 1 source_sha256 must be an exact lowercase SHA-256")
    inherited_analyze = getattr(base_agent, "analyze", None)
    if getattr(inherited_analyze, "_tool_agent_patched", False):
        raise RuntimeError("Stage 1 forbids TransferExplorer model-free actions")
    plan_queue_wrapped = bool(getattr(inherited_analyze, "_plan_queue_patched", False))
    plan_state = getattr(inherited_analyze, "__globals__", {}).get("_compact_state")
    if plan_queue_wrapped and not callable(plan_state):
        raise RuntimeError("Stage 1 cannot audit the inherited plan queue")

    description = getattr(tool_agent_module, "_PYTHON_TOOL_DESCRIPTION", None)
    if type(description) is not str or not description:
        description = "Run one ephemeral Python snippet against the current game state."
    base_schema = [{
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
    }]
    installed_schema = tool_schema(base_schema)

    session_cls = solver_module._HarnessGameSession
    context = getattr(session_cls, "_qwen38_stage1_context_holder", None)
    replacement = _Context(Path(artifact_root) if artifact_root is not None else None)
    if not isinstance(context, _ContextHolder):
        context = _ContextHolder(replacement)
        session_cls._qwen38_stage1_context_holder = context
    else:
        context.context = replacement
    dispatch_type = getattr(tool_agent_module, "_ToolDispatchResult")
    image_mode_probe = getattr(
        tool_agent_module, "current_grid_image_enabled", None
    )

    def expected_request_images() -> int:
        if not callable(image_mode_probe):
            raise RuntimeError("pinned current_grid_image_enabled() is unavailable")
        enabled = image_mode_probe()
        if type(enabled) is not bool:
            raise RuntimeError(
                "pinned current_grid_image_enabled() must return an exact boolean"
            )
        return 1 if enabled else 0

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

        def _record_attempt(self, event: dict[str, Any]) -> None:
            state = self._stage1_session_state
            if state.attempt_path is None:
                raise RuntimeError("Stage 1 attempt authority is unavailable")
            try:
                _append_jsonl(state.attempt_path, event)
                context.append_event(state, "model_attempt", copy.deepcopy(event))
            except Exception:
                _mark_invalid(context, state, "attempt_event")
                raise
            if state.current_turn is not None:
                state.current_turn.setdefault("_attempt_statuses", []).append(event["status"])

        def _finalize_pending_attempt(self, status: str | None = None) -> None:
            pending = getattr(self, "_stage1_pending_attempt", None)
            if type(pending) is not dict:
                return
            if status is not None:
                pending["status"] = status
            self._record_attempt(pending)
            self._stage1_pending_attempt = None

        def _persistent_history_messages(
            self,
            messages: list[dict[str, Any]],
            **kwargs: Any,
        ) -> list[dict[str, Any]]:
            # This virtual seam is called by the pinned harness immediately
            # before it assigns `_history_messages`.  Strip the now-finished
            # active image here, not after the next request has been built.
            canonical = _canonical_persistent_history(messages)
            history = super()._persistent_history_messages(canonical, **kwargs)
            return _canonical_persistent_history(history)

        def _chat_completion(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            state = getattr(self, "_stage1_session_state", None)
            if state is not None and state.initialized and state.current_turn is not None:
                messages = _canonical_outbound_messages(
                    messages,
                    active_turn_token=getattr(
                        self, "_stage1_active_user_token", ""
                    ),
                    expected_images=expected_request_images(),
                )
            if kwargs.get("tools") is None:
                return super()._chat_completion(messages, **kwargs)
            if state is None or not state.initialized or state.current_turn is None:
                result = super()._chat_completion(messages, **kwargs)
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
                return result
            self._finalize_pending_attempt()
            attempt_index = int(getattr(self, "_stage1_attempt_index", 0))
            request_sequence = context.reserve_sequence()
            try:
                result = super()._chat_completion(messages, **kwargs)
            except Exception:
                self._record_attempt(
                    {
                        "schema_version": 1,
                        "event_type": "model_attempt",
                        "session_id": state.session_id,
                        "game_id": state.game_id,
                        "turn_id": state.current_turn["turn_id"],
                        "attempt_index": attempt_index,
                        "attempt_kind": _attempt_kind(attempt_index, messages),
                        "request_sequence": request_sequence,
                        "response_sequence": None,
                        "raw_response_present": False,
                        "status": "request_error",
                        "call_source": "none",
                    }
                )
                self._stage1_attempt_index = attempt_index + 1
                raise
            response_sequence = context.reserve_sequence()
            prepared = prepare_tool_calls(
                getattr(result, "message", None),
                update_already_seen=bool(getattr(self, "_stage1_update_seen", False)),
            )
            event = {
                "schema_version": 1,
                "event_type": "model_attempt",
                "session_id": state.session_id,
                "game_id": state.game_id,
                "turn_id": state.current_turn["turn_id"],
                "attempt_index": attempt_index,
                "attempt_kind": _attempt_kind(attempt_index, messages),
                "request_sequence": request_sequence,
                "response_sequence": response_sequence,
                "raw_response_present": True,
                "status": (
                    "unknown_tool"
                    if prepared.poisoned
                    and any("unknown tool:" in error for error in prepared.errors)
                    else "invalid_python"
                    if prepared.poisoned
                    and any("invalid Python:" in error for error in prepared.errors)
                    else "schema_rejected"
                    if prepared.poisoned
                    else "missing_tool_call"
                    if prepared.source == "none"
                    else "valid_tool_call"
                ),
                "call_source": prepared.source,
            }
            if prepared.source != "none":
                message = dict(getattr(result, "message", {}) or {})
                message["tool_calls"] = [copy.deepcopy(call) for call in prepared.tool_calls]
                result.message = message
                self._stage1_dispatch_queue = [not prepared.poisoned] * len(prepared.tool_calls)
                self._stage1_last_call_source = prepared.source
                self._stage1_last_prepare_errors = prepared.errors
                if prepared.update_count:
                    self._stage1_update_seen = True
            state.current_turn["finalization_sequence"] = context.reserve_sequence()
            self._stage1_attempt_index = attempt_index + 1
            self._stage1_active_attempt_index = attempt_index
            if event["status"] in {"schema_rejected", "missing_tool_call"}:
                self._record_attempt(event)
                self._stage1_pending_attempt = None
            else:
                self._stage1_pending_attempt = event
            return result

        def _dispatch_tool(self, state_path: Path, name: str, arguments: dict[str, Any]) -> Any:
            queue = getattr(self, "_stage1_dispatch_queue", None)
            if type(queue) is list and queue:
                allowed = bool(queue.pop(0))
                if not allowed:
                    return dispatch_error("Stage 1 response rejected before dispatch")
            if str(name).strip() != "python":
                self._stage1_pending_status = "unknown_tool"
                result = super()._dispatch_tool(state_path, name, arguments)
                if not queue:
                    self._finalize_pending_attempt("unknown_tool")
                return result
            _TLS.attempt_index = getattr(self, "_stage1_active_attempt_index", None)
            try:
                result = super()._dispatch_tool(state_path, name, arguments)
            except Exception:
                state = getattr(self, "_stage1_session_state", None)
                turn = getattr(state, "current_turn", None)
                if type(turn) is dict and turn.get("executed_actions"):
                    self._finalize_pending_attempt("valid_tool_call")
                else:
                    self._finalize_pending_attempt(
                        getattr(self, "_stage1_pending_status", None)
                        or "valid_tool_call"
                    )
                raise
            finally:
                _TLS.attempt_index = None
            if not queue:
                self._finalize_pending_attempt(
                    getattr(self, "_stage1_pending_status", None) or "valid_tool_call"
                )
                self._stage1_pending_status = None
            return result

        def analyze(self, *args: Any, **kwargs: Any) -> Any:
            if not args:
                return super().analyze(*args, **kwargs)
            if plan_queue_wrapped:
                inherited_state = plan_state(self, runtime_dir=Path(args[0]).parent)
                queued = inherited_state.get("queue")
                if type(queued) is not list:
                    raise RuntimeError("Stage 1 inherited plan queue state is invalid")
                if queued:
                    inherited_state["queue"] = []
                    inherited_state["queue_report"] = (
                        "PLAN QUEUE DISABLED: Stage 1 requires each action to be model-authorized."
                    )
            self._ensure_session(Path(args[0]))
            state = self._stage1_session_state
            if not state.initialized:
                return super().analyze(*args, **kwargs)
            if state.pending_terminal_turn is not None:
                _mark_invalid(context, state, "analyze_before_auto_reset")
                raise RuntimeError("Stage 1 requires auto-reset before analyzer continuation")
            self._stage1_dispatch_queue = []
            self._stage1_update_seen = False
            self._stage1_last_call_source = "none"
            self._stage1_last_prepare_errors = ()
            self._stage1_attempt_index = 0
            self._stage1_pending_attempt = None
            self._stage1_pending_status = None
            self._stage1_active_attempt_index = None
            self._stage1_active_user_token = secrets.token_hex(16)
            state.current_turn = _new_turn(state)
            context.append_event(
                state,
                "invocation_start",
                {
                    "turn_id": state.current_turn["turn_id"],
                    "terminal": bool(state.last_terminal),
                },
            )
            try:
                result = super().analyze(*args, **kwargs)
                self._finalize_pending_attempt()
                turn = state.current_turn
                if turn["finalization_sequence"] is None:
                    turn["finalization_sequence"] = context.reserve_sequence()
                accepted = turn["accepted_attempt_index"]
                statuses = turn.get("_attempt_statuses", [])
                if (
                    accepted is not None
                    and not turn["executed_actions"]
                    and any(status != "valid_tool_call" for status in statuses[accepted + 1 :])
                ):
                    prior = turn.get("_ledger_before_update")
                    if isinstance(prior, TypedStateLedger):
                        state.ledger = prior
                    turn["accepted_update"] = None
                    turn["accepted_attempt_index"] = None
                turn["terminal"] = bool(turn.get("_terminal_after_action", False))
                state.last_terminal = bool(turn["terminal"])
                if turn.get("_game_over_after_action"):
                    if state.pending_terminal_turn is not None:
                        raise RuntimeError("Stage 1 already has a pending game-over turn")
                    state.pending_terminal_turn = turn
                else:
                    _finalize_turn_authority(context, state, turn)
                if result is None:
                    _mark_invalid(context, state, "analyze_returned_none")
                return result
            except Exception:
                self._finalize_pending_attempt()
                turn = state.current_turn
                if turn is not None and turn.get("executed_actions"):
                    if turn["finalization_sequence"] is None:
                        turn["finalization_sequence"] = context.reserve_sequence()
                    turn["terminal"] = bool(turn.get("_terminal_after_action", False))
                    state.last_terminal = bool(turn["terminal"])
                    if turn.get("_game_over_after_action"):
                        state.pending_terminal_turn = turn
                    else:
                        _finalize_turn_authority(context, state, turn)
                _mark_invalid(context, state, "analyze")
                raise
            finally:
                try:
                    self._history_messages = _canonical_persistent_history(
                        getattr(self, "_history_messages", [])
                    )
                except Exception:
                    _mark_invalid(context, state, "history_image_persistence")
                    raise
                finally:
                    self._stage1_active_user_token = None
                    state.current_turn = None

        def _build_user_message(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            message = super()._build_user_message(*args, **kwargs)
            state = getattr(self, "_stage1_session_state", None)
            if state is None or state.current_turn is None:
                return message
            token = getattr(self, "_stage1_active_user_token", None)
            if type(token) is not str or not token:
                raise RuntimeError("Stage 1 active user marker is unavailable")
            if type(message) is not dict:
                raise ValueError("pinned user message must be an exact dictionary")
            return _ActiveUserMessage(message, token)

        def _build_user_prompt(self, *args: Any, **kwargs: Any) -> str:
            # Clear before the base renderer runs: filtering after rendering is
            # too late for legacy Goal/Action/Plan bullets on this request.
            self._summarized_knowledge = {}
            prompt = super()._build_user_prompt(*args, **kwargs)
            lines: list[str] = []
            suppress_legacy_block = False
            legacy_prefixes = (
                "- goal model:",
                "- action model:",
                "- recent observations:",
                "- open questions:",
                "- plan:",
                "- cross-level",
            )
            for line in str(prompt).splitlines():
                lowered = line.strip().lower()
                if "working world model carried" in lowered:
                    suppress_legacy_block = True
                    continue
                if suppress_legacy_block and lowered.startswith("only tool:"):
                    suppress_legacy_block = False
                if suppress_legacy_block:
                    continue
                if (
                    "world model" in lowered
                    or "helpful optional prefixes" in lowered
                    or lowered.startswith(legacy_prefixes)
                ):
                    continue
                lines.append(line)
            lines = [
                line.replace(
                    "`current_frame` and `action(actions)`",
                    "`current_frame`, read-only `agent_state`, `evidence_query(query, params)`, and `action(actions)`",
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
                    (
                        "Use `evidence_query(query, params)` for bounded host evidence. Query/params: "
                        "frame={frame_indices}; transition={transition_indices}; "
                        "repeated_states={frame_index,limit}; "
                        "prior_actions={before_transition,limit,action,before_state,role}; "
                        "changes={start_transition,end_transition,limit}; "
                        "ineffective_loops={before_transition,limit,max_period,min_repeats,scan_limit}; "
                        "contradictions={before_transition,limit}. Read `evidence_snapshot_revision` in Python."
                    ),
                    f"STAGE1_AGENT_STATE {block}",
                ]
            )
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
                self._stage1_pending_status = "invalid_python"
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
                    self._stage1_pending_status = "schema_rejected"
                    return dispatch_error(f"state_update rejected: {'; '.join(applied.errors)}")
                state.provisional = shadow

            _TLS.transaction = state
            _TLS.context = context
            _TLS.pending_update = copy.deepcopy(update) if type(update) is dict else None
            _TLS.action_seen = False
            try:
                try:
                    dispatched = super()._run_python_tool(state_path, {"code": code})
                except Exception:
                    turn = state.current_turn
                    action_seen = bool(getattr(_TLS, "action_seen", False)) or bool(
                        type(turn) is dict and turn.get("executed_actions")
                    )
                    if shadow is not None and action_seen:
                        if turn is not None and turn["accepted_update"] is None:
                            turn["_ledger_before_update"] = copy.deepcopy(state.ledger)
                            turn["accepted_update"] = copy.deepcopy(update)
                            turn["accepted_attempt_index"] = getattr(
                                _TLS, "attempt_index", None
                            )
                        state.ledger = shadow
                    try:
                        context.append_event(
                            state,
                            "execution_failure",
                            {
                                "turn_id": turn["turn_id"] if turn is not None else None,
                                "attempt_index": getattr(_TLS, "attempt_index", None),
                                "after_action": action_seen,
                            },
                        )
                    except Exception:
                        _mark_invalid(context, state, "execution_failure_event")
                    raise
                action_seen = bool(getattr(_TLS, "action_seen", False)) or bool(
                    getattr(dispatched, "step_executed", False)
                )
                try:
                    payload = json.loads(dispatched.content)
                except Exception:
                    payload = {"tool_result": str(dispatched.content)}
                pre_action_failure = bool(payload.get("error")) and not action_seen
                if shadow is not None and not pre_action_failure:
                    turn = state.current_turn
                    if turn is not None and turn["accepted_update"] is None:
                        turn["_ledger_before_update"] = copy.deepcopy(state.ledger)
                        turn["accepted_update"] = copy.deepcopy(update)
                        turn["accepted_attempt_index"] = getattr(
                            _TLS, "attempt_index", None
                        )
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
                _TLS.context = None
                _TLS.pending_update = None
                _TLS.action_seen = False

    for method_name in (
        "_ensure_session",
        "_tools",
        "_chat_completion",
        "_dispatch_tool",
        "analyze",
        "_build_user_prompt",
        "_run_python_tool",
    ):
        original_method = getattr(base_agent, method_name, None)
        if original_method is not None:
            _forward_markers(getattr(_Stage1ToolAgent, method_name), original_method)

    _Stage1ToolAgent.__name__ = "Stage1ToolAgent"
    _Stage1ToolAgent.__qualname__ = "Stage1ToolAgent"
    global Stage1ToolAgent
    Stage1ToolAgent = _Stage1ToolAgent
    tool_agent_module.ToolAgent = _Stage1ToolAgent
    solver_module.ToolAgent = _Stage1ToolAgent
    _patch_bootstrap(sandbox_module)
    _wrap_sandbox(tool_agent_module, sandbox_module)
    _install_solver_wrappers(context, solver_module)
    tool_agent_module._QWEN38_STAGE1_INSTALLATION = {
        "schema_version": 1,
        "source_sha256": source_sha256,
        "tool_schema": copy.deepcopy(installed_schema),
        "patch_order": ["duck_patches", "behavior_probe", "stage1", "pc_driver"],
        "transfer_explorer_allowed": False,
        "plan_queue_direct_actions_allowed": False,
        "plan_queue_wrapper_observed": plan_queue_wrapped,
    }
    return True


__all__ = [
    "PreparedToolCalls",
    "Stage1ToolAgent",
    "install",
    "prepare_tool_calls",
    "tool_schema",
]
