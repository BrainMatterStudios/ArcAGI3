"""Local-only transport evidence for Qwen3.8 request-control validation.

This module deliberately contains no Modal, model, endpoint, or secret setup.
The caller supplies a loopback client whose authenticated state stays outside
the receipt.  Only fixed identifiers, statuses, counts, and digests escape.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable
from typing import Protocol


MODEL_REVISION = "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
TOKENIZER_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
CHAT_TEMPLATE_SHA256 = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"
VLLM_VERSION = "0.19.0"
TORCH_VERSION = "2.10.0"
FLASHINFER_VERSION = "0.6.6"
SERVED_MODEL_NAME = "Qwen/Qwen3.8-27B-FP8"

# These are preregistered constants, not values derived from the running
# snapshot.  The remote gate compares the realized server identity against
# this exact object before it accepts any token evidence.
EXPECTED_SERVER_IDENTITY_V1: dict[str, object] = {
    "model_revision": MODEL_REVISION,
    "tokenizer_sha256": TOKENIZER_SHA256,
    "chat_template_sha256": CHAT_TEMPLATE_SHA256,
    "runtime_versions": {
        "vllm": VLLM_VERSION,
        "torch": TORCH_VERSION,
        "flashinfer": FLASHINFER_VERSION,
    },
    "reasoning_parser": "qwen3",
    "tool_parser": "qwen3_coder",
    "default_chat_template_kwargs": {"preserve_thinking": True},
    "max_model_len": 65536,
    "kv_cache_dtype": "auto",
    "mtp": {"enabled": False, "num_speculative_tokens": 0},
}

RGB_GRID_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAF0lEQVR4nGP8//+//BQG"
    "hp82hv/vMAAANt0G83UmpZEAAAAASUVORK5CYII="
)
_EFFORTS = ("omit", "xhigh", "medium", "low")
_HISTORY_NAMES = ("first_text", "first_vision_png", "continuation", "tool_history")


class LoopbackClient(Protocol):
    """Minimal authenticated loopback transport; no URL or bearer is exposed."""

    def request(
        self, method: str, path: str, payload: object, *, auth_mode: str,
    ) -> tuple[int, object]: ...


TokenExtractor = Callable[[object, object], dict[str, object]]


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def expected_identity_sha256() -> str:
    """Stable digest of the independently frozen identity contract."""
    return hashlib.sha256(_canonical_bytes(EXPECTED_SERVER_IDENTITY_V1)).hexdigest()


def scored_tools_fixture() -> list[dict[str, object]]:
    """Safe copy of the scored client's sole Python-tool declaration."""
    return [{
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Run one ephemeral Python snippet against preloaded ASCII game state. "
                "Available globals: `current_frame`, `previous_frame`, `history`, "
                "`transitions`, `last_transition`, `valid_actions`, `last_action_result`, "
                "and `action(actions)` for executing one or more real environment actions."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": (
                    "Python code to run. The snippet is ephemeral and is not saved across tool calls."
                )}},
                "required": ["code"],
            },
        },
    }]


def _base_payload(messages: list[dict[str, object]]) -> dict[str, object]:
    """Scored vLLM envelope plus the narrow native-token trace opt-in."""
    return {
        "model": SERVED_MODEL_NAME,
        "messages": messages,
        "stream": False,
        "return_token_ids": True,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 1,
        "tools": scored_tools_fixture(),
        "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": True},
    }


def _history_payloads() -> dict[str, dict[str, object]]:
    system = {"role": "system", "content": "You are an ARC analyzer. Work carefully."}
    tool_history = _base_payload([
        system,
        {"role": "user", "content": "request a small calculation"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_gate_1", "type": "function",
            "function": {"name": "python", "arguments": '{"code":"1 + 1"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_gate_1", "content": "2"},
        {"role": "user", "content": "tool-history"},
    ])
    return {
        "first_text": _base_payload([system, {"role": "user", "content": "first-text"}]),
        "first_vision_png": _base_payload([system, {"role": "user", "content": [
            {"type": "text", "text": "vision-png"},
            {"type": "image_url", "image_url": {"url": RGB_GRID_PNG_DATA_URL}},
        ]}]),
        "continuation": _base_payload([
            system,
            {"role": "user", "content": "begin a short exchange"},
            {"role": "assistant", "content": "acknowledged"},
            {"role": "user", "content": "continuation"},
        ]),
        "tool_history": tool_history,
    }


def vision_text_only_payload() -> dict[str, object]:
    """Scored-envelope no-image twin used to prove multimodal token expansion."""
    payload = copy.deepcopy(_history_payloads()["first_vision_png"])
    content = payload["messages"][-1]["content"]
    assert type(content) is list and type(content[0]) is dict
    payload["messages"][-1]["content"] = content[0]["text"]
    return payload


def gate_payloads() -> dict[str, dict[str, dict[str, object]]]:
    """Build independent OpenAI Chat Completions payloads for the gate."""
    result: dict[str, dict[str, dict[str, object]]] = {}
    for history, base in _history_payloads().items():
        efforts: dict[str, dict[str, object]] = {}
        for effort in (*_EFFORTS, "high"):
            payload = copy.deepcopy(base)
            if effort != "omit":
                payload["chat_template_kwargs"]["reasoning_effort"] = effort
            efforts[effort] = payload
        result[history] = efforts
    return result


def _contains_token_fields(value: object) -> bool:
    if type(value) is dict:
        return any(
            key in {"prompt_token_ids", "token_ids"} or _contains_token_fields(item)
            for key, item in value.items()
        )
    if type(value) is list:
        return any(_contains_token_fields(item) for item in value)
    return False


def _exact_prompt_ids(extractor: TokenExtractor, request: object, response: object) -> list[int]:
    evidence = extractor(request, response)
    if type(evidence) is not dict:
        raise RuntimeError("native prompt token ids were not returned")
    prompt_ids = evidence.get("raw_prompt_token_ids")
    if (type(prompt_ids) is not list
            or not prompt_ids
            or any(type(token) is not int or token < 0 for token in prompt_ids)):
        raise RuntimeError("nonempty native prompt token ids were not returned")
    return list(prompt_ids)


def _digest_prompt_ids(token_ids: list[int]) -> str:
    return hashlib.sha256(_canonical_bytes(token_ids)).hexdigest()


def _require_nonempty_identity(value: object) -> dict[str, object]:
    if type(value) is not dict or value != EXPECTED_SERVER_IDENTITY_V1:
        raise RuntimeError("identity does not match frozen constants")
    return copy.deepcopy(value)


def _semantic_schema_rejection(status: int, body: object) -> dict[str, object]:
    """Accept only the expected vLLM bad-request schema, never infrastructure errors."""
    if status != 400 or _contains_token_fields(body) or type(body) is not dict:
        raise RuntimeError("semantic schema rejection was not returned")
    error = body.get("error")
    if type(error) is dict:
        error_type = error.get("type")
        valid = error_type == "BadRequestError" and type(error.get("message")) is str
    else:
        error_type = body.get("type")
        valid = (
            set(body) == {"object", "message", "type", "param", "code"}
            and body.get("object") == "error"
            and error_type == "BadRequestError"
            and body.get("code") == 400
            and type(body.get("message")) is str
            and body.get("param") is None
        )
    if not valid:
        raise RuntimeError("semantic schema rejection was not returned")
    return {
        "status": status,
        "schema_error_sha256": hashlib.sha256(_canonical_bytes({
            "status": status, "type": error_type,
        })).hexdigest(),
    }


def _strict_receipt(receipt: dict[str, object]) -> dict[str, object]:
    """Enforce the intentionally small receipt schema before returning it."""
    expected_keys = {
        "schema_version", "gate", "identity", "identity_sha256", "bad_bearer_statuses",
        "top_level_xhigh", "vision_prompt_differs_from_text_only",
        "vision_text_only_prompt_token_count", "vision_text_only_prompt_token_sha256", "histories",
    }
    if set(receipt) != expected_keys or receipt["schema_version"] != 1:
        raise RuntimeError("transport receipt is invalid")
    histories = receipt["histories"]
    if type(histories) is not dict or set(histories) != set(_HISTORY_NAMES):
        raise RuntimeError("transport receipt is invalid")
    for outcome in histories.values():
        if type(outcome) is not dict or set(outcome) != {
            "accepted_statuses", "nested_high", "prompt_token_counts",
            "prompt_token_sha256", "omit_equals_xhigh", "medium_differs_from_omit",
            "low_differs_from_omit",
        }:
            raise RuntimeError("transport receipt is invalid")
    serialized = _canonical_bytes(receipt).decode("ascii")
    forbidden = (
        "data:image", "prompt_token_ids", "token_ids", "Authorization", "Bearer",
        "http://", "https://",
    )
    if any(item in serialized for item in forbidden):
        raise RuntimeError("transport receipt is not redacted")
    return receipt


def run_transport_gate(client: LoopbackClient, extractor: TokenExtractor) -> dict[str, object]:
    """Run the local transport checks and return redacted, native-ID evidence."""
    identity_status, identity = client.request("GET", "/v1/identity", None, auth_mode="valid")
    if identity_status != 200:
        raise RuntimeError("identity endpoint did not return success")
    realized_identity = _require_nonempty_identity(identity)
    payload_sets = gate_payloads()
    bad_bearer_statuses: dict[str, int] = {}
    for auth_mode in ("invalid", "missing"):
        status, body = client.request(
            "POST", "/v1/chat/completions", payload_sets["first_text"]["omit"],
            auth_mode=auth_mode,
        )
        if status != 401 or _contains_token_fields(body):
            raise RuntimeError("bad bearer was not rejected without token evidence")
        bad_bearer_statuses[auth_mode] = status
    outcomes: dict[str, object] = {}
    for history in _HISTORY_NAMES:
        traces: dict[str, list[int]] = {}
        statuses: dict[str, int] = {}
        for effort in _EFFORTS:
            status, response = client.request(
                "POST", "/v1/chat/completions", payload_sets[history][effort], auth_mode="valid",
            )
            if status < 200 or status >= 300:
                raise RuntimeError("accepted nested effort did not return success")
            statuses[effort] = status
            traces[effort] = _exact_prompt_ids(extractor, payload_sets[history][effort], response)
        high_status, high_body = client.request(
            "POST", "/v1/chat/completions", payload_sets[history]["high"], auth_mode="valid",
        )
        high_rejection = _semantic_schema_rejection(high_status, high_body)
        if traces["omit"] != traces["xhigh"]:
            raise RuntimeError("omitted effort does not equal nested xhigh")
        if traces["omit"] == traces["medium"] or traces["omit"] == traces["low"]:
            raise RuntimeError("medium or low did not differ from omitted effort")
        outcomes[history] = {
            "accepted_statuses": statuses, "nested_high": high_rejection,
            "prompt_token_counts": {effort: len(traces[effort]) for effort in _EFFORTS},
            "prompt_token_sha256": {effort: _digest_prompt_ids(traces[effort]) for effort in _EFFORTS},
            "omit_equals_xhigh": True, "medium_differs_from_omit": True,
            "low_differs_from_omit": True,
        }
    top_level = copy.deepcopy(payload_sets["first_text"]["omit"])
    top_level["reasoning_effort"] = "xhigh"
    top_level_status, top_level_body = client.request(
        "POST", "/v1/chat/completions", top_level, auth_mode="valid",
    )
    top_level_rejection = _semantic_schema_rejection(top_level_status, top_level_body)
    vision_payload = payload_sets["first_vision_png"]["omit"]
    vision_text_payload = vision_text_only_payload()
    vision_status, vision_response = client.request(
        "POST", "/v1/chat/completions", vision_text_payload, auth_mode="valid",
    )
    if vision_status < 200 or vision_status >= 300:
        raise RuntimeError("vision text-only control did not return success")
    vision_text_only_ids = _exact_prompt_ids(extractor, vision_text_payload, vision_response)
    vision_ids_status, vision_ids_response = client.request(
        "POST", "/v1/chat/completions", vision_payload, auth_mode="valid",
    )
    if vision_ids_status < 200 or vision_ids_status >= 300:
        raise RuntimeError("vision multimodal evidence did not return success")
    vision_ids = _exact_prompt_ids(extractor, vision_payload, vision_ids_response)
    if vision_ids == vision_text_only_ids:
        raise RuntimeError("vision request did not prove multimodal token processing")
    return _strict_receipt({
        "schema_version": 1, "gate": "qwen38_vllm_transport_gate_v1",
        "identity": realized_identity, "identity_sha256": expected_identity_sha256(),
        "bad_bearer_statuses": bad_bearer_statuses, "top_level_xhigh": top_level_rejection,
        "vision_prompt_differs_from_text_only": True,
        "vision_text_only_prompt_token_count": len(vision_text_only_ids),
        "vision_text_only_prompt_token_sha256": _digest_prompt_ids(vision_text_only_ids),
        "histories": outcomes,
    })


__all__ = [
    "CHAT_TEMPLATE_SHA256", "EXPECTED_SERVER_IDENTITY_V1", "FLASHINFER_VERSION",
    "LoopbackClient", "MODEL_REVISION", "SERVED_MODEL_NAME", "TOKENIZER_SHA256",
    "RGB_GRID_PNG_DATA_URL", "TORCH_VERSION", "VLLM_VERSION", "expected_identity_sha256", "gate_payloads",
    "scored_tools_fixture", "vision_text_only_payload",
    "run_transport_gate",
]
