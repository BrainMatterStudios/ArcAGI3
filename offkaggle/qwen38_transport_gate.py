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
_SCORED_TOOL_SCHEMA_SHA256 = "259b74e297c3ac5bf018d43c8f14dc217807a3e4423468ea4d318f0528b035a7"
_EXPECTED_SCHEMA_REJECTIONS = {
    "nested_high": {
        "message": (
            "Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low."
        ),
        "message_sha256": "cffc8093ad71bc8597dadcdaf30c7e89c925000434366a36d95ec1608afa6b31",
    },
}
EXPECTED_TOP_LEVEL_REASONING_EFFORT_SCHEMA_AUTHORITY_V1 = {
    "schema_version": 1,
    "runtime_versions": {
        "vllm": "0.19.0", "fastapi": "0.141.1", "pydantic": "2.13.4",
    },
    "field": "reasoning_effort",
    "allowed_values": ["none", "low", "medium", "high"],
    "rejected_value": "xhigh",
    "validation": {
        "loc": ["reasoning_effort"], "type": "literal_error", "input": "xhigh",
    },
}
TOP_LEVEL_REASONING_EFFORT_SCHEMA_AUTHORITY_SHA256 = (
    "14965e12cc2ec99e4987dfd8e3a7739b4475c33c30576310b2c5e7325eaff376"
)
_TOP_LEVEL_XHIGH_ENVELOPE_SHA256 = "1691ab1a704e7a9e03dcfd6a382195dfef80b1df7bbba3fba6b0456b3178b647"
_MAX_TOP_LEVEL_ERROR_MESSAGE_BYTES = 4096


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
    """Safe copy of the exact scored client's Python-tool declaration."""
    try:
        from run_wave import registered_tool_schema
    except ModuleNotFoundError:
        from offkaggle.run_wave import registered_tool_schema
    schema = registered_tool_schema()
    if hashlib.sha256(_canonical_bytes(schema)).hexdigest() != _SCORED_TOOL_SCHEMA_SHA256:
        raise RuntimeError("shipped tool schema no longer matches frozen digest")
    return copy.deepcopy(schema)


def scored_tools_fixture_sha256() -> str:
    """Frozen independently checked digest for the scored tool declaration."""
    return _SCORED_TOOL_SCHEMA_SHA256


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
    payload["messages"][-1]["content"] = [content[0]]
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


def _require_top_level_schema_authority(value: object) -> str:
    if type(value) is not dict or set(value) != {
        "schema_authority", "schema_authority_sha256",
    }:
        raise RuntimeError("top-level schema authority is invalid")
    authority = value.get("schema_authority")
    claimed_digest = value.get("schema_authority_sha256")
    actual_digest = hashlib.sha256(_canonical_bytes(authority)).hexdigest()
    if (
        authority != EXPECTED_TOP_LEVEL_REASONING_EFFORT_SCHEMA_AUTHORITY_V1
        or claimed_digest != TOP_LEVEL_REASONING_EFFORT_SCHEMA_AUTHORITY_SHA256
        or actual_digest != TOP_LEVEL_REASONING_EFFORT_SCHEMA_AUTHORITY_SHA256
    ):
        raise RuntimeError("top-level schema authority is invalid")
    return actual_digest


def _runtime_top_level_schema_authority_v1() -> dict[str, object]:
    """Derive the authority inside the pinned vLLM runtime, never from a caller."""
    import importlib.metadata

    from pydantic import ValidationError
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    payload = {
        "model": "validation-probe",
        "messages": [{"role": "user", "content": "validation probe"}],
        "reasoning_effort": "xhigh",
    }
    try:
        ChatCompletionRequest.model_validate(payload)
    except ValidationError as error:
        errors = error.errors()
    else:
        raise RuntimeError("vLLM accepted top-level xhigh")
    if (len(errors) != 1
            or tuple(errors[0].get("loc", ())) != ("reasoning_effort",)
            or errors[0].get("type") != "literal_error"
            or errors[0].get("input") != "xhigh"):
        raise RuntimeError("vLLM schema authority did not isolate top-level xhigh")

    def enum_candidates(value: object) -> list[list[str]]:
        if type(value) is dict:
            candidates = ([list(value["enum"])] if (
                type(value.get("enum")) is list
                and all(type(item) is str for item in value["enum"])
            ) else [])
            for item in value.values():
                candidates.extend(enum_candidates(item))
            return candidates
        if type(value) is list:
            return [candidate for item in value for candidate in enum_candidates(item)]
        return []

    allowed_values = enum_candidates(
        ChatCompletionRequest.model_json_schema().get("properties", {}).get(
            "reasoning_effort"))
    if allowed_values != [["none", "low", "medium", "high"]]:
        raise RuntimeError("vLLM reasoning_effort enum changed")
    authority = {
        "schema_version": 1,
        "runtime_versions": {
            "vllm": importlib.metadata.version("vllm"),
            "fastapi": importlib.metadata.version("fastapi"),
            "pydantic": importlib.metadata.version("pydantic"),
        },
        "field": "reasoning_effort",
        "allowed_values": allowed_values[0],
        "rejected_value": "xhigh",
        "validation": {
            "loc": ["reasoning_effort"],
            "type": "literal_error",
            "input": "xhigh",
        },
    }
    return {
        "schema_authority": authority,
        "schema_authority_sha256": hashlib.sha256(_canonical_bytes(authority)).hexdigest(),
    }


def _semantic_schema_rejection(
    expected_rejection: str, status: int, body: object,
) -> dict[str, object]:
    """Require the pinned vLLM envelope and control-specific safe reason."""
    if status != 400 or _contains_token_fields(body) or type(body) is not dict:
        raise RuntimeError("semantic schema rejection was not returned")
    error = body.get("error")
    expected_error_type = (
        "BadRequestError" if expected_rejection == "nested_high" else "Bad Request"
    )
    if (
        set(body) != {"error"}
        or type(error) is not dict
        or set(error) != {"message", "type", "param", "code"}
        or error.get("type") != expected_error_type
        or error.get("param") is not None
        or error.get("code") != 400
    ):
        raise RuntimeError("semantic schema rejection was not returned")
    message = error.get("message")
    if expected_rejection == "nested_high":
        expected = _EXPECTED_SCHEMA_REJECTIONS[expected_rejection]
        if (
            message != expected["message"]
            or hashlib.sha256(message.encode("utf-8")).hexdigest()
            != expected["message_sha256"]
        ):
            raise RuntimeError("semantic schema rejection was not returned")
        digest = expected["message_sha256"]
    elif expected_rejection == "top_level_xhigh":
        if (
            type(message) is not str
            or len(message.encode("utf-8")) > _MAX_TOP_LEVEL_ERROR_MESSAGE_BYTES
        ):
            raise RuntimeError("semantic schema rejection was not returned")
        digest = _TOP_LEVEL_XHIGH_ENVELOPE_SHA256
    else:
        raise RuntimeError("semantic schema rejection was not returned")
    return {
        "status": status,
        "schema_error_sha256": digest,
    }


def _strict_receipt(receipt: dict[str, object]) -> dict[str, object]:
    """Enforce the intentionally small receipt schema before returning it."""
    expected_keys = {
        "schema_version", "gate", "identity", "identity_sha256", "bad_bearer_statuses",
        "top_level_schema_authority_sha256", "top_level_low", "top_level_xhigh",
        "vision_prompt_differs_from_text_only",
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
    schema_authority_sha256 = _require_top_level_schema_authority(
        _runtime_top_level_schema_authority_v1())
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
        high_rejection = _semantic_schema_rejection("nested_high", high_status, high_body)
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
    top_level_low = copy.deepcopy(payload_sets["first_text"]["omit"])
    top_level_xhigh = copy.deepcopy(payload_sets["first_text"]["omit"])
    top_level_low["reasoning_effort"] = "low"
    top_level_xhigh["reasoning_effort"] = "xhigh"
    comparable_low = copy.deepcopy(top_level_low)
    comparable_xhigh = copy.deepcopy(top_level_xhigh)
    comparable_low["reasoning_effort"] = comparable_xhigh["reasoning_effort"]
    if comparable_low != comparable_xhigh:
        raise RuntimeError("top-level control payloads differ beyond reasoning_effort")
    top_level_low_status, top_level_low_response = client.request(
        "POST", "/v1/chat/completions", top_level_low, auth_mode="valid",
    )
    if top_level_low_status < 200 or top_level_low_status >= 300:
        raise RuntimeError("allowed top-level reasoning_effort did not return success")
    top_level_low_ids = _exact_prompt_ids(extractor, top_level_low, top_level_low_response)
    top_level_status, top_level_body = client.request(
        "POST", "/v1/chat/completions", top_level_xhigh, auth_mode="valid",
    )
    top_level_rejection = _semantic_schema_rejection(
        "top_level_xhigh", top_level_status, top_level_body,
    )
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
        "bad_bearer_statuses": bad_bearer_statuses,
        "top_level_schema_authority_sha256": schema_authority_sha256,
        "top_level_low": {
            "status": top_level_low_status,
            "prompt_token_count": len(top_level_low_ids),
            "prompt_token_sha256": _digest_prompt_ids(top_level_low_ids),
        },
        "top_level_xhigh": top_level_rejection,
        "vision_prompt_differs_from_text_only": True,
        "vision_text_only_prompt_token_count": len(vision_text_only_ids),
        "vision_text_only_prompt_token_sha256": _digest_prompt_ids(vision_text_only_ids),
        "histories": outcomes,
    })


__all__ = [
    "CHAT_TEMPLATE_SHA256", "EXPECTED_SERVER_IDENTITY_V1",
    "EXPECTED_TOP_LEVEL_REASONING_EFFORT_SCHEMA_AUTHORITY_V1", "FLASHINFER_VERSION",
    "LoopbackClient", "MODEL_REVISION", "SERVED_MODEL_NAME", "TOKENIZER_SHA256",
    "RGB_GRID_PNG_DATA_URL", "TOP_LEVEL_REASONING_EFFORT_SCHEMA_AUTHORITY_SHA256",
    "TORCH_VERSION", "VLLM_VERSION", "expected_identity_sha256", "gate_payloads",
    "scored_tools_fixture", "scored_tools_fixture_sha256", "vision_text_only_payload",
    "run_transport_gate",
]
