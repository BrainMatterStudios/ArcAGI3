"""Helpers for provider-specific OpenAI-compatible requests."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any


REQUEST_CONTROLS_V1_ENV = "LOCAL_ANALYZER_REQUEST_CONTROLS_V1"
_REQUEST_CONTROL_KEYS = frozenset({
    "enabled",
    "reasoning_effort",
    "max_output_tokens",
    "token_trace",
    "prompt_reply_reserve_tokens",
})
_REASONING_EFFORTS = frozenset({"inherit", "xhigh", "medium", "low"})
_OUTPUT_TOKEN_CAPS = frozenset({4096, 8192})
_TOKEN_TRACES = frozenset({"disabled", "exact_vllm_token_ids_v1"})


@dataclass(frozen=True, slots=True)
class RequestControlsV1:
    """Exact scored-client copy of the immutable request-control contract."""

    enabled: bool
    reasoning_effort: str
    max_output_tokens: int | None
    token_trace: str
    prompt_reply_reserve_tokens: int

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be an exact bool")
        if (
            type(self.reasoning_effort) is not str
            or self.reasoning_effort not in _REASONING_EFFORTS
        ):
            raise ValueError("reasoning_effort is invalid")
        if self.max_output_tokens is not None and (
            type(self.max_output_tokens) is not int
            or self.max_output_tokens not in _OUTPUT_TOKEN_CAPS
        ):
            raise ValueError("max_output_tokens is invalid")
        if type(self.token_trace) is not str or self.token_trace not in _TOKEN_TRACES:
            raise ValueError("token_trace is invalid")
        if (
            type(self.prompt_reply_reserve_tokens) is not int
            or self.prompt_reply_reserve_tokens != 512
        ):
            raise ValueError("prompt_reply_reserve_tokens must be exactly 512")
        if not self.enabled and (
            self.reasoning_effort != "inherit"
            or self.max_output_tokens is not None
            or self.token_trace != "disabled"
        ):
            raise ValueError("disabled request controls must preserve inherited settings")

    def to_dict(self) -> dict[str, object]:
        if type(self) is not RequestControlsV1:
            raise ValueError("request control subclasses are not accepted")
        return {
            "enabled": self.enabled,
            "reasoning_effort": self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
            "token_trace": self.token_trace,
            "prompt_reply_reserve_tokens": self.prompt_reply_reserve_tokens,
        }


def load_request_controls_v1_from_environment() -> RequestControlsV1 | None:
    """Load the one canonical controlled-arm input; absence is exact legacy."""
    if REQUEST_CONTROLS_V1_ENV not in os.environ:
        return None
    raw = os.environ[REQUEST_CONTROLS_V1_ENV]
    try:
        payload = json.loads(raw)
        if type(payload) is not dict or set(payload) != _REQUEST_CONTROL_KEYS:
            raise ValueError("must be an exact object with exact keys")
        if any(type(key) is not str for key in payload):
            raise ValueError("keys must be exact strings")
        control = RequestControlsV1(
            enabled=payload["enabled"],
            reasoning_effort=payload["reasoning_effort"],
            max_output_tokens=payload["max_output_tokens"],
            token_trace=payload["token_trace"],
            prompt_reply_reserve_tokens=payload["prompt_reply_reserve_tokens"],
        )
        canonical = json.dumps(
            control.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        if raw != canonical:
            raise ValueError("must use the exact canonical JSON encoding")
        return control
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{REQUEST_CONTROLS_V1_ENV} is invalid: {exc}") from exc


def normalize_provider(value: str | None) -> str:
    provider = str(value or "").strip().lower()
    if provider in {"", "openai", "openai-compatible", "compat"}:
        return "vllm"
    if provider in {"openrouter", "router"}:
        return "openrouter"
    return provider


def build_headers(
    *,
    provider: str,
    api_key: str,
    referer: str = "",
    title: str = "",
) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    normalized = normalize_provider(provider)
    if normalized == "openrouter":
        if referer:
            headers["HTTP-Referer"] = referer
        if title:
            headers["X-Title"] = title
    return headers


def build_chat_payload(
    *,
    provider: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int | None,
    temperature: float,
    top_p: float,
    top_k: int,
    thinking: bool,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    seed: int | None = None,
    request_controls_v1: RequestControlsV1 | None = None,
) -> dict[str, Any]:
    effective_max_tokens = max_tokens
    if request_controls_v1 is not None:
        if type(request_controls_v1) is not RequestControlsV1:
            raise ValueError("request_controls_v1 must be an exact RequestControlsV1")
        if request_controls_v1.enabled:
            if max_tokens is not None:
                raise ValueError("controlled request cannot also set legacy max_tokens")
            effective_max_tokens = request_controls_v1.max_output_tokens

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": temperature,
        "top_p": top_p,
    }
    if effective_max_tokens is not None:
        payload["max_tokens"] = effective_max_tokens
    if tools:
        payload["tools"] = tools
        if tool_choice:
            payload["tool_choice"] = tool_choice

    normalized = normalize_provider(provider)
    if normalized == "vllm":
        if top_k > 0:
            payload["top_k"] = top_k
        chat_template_kwargs: dict[str, Any] = {"enable_thinking": bool(thinking)}
        if (
            request_controls_v1 is not None
            and request_controls_v1.enabled
            and request_controls_v1.reasoning_effort != "inherit"
        ):
            chat_template_kwargs["reasoning_effort"] = request_controls_v1.reasoning_effort
        payload["chat_template_kwargs"] = chat_template_kwargs
        if seed is not None and seed >= 0:
            payload["seed"] = seed
        if (
            request_controls_v1 is not None
            and request_controls_v1.enabled
            and request_controls_v1.token_trace == "exact_vllm_token_ids_v1"
        ):
            payload["return_token_ids"] = True

    return payload


def extract_exact_vllm_token_ids_v1(
    request_payload: object,
    response_payload: object,
) -> dict[str, object]:
    """Validate vLLM 0.19's native non-streaming token-ID response.

    Exact trace mode intentionally has no tokenizer-based or text-based
    fallback.  A malformed or incomplete server response invalidates the
    request rather than silently changing the capture protocol.
    """
    def invalid() -> None:
        raise ValueError("exact server token trace is invalid")

    def token_array(value: object) -> list[int]:
        if (
            type(value) is not list
            or len(value) > 65_536
            or any(type(token) is not int or token < 0 for token in value)
        ):
            invalid()
        return list(value)

    def count(value: object) -> int:
        if type(value) is not int or value < 0:
            invalid()
        return value

    if (
        type(request_payload) is not dict
        or request_payload.get("stream") is not False
        or request_payload.get("return_token_ids") is not True
        or type(response_payload) is not dict
    ):
        invalid()
    response_id = response_payload.get("id")
    if type(response_id) is not str or not response_id:
        invalid()
    prompt_ids = token_array(response_payload.get("prompt_token_ids"))
    choices = response_payload.get("choices")
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        invalid()
    choice = choices[0]
    if type(choice.get("index")) is not int or choice.get("index") != 0:
        invalid()
    generated_ids = token_array(choice.get("token_ids"))
    finish_reason = choice.get("finish_reason")
    if type(finish_reason) is not str or not finish_reason:
        invalid()
    usage = response_payload.get("usage")
    if type(usage) is not dict:
        invalid()
    prompt_tokens = count(usage.get("prompt_tokens"))
    completion_tokens = count(usage.get("completion_tokens"))
    total_tokens = count(usage.get("total_tokens"))
    if (
        len(prompt_ids) != prompt_tokens
        or len(generated_ids) != completion_tokens
        or total_tokens != prompt_tokens + completion_tokens
    ):
        invalid()
    return {
        "response_id": response_id,
        "choice_index": 0,
        "raw_prompt_token_ids": prompt_ids,
        "raw_generated_token_ids": generated_ids,
        "finish_reason": finish_reason,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }
