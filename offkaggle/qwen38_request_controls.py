"""Exact, immutable request controls for Qwen3.8 reasoning assays."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Literal


ReasoningEffort = Literal["inherit", "xhigh", "medium", "low"]
TokenTrace = Literal[
    "disabled",
    "exact_vllm_token_ids_v1",
    "exact_vllm_token_ids_and_diagnostics_v2",
]

_REASONING_EFFORTS = frozenset({"inherit", "xhigh", "medium", "low"})
_OUTPUT_TOKEN_CAPS = frozenset({4096, 8192})
_TOKEN_TRACES = frozenset({
    "disabled",
    "exact_vllm_token_ids_v1",
    "exact_vllm_token_ids_and_diagnostics_v2",
})
_CONTROL_KEYS = frozenset({
    "enabled",
    "reasoning_effort",
    "max_output_tokens",
    "token_trace",
    "prompt_reply_reserve_tokens",
})


@dataclass(frozen=True, slots=True)
class RequestControls:
    """A closed request-control value with no coercion or implicit defaults."""

    enabled: bool
    reasoning_effort: ReasoningEffort
    max_output_tokens: int | None
    token_trace: TokenTrace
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
        return request_controls_to_dict(self)

    @classmethod
    def from_dict(cls, payload: object) -> "RequestControls":
        if cls is not RequestControls:
            raise ValueError("request control subclasses are not accepted")
        return request_controls_from_dict(payload)

    @property
    def canonical_json(self) -> str:
        return canonical_request_controls_json(self)

    @property
    def sha256(self) -> str:
        return canonical_request_controls_sha256(self)

    def nested_request_controls(self) -> dict[str, str]:
        """Return only controls belonging inside ``chat_template_kwargs``."""
        _require_exact_control(self)
        if not self.enabled or self.reasoning_effort == "inherit":
            return {}
        return {"reasoning_effort": self.reasoning_effort}

    def top_level_request_controls(self) -> dict[str, int]:
        """Return only HTTP request controls; reasoning effort never belongs here."""
        _require_exact_control(self)
        if not self.enabled or self.max_output_tokens is None:
            return {}
        return {"max_tokens": self.max_output_tokens}

    def derive_request(self, base_request: object) -> dict[str, object]:
        """Derive a request without mutating or silently overriding its control fields."""
        _require_exact_control(self)
        if type(base_request) is not dict:
            raise ValueError("base request must be an exact dict")
        if any(type(key) is not str for key in base_request):
            raise ValueError("base request keys must be exact strings")
        if "reasoning_effort" in base_request:
            raise ValueError("top-level reasoning_effort is forbidden")
        if "max_tokens" in base_request:
            raise ValueError("base request already contains max_tokens")

        raw_nested = base_request.get("chat_template_kwargs")
        if raw_nested is not None:
            if type(raw_nested) is not dict:
                raise ValueError("chat_template_kwargs must be an exact dict")
            if any(type(key) is not str for key in raw_nested):
                raise ValueError("chat_template_kwargs keys must be exact strings")
            if "reasoning_effort" in raw_nested:
                raise ValueError("base request already contains reasoning_effort")

        derived = dict(base_request)
        nested_controls = self.nested_request_controls()
        if nested_controls:
            nested = {} if raw_nested is None else dict(raw_nested)
            nested.update(nested_controls)
            derived["chat_template_kwargs"] = nested
        derived.update(self.top_level_request_controls())
        return derived


def _require_exact_control(control: object) -> RequestControls:
    if type(control) is not RequestControls:
        raise ValueError("control must be an exact RequestControls")
    return control


def request_controls_to_dict(control: RequestControls) -> dict[str, object]:
    exact = _require_exact_control(control)
    return {
        "enabled": exact.enabled,
        "reasoning_effort": exact.reasoning_effort,
        "max_output_tokens": exact.max_output_tokens,
        "token_trace": exact.token_trace,
        "prompt_reply_reserve_tokens": exact.prompt_reply_reserve_tokens,
    }


def request_controls_from_dict(payload: object) -> RequestControls:
    if type(payload) is not dict or set(payload) != _CONTROL_KEYS:
        raise ValueError("request controls must be an exact dict with exact keys")
    if any(type(key) is not str for key in payload):
        raise ValueError("request control keys must be exact strings")
    return RequestControls(
        enabled=payload["enabled"],
        reasoning_effort=payload["reasoning_effort"],
        max_output_tokens=payload["max_output_tokens"],
        token_trace=payload["token_trace"],
        prompt_reply_reserve_tokens=payload["prompt_reply_reserve_tokens"],
    )


def canonical_request_controls_json(control: RequestControls) -> str:
    return json.dumps(
        request_controls_to_dict(control),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def canonical_request_controls_sha256(control: RequestControls) -> str:
    canonical = canonical_request_controls_json(control).encode("ascii")
    return hashlib.sha256(canonical).hexdigest()


__all__ = [
    "ReasoningEffort",
    "RequestControls",
    "TokenTrace",
    "canonical_request_controls_json",
    "canonical_request_controls_sha256",
    "request_controls_from_dict",
    "request_controls_to_dict",
]
