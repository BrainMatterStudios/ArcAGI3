from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from offkaggle import qwen38_transport_gate as gate
from offkaggle.qwen38_replay_trace import extract_exact_vllm_token_ids


def _native_response(prompt_ids: list[int]) -> dict[str, object]:
    return {
        "id": "chatcmpl-gate-1", "prompt_token_ids": prompt_ids,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop", "token_ids": [97]}],
        "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": 1,
                  "total_tokens": len(prompt_ids) + 1},
    }


def _exact_extractor(request: object, response: object) -> dict[str, object]:
    assert isinstance(request, dict) and request["stream"] is False
    assert request["return_token_ids"] is True and isinstance(response, dict)
    return {"raw_prompt_token_ids": list(response["prompt_token_ids"])}


class _FakeLoopback:
    def __init__(self, identity: dict[str, object]) -> None:
        self.identity = identity
        self.calls: list[tuple[str, str, object, bool]] = []

    def request(self, method: str, path: str, payload: object, *, authenticated: bool) -> tuple[int, object]:
        self.calls.append((method, path, payload, authenticated))
        if path == "/v1/identity":
            return 200, copy.deepcopy(self.identity)
        if not authenticated:
            return 401, {"error": {"message": "not returned"}}
        assert method == "POST" and path == "/v1/chat/completions" and isinstance(payload, dict)
        if "reasoning_effort" in payload:
            return 400, {"error": {"message": "not returned"}}
        effort = payload.get("chat_template_kwargs", {}).get("reasoning_effort")
        if effort == "high":
            return 400, {"error": {"message": "not returned"}}
        assert effort in (None, "xhigh", "medium", "low")
        content = payload["messages"][-1]["content"]
        index = 2 if isinstance(content, list) else {"first-text": 1, "continuation": 3, "tool-history": 4}[content]
        ids = [10, index] + ([20] if effort == "medium" else [30] if effort == "low" else [])
        return 200, _native_response(ids)


def test_gate_proves_matrix_with_native_ids_and_returns_redacted_receipt() -> None:
    client = _FakeLoopback(copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1))
    receipt = gate.run_transport_gate(client, extract_exact_vllm_token_ids)
    assert receipt["identity"] == gate.EXPECTED_SERVER_IDENTITY_V1
    assert receipt["identity_sha256"] == gate.expected_identity_sha256()
    assert receipt["bad_bearer_status"] == 401 and receipt["top_level_xhigh_status"] == 400
    assert set(receipt["histories"]) == {"first_text", "first_vision_png", "continuation", "tool_history"}
    for outcome in receipt["histories"].values():
        assert outcome["accepted_statuses"] == {"omit": 200, "xhigh": 200, "medium": 200, "low": 200}
        assert outcome["nested_high_status"] == 400
        assert outcome["omit_equals_xhigh"] and outcome["medium_differs_from_omit"] and outcome["low_differs_from_omit"]
        assert set(outcome["prompt_token_counts"]) == {"omit", "xhigh", "medium", "low"}
        assert all(len(value) == 64 for value in outcome["prompt_token_sha256"].values())
    serialized = json.dumps(receipt, sort_keys=True)
    for forbidden in ("data:image", "first-text", "vision-png", "tool-history", "prompt_token_ids", "token_ids", "not returned", "Authorization", "Bearer"):
        assert forbidden not in serialized
    assert len(client.calls) == 23


def test_gate_requires_independently_frozen_identity_before_token_requests() -> None:
    identity = copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1)
    identity["tokenizer_sha256"] = "0" * 64
    client = _FakeLoopback(identity)
    with pytest.raises(RuntimeError, match="identity does not match frozen constants"):
        gate.run_transport_gate(client, _exact_extractor)
    assert len(client.calls) == 1


def test_gate_rejects_non_native_token_evidence() -> None:
    client = _FakeLoopback(copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1))
    with pytest.raises(RuntimeError, match="native prompt token ids"):
        gate.run_transport_gate(client, lambda *_: {"other": []})


def test_payloads_are_nested_only_and_cover_png_and_tool_history() -> None:
    payloads = gate.gate_payloads()
    assert set(payloads) == {"first_text", "first_vision_png", "continuation", "tool_history"}
    for history in payloads.values():
        assert history["omit"]["chat_template_kwargs"] == {"enable_thinking": True}
        assert history["xhigh"]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
        assert "reasoning_effort" not in history["xhigh"]
        assert history["high"]["chat_template_kwargs"]["reasoning_effort"] == "high"
    assert payloads["first_vision_png"]["omit"]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    tool = payloads["tool_history"]["omit"]
    assert tool["messages"][1]["tool_calls"][0]["function"]["name"] == "python"
    assert tool["messages"][2]["role"] == "tool"


def test_modal_function_is_one_shot_localhost_only_and_hard_capped() -> None:
    source = (Path(__file__).parent / "modal_vllm_serve_qwen38.py").read_text(encoding="utf-8")
    assert "def transport_gate()" in source and "timeout=TRANSPORT_GATE_FUNCTION_TIMEOUT_S" in source
    assert "gpu=f\"{GPU_KIND}:{N_GPU}\"" in source and "max_containers=1" in source
    assert "TRANSPORT_GATE_FUNCTION_TIMEOUT_S = 1500" in source
    assert "TRANSPORT_GATE_STARTUP_TIMEOUT_S = 900" in source
    assert "TRANSPORT_GATE_INTERNAL_DEADLINE_S = 1420" in source
    assert "@modal.web_server" not in source[source.index("def transport_gate()"):]
    assert "http://127.0.0.1:8080" in source and "_terminate_transport_process" in source
    assert "EXPECTED_SERVER_IDENTITY_V1" in source
    assert "extract_exact_vllm_token_ids" in source
    assert 'bind_host: str = "0.0.0.0"' in source and "_run_auth_proxy(server_identity, bind_host=VLLM_HOST)" in source
