from __future__ import annotations

import copy
import base64
import importlib.util
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
from PIL import Image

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


class _FakeLoopback:
    def __init__(self, identity: dict[str, object], *, rejection_status: int = 400,
                 rejection_body: object | None = None, empty_prompt_ids: bool = False) -> None:
        self.identity = identity
        self.rejection_status = rejection_status
        self.rejection_body = rejection_body or {
            "error": {"type": "BadRequestError", "message": "invalid request"},
        }
        self.empty_prompt_ids = empty_prompt_ids
        self.calls: list[tuple[str, str, object, str]] = []

    def request(self, method: str, path: str, payload: object, *,
                authenticated: bool | None = None, auth_mode: str | None = None) -> tuple[int, object]:
        mode = auth_mode or ("valid" if authenticated else "missing")
        self.calls.append((method, path, payload, mode))
        if path == "/v1/identity":
            return 200, copy.deepcopy(self.identity)
        if mode in {"invalid", "missing"}:
            return 401, {"error": {"type": "AuthenticationError", "message": "denied"}}
        assert method == "POST" and path == "/v1/chat/completions" and isinstance(payload, dict)
        if "reasoning_effort" in payload:
            return self.rejection_status, copy.deepcopy(self.rejection_body)
        effort = payload.get("chat_template_kwargs", {}).get("reasoning_effort")
        if effort == "high":
            return self.rejection_status, copy.deepcopy(self.rejection_body)
        assert effort in (None, "xhigh", "medium", "low")
        history = payload["messages"][-1]["content"]
        index = 2 if isinstance(history, list) else {
            "first-text": 1, "vision-png": 22, "continuation": 3, "tool-history": 4,
        }[history]
        ids = [] if self.empty_prompt_ids and effort in (None, "xhigh") else [10, index]
        if effort == "medium":
            ids += [20]
        elif effort == "low":
            ids += [30]
        return 200, _native_response(ids)


def test_gate_proves_matrix_with_native_ids_and_returns_redacted_receipt() -> None:
    client = _FakeLoopback(copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1))
    receipt = gate.run_transport_gate(client, extract_exact_vllm_token_ids)
    assert receipt["identity"] == gate.EXPECTED_SERVER_IDENTITY_V1
    assert receipt["bad_bearer_statuses"] == {"invalid": 401, "missing": 401}
    assert receipt["top_level_xhigh"]["status"] == 400
    assert receipt["vision_prompt_differs_from_text_only"] is True
    for outcome in receipt["histories"].values():
        assert outcome["accepted_statuses"] == {"omit": 200, "xhigh": 200, "medium": 200, "low": 200}
        assert outcome["nested_high"]["status"] == 400
        assert outcome["omit_equals_xhigh"] and outcome["medium_differs_from_omit"] and outcome["low_differs_from_omit"]
        assert all(count > 0 for count in outcome["prompt_token_counts"].values())
    assert {mode for _, _, _, mode in client.calls} >= {"valid", "invalid", "missing"}
    serialized = json.dumps(receipt, sort_keys=True)
    for forbidden in ("data:image", "first-text", "vision-png", "tool-history", "prompt_token_ids", "token_ids", "denied", "Authorization", "Bearer"):
        assert forbidden not in serialized


@pytest.mark.parametrize("status", [401, 403, 404, 408, 429, 500, 502, 503])
def test_gate_rejects_infrastructure_or_auth_status_as_control_rejection(status: int) -> None:
    client = _FakeLoopback(copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1), rejection_status=status)
    with pytest.raises(RuntimeError, match="semantic schema rejection"):
        gate.run_transport_gate(client, extract_exact_vllm_token_ids)


def test_gate_requires_expected_400_schema_error_body() -> None:
    client = _FakeLoopback(copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1),
                           rejection_body={"error": {"type": "InternalError", "message": "invalid request"}})
    with pytest.raises(RuntimeError, match="semantic schema rejection"):
        gate.run_transport_gate(client, extract_exact_vllm_token_ids)


def test_gate_accepts_vllm_openai_top_level_bad_request_envelope() -> None:
    client = _FakeLoopback(
        copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1),
        rejection_body={
            "object": "error", "message": "invalid request",
            "type": "BadRequestError", "param": None, "code": 400,
        },
    )
    receipt = gate.run_transport_gate(client, extract_exact_vllm_token_ids)
    assert receipt["top_level_xhigh"]["status"] == 400


def test_gate_rejects_empty_native_prompt_ids() -> None:
    client = _FakeLoopback(copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1), empty_prompt_ids=True)
    with pytest.raises(RuntimeError, match="nonempty native prompt token ids"):
        gate.run_transport_gate(client, extract_exact_vllm_token_ids)


def test_payloads_match_scored_vllm_envelope_and_cover_rgb_vision_control() -> None:
    payloads = gate.gate_payloads()
    assert set(payloads) == {"first_text", "first_vision_png", "continuation", "tool_history"}
    for history in payloads.values():
        payload = history["omit"]
        assert payload["messages"][0]["role"] == "system"
        assert payload["tools"] == gate.scored_tools_fixture()
        assert payload["tool_choice"] == "auto"
        assert payload["temperature"] == 0.6 and payload["top_p"] == 0.95 and payload["top_k"] == 20
        assert payload["chat_template_kwargs"] == {"enable_thinking": True}
        assert history["xhigh"]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
        assert "reasoning_effort" not in history["xhigh"]
    vision = payloads["first_vision_png"]["omit"]["messages"][-1]["content"]
    assert vision[1]["image_url"]["url"] == gate.RGB_GRID_PNG_DATA_URL
    raw = base64.b64decode(gate.RGB_GRID_PNG_DATA_URL.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as image:
        assert image.mode == "RGB" and image.size == (2, 2)
    text_twin = gate.vision_text_only_payload()
    assert text_twin["messages"][-1]["content"] == vision[0]["text"]


def test_omit_payload_is_scored_build_chat_payload_projection_with_trace_opt_in() -> None:
    scored_path = (Path(__file__).parents[1] / "scratchpad" / "taaf_scored_ref" / "src"
                   / "ARC3-Inference" / "inference" / "utils" / "openai_compat.py")
    spec = importlib.util.spec_from_file_location("scored_openai_compat", scored_path)
    assert spec and spec.loader
    scored = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = scored
    spec.loader.exec_module(scored)
    payload = gate.gate_payloads()["first_text"]["omit"]
    expected = scored.build_chat_payload(
        provider="vllm", model=gate.SERVED_MODEL_NAME, messages=payload["messages"],
        max_tokens=1, temperature=0.6, top_p=0.95, top_k=20, thinking=True,
        tools=gate.scored_tools_fixture(), tool_choice="auto", seed=-1,
    )
    expected["return_token_ids"] = True
    assert payload == expected


def _load_server(name: str):
    path = Path(__file__).parent / "modal_vllm_serve_qwen38.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _pid_is_live(pid: int) -> bool:
    status = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], check=False,
        capture_output=True, text=True,
    ).stdout.strip()
    return bool(status) and not status.startswith("Z")


def test_transport_cleanup_terminates_entire_process_group() -> None:
    serve = _load_server("qwen38_transport_process_tree")
    child_code = (
        "import subprocess,sys,time; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "print(child.pid, flush=True); time.sleep(60)"
    )
    process = subprocess.Popen([sys.executable, "-c", child_code], start_new_session=True,
                               stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None
    child_pid = int(process.stdout.readline().strip())
    try:
        serve._terminate_transport_process(process)
        assert process.poll() is not None
        assert not _pid_is_live(child_pid)
    finally:
        if process.poll() is None:
            process.kill()
        try:
            import os
            os.kill(child_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_transport_cleanup_kills_workers_after_parent_exits() -> None:
    serve = _load_server("qwen38_transport_exited_parent")
    child_code = (
        "import subprocess,sys; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "print(child.pid, flush=True)"
    )
    process = subprocess.Popen([sys.executable, "-c", child_code], start_new_session=True,
                               stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None
    child_pid = int(process.stdout.readline().strip())
    process.wait(timeout=5)
    try:
        serve._terminate_transport_process(process)
        assert not _pid_is_live(child_pid)
    finally:
        try:
            import os
            os.kill(child_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_modal_function_is_single_use_loopback_only_and_deadline_aware() -> None:
    source = (Path(__file__).parent / "modal_vllm_serve_qwen38.py").read_text(encoding="utf-8")
    assert "def transport_gate()" in source and "timeout=TRANSPORT_GATE_FUNCTION_TIMEOUT_S" in source
    assert "single_use_containers=True" in source
    assert "start_new_session=True" in source
    assert "_stop_auth_proxy" in source and "proxy_server" in source
    assert "http://127.0.0.1:8080" in source and "_run_auth_proxy(server_identity, bind_host=VLLM_HOST)" in source
    assert "min(120.0" not in source
    assert "TRANSPORT_GATE_FUNCTION_TIMEOUT_S = 1500" in source
    assert "TRANSPORT_GATE_INTERNAL_DEADLINE_S = 1420" in source
