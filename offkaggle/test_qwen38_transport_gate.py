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

import pytest
from PIL import Image

from offkaggle import qwen38_transport_gate as gate
from offkaggle import run_wave
from offkaggle.qwen38_replay_trace import extract_exact_vllm_token_ids


NESTED_HIGH_MESSAGE = (
    "Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low."
)
TOP_LEVEL_XHIGH_MESSAGE = (
    "1 validation error for ChatCompletionRequest\nreasoning_effort\n"
    "  Input should be 'none', 'low', 'medium' or 'high' [type=literal_error, "
    "input_value='xhigh', input_type=str]\n"
    "    For further information visit https://errors.pydantic.dev/2.13/v/literal_error"
)
SCORED_TOOL_SCHEMA_SHA256 = "259b74e297c3ac5bf018d43c8f14dc217807a3e4423468ea4d318f0528b035a7"


def _native_response(prompt_ids: list[int]) -> dict[str, object]:
    return {
        "id": "chatcmpl-3123456789abcdef",
        "prompt_token_ids": prompt_ids,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop", "token_ids": [97]}],
        "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": 1,
                  "total_tokens": len(prompt_ids) + 1},
    }


class _FakeLoopback:
    def __init__(self, identity: dict[str, object], *, rejection_status: int = 400,
                 rejection_body: object | None = None, empty_prompt_ids: bool = False,
                 image_processing: bool = True,
                 representation_sensitive_ignores_images: bool = False,
                 top_level_rejection_body: object | None = None) -> None:
        self.identity = identity
        self.rejection_status = rejection_status
        self.rejection_body = rejection_body
        self.empty_prompt_ids = empty_prompt_ids
        self.image_processing = image_processing
        self.representation_sensitive_ignores_images = representation_sensitive_ignores_images
        self.top_level_rejection_body = top_level_rejection_body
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
            body = self.top_level_rejection_body or self.rejection_body or {"error": {
                "message": TOP_LEVEL_XHIGH_MESSAGE, "type": "BadRequestError",
                "param": None, "code": 400,
            }}
            return self.rejection_status, copy.deepcopy(body)
        effort = payload.get("chat_template_kwargs", {}).get("reasoning_effort")
        if effort == "high":
            body = self.rejection_body or {"error": {
                "message": NESTED_HIGH_MESSAGE, "type": "BadRequestError",
                "param": None, "code": 400,
            }}
            return self.rejection_status, copy.deepcopy(body)
        assert effort in (None, "xhigh", "medium", "low")
        history = payload["messages"][-1]["content"]
        if isinstance(history, list):
            has_image = any(part.get("type") == "image_url" for part in history)
            if self.representation_sensitive_ignores_images:
                index = 2
            else:
                index = 2 if has_image and self.image_processing else 22
        else:
            index = {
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


@pytest.mark.parametrize("message", ["model does not exist", "invalid media"])
def test_gate_rejects_unrelated_bad_request_reason(message: str) -> None:
    client = _FakeLoopback(
        copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1),
        rejection_body={
            "error": {"message": message, "type": "BadRequestError", "param": None, "code": 400},
        },
    )
    with pytest.raises(RuntimeError, match="semantic schema rejection"):
        gate.run_transport_gate(client, extract_exact_vllm_token_ids)


def test_gate_accepts_top_level_reasoning_effort_literal_error_despite_message_wording() -> None:
    client = _FakeLoopback(
        copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1),
        top_level_rejection_body={"error": {
            "message": (
                "1 validation error for ChatCompletionRequest\nreasoning_effort\n"
                "  allowed values are 'none', 'low', 'medium' or 'high'; got xhigh "
                "[type=literal_error, input_value='xhigh']"
            ),
            "type": "BadRequestError", "param": None, "code": 400,
        }},
    )
    receipt = gate.run_transport_gate(client, extract_exact_vllm_token_ids)
    assert receipt["top_level_xhigh"]["status"] == 400
    assert receipt["top_level_xhigh"]["schema_error_sha256"] == (
        "5524fdb3b73aebb85b1bfe5fd55b003e88c3632260dce2a1eb802cbf6136a57b"
    )


def test_gate_rejects_unrelated_top_level_bad_request_after_nested_controls_pass() -> None:
    client = _FakeLoopback(
        copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1),
        top_level_rejection_body={"error": {
            "message": "model does not exist", "type": "BadRequestError",
            "param": None, "code": 400,
        }},
    )
    with pytest.raises(RuntimeError, match="semantic schema rejection"):
        gate.run_transport_gate(client, extract_exact_vllm_token_ids)


def test_gate_rejects_top_level_reasoning_effort_error_with_wrong_pydantic_type() -> None:
    client = _FakeLoopback(
        copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1),
        top_level_rejection_body={"error": {
            "message": (
                "1 validation error for ChatCompletionRequest\nreasoning_effort\n"
                "  unsupported value [type=value_error, input_value='xhigh']"
            ),
            "type": "BadRequestError", "param": None, "code": 400,
        }},
    )
    with pytest.raises(RuntimeError, match="semantic schema rejection"):
        gate.run_transport_gate(client, extract_exact_vllm_token_ids)


def test_gate_rejects_top_level_literal_error_without_the_allowed_effort_enum() -> None:
    client = _FakeLoopback(
        copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1),
        top_level_rejection_body={"error": {
            "message": (
                "1 validation error for ChatCompletionRequest\nreasoning_effort\n"
                "  unrelated xhigh parsing failure [type=literal_error]"
            ),
            "type": "BadRequestError", "param": None, "code": 400,
        }},
    )
    with pytest.raises(RuntimeError, match="semantic schema rejection"):
        gate.run_transport_gate(client, extract_exact_vllm_token_ids)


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
    twin_content = text_twin["messages"][-1]["content"]
    assert type(twin_content) is list and twin_content == [vision[0]]
    assert all(part["type"] != "image_url" for part in twin_content)


def test_gate_rejects_vision_response_that_only_depends_on_content_representation() -> None:
    client = _FakeLoopback(
        copy.deepcopy(gate.EXPECTED_SERVER_IDENTITY_V1),
        representation_sensitive_ignores_images=True,
    )
    with pytest.raises(RuntimeError, match="vision request did not prove multimodal token processing"):
        gate.run_transport_gate(client, extract_exact_vllm_token_ids)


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
        tools=run_wave.registered_tool_schema(), tool_choice="auto", seed=-1,
    )
    expected["return_token_ids"] = True
    assert payload == expected


def test_gate_tool_fixture_is_exact_shipped_schema_with_frozen_digest() -> None:
    assert run_wave.registered_tool_schema_sha256() == SCORED_TOOL_SCHEMA_SHA256
    assert gate.scored_tools_fixture() == run_wave.registered_tool_schema()
    assert gate.scored_tools_fixture_sha256() == SCORED_TOOL_SCHEMA_SHA256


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


def test_transport_cleanup_kills_sigterm_ignoring_worker_after_leader_exits() -> None:
    serve = _load_server("qwen38_transport_stubborn_worker")
    child_code = (
        "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('READY', flush=True); time.sleep(60)"
    )
    parent_code = (
        "import subprocess,sys,time; "
        f"child=subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "print(child.pid, flush=True); time.sleep(60)"
    )
    process = subprocess.Popen([sys.executable, "-c", parent_code], start_new_session=True,
                               stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None
    child_pid = int(process.stdout.readline().strip())
    assert process.stdout.readline().strip() == "READY"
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


def test_modal_image_packages_gate_modules_and_cpu_import_probe() -> None:
    source = (Path(__file__).parent / "modal_vllm_serve_qwen38.py").read_text(encoding="utf-8")
    assert '.add_local_python_source("offkaggle")' in source
    assert source.index(".env(_CONTAINER_ENV)") < source.index(
        '.add_local_python_source("offkaggle")')
    assert "def package_import_probe()" in source
    assert "def packaging_probe()" in source
    assert "package_import_probe.remote()" in source
    probe_start = source.index("def package_import_probe()")
    probe_end = source.index("    @app.function(image=image, volumes=", probe_start)
    probe_source = source[probe_start:probe_end]
    assert "gpu=" not in probe_source and "volumes=" not in probe_source
    assert "from offkaggle.qwen38_replay_receipt import canonical_bytes" in probe_source
    assert "from offkaggle.qwen38_replay_trace import extract_exact_vllm_token_ids" in probe_source
    assert "from offkaggle.qwen38_transport_gate import run_transport_gate" in probe_source


def test_exact_image_schema_probe_is_cpu_only_and_redacts_validation_text() -> None:
    source = (Path(__file__).parent / "modal_vllm_serve_qwen38.py").read_text(encoding="utf-8")
    assert "def top_level_schema_probe()" in source
    assert "def top_level_schema_probe_run()" in source
    assert "top_level_schema_probe.remote()" in source
    start = source.index("def top_level_schema_probe()")
    end = source.index("    @app.function(image=image, volumes=", start)
    probe_source = source[start:end]
    assert "gpu=" not in probe_source and "volumes=" not in probe_source
    assert "ChatCompletionRequest" in probe_source
    assert "vllm.entrypoints.openai.chat_completion.protocol" in probe_source
    assert "message_sha256" in probe_source
    assert 'validate.__annotations__["request"] = ChatCompletionRequest' in probe_source
