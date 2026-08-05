from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from capability_config import CANDIDATES


def _model_config(spec, *, name=True, quantization=Ellipsis):
    config = {
        "model_type": spec.model_type,
        "architectures": list(spec.architectures),
    }
    if name:
        config["_name_or_path"] = spec.model_name
    if quantization is Ellipsis:
        quantization = dict(spec.config_quantization) if spec.config_quantization else None
    if quantization is not ...:
        config["quantization_config"] = quantization
    return config


def make_model(path: Path, spec, *, config=None, index_name="model.safetensors.index.json") -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config or _model_config(spec)), encoding="utf-8")
    (path / index_name).write_text('{"weight_map": {"x": "model-00001.safetensors"}}', encoding="utf-8")
    return path


class _FakeOpenAI:
    def __init__(self, *, model="qwen36", failure=None, completion_tokens=17, delay_s=0.0):
        self.model = model
        self.failure = failure
        self.completion_tokens = completion_tokens
        self.delay_s = delay_s
        self.calls: list[tuple[str, dict | None]] = []
        self._server = None
        self._thread = None

    def __enter__(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def _send(self, status, payload):
                encoded = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self):
                fake.calls.append((self.path, None))
                if self.path != "/v1/models":
                    self._send(404, {"error": "wrong route"})
                elif fake.failure == "models_http":
                    self._send(503, {"error": "down"})
                elif fake.failure == "models_malformed":
                    self._send(200, {"data": "not-a-list"})
                else:
                    self._send(200, {"object": "list", "data": [{"id": fake.model, "object": "model"}]})

            def do_POST(self):
                try:
                    payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                except Exception:
                    self._send(400, {"error": "invalid json"})
                    return
                fake.calls.append((self.path, payload))
                if self.path != "/v1/chat/completions":
                    self._send(404, {"error": "wrong route"})
                    return
                if fake.failure == "chat_http":
                    self._send(500, {"error": "boom"})
                    return
                if fake.delay_s:
                    time.sleep(fake.delay_s)
                if fake.failure == "chat_malformed":
                    self._send(200, {"choices": [{}], "usage": {"completion_tokens": 3}})
                    return
                is_fingerprint = payload.get("logprobs") is True
                body = {
                    "id": "chatcmpl-local",
                    "choices": [{
                        "message": {"role": "assistant", "content": "ok"},
                        "logprobs": {"content": [
                            {"token": "ok", "logprob": -0.125},
                            {"token": "!", "logprob": -0.25},
                        ]} if is_fingerprint else None,
                    }],
                    "usage": {"completion_tokens": 2 if is_fingerprint else fake.completion_tokens},
                }
                self._send(200, body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self._server.server_port}/v1"

    def __exit__(self, *_args):
        self._server.shutdown()
        self._thread.join()
        self._server.server_close()


def _argv(spec, model_path="/models/qwen36", *, equals=False):
    pairs = [
        ("--model", model_path),
        ("--served-model-name", spec.served_name),
        ("--host", "127.0.0.1"),
        ("--port", "1234"),
        ("--max-model-len", "65536"),
        ("--tensor-parallel-size", "1"),
    ]
    argv = ["python", "-m", "vllm.entrypoints.openai.api_server"]
    for flag, value in pairs:
        argv.extend([f"{flag}={value}"] if equals else [flag, value])
    if spec.key == "agentworld":
        argv.extend(["--quantization", "fp8", "--language-model-only"])
    return argv


def _clock(values):
    iterator = iter(values)
    return lambda: next(iterator)


def test_resolve_model_path_matches_raw_config_and_path_token_not_first_match(tmp_path):
    from serving_probe import resolve_model_path

    spec = CANDIDATES["qwen36"]
    wrong = make_model(tmp_path / "qwen36-35b-a3b-fp8-wrong", spec)
    wrong_config = _model_config(spec)
    wrong_config["model_type"] = "other"
    (wrong / "config.json").write_text(json.dumps(wrong_config))
    chosen = make_model(tmp_path / "nested" / spec.path_token, spec)

    assert resolve_model_path(spec, [tmp_path]) == chosen.resolve()


def test_resolve_model_path_rejects_missing_wrong_ambiguous_and_symlink_escape(tmp_path):
    from serving_probe import resolve_model_path

    spec = CANDIDATES["qwen36"]
    with pytest.raises(RuntimeError, match="no matching"):
        resolve_model_path(spec, [tmp_path])
    make_model(tmp_path / "no-token", spec)
    with pytest.raises(RuntimeError, match="no matching"):
        resolve_model_path(spec, [tmp_path])
    make_model(tmp_path / "one" / spec.path_token, spec)
    make_model(tmp_path / "two" / spec.path_token, spec)
    with pytest.raises(RuntimeError, match="ambiguous"):
        resolve_model_path(spec, [tmp_path])

    safe_root = tmp_path / "safe"
    safe_root.mkdir()
    outside = make_model(tmp_path / "outside" / spec.path_token, spec)
    os.symlink(outside, safe_root / "escape")
    with pytest.raises(RuntimeError, match="no matching"):
        resolve_model_path(spec, [safe_root])


def test_collect_static_identity_preserves_raw_bytes_and_only_present_name(tmp_path):
    from serving_probe import collect_static_identity

    spec = CANDIDATES["qwen36"]
    config = _model_config(spec, name=False)
    config["unused"] = {"kept": "only in raw config"}
    path = make_model(tmp_path / spec.path_token, spec, config=config)
    raw = (path / "config.json").read_bytes()
    identity = collect_static_identity(path)

    assert identity == {
        "candidate_key": spec.key,
        "source": spec.source,
        "path_token": spec.path_token,
        "served_name": spec.served_name,
        "realpath": str(path.resolve()),
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "weight_index_sha256": hashlib.sha256((path / "model.safetensors.index.json").read_bytes()).hexdigest(),
        "config": {
            "model_type": spec.model_type,
            "architectures": list(spec.architectures),
            "quantization_config": dict(spec.config_quantization),
        },
        "raw_config": config,
    }


def test_collect_static_identity_requires_exactly_one_weight_index_and_correct_agentworld_semantics(tmp_path):
    from serving_probe import collect_static_identity

    agent = CANDIDATES["agentworld"]
    path = make_model(tmp_path / agent.path_token, agent, config=_model_config(agent, quantization=None))
    identity = collect_static_identity(path)
    assert identity["config"]["quantization_config"] is None
    assert identity["config"]["_name_or_path"] == agent.model_name
    (path / "pytorch_model.bin.index.json").write_text("{}")
    with pytest.raises(RuntimeError, match="exactly one"):
        collect_static_identity(path)


def test_probe_server_returns_only_complete_authenticated_serve_object_from_local_http_server():
    from serving_probe import probe_server

    spec = CANDIDATES["qwen36"]
    with _FakeOpenAI(model=spec.served_name, completion_tokens=7) as server:
        result = probe_server(
            server.base_url,
            spec,
            cmdline_reader=lambda: _argv(spec, equals=True),
            log_reader=lambda: "worker initialized on cuda",
            clock=_clock([100.0, 101.0, 103.5]),
            startup_started_at=90.0,
        )

    assert set(result) == {
        "models_response", "healthy", "server_crashed", "server_cmdline",
        "temperature_zero_fingerprint", "serve_startup_elapsed_s", "throughput_probe", "cpu_offload",
    }
    assert result["healthy"] is True
    assert result["server_crashed"] is False
    assert result["cpu_offload"] is False
    assert result["server_cmdline"] == _argv(spec)
    assert result["models_response"]["data"][0]["id"] == spec.served_name
    assert result["temperature_zero_fingerprint"] == {
        "model": spec.served_name,
        "temperature": 0.0,
        "prompt_sha256": hashlib.sha256(b"Return exactly the word capability.").hexdigest(),
        "tokens": ["ok", "!"],
        "logprobs": [-0.125, -0.25],
    }
    assert result["serve_startup_elapsed_s"] == 10.0
    assert result["throughput_probe"] == {
        "requested_max_tokens": 400,
        "completion_tokens": 7,
        "elapsed_s": 2.5,
        "tokens_per_second": 2.8,
    }


def test_probe_server_rejects_wrong_alias_malformed_payload_http_failure_and_timeout():
    from serving_probe import ProbeError, probe_server

    spec = CANDIDATES["qwen36"]
    for failure, model, expected in [
        (None, "other", "served model"),
        ("models_malformed", spec.served_name, "models"),
        ("models_http", spec.served_name, "models"),
        ("chat_malformed", spec.served_name, "fingerprint"),
    ]:
        with _FakeOpenAI(model=model, failure=failure) as server:
            with pytest.raises(ProbeError, match=expected):
                probe_server(
                    server.base_url,
                    spec,
                    cmdline_reader=lambda: _argv(spec),
                    clock=_clock([1, 2, 3]),
                    startup_started_at=0,
                )
    with _FakeOpenAI(model=spec.served_name, delay_s=0.05) as server:
        with pytest.raises(ProbeError, match="chat"):
            probe_server(
                server.base_url,
                spec,
                timeout_s=0.001,
                cmdline_reader=lambda: _argv(spec),
                clock=_clock([1, 2, 3]),
                startup_started_at=0,
            )


def test_probe_server_detects_crash_cpu_offload_early_stop_and_candidate_flags():
    from serving_probe import ProbeError, probe_server

    qwen = CANDIDATES["qwen36"]
    with _FakeOpenAI(model=qwen.served_name, completion_tokens=1) as server:
        result = probe_server(
            server.base_url, qwen, cmdline_reader=lambda: _argv(qwen),
            log_reader=lambda: "CPU offload enabled for 3 layers", clock=_clock([1, 2, 4]), startup_started_at=0,
        )
    assert result["cpu_offload"] is True
    assert result["throughput_probe"]["completion_tokens"] == 1

    class Crashed:
        def poll(self):
            return 17

    with _FakeOpenAI(model=qwen.served_name) as server:
        with pytest.raises(ProbeError, match="crashed"):
            probe_server(server.base_url, qwen, process=Crashed(), cmdline_reader=lambda: _argv(qwen))

    agent = CANDIDATES["agentworld"]
    with _FakeOpenAI(model=agent.served_name) as server:
        with pytest.raises(ProbeError, match="language-model-only"):
            probe_server(server.base_url, agent, cmdline_reader=lambda: _argv(agent)[:-1])
    with _FakeOpenAI(model=qwen.served_name) as server:
        with pytest.raises(ProbeError, match="quantization"):
            probe_server(server.base_url, qwen, cmdline_reader=lambda: _argv(qwen) + ["--quantization", "fp8"])
