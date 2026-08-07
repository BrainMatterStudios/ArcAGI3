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
    def __init__(
        self,
        *,
        model=CANDIDATES["qwen36"].served_name,
        response_model=Ellipsis,
        failure=None,
        completion_tokens=17,
        delay_s=0.0,
        finish_reason="stop",
        assistant_content="ok",
    ):
        self.model = model
        self.response_model = model if response_model is Ellipsis else response_model
        self.failure = failure
        self.completion_tokens = completion_tokens
        self.delay_s = delay_s
        self.finish_reason = finish_reason
        self.assistant_content = assistant_content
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
                if fake.failure == "throughput_malformed" and not is_fingerprint:
                    self._send(200, {"model": fake.model, "choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"completion_tokens": 3}})
                    return
                if fake.failure == "throughput_wrong_model" and not is_fingerprint:
                    self._send(200, {"model": "other", "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}], "usage": {"completion_tokens": 3}})
                    return
                if fake.failure == "throughput_float_usage" and not is_fingerprint:
                    self._send(200, {"model": fake.model, "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}], "usage": {"completion_tokens": 3.0}})
                    return
                if fake.failure == "fingerprint_count_mismatch" and is_fingerprint:
                    self._send(200, {"model": fake.model, "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}, "logprobs": {"content": [{"token": "ok", "logprob": -0.125}]}}], "usage": {"completion_tokens": 2}})
                    return
                body = {
                    "id": "chatcmpl-local",
                    "model": fake.response_model,
                    "choices": [{
                        "finish_reason": fake.finish_reason,
                        "message": {"role": "assistant", "content": fake.assistant_content},
                        "logprobs": {"content": [
                            {"token": "ok", "logprob": -0.125},
                            {"token": "!", "logprob": -0.25},
                        ]} if is_fingerprint else None,
                    }],
                    "usage": {"completion_tokens": 999 if fake.failure == "fingerprint_999_usage" and is_fingerprint else 2 if is_fingerprint else fake.completion_tokens},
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
        ("--max-num-seqs", "512"),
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


class _LiveProcess:
    pid = 12345

    def __init__(self, status=None):
        self.status = status

    def poll(self):
        return self.status


def _evidence(spec, *, clock=None, log="CPU offload disabled (0 GiB)", process=None):
    return {
        "process": process or _LiveProcess(),
        "cmdline_reader": lambda: _argv(spec),
        "log_reader": lambda: log,
        "clock": clock or _clock([10.0, 11.0, 13.5]),
        "startup_started_at": 0.0,
    }


def test_resolve_model_path_matches_raw_config_and_path_token_not_first_match(tmp_path):
    from serving_probe import resolve_model_path

    spec = CANDIDATES["qwen36"]
    wrong = make_model(tmp_path / f"{spec.path_token}-wrong", spec)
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


def test_quantization_extra_metadata_is_raw_only_and_still_forms_a_task1_go_identity(tmp_path):
    from capability_config import classify_candidate
    from serving_probe import collect_static_identity, resolve_model_path
    from test_capability_config import baseline, valid_result

    spec = CANDIDATES["qwen36"]
    raw_quantization = {**dict(spec.config_quantization), "weight_block_size": [128, 128], "revision": 3}
    path = make_model(tmp_path / spec.path_token, spec, config=_model_config(spec, quantization=raw_quantization))

    identity = collect_static_identity(resolve_model_path(spec, [tmp_path]))
    assert identity["raw_config"]["quantization_config"] == raw_quantization
    assert identity["config"]["quantization_config"] == dict(spec.config_quantization)
    result = valid_result.__wrapped__()
    result["identity"] = identity
    result["serve"]["server_cmdline"][4] = identity["realpath"]
    assert classify_candidate(result, baseline.__wrapped__())["state"] == "GO"


def test_resolver_rejects_token_substrings_in_ancestor_and_symlink_roots(tmp_path):
    from serving_probe import resolve_model_path

    spec = CANDIDATES["qwen36"]
    near_match = make_model(tmp_path / f"prefix-{spec.path_token}-suffix" / "model", spec)
    assert near_match.exists()
    with pytest.raises(RuntimeError, match="no matching"):
        resolve_model_path(spec, [tmp_path])

    actual_parent = tmp_path / "actual"
    make_model(actual_parent / spec.path_token, spec)
    symlink_root = tmp_path / "symlink-root"
    os.symlink(actual_parent, symlink_root)
    with pytest.raises(RuntimeError, match="no matching"):
        resolve_model_path(spec, [symlink_root])


@pytest.mark.parametrize(
    "index_name,index_content",
    [
        ("notes.index.json", '{"weight_map": {"x": "a.safetensors"}}'),
        ("model.safetensors.index.json", "not json"),
        ("model.safetensors.index.json", '{"weight_map": {}}'),
        ("model.safetensors.index.json", '{"weight_map": {"x": 3}}'),
    ],
)
def test_weight_index_must_be_one_canonical_valid_huggingface_weight_map(tmp_path, index_name, index_content):
    from serving_probe import collect_static_identity

    spec = CANDIDATES["qwen36"]
    path = make_model(tmp_path / spec.path_token, spec, index_name=index_name)
    index = path / index_name
    index.write_text(index_content)
    with pytest.raises(RuntimeError, match="weight index"):
        collect_static_identity(path)


def test_weight_index_symlink_is_not_accepted_as_static_identity(tmp_path):
    from serving_probe import collect_static_identity

    spec = CANDIDATES["qwen36"]
    path = make_model(tmp_path / spec.path_token, spec)
    index = path / "model.safetensors.index.json"
    external = tmp_path / "external.index.json"
    external.write_bytes(index.read_bytes())
    index.unlink()
    os.symlink(external, index)
    with pytest.raises(RuntimeError, match="weight index"):
        collect_static_identity(path)


def test_probe_server_returns_only_complete_authenticated_serve_object_from_local_http_server():
    from serving_probe import probe_server

    spec = CANDIDATES["qwen36"]
    with _FakeOpenAI(model=spec.served_name, completion_tokens=7) as server:
        result = probe_server(
            server.base_url,
            spec,
            **_evidence(
                spec,
                clock=_clock([100.0, 101.0, 103.5]),
            ),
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
    assert result["serve_startup_elapsed_s"] == 100.0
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
                    **_evidence(spec, clock=_clock([1, 2, 3])),
                )
    # The fake delays only the chat route, so a timeout between the fast local
    # /models response and the chat delay deterministically times out at chat.
    with _FakeOpenAI(model=spec.served_name, delay_s=0.5) as server:
        with pytest.raises(ProbeError, match="chat"):
            probe_server(
                server.base_url,
                spec,
                timeout_s=0.1,
                **_evidence(spec, clock=_clock([1, 2, 3])),
            )


def test_probe_server_detects_crash_cpu_offload_early_stop_and_candidate_flags():
    from serving_probe import ProbeError, probe_server

    qwen = CANDIDATES["qwen36"]
    with _FakeOpenAI(model=qwen.served_name, completion_tokens=1) as server:
        result = probe_server(
            server.base_url,
            qwen,
            **_evidence(qwen, log="CPU offload enabled for 3 layers", clock=_clock([1, 2, 4])),
        )
    assert result["cpu_offload"] is True
    assert result["throughput_probe"]["completion_tokens"] == 1

    class Crashed:
        pid = 12345

        def poll(self):
            return 17

    with _FakeOpenAI(model=qwen.served_name) as server:
        with pytest.raises(ProbeError, match="crashed"):
            probe_server(server.base_url, qwen, **_evidence(qwen, process=Crashed()))

    agent = CANDIDATES["agentworld"]
    with _FakeOpenAI(model=agent.served_name) as server:
        with pytest.raises(ProbeError, match="language-model-only"):
            evidence = _evidence(agent)
            evidence["cmdline_reader"] = lambda: _argv(agent)[:-1]
            probe_server(server.base_url, agent, **evidence)
    with _FakeOpenAI(model=qwen.served_name) as server:
        with pytest.raises(ProbeError, match="quantization"):
            evidence = _evidence(qwen)
            evidence["cmdline_reader"] = lambda: _argv(qwen) + ["--quantization", "fp8"]
            probe_server(server.base_url, qwen, **evidence)


def test_live_probe_requires_authenticated_complete_evidence_and_measures_startup_after_models():
    from serving_probe import ProbeError, probe_server

    spec = CANDIDATES["qwen36"]
    with _FakeOpenAI(model=spec.served_name) as server:
        for missing in ("process", "cmdline_reader", "log_reader", "startup_started_at"):
            evidence = _evidence(spec)
            evidence[missing] = None
            with pytest.raises(ProbeError, match="required"):
                probe_server(server.base_url, spec, **evidence)
    with _FakeOpenAI(model=spec.served_name, failure="models_http") as server:
        with pytest.raises(ProbeError, match="models"):
            probe_server(server.base_url, spec, **_evidence(spec, clock=lambda: (_ for _ in ()).throw(AssertionError("clock before models"))))


def test_live_probe_requires_affirmative_zero_offload_and_parses_disabled_zero_and_positive_logs():
    from serving_probe import ProbeError, detect_cpu_offload, probe_server

    assert detect_cpu_offload("CPU offload disabled (0 GiB)") is False
    assert detect_cpu_offload("--cpu-offload-gb=0") is False
    assert detect_cpu_offload("--cpu-offload-gb 2") is True
    assert detect_cpu_offload("CPU offload enabled for 2 GiB") is True
    assert detect_cpu_offload("CPU offload disabled; CPU offload enabled for 2 GiB") is True
    assert detect_cpu_offload("CPU offload enabled for 2 GiB; CPU offload disabled") is True
    assert detect_cpu_offload("CPU offload 0 layers; CPU offload disabled") is False
    assert detect_cpu_offload("Offloading 0 layers to CPU") is False
    assert detect_cpu_offload("Offloading 0 GiB to CPU") is False
    assert detect_cpu_offload("Offloading 2 layers to CPU") is True
    spec = CANDIDATES["qwen36"]
    with _FakeOpenAI(model=spec.served_name) as server:
        with pytest.raises(ProbeError, match="zero-offload"):
            probe_server(server.base_url, spec, **_evidence(spec, log="server ready"))


@pytest.mark.parametrize("response_model,finish_reason,assistant_content", [
    ("other", "stop", "ok"),
    (None, "stop", "ok"),
    (CANDIDATES["qwen36"].served_name, None, "ok"),
    (CANDIDATES["qwen36"].served_name, "stop", None),
])
def test_live_probe_fails_closed_for_wrong_response_model_or_invalid_choice_shape(response_model, finish_reason, assistant_content):
    from serving_probe import ProbeError, probe_server

    spec = CANDIDATES["qwen36"]
    with _FakeOpenAI(
        model=spec.served_name,
        response_model=response_model,
        finish_reason=finish_reason,
        assistant_content=assistant_content,
    ) as server:
        with pytest.raises(ProbeError, match="response"):
            probe_server(server.base_url, spec, **_evidence(spec))


@pytest.mark.parametrize("failure", ("throughput_malformed", "throughput_wrong_model", "throughput_float_usage"))
def test_live_probe_validates_throughput_response_shape_model_and_integer_usage(failure):
    from serving_probe import ProbeError, probe_server

    spec = CANDIDATES["qwen36"]
    with _FakeOpenAI(model=spec.served_name, failure=failure) as server:
        with pytest.raises(ProbeError, match="throughput response"):
            probe_server(server.base_url, spec, **_evidence(spec))


def test_live_probe_converts_bad_readers_shlex_and_payloads_to_probe_error():
    from serving_probe import ProbeError, probe_server

    spec = CANDIDATES["qwen36"]
    with _FakeOpenAI(model=spec.served_name) as server:
        for mutate in (
            lambda evidence: evidence.update(cmdline_reader=lambda: "'unterminated"),
            lambda evidence: evidence.update(cmdline_reader=lambda: (_ for _ in ()).throw(ValueError("reader"))),
            lambda evidence: evidence.update(request=lambda *_args: []),
            lambda evidence: evidence.update(log_reader=lambda: (_ for _ in ()).throw(OSError("log"))),
        ):
            evidence = _evidence(spec)
            mutate(evidence)
            with pytest.raises(ProbeError):
                probe_server(server.base_url, spec, **evidence)


def test_live_probe_argv_cpu_offload_positive_dominates_zero_log_and_bad_values_fail_closed():
    from serving_probe import ProbeError, probe_server

    spec = CANDIDATES["qwen36"]
    with _FakeOpenAI(model=spec.served_name) as server:
        evidence = _evidence(spec)
        evidence["cmdline_reader"] = lambda: _argv(spec) + ["--cpu-offload-gb", "3"]
        assert probe_server(server.base_url, spec, **evidence)["cpu_offload"] is True
    for value in ("-1", "nan", "inf"):
        with _FakeOpenAI(model=spec.served_name) as server:
            evidence = _evidence(spec)
            evidence["cmdline_reader"] = lambda value=value: _argv(spec) + ["--cpu-offload-gb", value]
            with pytest.raises(ProbeError, match="cpu-offload"):
                probe_server(server.base_url, spec, **evidence)
    with _FakeOpenAI(model=spec.served_name) as server:
        evidence = _evidence(spec)
        evidence["cmdline_reader"] = lambda: _argv(spec) + ["--cpu-offload-gb", "0", "--cpu-offload-gb", "1"]
        with pytest.raises(ProbeError, match="duplicate"):
            probe_server(server.base_url, spec, **evidence)


@pytest.mark.parametrize(
    "failure,assistant_content,expected",
    [
        ("fingerprint_999_usage", "ok", "fingerprint response usage"),
        ("fingerprint_count_mismatch", "ok", "fingerprint response logprobs"),
        (None, "", "fingerprint response choice"),
    ],
)
def test_fingerprint_enforces_content_max_token_usage_and_logprob_count(failure, assistant_content, expected):
    from serving_probe import ProbeError, probe_server

    spec = CANDIDATES["qwen36"]
    with _FakeOpenAI(model=spec.served_name, failure=failure, assistant_content=assistant_content) as server:
        with pytest.raises(ProbeError, match=expected):
            probe_server(server.base_url, spec, **_evidence(spec))


def test_live_probe_detects_process_crash_during_log_read_before_clean_return():
    from serving_probe import ProbeError, probe_server

    spec = CANDIDATES["qwen36"]
    process = _LiveProcess()
    evidence = _evidence(spec, process=process)

    def read_log():
        process.status = 9
        return "CPU offload disabled (0 GiB)"

    evidence["log_reader"] = read_log
    with _FakeOpenAI(model=spec.served_name) as server:
        with pytest.raises(ProbeError, match="crashed"):
            probe_server(server.base_url, spec, **evidence)


def test_real_static_and_live_proofs_compose_to_task1_go_and_infrastructure_paths(tmp_path):
    from capability_config import classify_candidate
    from serving_probe import collect_static_identity, probe_server
    from test_capability_config import baseline, valid_result

    spec = CANDIDATES["qwen36"]
    identity = collect_static_identity(make_model(tmp_path / spec.path_token, spec))
    evidence = _evidence(spec, clock=_clock([10.0, 11.0, 13.0]))
    evidence["cmdline_reader"] = lambda: _argv(spec, model_path=identity["realpath"])
    with _FakeOpenAI(model=spec.served_name, completion_tokens=3) as server:
        serve = probe_server(server.base_url, spec, model_path=Path(identity["realpath"]), **evidence)

    result = valid_result.__wrapped__()
    result["identity"] = identity
    result["serve"] = serve
    base = baseline.__wrapped__()
    assert classify_candidate(result, base)["state"] == "GO"
    result["serve"]["cpu_offload"] = True
    assert classify_candidate(result, base)["state"] == "INFRA_FAILURE"
    result["serve"]["cpu_offload"] = False
    result["serve"]["server_crashed"] = True
    assert classify_candidate(result, base)["state"] == "INFRA_FAILURE"


def test_probe_server_requires_max_num_seqs_512_in_the_frozen_serve_contract():
    from serving_probe import ProbeError, probe_server

    qwen = CANDIDATES["qwen36"]

    def missing_flag():
        argv = _argv(qwen)
        index = argv.index("--max-num-seqs")
        return argv[:index] + argv[index + 2 :]

    with _FakeOpenAI(model=qwen.served_name) as server:
        with pytest.raises(ProbeError, match="frozen serving contract"):
            evidence = _evidence(qwen)
            evidence["cmdline_reader"] = missing_flag
            probe_server(server.base_url, qwen, **evidence)

    def default_1024():
        argv = _argv(qwen)
        argv[argv.index("--max-num-seqs") + 1] = "1024"
        return argv

    with _FakeOpenAI(model=qwen.served_name) as server:
        with pytest.raises(ProbeError, match="frozen serving contract"):
            evidence = _evidence(qwen)
            evidence["cmdline_reader"] = default_1024
            probe_server(server.base_url, qwen, **evidence)


def _reasoning_chat_response(spec, *, fingerprint, content=None, reasoning="capability"):
    message = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    choice = {"finish_reason": "stop", "message": message}
    if fingerprint:
        choice["logprobs"] = {"content": [
            {"token": "cap", "logprob": -0.125},
            {"token": "ability", "logprob": -0.25},
        ]}
        usage = {"completion_tokens": 2}
    else:
        usage = {"completion_tokens": 100}
    return {"model": spec.served_name, "choices": [choice], "usage": usage}


def _reasoning_requester(spec, recorded, *, content=None, reasoning="capability"):
    def requester(url, payload, _timeout):
        if url.endswith("/models"):
            return {"data": [{"id": spec.served_name}]}
        recorded.append(payload)
        return _reasoning_chat_response(
            spec,
            fingerprint=payload["max_tokens"] == 16,
            content=content,
            reasoning=reasoning,
        )

    return requester


def test_probe_chat_payloads_disable_thinking_and_accept_reasoning_only_responses():
    from serving_probe import probe_server

    spec = CANDIDATES["qwen36"]
    recorded = []

    result = probe_server(
        "http://fake/v1",
        spec,
        request=_reasoning_requester(spec, recorded),
        **_evidence(spec),
    )

    assert [payload["max_tokens"] for payload in recorded] == [16, 400]
    for payload in recorded:
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["temperature"] == 0.0
    assert result["healthy"] is True
    assert result["temperature_zero_fingerprint"]["tokens"] == ["cap", "ability"]
    assert result["temperature_zero_fingerprint"]["logprobs"] == [-0.125, -0.25]
    assert result["throughput_probe"]["completion_tokens"] == 100


def test_probe_accepts_content_only_responses_without_reasoning_field():
    from serving_probe import probe_server

    spec = CANDIDATES["qwen36"]

    def requester(url, payload, _timeout):
        if url.endswith("/models"):
            return {"data": [{"id": spec.served_name}]}
        response = _reasoning_chat_response(
            spec, fingerprint=payload["max_tokens"] == 16, content="ok", reasoning=None
        )
        del response["choices"][0]["message"]["reasoning_content"]
        return response

    result = probe_server("http://fake/v1", spec, request=requester, **_evidence(spec))

    assert result["healthy"] is True
    assert result["temperature_zero_fingerprint"]["tokens"] == ["cap", "ability"]


@pytest.mark.parametrize(
    "content,reasoning",
    [
        (None, None),
        ("", ""),
        (None, 7),
        (17, "capability"),
    ],
    ids=("both-missing", "both-empty", "non-string-reasoning", "non-string-content"),
)
def test_fingerprint_rejects_responses_with_no_usable_text(content, reasoning):
    from serving_probe import ProbeError, probe_server

    spec = CANDIDATES["qwen36"]

    with pytest.raises(ProbeError, match="fingerprint response choice"):
        probe_server(
            "http://fake/v1",
            spec,
            request=_reasoning_requester(spec, [], content=content, reasoning=reasoning),
            **_evidence(spec),
        )


# Verbatim lines from the live gate kernel's vllm-openai-server.log (vLLM 0.19,
# RTX Pro 6000, 2026-08-07 v2 run): a zero-offload serve emits NO offload
# vocabulary; its affirmative evidence is the engine's non-default args
# enumeration (no cpu_offload_gb => default 0) plus GPU placement lines.
_REAL_VLLM19_ZERO_OFFLOAD_LOG = (
    "(APIServer pid=147) INFO 08-07 22:39:14 [utils.py:233] non-default args: "
    "{'default_chat_template_kwargs': {'preserve_thinking': True}, "
    "'enable_auto_tool_choice': True, 'tool_call_parser': 'qwen3_coder', "
    "'host': '127.0.0.1', 'port': 1234, "
    "'model': '/kaggle/input/datasets/cmechevalier/face-of-agi-qwen36-35b-fp8-weights', "
    "'max_model_len': 65536, "
    "'served_model_name': ['cmechevalier/Qwen3.6-35B-A3B-FP8'], "
    "'generation_config': 'vllm', 'reasoning_parser': 'qwen3', "
    "'enable_prefix_caching': True, 'max_num_seqs': 512}\n"
    "(EngineCore pid=477) INFO 08-07 22:40:30 [gpu_model_runner.py:4820] "
    "Model loading took 34.23 GiB memory and 50.703710 seconds\n"
    "(EngineCore pid=477) INFO 08-07 22:42:47 [gpu_worker.py:436] "
    "Available KV cache memory: 44.39 GiB\n"
    "(EngineCore pid=477) INFO 08-07 22:42:47 [kv_cache_utils.py:1319] "
    "GPU KV cache size: 581,856 tokens\n"
    "(EngineCore pid=477) INFO 08-07 22:42:57 [core.py:283] "
    "init engine (profile, create kv cache, warmup model) took 146.63 seconds\n"
)


def test_real_vllm19_zero_offload_log_is_affirmative_zero_evidence():
    from serving_probe import _cpu_offload_evidence

    assert _cpu_offload_evidence(_REAL_VLLM19_ZERO_OFFLOAD_LOG) is False


def test_real_vllm19_log_shape_passes_the_probe_end_to_end():
    from serving_probe import probe_server

    spec = CANDIDATES["qwen36"]
    evidence = _evidence(spec, log=_REAL_VLLM19_ZERO_OFFLOAD_LOG)

    result = probe_server(
        "http://fake/v1", spec, request=_reasoning_requester(spec, []), **evidence
    )

    assert result["healthy"] is True
    assert result["cpu_offload"] is False


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (lambda log: log.replace("'max_num_seqs': 512}", "'max_num_seqs': 512, 'cpu_offload_gb': 4.0}"), True),
        (lambda log: log.replace("'max_num_seqs': 512}", "'max_num_seqs': 512, 'cpu_offload_gb': 0}"), False),
        (lambda log: "\n".join(line for line in log.splitlines() if "non-default args" not in line), None),
        (lambda log: "\n".join(line for line in log.splitlines() if "KV cache" not in line), None),
    ],
    ids=("offload-in-engine-args", "explicit-zero-in-engine-args", "no-args-enumeration", "no-gpu-placement"),
)
def test_offload_evidence_still_fails_closed_on_mutated_real_logs(mutate, expected):
    from serving_probe import _cpu_offload_evidence

    assert _cpu_offload_evidence(mutate(_REAL_VLLM19_ZERO_OFFLOAD_LOG)) is expected
