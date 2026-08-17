from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from offkaggle import qwen38_replay_receipt as receipt_crypto
from offkaggle.qwen38_replay_trace import canonical_json_sha256


RECEIPT_PRIVATE_KEY_HEX = (
    "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
)


def _load(name: str, filename: str):
    path = Path(__file__).parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _identity(revision: str = "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"):
    return {
        "model_revision": revision,
        "tokenizer_sha256": "a" * 64,
        "chat_template_sha256": "b" * 64,
        "runtime_versions": {
            "vllm": "0.19.0", "torch": "2.10.0", "flashinfer": "0.6.6",
        },
        "reasoning_parser": "qwen3",
        "tool_parser": "qwen3_coder",
        "default_chat_template_kwargs": {"preserve_thinking": True},
        "max_model_len": 65536,
        "kv_cache_dtype": "auto",
        "mtp": {"enabled": False, "num_speculative_tokens": 0},
    }


def test_snapshot_download_is_revision_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    serve = _load("qwen38_identity_serve_revision", "modal_vllm_serve_qwen38.py")
    calls = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        snapshot_download=lambda **kwargs: calls.append(kwargs) or "/cache/snapshot",
    ))

    assert serve._download_snapshot() == "/cache/snapshot"
    assert calls == [{
        "repo_id": "Qwen/Qwen3.8-27B-FP8",
        "revision": "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
    }]


def test_realized_identity_hashes_selected_bytes_and_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_identity_serve_realized", "modal_vllm_serve_qwen38.py")
    snapshot = tmp_path / "snapshots" / serve.HF_MODEL_REVISION
    snapshot.mkdir(parents=True)
    tokenizer = b'{"model":{"type":"BPE"}}\n'
    template = "{% for message in messages %}{{ message.content }}{% endfor %}"
    (snapshot / "tokenizer.json").write_bytes(tokenizer)
    (snapshot / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": template}), encoding="utf-8",
    )
    versions = {
        "vllm": "0.19.0", "torch": "2.10.0", "flashinfer-python": "0.6.6",
    }
    monkeypatch.setattr(
        serve.importlib.metadata, "version", lambda distribution: versions[distribution],
    )

    observed = serve._realized_server_identity(str(snapshot))

    assert observed == {
        **_identity(),
        "tokenizer_sha256": hashlib.sha256(tokenizer).hexdigest(),
        "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
    }


def test_expected_identity_is_deterministically_derived_from_pinned_snapshot_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_identity_serve_expected", "modal_vllm_serve_qwen38.py")
    snapshot = tmp_path / "snapshots" / serve.HF_MODEL_REVISION
    snapshot.mkdir(parents=True)
    tokenizer = b'{"model":{"type":"BPE"}}\n'
    template = "{% for message in messages %}{{ message.content }}{% endfor %}"
    (snapshot / "tokenizer.json").write_bytes(tokenizer)
    (snapshot / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": template}), encoding="utf-8",
    )
    monkeypatch.setattr(
        serve.importlib.metadata, "version",
        lambda distribution: pytest.fail(f"live package lookup: {distribution}"),
    )

    first = serve.derive_expected_server_identity_v1(str(snapshot))
    second = serve.derive_expected_server_identity_v1(str(snapshot))

    assert first == second == {
        **_identity(),
        "tokenizer_sha256": hashlib.sha256(tokenizer).hexdigest(),
        "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
    }


def test_realized_identity_rejects_revision_drift_before_serving(tmp_path: Path) -> None:
    serve = _load("qwen38_identity_serve_drift", "modal_vllm_serve_qwen38.py")
    snapshot = tmp_path / "snapshots" / ("0" * 40)
    snapshot.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="model snapshot identity is invalid") as caught:
        serve._realized_server_identity(str(snapshot))

    assert "0" * 40 not in str(caught.value)


def _handler(serve, token: str, identity: dict, *, authorization: str = "",
             path: str = "/v1/identity", method: str = "GET", body: bytes = b"",
             receipt_private_key: str | None = None, persistence_hook=None,
             upstream_timeout_s: int | None = None, handler_class=None):
    timeout_kwargs = ({} if upstream_timeout_s is None
                      else {"upstream_timeout_s": upstream_timeout_s})
    cls = handler_class or serve._auth_proxy_handler(
        token, identity, receipt_private_key=receipt_private_key,
        persistence_hook=persistence_hook, **timeout_kwargs)
    handler = cls.__new__(cls)
    handler.command = method
    handler.path = path
    handler.headers = {
        "Authorization": authorization,
        "Content-Length": str(len(body)),
    }
    handler.rfile = io.BytesIO(body)
    replies = []
    handler._reply = lambda code, body, ctype="application/json", replay_challenge=None, replay_session=None, response_receipt=None, append_capability=None, replay_final=None: replies.append(
        ((code, body, ctype) if all(
            item is None for item in (
                replay_challenge, replay_session, response_receipt, append_capability,
                replay_final))
         else (code, body, ctype, replay_challenge)
         if (replay_challenge is not None and replay_session is None
             and response_receipt is None and append_capability is None
             and replay_final is None)
         else (code, body, ctype, replay_challenge, replay_session,
               response_receipt, append_capability, replay_final))
    )
    return handler, replies


def test_identity_endpoint_is_authenticated_and_returns_only_allowlisted_identity() -> None:
    serve = _load("qwen38_identity_serve_auth", "modal_vllm_serve_qwen38.py")
    identity = _identity()
    unauthenticated, denied = _handler(serve, "top-secret", identity)
    unauthenticated._handle()
    authenticated, allowed = _handler(
        serve, "top-secret", identity, authorization="Bearer top-secret",
    )
    authenticated._handle()

    assert denied == [(401, b'{"error":"unauthorized"}', "application/json")]
    assert allowed == [(200, json.dumps(
        identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii"), "application/json")]
    serialized = allowed[0][1].decode("ascii")
    for forbidden in ("top-secret", "Authorization", "Bearer", "http://", "TOKEN"):
        assert forbidden not in serialized


def test_auth_proxy_uses_explicit_upstream_timeout_without_changing_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_proxy_timeout", "modal_vllm_serve_qwen38.py")
    seen: list[int] = []

    class Upstream:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b"{}"

    def urlopen(_request, *, timeout):
        seen.append(timeout)
        return Upstream()

    monkeypatch.setattr(serve.urllib.request, "urlopen", urlopen)
    explicit, _ = _handler(
        serve, "token", _identity(), authorization="Bearer token",
        path="/v1/chat/completions", method="POST", body=b"{}",
        upstream_timeout_s=300,
    )
    explicit._handle()
    legacy, _ = _handler(
        serve, "token", _identity(), authorization="Bearer token",
        path="/v1/chat/completions", method="POST", body=b"{}",
    )
    legacy._handle()

    assert seen == [300, serve.PROXY_UPSTREAM_TIMEOUT_S]


def test_authenticated_identity_echoes_and_consumes_exact_replay_challenge_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARC3_REPLAY_CHALLENGE_LEDGER", str(tmp_path / "ledger"))
    serve = _load("qwen38_identity_replay_challenge", "modal_vllm_serve_qwen38.py")
    handler, replies = _handler(
        serve, "top-secret", _identity(), authorization="Bearer top-secret")
    handler.headers["X-ARC3-Replay-Challenge"] = "a" * 64
    handler._handle()

    assert replies == [(
        200,
        json.dumps(_identity(), sort_keys=True, separators=(",", ":"),
                   ensure_ascii=True).encode("ascii"),
        "application/json",
        "a" * 64,
    )]
    reused, denied = _handler(
        serve, "top-secret", _identity(), authorization="Bearer top-secret")
    reused.headers["X-ARC3-Replay-Challenge"] = "a" * 64
    reused._handle()
    assert denied == [(409, b'{"error":"replay rejected"}', "application/json")]


def test_server_issues_durable_session_and_signed_sequence_consuming_response_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_signed_replay_receipt", "modal_vllm_serve_qwen38.py")
    monkeypatch.setenv("ARC3_REPLAY_CHALLENGE_LEDGER", str(tmp_path / "ledger"))
    persisted: list[str] = []
    identity = _identity()
    manifest_sha256 = "b" * 64
    raw_challenge = "c" * 64
    challenge_sha256 = hashlib.sha256(bytes.fromhex(raw_challenge)).hexdigest()
    identity_sha256 = canonical_json_sha256(identity)

    identity_handler, identity_replies = _handler(
        serve, "top-secret", identity, authorization="Bearer top-secret",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: persisted.append("persisted"),
    )
    identity_handler.headers.update({
        "X-ARC3-Run-Challenge": raw_challenge,
        "X-ARC3-Manifest-SHA256": manifest_sha256,
        "X-ARC3-Server-Identity-SHA256": identity_sha256,
    })
    identity_handler._handle()
    assert identity_replies[0][:3] == (
        200, json.dumps(identity, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=True).encode("ascii"), "application/json")
    session_encoded = identity_replies[0][4]
    authority = receipt_crypto.decode_header_document(session_encoded)
    public_key = receipt_crypto.public_key_v1_from_private_hex(RECEIPT_PRIVATE_KEY_HEX)
    session = receipt_crypto.verify_document_v1(public_key, authority)
    assert session["run_challenge_sha256"] == challenge_sha256
    assert session["expected_record_count"] == 120
    reused_identity, reuse_denied = _handler(
        serve, "top-secret", identity, authorization="Bearer top-secret",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: persisted.append("unexpected"),
    )
    reused_identity.headers.update(identity_handler.headers)
    reused_identity._handle()
    assert reuse_denied == [
        (409, b'{"error":"replay rejected"}', "application/json")]

    response_body = json.dumps({
        "id": "chatcmpl-2123456789abcdef", "object": "chat.completion",
        "prompt_token_ids": [10, 11],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop", "token_ids": [20]}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }, sort_keys=True, separators=(",", ":")).encode("ascii")
    request_body = json.dumps({
        "model": "synthetic", "stream": False, "return_token_ids": True,
    }, sort_keys=True, separators=(",", ":")).encode("ascii")
    request_sha256 = hashlib.sha256(request_body).hexdigest()
    correlation = canonical_json_sha256({
        "domain": "arc3-qwen38-request-correlation-v2",
        "manifest_sha256": manifest_sha256,
        "run_challenge_sha256": challenge_sha256,
        "session_id": session["session_id"],
        "sequence": 0,
        "request_sha256": request_sha256,
    })

    class Upstream:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return response_body

    monkeypatch.setattr(serve.urllib.request, "urlopen", lambda *args, **kwargs: Upstream())
    chat, replies = _handler(
        serve, "top-secret", identity, authorization="Bearer top-secret",
        path="/v1/chat/completions", method="POST", body=request_body,
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: persisted.append("persisted"),
    )
    chat.headers.update({
        "X-ARC3-Replay-Session": session_encoded,
        "X-ARC3-Sequence": "0",
        "X-ARC3-Request-SHA256": request_sha256,
        "X-ARC3-Request-Correlation": correlation,
    })
    chat._handle()
    assert replies[0][:3] == (200, response_body, "application/json")
    receipt = receipt_crypto.decode_header_document(replies[0][5])
    receipt_payload = receipt_crypto.verify_document_v1(public_key, receipt)
    assert receipt_payload["request_correlation_id"] == correlation
    assert receipt_payload["response_body_sha256"] == hashlib.sha256(response_body).hexdigest()
    assert receipt_payload["sequence"] == 0
    assert receipt_payload["append_capability_sha256"] == hashlib.sha256(
        bytes.fromhex(replies[0][6])).hexdigest()
    assert persisted == ["persisted", "persisted", "persisted"]

    replayed, denied = _handler(
        serve, "top-secret", identity, authorization="Bearer top-secret",
        path="/v1/chat/completions", method="POST", body=request_body,
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: persisted.append("unexpected"),
    )
    replayed.headers.update(chat.headers)
    replayed._handle()
    assert denied == [(409, b'{"error":"replay rejected"}', "application/json")]


def test_server_finalizes_only_exact_attempt_ledger_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_signed_replay_final", "modal_vllm_serve_qwen38.py")
    ledger = tmp_path / "ledger"
    monkeypatch.setenv("ARC3_REPLAY_CHALLENGE_LEDGER", str(ledger))
    identity = _identity()
    raw_challenge = "d" * 64
    challenge_sha256 = hashlib.sha256(bytes.fromhex(raw_challenge)).hexdigest()
    handler, replies = _handler(
        serve, "top-secret", identity, authorization="Bearer top-secret",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    handler.headers.update({
        "X-ARC3-Run-Challenge": raw_challenge,
        "X-ARC3-Manifest-SHA256": "e" * 64,
        "X-ARC3-Server-Identity-SHA256": canonical_json_sha256(identity),
    })
    handler._handle()
    session_encoded = replies[0][4]
    authority = receipt_crypto.decode_header_document(session_encoded)
    state_path = ledger / f"challenge-{challenge_sha256}.json"
    state = json.loads(state_path.read_text())
    state.update(attempts=120, successes=120, errors=0, next_sequence=120)
    state_path.write_bytes(receipt_crypto.canonical_bytes(state))

    finalizer, final_replies = _handler(
        serve, "top-secret", identity, authorization="Bearer top-secret",
        path="/v1/replay/finalize", method="POST",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    finalizer.headers["X-ARC3-Replay-Session"] = session_encoded
    finalizer._handle()
    assert final_replies[0][:3] == (
        200, b'{"status":"finalized"}', "application/json")
    signed_final = receipt_crypto.decode_header_document(final_replies[0][7])
    payload = receipt_crypto.verify_document_v1(
        receipt_crypto.public_key_v1_from_private_hex(RECEIPT_PRIVATE_KEY_HEX),
        signed_final)
    assert payload == {
        "schema_version": 2,
        "domain": "arc3-qwen38-replay-final-v2",
        "manifest_sha256": "e" * 64,
        "run_challenge_sha256": challenge_sha256,
        "session_id": authority["payload"]["session_id"],
        "server_identity_sha256": canonical_json_sha256(identity),
        "attempts": 120, "successes": 120, "errors": 0,
        "next_sequence": 120,
        "policy": "exactly_one_no_retry_abort_on_non_2xx",
    }
    finalizer2, denied = _handler(
        serve, "top-secret", identity, authorization="Bearer top-secret",
        path="/v1/replay/finalize", method="POST",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    finalizer2.headers["X-ARC3-Replay-Session"] = session_encoded
    finalizer2._handle()
    assert denied == [(409, b'{"error":"replay rejected"}', "application/json")]


@pytest.mark.parametrize(
    ("method", "body", "content_lengths", "transfer_encoding", "challenge"),
    [
        ("GET", b"", ["0"], None, None),
        ("PUT", b"", ["0"], None, None),
        ("DELETE", b"", ["0"], None, None),
        ("PATCH", b"", ["0"], None, None),
        ("HEAD", b"", ["0"], None, None),
        ("OPTIONS", b"", ["0"], None, None),
        ("BREW", b"", ["0"], None, None),
        ("POST", b"not-empty", [str(len(b"not-empty"))], None, None),
        ("POST", b"", ["malformed"], None, None),
        ("POST", b"", [], None, None),
        ("POST", b"", ["+0"], None, None),
        ("POST", b"", ["00"], None, None),
        ("POST", b"", [" 0"], None, None),
        ("POST", b"", ["0", "0"], None, None),
        ("POST", b"chunked", [], "chunked", None),
        ("POST", b"", ["0"], None, "x"),
    ],
    ids=[
        "get", "put", "delete", "patch", "head", "options", "extension-method",
        "nonempty-body", "bad-content-length", "missing-content-length",
        "plus-zero-content-length", "double-zero-content-length",
        "space-content-length", "duplicate-content-length", "chunked-body",
        "unrelated-malformed-challenge",
    ],
)
def test_attributable_malformed_finalize_durably_poisons_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    method: str, body: bytes, content_lengths: list[str],
    transfer_encoding: str | None, challenge: str | None,
) -> None:
    serve = _load(
        f"qwen38_malformed_finalize_{method}_{len(body)}_"
        f"{len(content_lengths)}_{transfer_encoding}_{challenge}",
        "modal_vllm_serve_qwen38.py")
    ledger = tmp_path / "ledger"
    monkeypatch.setenv("ARC3_REPLAY_CHALLENGE_LEDGER", str(ledger))
    identity = _identity()
    raw_challenge = "a" * 64
    challenge_sha256 = hashlib.sha256(bytes.fromhex(raw_challenge)).hexdigest()
    identity_handler, replies = _handler(
        serve, "token", identity, authorization="Bearer token",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    identity_handler.headers.update({
        "X-ARC3-Run-Challenge": raw_challenge,
        "X-ARC3-Manifest-SHA256": "b" * 64,
        "X-ARC3-Server-Identity-SHA256": canonical_json_sha256(identity),
    })
    identity_handler._handle()
    session_encoded = replies[0][4]
    state_path = ledger / f"challenge-{challenge_sha256}.json"
    state = json.loads(state_path.read_text())
    state.update(attempts=120, successes=120, errors=0, next_sequence=120)
    state_path.write_bytes(receipt_crypto.canonical_bytes(state))

    malformed, first_output = _handler(
        serve, "token", identity, authorization="Bearer token",
        path="/v1/replay/finalize", method=method, body=body,
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    malformed.headers["X-ARC3-Replay-Session"] = session_encoded
    if content_lengths:
        malformed.headers["Content-Length"] = content_lengths[0]
    else:
        malformed.headers.pop("Content-Length", None)
    if transfer_encoding is not None:
        malformed.headers["Transfer-Encoding"] = transfer_encoding
    if challenge is not None:
        malformed.headers["X-ARC3-Replay-Challenge"] = challenge

    class Headers(dict):
        def get_all(self, name, failobj=None):
            if name.casefold() == "content-length":
                return content_lengths or failobj
            value = self.get(name)
            return [value] if value is not None else failobj

    malformed.headers = Headers(malformed.headers)
    getattr(malformed, f"do_{method}")()
    assert first_output == [
        (400, b'{"error":"invalid request"}', "application/json")]

    retry, retry_output = _handler(
        serve, "token", identity, authorization="Bearer token",
        path="/v1/replay/finalize", method="POST", body=b"",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    retry.headers["X-ARC3-Replay-Session"] = session_encoded
    retry._handle()
    assert retry_output == [
        (409, b'{"error":"replay rejected"}', "application/json")]
    poisoned = json.loads(state_path.read_text())
    assert poisoned["finalize_attempted"] is True
    assert poisoned["finalized"] is False


def test_finalize_attempt_persistence_failure_quarantines_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_finalize_persistence", "modal_vllm_serve_qwen38.py")
    ledger = tmp_path / "ledger"
    monkeypatch.setenv("ARC3_REPLAY_CHALLENGE_LEDGER", str(ledger))
    identity = _identity()
    persistence_calls = 0

    def persist() -> None:
        nonlocal persistence_calls
        persistence_calls += 1
        if persistence_calls > 1:
            raise RuntimeError("volume unavailable")

    raw_challenge = "c" * 64
    challenge_sha256 = hashlib.sha256(bytes.fromhex(raw_challenge)).hexdigest()
    identity_handler, replies = _handler(
        serve, "token", identity, authorization="Bearer token",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=persist,
    )
    identity_handler.headers.update({
        "X-ARC3-Run-Challenge": raw_challenge,
        "X-ARC3-Manifest-SHA256": "d" * 64,
        "X-ARC3-Server-Identity-SHA256": canonical_json_sha256(identity),
    })
    identity_handler._handle()
    session_encoded = replies[0][4]
    state_path = ledger / f"challenge-{challenge_sha256}.json"
    state = json.loads(state_path.read_text())
    state.update(attempts=120, successes=120, errors=0, next_sequence=120)
    state_path.write_bytes(receipt_crypto.canonical_bytes(state))

    finalize, output = _handler(
        serve, "token", identity, authorization="Bearer token",
        path="/v1/replay/finalize", method="POST", body=b"",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=persist,
        handler_class=type(identity_handler),
    )
    finalize.headers["X-ARC3-Replay-Session"] = session_encoded
    finalize._handle()
    assert output == [(502, b'{"error":"upstream unavailable"}', "application/json")]
    failed_state = json.loads(state_path.read_text())
    assert failed_state["finalize_attempted"] is True
    assert failed_state["finalized"] is False

    retry, denied = _handler(
        serve, "token", identity, authorization="Bearer token",
        path="/v1/replay/finalize", method="POST", body=b"",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=persist,
        handler_class=type(identity_handler),
    )
    retry.headers["X-ARC3-Replay-Session"] = session_encoded
    retry._handle()
    assert denied == [(503, b'{"error":"service unavailable"}', "application/json")]


def test_finalize_local_ledger_write_failure_quarantines_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_finalize_local_write", "modal_vllm_serve_qwen38.py")
    ledger = tmp_path / "ledger"
    monkeypatch.setenv("ARC3_REPLAY_CHALLENGE_LEDGER", str(ledger))
    identity = _identity()
    raw_challenge = "e" * 64
    challenge_sha256 = hashlib.sha256(bytes.fromhex(raw_challenge)).hexdigest()
    identity_handler, replies = _handler(
        serve, "token", identity, authorization="Bearer token",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    identity_handler.headers.update({
        "X-ARC3-Run-Challenge": raw_challenge,
        "X-ARC3-Manifest-SHA256": "f" * 64,
        "X-ARC3-Server-Identity-SHA256": canonical_json_sha256(identity),
    })
    identity_handler._handle()
    session_encoded = replies[0][4]
    state_path = ledger / f"challenge-{challenge_sha256}.json"
    state = json.loads(state_path.read_text())
    state.update(attempts=120, successes=120, errors=0, next_sequence=120)
    state_path.write_bytes(receipt_crypto.canonical_bytes(state))
    real_ftruncate = serve.os.ftruncate
    failures = 0

    def fail_first_ftruncate(fd: int, length: int) -> None:
        nonlocal failures
        failures += 1
        if failures == 1:
            raise OSError("local ledger unavailable")
        real_ftruncate(fd, length)

    monkeypatch.setattr(serve.os, "ftruncate", fail_first_ftruncate)
    handler_class = type(identity_handler)
    finalize, output = _handler(
        serve, "token", identity, authorization="Bearer token",
        path="/v1/replay/finalize", method="POST", body=b"",
        handler_class=handler_class,
    )
    finalize.headers["X-ARC3-Replay-Session"] = session_encoded
    finalize._handle()
    assert output == [(502, b'{"error":"upstream unavailable"}', "application/json")]
    assert json.loads(state_path.read_text())["finalize_attempted"] is False

    retry, denied = _handler(
        serve, "token", identity, authorization="Bearer token",
        path="/v1/replay/finalize", method="POST", body=b"",
        handler_class=handler_class,
    )
    retry.headers["X-ARC3-Replay-Session"] = session_encoded
    retry._handle()
    assert denied == [(503, b'{"error":"service unavailable"}', "application/json")]


def test_non_2xx_durably_poisons_retry_and_finalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_signed_replay_error", "modal_vllm_serve_qwen38.py")
    ledger = tmp_path / "ledger"
    monkeypatch.setenv("ARC3_REPLAY_CHALLENGE_LEDGER", str(ledger))
    identity = _identity()
    raw_challenge = "8" * 64
    challenge_sha256 = hashlib.sha256(bytes.fromhex(raw_challenge)).hexdigest()
    identity_handler, replies = _handler(
        serve, "top-secret", identity, authorization="Bearer top-secret",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    identity_handler.headers.update({
        "X-ARC3-Run-Challenge": raw_challenge,
        "X-ARC3-Manifest-SHA256": "9" * 64,
        "X-ARC3-Server-Identity-SHA256": canonical_json_sha256(identity),
    })
    identity_handler._handle()
    session_encoded = replies[0][4]
    authority = receipt_crypto.decode_header_document(session_encoded)
    session = authority["payload"]
    request_body = b'{"model":"synthetic","return_token_ids":true,"stream":false}'
    request_sha256 = hashlib.sha256(request_body).hexdigest()
    correlation = canonical_json_sha256({
        "domain": "arc3-qwen38-request-correlation-v2",
        "manifest_sha256": session["manifest_sha256"],
        "run_challenge_sha256": session["run_challenge_sha256"],
        "session_id": session["session_id"],
        "sequence": 0,
        "request_sha256": request_sha256,
    })

    def upstream_error(*_args, **_kwargs):
        raise serve.urllib.error.HTTPError(
            "http://upstream", 503, "unavailable", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr(serve.urllib.request, "urlopen", upstream_error)

    def request_handler(path="/v1/chat/completions", body=request_body):
        handler, output = _handler(
            serve, "top-secret", identity, authorization="Bearer top-secret",
            path=path, method="POST", body=body,
            receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
            persistence_hook=lambda: None,
        )
        handler.headers["X-ARC3-Replay-Session"] = session_encoded
        if body:
            handler.headers.update({
                "X-ARC3-Sequence": "0",
                "X-ARC3-Request-SHA256": request_sha256,
                "X-ARC3-Request-Correlation": correlation,
            })
        handler._handle()
        return output

    assert request_handler() == [(503, b"{}", "application/json")]
    state = json.loads((
        ledger / f"challenge-{challenge_sha256}.json").read_text())
    assert state == {
        "schema_version": 2,
        "session_authority_v1": authority,
        "next_sequence": 0,
        "attempts": 1,
        "successes": 0,
        "errors": 1,
        "finalize_attempted": False,
        "finalized": False,
    }
    assert request_handler() == [
        (409, b'{"error":"replay rejected"}', "application/json")]
    assert request_handler("/v1/replay/finalize", b"") == [
        (409, b'{"error":"replay rejected"}', "application/json")]


def test_attributable_invalid_attempt_then_all_valid_requests_cannot_finalize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_attributable_invalid", "modal_vllm_serve_qwen38.py")
    ledger = tmp_path / "ledger"
    monkeypatch.setenv("ARC3_REPLAY_CHALLENGE_LEDGER", str(ledger))
    identity = _identity()
    raw_challenge = "6" * 64
    challenge_sha256 = hashlib.sha256(bytes.fromhex(raw_challenge)).hexdigest()
    identity_handler, replies = _handler(
        serve, "token", identity, authorization="Bearer token",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    identity_handler.headers.update({
        "X-ARC3-Run-Challenge": raw_challenge,
        "X-ARC3-Manifest-SHA256": "7" * 64,
        "X-ARC3-Server-Identity-SHA256": canonical_json_sha256(identity),
    })
    identity_handler._handle()
    session_encoded = replies[0][4]
    session = receipt_crypto.decode_header_document(session_encoded)["payload"]
    body = b'{"model":"synthetic","return_token_ids":true,"stream":false}'

    def attempt(
        sequence: int, request_sha256: str, *, correlation_override=None,
    ):
        correlation = canonical_json_sha256({
            "domain": "arc3-qwen38-request-correlation-v2",
            "manifest_sha256": session["manifest_sha256"],
            "run_challenge_sha256": session["run_challenge_sha256"],
            "session_id": session["session_id"],
            "sequence": sequence,
            "request_sha256": request_sha256,
        })
        handler, output = _handler(
            serve, "token", identity, authorization="Bearer token",
            path="/v1/chat/completions", method="POST", body=body,
            receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
            persistence_hook=lambda: None,
        )
        handler.headers.update({
            "X-ARC3-Replay-Session": session_encoded,
            "X-ARC3-Sequence": str(sequence),
            "X-ARC3-Request-SHA256": request_sha256,
            "X-ARC3-Request-Correlation": (
                correlation if correlation_override is None
                else correlation_override),
        })
        handler._handle()
        return output

    assert attempt(0, "0" * 64) == [
        (400, b'{"error":"invalid request"}', "application/json")]
    correct_sha256 = hashlib.sha256(body).hexdigest()
    assert attempt(0, correct_sha256, correlation_override="f" * 64) == [
        (400, b'{"error":"invalid request"}', "application/json")]
    for sequence in range(120):
        assert attempt(sequence, correct_sha256) == [
            (409, b'{"error":"replay rejected"}', "application/json")]

    state = json.loads((
        ledger / f"challenge-{challenge_sha256}.json").read_text())
    assert state["attempts"] == 122
    assert state["successes"] == 0
    assert state["errors"] == 122
    assert state["next_sequence"] == 0
    finalizer, final_output = _handler(
        serve, "token", identity, authorization="Bearer token",
        path="/v1/replay/finalize", method="POST", body=b"",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    finalizer.headers["X-ARC3-Replay-Session"] = session_encoded
    finalizer._handle()
    assert final_output == [
        (409, b'{"error":"replay rejected"}', "application/json")]


def test_persistence_failure_quarantines_handler_after_bounded_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_durability_quarantine", "modal_vllm_serve_qwen38.py")
    monkeypatch.setenv("ARC3_REPLAY_CHALLENGE_LEDGER", str(tmp_path / "ledger"))
    identity = _identity()
    persistence_calls = 0

    def persist():
        nonlocal persistence_calls
        persistence_calls += 1
        if persistence_calls > 1:
            raise RuntimeError("volume commit unavailable")

    raw_challenge = "4" * 64
    identity_handler, replies = _handler(
        serve, "token", identity, authorization="Bearer token",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=persist,
    )
    identity_handler.headers.update({
        "X-ARC3-Run-Challenge": raw_challenge,
        "X-ARC3-Manifest-SHA256": "5" * 64,
        "X-ARC3-Server-Identity-SHA256": canonical_json_sha256(identity),
    })
    identity_handler._handle()
    session_encoded = replies[0][4]
    session = receipt_crypto.decode_header_document(session_encoded)["payload"]
    body = b'{"model":"synthetic","return_token_ids":true,"stream":false}'
    request_sha256 = hashlib.sha256(body).hexdigest()
    correlation = canonical_json_sha256({
        "domain": "arc3-qwen38-request-correlation-v2",
        "manifest_sha256": session["manifest_sha256"],
        "run_challenge_sha256": session["run_challenge_sha256"],
        "session_id": session["session_id"],
        "sequence": 0,
        "request_sha256": request_sha256,
    })
    handler_class = type(identity_handler)

    def chat():
        handler, output = _handler(
            serve, "token", identity, authorization="Bearer token",
            path="/v1/chat/completions", method="POST", body=body,
            handler_class=handler_class,
        )
        handler.headers.update({
            "X-ARC3-Replay-Session": session_encoded,
            "X-ARC3-Sequence": "0",
            "X-ARC3-Request-SHA256": request_sha256,
            "X-ARC3-Request-Correlation": correlation,
        })
        handler._handle()
        return output

    assert chat() == [(502, b'{"error":"upstream unavailable"}', "application/json")]
    assert persistence_calls == 4
    assert chat() == [(503, b'{"error":"service unavailable"}', "application/json")]
    assert persistence_calls == 4

    # Simulate a cold container restart: in-memory quarantine is gone, but the
    # old authority remains cryptographically bound to the dead process.
    serve._REPLAY_PROCESS_ID = "e" * 64
    restarted, restarted_output = _handler(
        serve, "token", identity, authorization="Bearer token",
        path="/v1/chat/completions", method="POST", body=body,
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    restarted.headers.update({
        "X-ARC3-Replay-Session": session_encoded,
        "X-ARC3-Sequence": "0",
        "X-ARC3-Request-SHA256": request_sha256,
        "X-ARC3-Request-Correlation": correlation,
    })
    restarted._handle()
    assert restarted_output == [
        (400, b'{"error":"invalid request"}', "application/json")]

def test_replay_ledger_rejects_symlinked_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    monkeypatch.setenv(
        "ARC3_REPLAY_CHALLENGE_LEDGER", str(alias / "ledger"))
    serve = _load("qwen38_replay_ledger_symlink", "modal_vllm_serve_qwen38.py")
    handler, replies = _handler(
        serve, "top-secret", _identity(), authorization="Bearer top-secret",
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=lambda: None,
    )
    handler.headers.update({
        "X-ARC3-Run-Challenge": "d" * 64,
        "X-ARC3-Manifest-SHA256": "b" * 64,
        "X-ARC3-Server-Identity-SHA256": canonical_json_sha256(_identity()),
    })
    handler._handle()
    assert replies == [(503, b'{"error":"service unavailable"}', "application/json")]


@pytest.mark.parametrize("authorization", [
    "Basic top-secret",
    "Bearer",
    "Bearer top-secret-suffix",
    "Bearertop-secret",
    "Bearer  top-secret",
])
def test_identity_endpoint_rejects_malformed_or_nonexact_bearer_credentials(
    authorization: str,
) -> None:
    serve = _load(
        "qwen38_identity_serve_auth_malformed_" + hashlib.sha256(
            authorization.encode()).hexdigest()[:8],
        "modal_vllm_serve_qwen38.py",
    )
    handler, replies = _handler(
        serve, "top-secret", _identity(), authorization=authorization,
    )

    handler._handle()

    assert replies == [(401, b'{"error":"unauthorized"}', "application/json")]


def test_proxy_errors_are_generic_and_do_not_echo_backend_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve = _load("qwen38_identity_serve_errors", "modal_vllm_serve_qwen38.py")
    secret = "backend secret Bearer reusable-value https://user:pass@example.test"
    monkeypatch.setattr(
        serve.urllib.request, "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError(secret)),
    )
    handler, replies = _handler(
        serve, "top-secret", _identity(), authorization="Bearer top-secret",
        path="/v1/chat/completions", method="POST",
    )
    handler._handle()

    assert replies[0][0] == 502
    assert replies[0][1] == b'{"error":"upstream unavailable"}'
    assert secret not in replies[0][1].decode("ascii")


@pytest.mark.parametrize("mutation", [
    lambda value: value.update({"extra": "x"}),
    lambda value: value.pop("mtp"),
    lambda value: value.update({"max_model_len": True}),
    lambda value: value.update({"runtime_versions": {"vllm": "0.19.0"}}),
    lambda value: value.update({"mtp": {"enabled": 0, "num_speculative_tokens": 0}}),
])
def test_driver_rejects_malformed_server_identity(mutation) -> None:
    driver = _load("qwen38_identity_driver_malformed", "../submission/_ab_patch_closure/pc_driver.py")
    value = _identity()
    mutation(value)

    with pytest.raises(ValueError, match="server identity is invalid"):
        driver._pc_validated_server_identity(value)


@pytest.mark.parametrize("mutation", [
    lambda value: type("DictSubclass", (dict,), {})(value),
    lambda value: {**value, "runtime_versions": type("DictSubclass", (dict,), {})(
        value["runtime_versions"])},
    lambda value: {**value, "mtp": type("DictSubclass", (dict,), {})(value["mtp"])},
])
def test_driver_rejects_server_identity_container_subclasses(mutation) -> None:
    driver = _load("qwen38_identity_driver_subclass", "../submission/_ab_patch_closure/pc_driver.py")

    with pytest.raises(ValueError, match="server identity is invalid"):
        driver._pc_validated_server_identity(mutation(_identity()))


@pytest.mark.parametrize("mutation", [
    lambda value, subclass: value.update({"reasoning_parser": subclass("qwen3")}),
    lambda value, subclass: value["runtime_versions"].update({
        "vllm": subclass("0.19.0"),
    }),
    lambda value, subclass: value.update({"kv_cache_dtype": subclass("auto")}),
    lambda value, subclass: value.update({
        subclass("reasoning_parser"): value.pop("reasoning_parser"),
    }),
])
def test_driver_rejects_server_identity_scalar_and_key_subclasses(mutation) -> None:
    driver = _load(
        "qwen38_identity_driver_scalar_subclass",
        "../submission/_ab_patch_closure/pc_driver.py",
    )
    subclass = type("StringSubclass", (str,), {})
    value = _identity()
    mutation(value, subclass)

    with pytest.raises(ValueError, match="server identity is invalid"):
        driver._pc_validated_server_identity(value)


def test_driver_rejects_realized_revision_drift_without_leaking_auth_or_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver = _load("qwen38_identity_driver_drift", "../submission/_ab_patch_closure/pc_driver.py")
    expected = _identity()
    realized = _identity("0" * 40)
    seen = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(self.payload).encode("utf-8")

    def urlopen(request, timeout):
        seen.append(request)
        if isinstance(request, str):
            return Response({"data": [{"id": "Qwen/Qwen3.8-27B-FP8"}]})
        return Response(realized)

    monkeypatch.setenv("LOCAL_ANALYZER_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LOCAL_ANALYZER_MODEL_ID", "Qwen/Qwen3.8-27B-FP8")
    monkeypatch.setenv("LOCAL_ANALYZER_API_KEY", "reusable-secret")
    monkeypatch.setattr(driver._pc_urlreq, "urlopen", urlopen)

    with pytest.raises(
        RuntimeError, match="server identity differs from immutable manifest",
    ) as caught:
        driver._pc_serving_probe(expected)

    assert len(seen) == 2
    serialized_error = str(caught.value)
    for forbidden in ("reusable-secret", "Authorization", "Bearer", "example.test"):
        assert forbidden not in serialized_error


def test_registered_identity_config_freezes_exact_server_identity() -> None:
    run_wave = _load("qwen38_identity_manifest_exact", "run_wave.py")
    identity = _identity()

    config = run_wave.registered_identity_config(
        temperature=0.6, seed=38101, upscale=4, per_game_s=7920,
        concurrency=28, server_identity_v1=identity,
    )

    assert config["server_identity_v1"] == identity
    assert config["server_identity_v1"] is not identity
    assert "server_identity_v1" not in run_wave.registered_identity_config(
        temperature=0.6, seed=38101, upscale=4, per_game_s=7920,
        concurrency=28,
    )


@pytest.mark.parametrize("mutation", [
    lambda value: value.update({"extra": "x"}),
    lambda value: value.pop("model_revision"),
    lambda value: value.update({"model_revision": "0" * 40}),
    lambda value: value.update({"tokenizer_sha256": "not-a-digest"}),
    lambda value: value["runtime_versions"].update({"vllm": "0.20.0"}),
    lambda value: value.update({"reasoning_parser": "other"}),
    lambda value: value.update({"max_model_len": True}),
    lambda value: value["mtp"].update({"enabled": 0}),
])
def test_registered_identity_config_rejects_server_identity_drift(mutation) -> None:
    run_wave = _load("qwen38_identity_manifest_drift", "run_wave.py")
    identity = _identity()
    mutation(identity)

    with pytest.raises(ValueError, match="server identity is invalid"):
        run_wave.registered_identity_config(
            temperature=0.6, seed=38101, upscale=4, per_game_s=7920,
            concurrency=28, server_identity_v1=identity,
        )


def test_registered_identity_config_rejects_server_identity_subclasses() -> None:
    run_wave = _load("qwen38_identity_manifest_subclass", "run_wave.py")
    identity = type("DictSubclass", (dict,), {})(_identity())

    with pytest.raises(ValueError, match="server identity is invalid"):
        run_wave.registered_identity_config(
            temperature=0.6, seed=38101, upscale=4, per_game_s=7920,
            concurrency=28, server_identity_v1=identity,
        )


def test_screen_freezes_server_identity_into_every_controlled_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    screen = _load("qwen38_identity_screen_manifest", "qwen38_screen.py")
    identity = _identity()
    specs = screen.build_screen_commands(
        python=Path(sys.executable), runner=Path(__file__).with_name("run_wave.py"),
        base_url="https://example.test/v1", output_root=tmp_path,
        seed=38101, per_game_s=3600, runner_arm="shipped",
    )
    full_ids = [f"{stem}-00000000" for stem in screen.FOCUS_GAMES]
    monkeypatch.setattr(screen, "screen_environment_identity", lambda: {
        "full_game_ids": full_ids,
        "environment_manifest_sha256": "e" * 64,
        "toolkit_revision": "toolkit-revision",
    })
    monkeypatch.setattr(screen, "identity_code_hashes", lambda *_args, **_kwargs: {
        "runner": "a" * 64,
    })

    block = screen.build_block_expectation(
        specs, block_id="fixed-block", created_utc="2026-08-17T12:00:00Z",
        server_identity_v1=identity,
    )

    assert len(block.arms) == 4
    assert all(arm.config["server_identity_v1"] == identity for arm in block.arms)

    block.arms[0].config["server_identity_v1"]["reasoning_parser"] = "drifted"
    with pytest.raises(ValueError, match="server identity is invalid"):
        screen.validate_request_control_block(block)


def test_server_identity_file_loader_rejects_extra_keys_without_echoing_values(
    tmp_path: Path,
) -> None:
    screen = _load("qwen38_identity_screen_loader", "qwen38_screen.py")
    identity = _identity()
    identity["authorization"] = "Bearer reusable-secret"
    path = tmp_path / "identity.json"
    path.write_text(json.dumps(identity), encoding="utf-8")

    with pytest.raises(ValueError, match="server identity is invalid") as caught:
        screen.load_server_identity_v1(path)

    assert "reusable-secret" not in str(caught.value)


def test_manifest_validator_rejects_malformed_identity_on_legacy_arm() -> None:
    run_wave = _load("qwen38_identity_legacy_manifest", "run_wave.py")
    invalid = _identity()
    invalid["tool_parser"] = "drifted"
    block = SimpleNamespace(arms=(SimpleNamespace(
        experimental_arm="control", config={"server_identity_v1": invalid},
    ),))

    with pytest.raises(ValueError, match="server identity is invalid"):
        run_wave.validate_request_control_block(block)
