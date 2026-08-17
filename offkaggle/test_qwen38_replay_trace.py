from __future__ import annotations

import base64
import copy
import hashlib
import http.server
import importlib
import json
import os
from pathlib import Path
import subprocess
import struct
import sys
import threading
import zlib

import pytest

from offkaggle import run_wave
from offkaggle import test_qwen38_result_contract as result_fixtures
import offkaggle.qwen38_replay_trace as replay
import offkaggle.modal_vllm_serve_qwen38 as replay_serve
from offkaggle import qwen38_replay_receipt as receipt_crypto
from offkaggle.qwen38_replay_trace import (
    AtomicTraceLog,
    ReplayContractError,
    append_exact_trace_response,
    build_replay_manifest,
    canonical_json_sha256,
    create_replay_manifest,
    extract_exact_vllm_token_ids,
    load_replay_manifest,
    validate_corpus_document,
    validate_trace_log,
)
from submission._ab_patch_closure import pc_driver


REPO = Path(__file__).resolve().parents[1]
SCORED_CLIENT = REPO / "scratchpad/taaf_scored_ref/src/ARC3-Inference"
TOKENIZER_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
TEMPLATE_SHA256 = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"
RUN_CHALLENGE = "c" * 64
CAPTURE_URL = "https://capture.example/v1"
RECEIPT_PRIVATE_KEY_HEX = (
    "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
)
VALID_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))


def _png_data_url_from_chunks(
    chunks: list[tuple[bytes, bytes]], *, width: int = 1, height: int = 1,
    bit_depth: int = 8, color_type: int = 4, interlace: int = 0,
) -> str:
    ihdr = struct.pack(
        ">IIBBBBB", width, height, bit_depth, color_type, 0, 0, interlace)
    png = (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
           + b"".join(_png_chunk(kind, data) for kind, data in chunks))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _png_data_url(
    *, idat: bytes, width: int = 1, height: int = 1, interlace: int = 0,
) -> str:
    return _png_data_url_from_chunks(
        [(b"IDAT", idat), (b"IEND", b"")],
        width=width, height=height, interlace=interlace)


def _base_request(index: int = 0) -> dict[str, object]:
    return {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [{"role": "user", "content": f"synthetic-{index}"}],
    }


def _public_authority(corpus: dict[str, object]) -> dict[str, object]:
    string_digests: set[str] = set()

    def visit(value: object) -> None:
        if type(value) is str:
            string_digests.add(hashlib.sha256(value.encode("utf-8")).hexdigest())
        elif type(value) is list:
            for item in value:
                visit(item)
        elif type(value) is dict:
            for item in value.values():
                visit(item)

    visit(corpus)
    return {
        "schema_version": 1,
        "authority_type": "audited_local_public_synthetic_v1",
        "corpus_sha256": canonical_json_sha256(corpus),
        "allowed_string_sha256s": sorted(string_digests),
    }


def _identity() -> dict[str, object]:
    return {
        "model_revision": "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
        "tokenizer_sha256": TOKENIZER_SHA256,
        "chat_template_sha256": TEMPLATE_SHA256,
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


def _protected_corpus(count: int = 10) -> dict[str, object]:
    return {
        "schema_version": 1,
        "corpus_role": "protected",
        "prompts": [
            {
                "prompt_id": f"p-{index:02d}",
                "request_sha256": canonical_json_sha256(_base_request(index)),
                "strata": {
                    "game": f"g{index % 5}",
                    "turn": "first" if index % 2 == 0 else "continuation",
                    "prompt_length_quartile": (index % 4) + 1,
                    "phase": "inspect" if index % 2 == 0 else "act",
                },
            }
            for index in range(count)
        ],
    }


def _manifest_for_corpus(
    corpus: dict[str, object], *, capture_url: str = CAPTURE_URL,
    public_synthetic_authority: dict[str, object] | None = None,
    expected_public_synthetic_authority_sha256: str | None = None,
) -> dict[str, object]:
    return build_replay_manifest(
        corpus,
        model_identity={
            "model_id": "Qwen/Qwen3.8-27B-FP8",
            "model_revision": _identity()["model_revision"],
            "tokenizer_sha256": TOKENIZER_SHA256,
            "chat_template_sha256": TEMPLATE_SHA256,
        },
        server_identity_v1=_identity(),
        seeds=[17, 29, 43],
        public_synthetic_authority=public_synthetic_authority,
        expected_public_synthetic_authority_sha256=(
            expected_public_synthetic_authority_sha256),
        token_id_capture_authority={
            "schema_version": 1,
            "authority_type": "audited_replay_token_ids_v1",
            "corpus_sha256": canonical_json_sha256(corpus),
        },
        run_challenge_sha256=hashlib.sha256(bytes.fromhex(RUN_CHALLENGE)).hexdigest(),
        endpoint_fingerprint_sha256=canonical_json_sha256(
            replay._endpoint_fingerprint(capture_url)),
        receipt_public_key_v1=receipt_crypto.public_key_v1_from_private_hex(
            RECEIPT_PRIVATE_KEY_HEX),
    )


def _manifest() -> dict[str, object]:
    return _manifest_for_corpus(_protected_corpus())


def _request(arm_id: str = "A", *, prompt_index: int = 0, seed: int = 17) -> dict[str, object]:
    values = {
        "A": ("inherit", None), "B": ("medium", None),
        "C": ("inherit", 8192), "D": ("medium", 8192),
    }
    effort, cap = values[arm_id]
    request: dict[str, object] = {
        **_base_request(prompt_index),
        "stream": False,
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": True},
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
    }
    if effort != "inherit":
        request["chat_template_kwargs"]["reasoning_effort"] = effort
    if cap is not None:
        request["max_tokens"] = cap
    return request


def _response() -> dict[str, object]:
    return {
        "id": "chatcmpl-0123456789abcdef",
        "object": "chat.completion",
        "prompt_token_ids": [10, 11, 12],
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
            "token_ids": [20, 21],
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def _response_body(response: dict[str, object] | None = None) -> bytes:
    return json.dumps(
        _response() if response is None else response,
        sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")


def _session_authority(manifest: dict[str, object], session_id: str = "1" * 64):
    return receipt_crypto.sign_document_v1(RECEIPT_PRIVATE_KEY_HEX, {
        "schema_version": 2,
        "domain": "arc3-qwen38-replay-session-v2",
        "manifest_sha256": manifest["manifest_sha256"],
        "run_challenge_sha256": manifest["run_challenge_sha256"],
        "session_id": session_id,
        "server_identity_sha256": manifest["server_identity_sha256"],
        "receipt_public_key_sha256": canonical_json_sha256(
            manifest["receipt_public_key_v1"]),
        "server_process_id": "2" * 64,
        "expected_record_count": 120,
    })


def _expected_correlation(
    manifest: dict[str, object], session_id: str, order_index: int,
    request_sha256: str,
) -> str:
    return canonical_json_sha256({
        "domain": "arc3-qwen38-request-correlation-v2",
        "manifest_sha256": manifest["manifest_sha256"],
        "run_challenge_sha256": manifest["run_challenge_sha256"],
        "session_id": session_id,
        "sequence": order_index,
        "request_sha256": request_sha256,
    })


def _response_receipt(
    manifest: dict[str, object], session_id: str, order_index: int,
    request: dict[str, object], response_body: bytes,
    append_capability: str = "e" * 64,
):
    response = json.loads(response_body)
    request_sha256 = canonical_json_sha256(request)
    trace_claims_sha256 = replay.response_trace_claims_sha256(request, response)
    return receipt_crypto.sign_document_v1(RECEIPT_PRIVATE_KEY_HEX, {
        "schema_version": 2,
        "domain": "arc3-qwen38-response-receipt-v2",
        "manifest_sha256": manifest["manifest_sha256"],
        "run_challenge_sha256": manifest["run_challenge_sha256"],
        "session_id": session_id,
        "sequence": order_index,
        "request_sha256": request_sha256,
        "request_correlation_id": _expected_correlation(
            manifest, session_id, order_index, request_sha256),
        "response_id": response["id"],
        "response_body_sha256": hashlib.sha256(response_body).hexdigest(),
        "trace_claims_sha256": trace_claims_sha256,
        "response_diagnostics_sha256": canonical_json_sha256(
            replay.response_diagnostics_v1(request, response)),
        "append_capability_sha256": hashlib.sha256(
            bytes.fromhex(append_capability)).hexdigest(),
        "server_identity_sha256": manifest["server_identity_sha256"],
    })


def _append_direct(
    *, log, manifest, order_index, request, response,
    latency_monotonic_seconds,
):
    body = _response_body(response)
    authority = _session_authority(manifest)
    receipt = _response_receipt(
        manifest, authority["payload"]["session_id"], order_index, request, body)
    return append_exact_trace_response(
        log=log, manifest=manifest, order_index=order_index,
        request=request, response_body=body,
        latency_monotonic_seconds=latency_monotonic_seconds,
        session_authority_v1=authority, response_receipt_v1=receipt,
        append_capability="e" * 64,
        realized_server_identity_v1=_identity(),
    )


def _final_summary(manifest: dict[str, object], session_id: str = "1" * 64):
    return receipt_crypto.sign_document_v1(RECEIPT_PRIVATE_KEY_HEX, {
        "schema_version": 2,
        "domain": "arc3-qwen38-replay-final-v2",
        "manifest_sha256": manifest["manifest_sha256"],
        "run_challenge_sha256": manifest["run_challenge_sha256"],
        "session_id": session_id,
        "server_identity_sha256": manifest["server_identity_sha256"],
        "attempts": 120, "successes": 120, "errors": 0,
        "next_sequence": 120,
        "policy": "exactly_one_no_retry_abort_on_non_2xx",
    })


def test_scored_payload_enables_native_token_ids_only_for_exact_trace() -> None:
    source = """
import json
from inference.utils.openai_compat import RequestControlsV1, build_chat_payload

def payload(trace):
    control = RequestControlsV1(True, 'inherit', None, trace, 512)
    return build_chat_payload(
        provider='vllm', model='Qwen/Qwen3.8-27B-FP8',
        messages=[{'role':'user','content':'act'}], max_tokens=None,
        temperature=0.6, top_p=0.95, top_k=20, thinking=True,
        seed=7, request_controls_v1=control,
    )
print(json.dumps({'disabled': payload('disabled'), 'exact': payload('exact_vllm_token_ids_v1')},
                 sort_keys=True, separators=(',', ':')))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SCORED_CLIENT)
    completed = subprocess.run(
        [sys.executable, "-c", source], cwd=REPO, env=env, text=True,
        capture_output=True, check=False,
    )

    assert completed.returncode == 0, completed.stderr
    values = json.loads(completed.stdout)
    assert "return_token_ids" not in values["disabled"]
    assert values["exact"]["return_token_ids"] is True
    disabled = dict(values["exact"])
    disabled.pop("return_token_ids")
    assert disabled == values["disabled"]


def test_scored_legacy_payload_bytes_are_unchanged() -> None:
    source = """
import json
from inference.utils.openai_compat import build_chat_payload
value = build_chat_payload(
    provider='vllm', model='m', messages=[{'role':'user','content':'act'}],
    max_tokens=None, temperature=0.6, top_p=0.95, top_k=20,
    thinking=True, seed=7,
)
print(json.dumps(value, separators=(',', ':'), ensure_ascii=True))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SCORED_CLIENT)
    completed = subprocess.run(
        [sys.executable, "-c", source], cwd=REPO, env=env, text=True,
        capture_output=True, check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().encode("ascii") == (
        b'{"model":"m","messages":[{"role":"user","content":"act"}],'
        b'"stream":false,"temperature":0.6,"top_p":0.95,"top_k":20,'
        b'"chat_template_kwargs":{"enable_thinking":true},"seed":7}'
    )


def test_scored_client_returns_validated_exact_server_token_ids() -> None:
    control = json.dumps({
        "enabled": True,
        "reasoning_effort": "inherit",
        "max_output_tokens": None,
        "token_trace": "exact_vllm_token_ids_v1",
        "prompt_reply_reserve_tokens": 512,
    }, sort_keys=True, separators=(",", ":"))
    source = """
from inference.agent import tool_agent

class Response:
    status_code = 200
    text = ''
    def raise_for_status(self): pass
    def json(self):
        return {
            'id': 'chatcmpl-1', 'prompt_token_ids': [1, 2],
            'choices': [{'index': 0, 'message': {'role':'assistant','content':'ok'},
                         'finish_reason':'stop', 'token_ids':[3]}],
            'usage': {'prompt_tokens':2, 'completion_tokens':1, 'total_tokens':3},
        }

seen = {}
tool_agent.requests.post = lambda url, **kwargs: seen.update(kwargs) or Response()
agent = tool_agent.ToolAgent.__new__(tool_agent.ToolAgent)
agent._model = tool_agent.AnalyzerModelConfig('vllm', 'http://local.invalid/v1', 'm')
agent._max_output_tokens = None
agent._timeout = 1.0
agent._api_key = ''
result = agent._chat_completion([{'role':'user','content':'act'}], tools=None)
assert seen['json']['return_token_ids'] is True
assert result.token_trace_v1 == {
    'response_id':'chatcmpl-1', 'choice_index':0,
    'raw_prompt_token_ids':[1,2], 'raw_generated_token_ids':[3],
    'finish_reason':'stop',
    'usage':{'prompt_tokens':2,'completion_tokens':1,'total_tokens':3},
}
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SCORED_CLIENT)
    env["LOCAL_ANALYZER_REQUEST_CONTROLS_V1"] = control
    completed = subprocess.run(
        [sys.executable, "-c", source], cwd=REPO, env=env, text=True,
        capture_output=True, check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_scored_client_kills_exact_trace_instead_of_falling_back() -> None:
    control = json.dumps({
        "enabled": True, "reasoning_effort": "inherit", "max_output_tokens": None,
        "token_trace": "exact_vllm_token_ids_v1", "prompt_reply_reserve_tokens": 512,
    }, sort_keys=True, separators=(",", ":"))
    source = """
from inference.agent import tool_agent
class Response:
    status_code = 200
    text = ''
    def raise_for_status(self): pass
    def json(self):
        return {'id':'chatcmpl-1', 'prompt_token_ids':[1],
                'choices':[{'index':0,'message':{},'finish_reason':'stop','token_ids':[2]}],
                'usage':{'prompt_tokens':2,'completion_tokens':1,'total_tokens':3}}
tool_agent.requests.post = lambda *args, **kwargs: Response()
agent = tool_agent.ToolAgent.__new__(tool_agent.ToolAgent)
agent._model = tool_agent.AnalyzerModelConfig('vllm', 'http://local.invalid/v1', 'm')
agent._max_output_tokens = None
agent._timeout = 1.0
agent._api_key = ''
agent._chat_completion([{'role':'user','content':'act'}], tools=None)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SCORED_CLIENT)
    env["LOCAL_ANALYZER_REQUEST_CONTROLS_V1"] = control
    completed = subprocess.run(
        [sys.executable, "-c", source], cwd=REPO, env=env, text=True,
        capture_output=True, check=False,
    )

    assert completed.returncode != 0
    assert "exact server token trace is invalid" in completed.stderr


def test_exact_trace_uses_new_immutable_request_schema_without_changing_v2() -> None:
    common = {
        "temperature": 0.6, "seed": 17, "upscale": 4,
        "per_game_s": 60, "concurrency": 1,
    }
    disabled = run_wave.RequestControls(True, "inherit", None, "disabled", 512)
    exact = run_wave.RequestControls(
        True, "inherit", None, "exact_vllm_token_ids_v1", 512)

    v2 = run_wave.registered_identity_config(**common, request_controls_v1=disabled)
    v3 = run_wave.registered_identity_config(**common, request_controls_v1=exact)

    assert v2["request_schema_version"] == 2
    assert "return_token_ids" not in v2["request_payload_keys"]
    assert v3["request_schema_version"] == 3
    assert v3["request_payload_keys"] == [
        "chat_template_kwargs", "messages", "model", "return_token_ids", "seed",
        "stream", "temperature", "tool_choice", "tools", "top_k", "top_p",
    ]
    assert pc_driver._pc_runtime_request_controls_v1(exact.canonical_json) == exact.to_dict()


@pytest.mark.parametrize("remove_return_token_ids", [False, True])
def test_result_consumer_validates_schema_v3_return_token_ids(
    tmp_path: Path, remove_return_token_ids: bool,
) -> None:
    contract = result_fixtures.load_contract_module()
    expectation = result_fixtures._expectations(contract, tmp_path)
    arm = expectation.arms[0]
    arm.config.update({
        "request_schema_version": 3,
        "request_payload_keys": [
            "chat_template_kwargs", "messages", "model", "return_token_ids", "seed",
            "stream", "temperature", "tool_choice", "tools", "top_k", "top_p",
        ],
        "request_controls_v1": {
            "enabled": True, "reasoning_effort": "inherit", "max_output_tokens": None,
            "token_trace": "exact_vllm_token_ids_v1",
            "prompt_reply_reserve_tokens": 512,
        },
    })
    result = result_fixtures._result(contract, arm)
    result["contract_sha256"] = contract.canonical_contract_sha256(arm)
    result["block_contract_sha256"] = contract.canonical_block_contract_sha256(expectation)
    result["identity"]["config"] = {
        key: value for key, value in arm.config.items() if key != "policy"
    }

    def upgrade(payload: dict[str, object]) -> None:
        payload.update({
            "raw_keys": list(arm.config["request_payload_keys"]),
            "reasoning_effort": "inherit", "max_tokens_present": False,
            "enable_thinking": True,
            "enable_thinking_source": "preserved_base_request",
            "prompt_reply_reserve_tokens": 512,
            "omitted_sampling_controls": [
                "min_p", "presence_penalty", "repetition_penalty",
            ],
            "return_token_ids": True,
        })

    sample = result["identity"]["request_sample"]
    sample["request_schema_version"] = 3
    upgrade(sample["payload"])
    log_path = Path(result["identity"]["requests"]["log_path"])
    record = json.loads(log_path.read_text(encoding="ascii"))
    record["request"]["request_schema_version"] = 3
    upgrade(record["request"]["payload"])
    if remove_return_token_ids:
        sample["payload"].pop("return_token_ids")
        record["request"]["payload"].pop("return_token_ids")
    raw = (json.dumps(record, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True) + "\n").encode("ascii")
    log_path.write_bytes(raw)
    stat = log_path.stat()
    result["identity"]["requests"].update({
        "rolling_sha256": hashlib.sha256(raw).hexdigest(),
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "log_device": stat.st_dev, "log_inode": stat.st_ino,
        "log_size": stat.st_size, "log_mtime_ns": stat.st_mtime_ns,
        "log_ctime_ns": stat.st_ctime_ns, "log_nlink": stat.st_nlink,
    })

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")
    if remove_return_token_ids:
        assert any("return_token_ids" in item or "payload schema" in item
                   for item in violations), violations
    else:
        assert violations == ["INELIGIBLE: control: mandatory remote identity is unknown"]


def test_exact_response_accepts_only_one_nonstreaming_choice_zero() -> None:
    observed = extract_exact_vllm_token_ids(_request(), _response())

    assert observed == {
        "response_id": "chatcmpl-0123456789abcdef",
        "choice_index": 0,
        "raw_prompt_token_ids": [10, 11, 12],
        "raw_generated_token_ids": [20, 21],
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


@pytest.mark.parametrize(
    "mutator",
    [
        lambda request, response: request.update(stream=True),
        lambda request, response: request.pop("return_token_ids"),
        lambda request, response: response.pop("prompt_token_ids"),
        lambda request, response: response["choices"][0].pop("token_ids"),
        lambda request, response: response["choices"].append(copy.deepcopy(response["choices"][0])),
        lambda request, response: response["choices"][0].update(index=1),
        lambda request, response: response.update(choices=[]),
        lambda request, response: response.update(prompt_token_ids=[10, True, 12]),
        lambda request, response: response["choices"][0].update(token_ids=[20, False]),
        lambda request, response: response["usage"].update(prompt_tokens=2),
        lambda request, response: response["usage"].update(completion_tokens=1),
        lambda request, response: response["usage"].update(total_tokens=6),
    ],
)
def test_exact_response_kills_trace_on_malformed_or_incomplete_tokens(mutator) -> None:
    request, response = _request(), _response()
    mutator(request, response)

    with pytest.raises(ReplayContractError):
        extract_exact_vllm_token_ids(request, response)


def test_exact_response_rejects_int_subclasses() -> None:
    class Token(int):
        pass

    response = _response()
    response["prompt_token_ids"] = [Token(10), 11, 12]
    with pytest.raises(ReplayContractError):
        extract_exact_vllm_token_ids(_request(), response)


def test_manifest_binds_exact_corpus_identity_arms_seeds_order_and_server() -> None:
    manifest = _manifest()

    assert manifest["schema_version"] == 2
    assert manifest["capture_protocol"] == "exact_vllm_token_ids_and_diagnostics_v2"
    assert manifest["seeds"] == [17, 29, 43]
    assert [arm["arm_id"] for arm in manifest["arms"]] == ["A", "B", "C", "D"]
    assert len(manifest["request_order"]) == 120
    assert [item["prompt_id"] for item in manifest["corpus"]["ordered_prompts"]] == [
        f"p-{index:02d}" for index in range(10)
    ]
    assert manifest["server_identity_sha256"] == canonical_json_sha256(_identity())
    assert manifest["receipt_public_key_v1"] == receipt_crypto.public_key_v1_from_private_hex(
        RECEIPT_PRIVATE_KEY_HEX)
    assert manifest["token_id_capture_authority"] == {
        "schema_version": 1,
        "authority_type": "audited_replay_token_ids_v1",
        "corpus_sha256": manifest["corpus"]["corpus_sha256"],
    }
    assert manifest["manifest_sha256"] == canonical_json_sha256({
        key: value for key, value in manifest.items() if key != "manifest_sha256"
    })
    positions = {
        arm: [row["arm_id"] for row in manifest["request_order"]]
        .count(arm) for arm in "ABCD"
    }
    assert positions == {"A": 30, "B": 30, "C": 30, "D": 30}


def test_manifest_binds_parent_held_public_authority_commitment() -> None:
    prompts = []
    for index in range(10):
        request = _base_request(index)
        prompts.append({
            "prompt_id": f"public-{index}",
            "request_sha256": canonical_json_sha256(request),
            "strata": {"game": "synthetic", "turn": "first",
                       "prompt_length_quartile": (index % 4) + 1,
                       "phase": "inspect"},
            "request": request,
        })
    corpus = {"schema_version": 1, "corpus_role": "public_synthetic",
              "prompts": prompts}
    authority = _public_authority(corpus)
    parent_commitment = canonical_json_sha256(authority)

    manifest = _manifest_for_corpus(
        corpus, public_synthetic_authority=authority,
        expected_public_synthetic_authority_sha256=parent_commitment)

    assert manifest["corpus"][
        "public_synthetic_authority_sha256"] == parent_commitment


def test_manifest_refuses_reversible_token_capture_without_explicit_audit_authority() -> None:
    corpus = _protected_corpus()
    with pytest.raises(ReplayContractError):
        build_replay_manifest(
            corpus,
            model_identity={
                "model_id": "Qwen/Qwen3.8-27B-FP8",
                "model_revision": _identity()["model_revision"],
                "tokenizer_sha256": TOKENIZER_SHA256,
                "chat_template_sha256": TEMPLATE_SHA256,
            },
            server_identity_v1=_identity(), seeds=[17, 29, 43],
        )


@pytest.mark.parametrize("bad_id", ["https://example.invalid", "Bearer-secret", "x" * 129])
def test_manifest_and_response_refuse_unsafe_identifiers(bad_id: str) -> None:
    corpus = _protected_corpus()
    corpus["prompts"][0]["prompt_id"] = bad_id
    with pytest.raises(ReplayContractError):
        validate_corpus_document(corpus)

    response = _response()
    response["id"] = bad_id
    with pytest.raises(ReplayContractError):
        extract_exact_vllm_token_ids(_request(), response)


@pytest.mark.parametrize("corpus_role", ["protected", "default"])
@pytest.mark.parametrize("identifier_field", ["prompt_id", "game"])
@pytest.mark.parametrize("credential_id", [
    "sk-abcdefgh123456",
    "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
    "AKIAIOSFODNN7EXAMPLE",
    "ASIAIOSFODNN7EXAMPLE",
    "github_pat_11AA0_example_token_value",
    "passwd-hunter2",
])
def test_every_corpus_role_rejects_credential_bearing_identifiers(
    corpus_role: str, identifier_field: str, credential_id: str,
) -> None:
    corpus = _protected_corpus()
    corpus["corpus_role"] = corpus_role
    if identifier_field == "prompt_id":
        corpus["prompts"][0]["prompt_id"] = credential_id
    else:
        corpus["prompts"][0]["strata"]["game"] = credential_id
    with pytest.raises(ReplayContractError):
        validate_corpus_document(corpus)


@pytest.mark.parametrize("credential_id", [
    "sk-abcdefgh123456",
    "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
    "AKIAIOSFODNN7EXAMPLE",
    "ASIAIOSFODNN7EXAMPLE",
    "github_pat_11AA0_example_token_value",
    "passwd-hunter2",
])
def test_response_ids_reject_credential_bearing_identifiers(
    credential_id: str,
) -> None:
    response = _response()
    response["id"] = credential_id
    with pytest.raises(ReplayContractError):
        extract_exact_vllm_token_ids(_request(), response)


def test_response_identifier_policy_accepts_vllm_v019_random_uuid_shape() -> None:
    response = _response()
    response["id"] = "chatcmpl-0123456789abcdef"
    evidence = extract_exact_vllm_token_ids(_request(), response)
    assert evidence["response_id"] == response["id"]


@pytest.mark.parametrize("bad_response_id", [
    "chatcmpl-0123456789abcde",
    "chatcmpl-0123456789abcdef0",
    "chatcmpl-0123456789abcdeg",
    "ASIAIOSFODNN7EXAMPLE",
    "github_pat_11AA0_example_token_value",
    "passwd-hunter2",
])
def test_response_identifier_policy_rejects_wrong_shape_and_credentials(
    bad_response_id: str,
) -> None:
    response = _response()
    response["id"] = bad_response_id
    with pytest.raises(ReplayContractError):
        extract_exact_vllm_token_ids(_request(), response)


@pytest.mark.parametrize("mutation", ["prompt", "copy", "reorder", "seed", "arm", "server"])
def test_manifest_mutation_copy_and_reorder_drift_fail_before_use(
    tmp_path: Path, mutation: str,
) -> None:
    manifest = _manifest()
    if mutation == "prompt":
        manifest["corpus"]["ordered_prompts"][0]["request_sha256"] = "f" * 64
    elif mutation == "copy":
        manifest["corpus"]["ordered_prompts"][1] = copy.deepcopy(
            manifest["corpus"]["ordered_prompts"][0]
        )
    elif mutation == "reorder":
        manifest["corpus"]["ordered_prompts"][0:2] = reversed(
            manifest["corpus"]["ordered_prompts"][0:2]
        )
    elif mutation == "seed":
        manifest["seeds"][0] = 18
    elif mutation == "arm":
        manifest["arms"][0]["request_controls_v1"]["reasoning_effort"] = "medium"
    else:
        manifest["server_identity_v1"]["reasoning_parser"] = "other"
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ReplayContractError):
        load_replay_manifest(path)


def test_self_consistent_manifest_still_rejects_bool_int_equivalence(tmp_path: Path) -> None:
    manifest = _manifest()
    manifest["arms"][0]["request_controls_v1"]["enabled"] = 1
    manifest["manifest_sha256"] = canonical_json_sha256({
        key: value for key, value in manifest.items() if key != "manifest_sha256"
    })
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ReplayContractError):
        load_replay_manifest(path)


def test_manifest_creation_is_atomic_exclusive_and_loads_before_network(tmp_path: Path) -> None:
    path = tmp_path / "replay-manifest.json"
    expected = _manifest()

    parent_anchor = create_replay_manifest(path, expected)
    assert parent_anchor == expected["manifest_sha256"]
    assert load_replay_manifest(path, expected_manifest_sha256=parent_anchor) == expected
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(FileExistsError):
        create_replay_manifest(path, expected)


def test_external_parent_anchor_rejects_self_consistent_manifest_replacement(
    tmp_path: Path,
) -> None:
    original = _manifest()
    replacement = build_replay_manifest(
        _protected_corpus(),
        model_identity=original["model_identity"],
        server_identity_v1=_identity(), seeds=[19, 31, 47],
        token_id_capture_authority=original["token_id_capture_authority"],
        run_challenge_sha256=original["run_challenge_sha256"],
        endpoint_fingerprint_sha256=original["endpoint_fingerprint_sha256"],
        receipt_public_key_v1=original["receipt_public_key_v1"],
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(replacement), encoding="utf-8")

    with pytest.raises(ReplayContractError):
        load_replay_manifest(
            path, expected_manifest_sha256=original["manifest_sha256"])


@pytest.mark.parametrize("role", ["protected", "default"])
def test_protected_and_default_corpus_refuse_literal_raw_capture(role: str) -> None:
    corpus = _protected_corpus()
    corpus["corpus_role"] = role
    corpus["prompts"][0]["request"] = {"messages": [{"role": "user", "content": "raw"}]}

    with pytest.raises(ReplayContractError):
        validate_corpus_document(corpus)


@pytest.mark.parametrize("role", ["unknown", "private", "protected_raw"])
def test_unknown_corpus_roles_are_refused(role: str) -> None:
    corpus = _protected_corpus()
    corpus["corpus_role"] = role
    with pytest.raises(ReplayContractError):
        validate_corpus_document(corpus)


def test_public_synthetic_raw_capture_requires_separate_matching_authority() -> None:
    request = {"model": "Qwen/Qwen3.8-27B-FP8",
               "messages": [{"role": "user", "content": "hello"}]}
    corpus = {
        "schema_version": 1,
        "corpus_role": "public_synthetic",
        "prompts": [{
            "prompt_id": "public-1",
            "request_sha256": canonical_json_sha256(request),
            "strata": {
                "game": "synthetic", "turn": "first",
                "prompt_length_quartile": 1, "phase": "inspect",
            },
            "request": request,
        }],
    }
    authority = _public_authority(corpus)
    parent_commitment = canonical_json_sha256(authority)

    with pytest.raises(ReplayContractError):
        validate_corpus_document(corpus)
    assert validate_corpus_document(
        corpus, public_synthetic_authority=authority,
        expected_public_synthetic_authority_sha256=parent_commitment,
    )[
        "corpus_role"
    ] == "public_synthetic"
    authority["corpus_sha256"] = "b" * 64
    with pytest.raises(ReplayContractError):
        validate_corpus_document(
            corpus, public_synthetic_authority=authority,
            expected_public_synthetic_authority_sha256=parent_commitment)


def test_public_synthetic_raw_request_must_match_its_declared_digest() -> None:
    request = {"messages": [{"role": "user", "content": "hello"}]}
    corpus = {
        "schema_version": 1, "corpus_role": "public_synthetic",
        "prompts": [{
            "prompt_id": "public-1", "request_sha256": "a" * 64,
            "strata": {"game": "synthetic", "turn": "first",
                       "prompt_length_quartile": 1, "phase": "inspect"},
            "request": request,
        }],
    }
    authority = _public_authority(corpus)

    with pytest.raises(ReplayContractError):
        validate_corpus_document(
            corpus, public_synthetic_authority=authority,
            expected_public_synthetic_authority_sha256=canonical_json_sha256(
                authority))


@pytest.mark.parametrize("forbidden", [
    {"headers": {"Authorization": "Bearer secret"}},
    {"url": "https://example.invalid/v1"},
    {"env": {"TOKEN": "secret"}},
    {"backend_exception": "secret internal failure"},
])
def test_public_synthetic_capture_refuses_secrets_urls_env_and_backend_details(
    forbidden: dict[str, object],
) -> None:
    corpus = {
        "schema_version": 1,
        "corpus_role": "public_synthetic",
        "prompts": [{
            "prompt_id": "public-1", "request_sha256": "a" * 64,
            "strata": {"game": "synthetic", "turn": "first",
                       "prompt_length_quartile": 1, "phase": "inspect"},
            "request": {"messages": [{"role": "user", "content": "hello"}], **forbidden},
        }],
    }
    authority = _public_authority(corpus)
    with pytest.raises(ReplayContractError):
        validate_corpus_document(
            corpus, public_synthetic_authority=authority,
            expected_public_synthetic_authority_sha256=canonical_json_sha256(
                authority))


def test_atomic_hash_chained_trace_round_trip_contains_only_allowlisted_evidence(
    tmp_path: Path,
) -> None:
    manifest = _manifest()
    log = AtomicTraceLog(tmp_path / "trace", manifest["manifest_sha256"])

    first = _append_direct(
        log=log, manifest=manifest, order_index=0, request=_request(), response=_response(),
        latency_monotonic_seconds=1.25,
    )
    second_response = _response()
    second_response["id"] = "chatcmpl-1123456789abcdef"
    second = _append_direct(
        log=log, manifest=manifest, order_index=1, request=_request("B"),
        response=second_response, latency_monotonic_seconds=0.75,
    )

    assert first["sequence"] == 0
    assert second["sequence"] == 1
    records = validate_trace_log(tmp_path / "trace", manifest)
    assert len(records) == 2
    row = records[0]["record"]
    assert set(row) == {
        "trace_schema_version", "record_id", "prompt_id", "response_id",
        "choice_index", "request_sha256", "request_controls_sha256",
        "server_identity_sha256", "raw_prompt_token_ids",
        "raw_generated_token_ids", "finish_reason", "usage",
        "latency_monotonic_seconds", "seed", "realized_controls",
        "outcome_class", "authorized_request_sha256", "run_challenge_sha256",
        "request_correlation_id", "session_id", "session_authority_v1",
        "session_authority_sha256", "response_body_sha256",
            "trace_claims_sha256", "response_receipt_v1", "response_receipt_sha256",
            "response_diagnostics_v1", "response_diagnostics_sha256",
            "append_capability_sha256",
    }
    encoded = json.dumps(records, sort_keys=True)
    for forbidden in (
        "Authorization", "Bearer", "https://", "messages", "backend_exception", "e" * 64,
    ):
        assert forbidden not in encoded


def test_trace_validation_rejects_tampering_missing_records_and_partial_writes(
    tmp_path: Path,
) -> None:
    manifest = _manifest()
    trace_dir = tmp_path / "trace"
    log = AtomicTraceLog(trace_dir, manifest["manifest_sha256"])
    _append_direct(
        log=log, manifest=manifest, order_index=0, request=_request(), response=_response(),
        latency_monotonic_seconds=1.0,
    )
    second_response = _response()
    second_response["id"] = "chatcmpl-1123456789abcdef"
    _append_direct(
        log=log, manifest=manifest, order_index=1, request=_request("B"), response=second_response,
        latency_monotonic_seconds=1.0,
    )
    second = trace_dir / "000000000001.json"
    second_bytes = second.read_bytes()
    second.unlink()
    with pytest.raises(ReplayContractError):
        validate_trace_log(trace_dir, manifest)

    second.write_bytes(second_bytes)
    first = trace_dir / "000000000000.json"
    first_bytes = first.read_bytes()
    value = json.loads(first.read_text())
    value["record"]["seed"] += 1
    first.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ReplayContractError):
        validate_trace_log(trace_dir, manifest)

    first.write_bytes(first_bytes)
    first.write_text("{", encoding="utf-8")
    with pytest.raises(ReplayContractError):
        validate_trace_log(trace_dir, manifest)
    first.write_bytes(first_bytes)
    (trace_dir / ".000000000002.partial").write_text("partial", encoding="utf-8")
    with pytest.raises(ReplayContractError):
        validate_trace_log(trace_dir, manifest)


@pytest.mark.parametrize(
    "mutation", ["reasoning", "cap", "thinking", "thinking_int", "order"])
def test_trace_refuses_request_control_or_order_drift_before_writing(
    tmp_path: Path, mutation: str,
) -> None:
    manifest = _manifest()
    log = AtomicTraceLog(tmp_path / "trace", manifest["manifest_sha256"])
    order_index = 0
    request = _request()
    if mutation == "reasoning":
        request["chat_template_kwargs"]["reasoning_effort"] = "medium"
    elif mutation == "cap":
        request["max_tokens"] = 8192
    elif mutation == "thinking":
        request["chat_template_kwargs"]["enable_thinking"] = False
    elif mutation == "thinking_int":
        request["chat_template_kwargs"]["enable_thinking"] = 1
    else:
        order_index = 1

    with pytest.raises(ReplayContractError):
        _append_direct(
            log=log, manifest=manifest, order_index=order_index, request=request,
            response=_response(), latency_monotonic_seconds=1.0,
        )
    assert not list((tmp_path / "trace").glob("0*.json"))


def test_preflight_only_cli_validates_manifest_and_corpus_offline(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    corpus_path = tmp_path / "corpus.json"
    manifest_path.write_text(json.dumps(_manifest()), encoding="utf-8")
    corpus_path.write_text(json.dumps(_protected_corpus()), encoding="utf-8")

    blocker = tmp_path / "network-blocker"
    blocker.mkdir()
    (blocker / "sitecustomize.py").write_text(
        "import socket\n"
        "def blocked(*args, **kwargs):\n"
        "    raise AssertionError('offline preflight attempted network access')\n"
        "socket.create_connection = blocked\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, str(REPO / "offkaggle/qwen38_replay_trace.py"),
         "--preflight-only", "--manifest", str(manifest_path),
         "--expected-manifest-sha256", _manifest()["manifest_sha256"],
         "--corpus", str(corpus_path)],
        cwd=REPO, text=True, capture_output=True, check=False,
        env={**os.environ, "PYTHONPATH": str(blocker)},
    )

    assert completed.returncode == 0, completed.stderr
    output = json.loads(completed.stdout)
    assert output == {
        "manifest_sha256": _manifest()["manifest_sha256"],
        "preflight": "valid_offline",
        "requests": 120,
    }


def test_real_process_capture_all_uses_one_signed_session_for_all_120_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "ARC3_REPLAY_CHALLENGE_LEDGER", str(tmp_path / "server-ledger"))
    response_count = 0
    response_lock = threading.Lock()

    class Upstream:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __init__(self, body: bytes):
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return self._body

    def fake_upstream(*_args, **_kwargs):
        nonlocal response_count
        with response_lock:
            response_count += 1
            response = _response()
            response["id"] = f"chatcmpl-{response_count:016x}"
            response["choices"][0]["finish_reason"] = "tool_calls"
            response["choices"][0]["message"] = {
                "role": "assistant", "content": None,
                "tool_calls": [_response_tool_call()],
            }
        return Upstream(_response_body(response))

    monkeypatch.setattr(replay_serve.urllib.request, "urlopen", fake_upstream)
    persistence_count = 0

    def persist():
        nonlocal persistence_count
        persistence_count += 1

    handler = replay_serve._auth_proxy_handler(
        "process-token", _identity(),
        receipt_private_key=RECEIPT_PRIVATE_KEY_HEX,
        persistence_hook=persist,
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    corpus = _protected_corpus()
    manifest = _manifest_for_corpus(corpus, capture_url=endpoint)
    manifest_path = tmp_path / "manifest.json"
    corpus_path = tmp_path / "corpus.json"
    trace_dir = tmp_path / "trace"
    create_replay_manifest(manifest_path, manifest)
    corpus_path.write_text(json.dumps(corpus), encoding="utf-8")
    requests_document = {
        "schema_version": 1,
        "requests": [
            {"prompt_id": f"p-{index:02d}", "request": _base_request(index)}
            for index in range(10)
        ],
    }

    challenge_read, challenge_write = os.pipe()
    bearer_read, bearer_write = os.pipe()
    requests_read, requests_write = os.pipe()
    try:
        os.write(challenge_write, RUN_CHALLENGE.encode("ascii"))
        os.write(bearer_write, b"process-token")
        os.write(requests_write, json.dumps(requests_document).encode("utf-8"))
        os.close(challenge_write)
        os.close(bearer_write)
        os.close(requests_write)
        completed = subprocess.run(
            [
                sys.executable, str(REPO / "offkaggle/qwen38_replay_trace.py"),
                "--capture-all", "--manifest", str(manifest_path),
                "--expected-manifest-sha256", manifest["manifest_sha256"],
                "--corpus", str(corpus_path), "--trace-dir", str(trace_dir),
                "--endpoint", endpoint,
                "--run-challenge-fd", str(challenge_read),
                "--bearer-token-fd", str(bearer_read),
                "--requests-fd", str(requests_read),
            ],
            cwd=REPO, text=True, capture_output=True, check=False,
            pass_fds=(challenge_read, bearer_read, requests_read),
        )
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)

    assert completed.returncode == 0, completed.stderr
    output = json.loads(completed.stdout)
    assert output["status"] == "complete_externally_anchor_this_digest"
    records = replay.validate_complete_trace(
        trace_dir, manifest,
        expected_final_commitment_sha256=output["final_commitment_sha256"],
    )
    assert [records[index]["sequence"] for index in (0, 1, 119)] == [0, 1, 119]
    assert len({row["record"]["session_id"] for row in records}) == 1
    assert {row["record"]["outcome_class"] for row in records} == {"parse_error"}
    assert response_count == 120
    assert persistence_count == 243


def _request_for_order(manifest: dict[str, object], order_index: int) -> dict[str, object]:
    order = manifest["request_order"][order_index]
    prompt_index = int(str(order["prompt_id"]).split("-")[-1])
    return _request(
        order["arm_id"], prompt_index=prompt_index, seed=order["seed"])


def _capture_session(
    tmp_path: Path, *, identity=None, response_factory=None,
    run_challenge: str = RUN_CHALLENGE,
):
    manifest = _manifest()
    manifest_path = tmp_path / "manifest.json"
    corpus_path = tmp_path / "corpus.json"
    create_replay_manifest(manifest_path, manifest)
    corpus_path.write_text(json.dumps(_protected_corpus()), encoding="utf-8")
    calls: list[tuple[str, str]] = []

    def identity_transport(endpoint, bearer, raw_challenge, manifest_sha256,
                           server_identity_sha256):
        calls.append(("identity", hashlib.sha256(
            bytes.fromhex(raw_challenge)).hexdigest()))
        return {"identity": _identity() if identity is None else identity,
                "session_authority_v1": _session_authority(manifest)}

    def chat_transport(endpoint, bearer, authority, sequence, correlation, request_body):
        calls.append(("chat", correlation))
        response = (_response() if response_factory is None
                    else response_factory(len([item for item in calls if item[0] == "chat"])))
        body = _response_body(response)
        return {
            "response_body": body,
            "response_receipt_v1": _response_receipt(
                manifest, authority["payload"]["session_id"], sequence,
                json.loads(request_body), body),
            "append_capability": "e" * 64,
        }

    def finalize_transport(endpoint, bearer, authority):
        calls.append(("finalize", authority["payload"]["session_id"]))
        return _final_summary(manifest, authority["payload"]["session_id"])

    session = replay.ReplayCaptureSession.from_paths(
        manifest_path=manifest_path,
        expected_manifest_sha256=manifest["manifest_sha256"],
        corpus_path=corpus_path,
        trace_dir=tmp_path / "trace",
        run_challenge=run_challenge,
        endpoint=CAPTURE_URL,
        bearer_token="in-memory-only",
        identity_transport=identity_transport,
        chat_transport=chat_transport,
        finalize_transport=finalize_transport,
    )
    return manifest, session, calls


def test_manifest_gated_capture_validates_before_authenticated_transport_and_appends(
    tmp_path: Path,
) -> None:
    manifest, session, calls = _capture_session(tmp_path)
    first = session.capture(0, _request_for_order(manifest, 0))

    assert [item[0] for item in calls] == ["identity", "chat"]
    assert first["record"]["server_identity_sha256"] == manifest["server_identity_sha256"]
    assert first["record"]["run_challenge_sha256"] == manifest["run_challenge_sha256"]
    assert first["record"]["request_correlation_id"] == calls[-1][1]


def test_capture_rejects_unrelated_prompt_before_any_network_or_write(tmp_path: Path) -> None:
    manifest, session, calls = _capture_session(tmp_path)
    request = _request_for_order(manifest, 0)
    request["messages"][0]["content"] = "unrelated-content"

    with pytest.raises(ReplayContractError):
        session.capture(0, request)

    assert calls == []
    assert not list((tmp_path / "trace").glob("0*.json"))


def test_capture_rejects_wrong_run_challenge_and_duplicate_response_ids(tmp_path: Path) -> None:
    with pytest.raises(ReplayContractError):
        _capture_session(tmp_path / "wrong", run_challenge="d" * 64)

    def repeated(_count: int):
        return _response()

    manifest, session, _calls = _capture_session(
        tmp_path / "duplicate", response_factory=repeated)
    session.capture(0, _request_for_order(manifest, 0))
    with pytest.raises(ReplayContractError):
        session.capture(1, _request_for_order(manifest, 1))


def test_direct_append_rejects_correlation_not_derived_from_scheduled_request(
    tmp_path: Path,
) -> None:
    manifest = _manifest()
    log = AtomicTraceLog(tmp_path / "trace", manifest["manifest_sha256"])

    request = _request_for_order(manifest, 0)
    body = _response_body()
    authority = _session_authority(manifest)
    receipt = _response_receipt(manifest, "1" * 64, 0, request, body)
    receipt["payload"]["request_correlation_id"] = "f" * 64
    receipt = receipt_crypto.sign_document_v1(
        RECEIPT_PRIVATE_KEY_HEX, receipt["payload"])
    with pytest.raises(ReplayContractError):
        append_exact_trace_response(
            log=log, manifest=manifest, order_index=0,
            request=request, response_body=body,
            latency_monotonic_seconds=1.0,
            session_authority_v1=authority, response_receipt_v1=receipt,
            append_capability="e" * 64,
            realized_server_identity_v1=_identity(),
        )


def test_complete_trace_requires_all_rows_and_external_final_anchor(tmp_path: Path) -> None:
    def unique(count: int):
        response = _response()
        response["id"] = f"chatcmpl-{count:016x}"
        return response

    manifest, session, _calls = _capture_session(tmp_path, response_factory=unique)
    with pytest.raises(ReplayContractError):
        session.finalize()
    for index in range(len(manifest["request_order"])):
        session.capture(index, _request_for_order(manifest, index))
    final = session.finalize()
    with pytest.raises(ReplayContractError):
        session.finalize()

    records = replay.validate_complete_trace(
        tmp_path / "trace", manifest,
        expected_final_commitment_sha256=final["final_commitment_sha256"],
    )
    assert len(records) == 120

    final_path = tmp_path / "trace" / "trace-final.json"
    replacement = json.loads(final_path.read_text())
    replacement["last_envelope_sha256"] = "f" * 64
    replacement["final_commitment_sha256"] = canonical_json_sha256({
        key: value for key, value in replacement.items()
        if key != "final_commitment_sha256"
    })
    final_path.write_text(json.dumps(replacement), encoding="utf-8")
    with pytest.raises(ReplayContractError):
        replay.validate_complete_trace(
            tmp_path / "trace", manifest,
            expected_final_commitment_sha256=final["final_commitment_sha256"],
        )


def test_complete_trace_rejects_coordinated_control_rewrite_even_with_new_anchor(
    tmp_path: Path,
) -> None:
    def unique(count: int):
        response = _response()
        response["id"] = f"chatcmpl-{count:016x}"
        return response

    manifest, session, _calls = _capture_session(tmp_path, response_factory=unique)
    for index in range(len(manifest["request_order"])):
        session.capture(index, _request_for_order(manifest, index))
    session.finalize()

    trace_dir = tmp_path / "trace"
    previous = manifest["manifest_sha256"]
    last_envelope = None
    response_ids = []
    for index in range(len(manifest["request_order"])):
        path = trace_dir / f"{index:012d}.json"
        envelope = json.loads(path.read_text())
        record = envelope["record"]
        if index == 0:
            record["run_challenge_sha256"] = "f" * 64
            record["record_id"] = canonical_json_sha256({
                key: value for key, value in record.items() if key != "record_id"
            })
        envelope["previous_record_sha256"] = previous
        envelope["record_sha256"] = canonical_json_sha256(record)
        path.write_text(json.dumps(envelope), encoding="utf-8")
        previous = canonical_json_sha256(envelope)
        last_envelope = envelope
        response_ids.append(record["response_id"])
    head_path = trace_dir / "trace-head.json"
    head = json.loads(head_path.read_text())
    head["last_envelope_sha256"] = previous
    head_path.write_text(json.dumps(head), encoding="utf-8")
    final_path = trace_dir / "trace-final.json"
    final = json.loads(final_path.read_text())
    final["last_envelope_sha256"] = canonical_json_sha256(last_envelope)
    final["response_ids_sha256"] = canonical_json_sha256(response_ids)
    final["final_commitment_sha256"] = canonical_json_sha256({
        key: value for key, value in final.items()
        if key != "final_commitment_sha256"
    })
    final_path.write_text(json.dumps(final), encoding="utf-8")

    with pytest.raises(ReplayContractError):
        replay.validate_complete_trace(
            trace_dir, manifest,
            expected_final_commitment_sha256=final["final_commitment_sha256"],
        )


def test_finalize_semantically_revalidates_all_120_rows_before_emitting_anchor(
    tmp_path: Path,
) -> None:
    def unique(count: int):
        response = _response()
        response["id"] = f"chatcmpl-{count:016x}"
        return response

    manifest, session, _calls = _capture_session(tmp_path, response_factory=unique)
    for index in range(120):
        session.capture(index, _request_for_order(manifest, index))
    last_path = tmp_path / "trace" / "000000000119.json"
    envelope = json.loads(last_path.read_text())
    envelope["record"]["seed"] += 1
    envelope["record"]["record_id"] = canonical_json_sha256({
        key: value for key, value in envelope["record"].items() if key != "record_id"
    })
    envelope["record_sha256"] = canonical_json_sha256(envelope["record"])
    last_path.write_text(json.dumps(envelope), encoding="utf-8")
    head_path = tmp_path / "trace" / "trace-head.json"
    head = json.loads(head_path.read_text())
    head["last_envelope_sha256"] = canonical_json_sha256(envelope)
    head_path.write_text(json.dumps(head), encoding="utf-8")

    with pytest.raises(ReplayContractError):
        session.finalize()
    assert not (tmp_path / "trace" / "trace-final.json").exists()


@pytest.mark.parametrize("finish_reason", ["server says secret", "https://leak.invalid", "stop\nsecret"])
def test_server_strings_and_strata_are_closed_leakage_channels(finish_reason: str) -> None:
    response = _response()
    response["choices"][0]["finish_reason"] = finish_reason
    with pytest.raises(ReplayContractError):
        extract_exact_vllm_token_ids(_request(), response)

    corpus = _protected_corpus()
    corpus["prompts"][0]["strata"]["game"] = finish_reason
    with pytest.raises(ReplayContractError):
        validate_corpus_document(corpus)


def test_public_synthetic_exact_schema_accepts_data_image_and_rejects_unknown_fields() -> None:
    request = {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "public synthetic"},
            {"type": "image_url", "image_url": {
                "url": VALID_PNG_DATA_URL, "detail": "low",
            }},
        ]}],
    }
    corpus = {
        "schema_version": 1, "corpus_role": "public_synthetic",
        "prompts": [{
            "prompt_id": "public-1", "request_sha256": canonical_json_sha256(request),
            "strata": {"game": "synthetic", "turn": "first",
                       "prompt_length_quartile": 1, "phase": "inspect"},
            "request": request,
        }],
    }
    authority = _public_authority(corpus)
    assert validate_corpus_document(
        corpus, public_synthetic_authority=authority,
        expected_public_synthetic_authority_sha256=canonical_json_sha256(authority),
    )["corpus_role"] == "public_synthetic"

    for field in ("request_headers", "credentials", "access_token",
                  "environment_variables", "unexpected"):
        mutated = copy.deepcopy(corpus)
        mutated["prompts"][0]["request"][field] = "arbitrary-secret-value"
        mutated["prompts"][0]["request_sha256"] = canonical_json_sha256(
            mutated["prompts"][0]["request"])
        mutated_authority = _public_authority(mutated)
        with pytest.raises(ReplayContractError):
            validate_corpus_document(
                mutated, public_synthetic_authority=mutated_authority,
                expected_public_synthetic_authority_sha256=canonical_json_sha256(
                    mutated_authority))


def test_public_synthetic_requires_explicit_audited_string_allowlist() -> None:
    request = _base_request()
    corpus = {
        "schema_version": 1, "corpus_role": "public_synthetic",
        "prompts": [{
            "prompt_id": "public-1", "request_sha256": canonical_json_sha256(request),
            "strata": {"game": "synthetic", "turn": "first",
                       "prompt_length_quartile": 1, "phase": "inspect"},
            "request": request,
        }],
    }
    legacy_authority = {
        "schema_version": 1,
        "authority_type": "audited_local_public_synthetic_v1",
        "corpus_sha256": canonical_json_sha256(corpus),
    }
    with pytest.raises(ReplayContractError):
        validate_corpus_document(
            corpus, public_synthetic_authority=legacy_authority,
            expected_public_synthetic_authority_sha256=canonical_json_sha256(
                legacy_authority))


def test_public_synthetic_authority_without_parent_commitment_is_not_trusted() -> None:
    request = _base_request()
    corpus = {
        "schema_version": 1, "corpus_role": "public_synthetic",
        "prompts": [{
            "prompt_id": "public-1", "request_sha256": canonical_json_sha256(request),
            "strata": {"game": "synthetic", "turn": "first",
                       "prompt_length_quartile": 1, "phase": "inspect"},
            "request": request,
        }],
    }
    with pytest.raises(ReplayContractError):
        validate_corpus_document(
            corpus, public_synthetic_authority=_public_authority(corpus))


def test_parent_commitment_rejects_fresh_self_authority_for_changed_corpus() -> None:
    approved_request = _base_request()
    approved_corpus = {
        "schema_version": 1, "corpus_role": "public_synthetic",
        "prompts": [{
            "prompt_id": "public-1",
            "request_sha256": canonical_json_sha256(approved_request),
            "strata": {"game": "synthetic", "turn": "first",
                       "prompt_length_quartile": 1, "phase": "inspect"},
            "request": approved_request,
        }],
    }
    approved_authority = _public_authority(approved_corpus)
    parent_commitment = canonical_json_sha256(approved_authority)

    changed_corpus = copy.deepcopy(approved_corpus)
    changed_request = changed_corpus["prompts"][0]["request"]
    changed_request["messages"][0]["content"] = "changed synthetic payload"
    changed_corpus["prompts"][0]["request_sha256"] = canonical_json_sha256(
        changed_request)
    changed_authority = _public_authority(changed_corpus)

    with pytest.raises(ReplayContractError):
        validate_corpus_document(
            changed_corpus,
            public_synthetic_authority=changed_authority,
            expected_public_synthetic_authority_sha256=parent_commitment,
        )


@pytest.mark.parametrize("changed_content", [
    "password is hunter2",
    "api key is value-123",
    "authorization token dXNlcjpwYXNz",
])
def test_parent_commitment_rejects_alternate_credential_strings(
    changed_content: str,
) -> None:
    approved_request = _base_request()
    approved_corpus = {
        "schema_version": 1, "corpus_role": "public_synthetic",
        "prompts": [{
            "prompt_id": "public-1",
            "request_sha256": canonical_json_sha256(approved_request),
            "strata": {"game": "synthetic", "turn": "first",
                       "prompt_length_quartile": 1, "phase": "inspect"},
            "request": approved_request,
        }],
    }
    approved_authority = _public_authority(approved_corpus)
    parent_commitment = canonical_json_sha256(approved_authority)
    changed_corpus = copy.deepcopy(approved_corpus)
    changed_request = changed_corpus["prompts"][0]["request"]
    changed_request["messages"][0]["content"] = changed_content
    changed_corpus["prompts"][0]["request_sha256"] = canonical_json_sha256(
        changed_request)

    with pytest.raises(ReplayContractError):
        validate_corpus_document(
            changed_corpus,
            public_synthetic_authority=_public_authority(changed_corpus),
            expected_public_synthetic_authority_sha256=parent_commitment,
        )


def test_parent_commitment_rejects_secret_encoded_in_raw_rgb_pixels() -> None:
    approved_request = _base_request()
    approved_corpus = {
        "schema_version": 1, "corpus_role": "public_synthetic",
        "prompts": [{
            "prompt_id": "public-1",
            "request_sha256": canonical_json_sha256(approved_request),
            "strata": {"game": "synthetic", "turn": "first",
                       "prompt_length_quartile": 1, "phase": "inspect"},
            "request": approved_request,
        }],
    }
    approved_authority = _public_authority(approved_corpus)
    parent_commitment = canonical_json_sha256(approved_authority)
    pixel_secret = b"password=hunter2"
    padded_pixels = pixel_secret + b"\x00" * ((-len(pixel_secret)) % 3)
    secret_image = _png_data_url_from_chunks([
        (b"IDAT", zlib.compress(b"\x00" + padded_pixels)),
        (b"IEND", b""),
    ], width=len(padded_pixels) // 3, color_type=2)
    changed_corpus = copy.deepcopy(approved_corpus)
    changed_request = changed_corpus["prompts"][0]["request"]
    changed_request["messages"][0]["content"] = [{
        "type": "image_url", "image_url": {"url": secret_image},
    }]
    changed_corpus["prompts"][0]["request_sha256"] = canonical_json_sha256(
        changed_request)

    with pytest.raises(ReplayContractError):
        validate_corpus_document(
            changed_corpus,
            public_synthetic_authority=_public_authority(changed_corpus),
            expected_public_synthetic_authority_sha256=parent_commitment,
        )


@pytest.mark.parametrize("attack", ["manifest_symlink", "corpus_hardlink", "sidecar"])
def test_safe_preflight_rejects_symlink_hardlink_and_sidecar_files(
    tmp_path: Path, attack: str,
) -> None:
    manifest = _manifest()
    manifest_path = tmp_path / "manifest.json"
    corpus_path = tmp_path / "corpus.json"
    create_replay_manifest(manifest_path, manifest)
    corpus_path.write_text(json.dumps(_protected_corpus()), encoding="utf-8")
    trace_dir = tmp_path / "trace"
    if attack == "manifest_symlink":
        target = tmp_path / "manifest-target.json"
        manifest_path.rename(target)
        manifest_path.symlink_to(target)
    elif attack == "corpus_hardlink":
        os.link(corpus_path, tmp_path / "corpus-alias.json")
    else:
        trace_dir.mkdir()
        (trace_dir / "unexpected.sidecar").write_text("x")

    with pytest.raises(ReplayContractError):
        replay.ReplayCaptureSession.from_paths(
            manifest_path=manifest_path,
            expected_manifest_sha256=manifest["manifest_sha256"],
            corpus_path=corpus_path, trace_dir=trace_dir,
            run_challenge=RUN_CHALLENGE, endpoint=CAPTURE_URL,
            bearer_token="in-memory-only",
            identity_transport=lambda *_: pytest.fail("network called"),
            chat_transport=lambda *_: pytest.fail("network called"),
        )


def test_outcome_is_request_aware_and_cannot_be_caller_overridden(tmp_path: Path) -> None:
    def tool_response(_count: int):
        response = _response()
        response["choices"][0]["finish_reason"] = "tool_calls"
        response["choices"][0]["message"] = {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "call_00001", "type": "function",
                            "function": {"name": "python", "arguments": (
                                "{\"code\":\"print(1)\"}")}}],
        }
        return response

    manifest, session, _calls = _capture_session(tmp_path, response_factory=tool_response)
    envelope = session.capture(0, _request_for_order(manifest, 0))
    assert envelope["record"]["outcome_class"] == "parse_error"
    with pytest.raises(TypeError):
        session.capture(1, _request_for_order(manifest, 1), outcome_class="success_content")


def test_capture_requires_matching_authenticated_identity_and_response_correlation(
    tmp_path: Path,
) -> None:
    wrong = _identity()
    wrong["tool_parser"] = "other"
    manifest, session, calls = _capture_session(tmp_path / "identity", identity=wrong)
    with pytest.raises(ReplayContractError):
        session.capture(0, _request_for_order(manifest, 0))
    assert [item[0] for item in calls] == ["identity"]

    manifest2 = _manifest()
    manifest_path = tmp_path / "correlation-manifest.json"
    corpus_path = tmp_path / "correlation-corpus.json"
    create_replay_manifest(manifest_path, manifest2)
    corpus_path.write_text(json.dumps(_protected_corpus()))
    def identity_transport(endpoint, bearer, raw_challenge, manifest_sha, identity_sha):
        return {"identity": _identity(),
                "session_authority_v1": _session_authority(manifest2)}

    def wrong_receipt_transport(
        endpoint, bearer, authority, sequence, correlation, request_body,
    ):
        body = _response_body()
        request = json.loads(request_body)
        receipt = _response_receipt(
            manifest2, authority["payload"]["session_id"], sequence, request, body)
        receipt["payload"]["request_correlation_id"] = "f" * 64
        return {"response_body": body, "response_receipt_v1":
                receipt_crypto.sign_document_v1(
                    RECEIPT_PRIVATE_KEY_HEX, receipt["payload"])}

    session2 = replay.ReplayCaptureSession.from_paths(
        manifest_path=manifest_path,
        expected_manifest_sha256=manifest2["manifest_sha256"],
        corpus_path=corpus_path, trace_dir=tmp_path / "correlation-trace",
        run_challenge=RUN_CHALLENGE, endpoint=CAPTURE_URL,
        bearer_token="in-memory-only",
        identity_transport=identity_transport,
        chat_transport=wrong_receipt_transport,
    )
    with pytest.raises(ReplayContractError):
        session2.capture(0, _request_for_order(manifest2, 0))


def test_schedule_is_balanced_by_position() -> None:
    manifest = _manifest()
    counts = {(arm, position): 0 for arm in "ABCD" for position in range(4)}
    for row in manifest["request_order"]:
        counts[(row["arm_id"], row["position"])] += 1
    for arm in "ABCD":
        values = [counts[(arm, position)] for position in range(4)]
        assert max(values) - min(values) <= 1


def _scored_tool() -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Run bounded synthetic code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Synthetic code."},
                },
                "required": ["code"],
            },
        },
    }


def test_request_projection_accepts_real_scored_first_and_tool_continuation_shapes() -> None:
    first = {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [
            {"role": "system", "content": "Synthetic system."},
            {"role": "user", "content": [
                {"type": "text", "text": "Inspect synthetic frame."},
                {"type": "image_url", "image_url": {"url": (
                    VALID_PNG_DATA_URL
                )}},
            ]},
        ],
        "tools": [_scored_tool()],
        "tool_choice": "auto",
    }
    continuation = copy.deepcopy(first)
    continuation["messages"].extend([
        {
            "role": "assistant",
            "reasoning": "Synthetic reasoning.",
            "content": None,
            "tool_calls": [{
                "id": "call_00001", "type": "function",
                "function": {"name": "python", "arguments": "{\"code\":\"print(1)\"}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call_00001", "content": "synthetic result"},
    ])

    assert replay._validate_base_request(first) == first
    assert replay._validate_base_request(continuation) == continuation


@pytest.mark.parametrize("arguments", ["[]", "{}", "{\"code\":1}"])
def test_request_projection_rejects_non_dispatchable_python_arguments(
    arguments: str,
) -> None:
    request = {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [
            {"role": "user", "content": "Synthetic request."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_00001", "type": "function",
                "function": {"name": "python", "arguments": arguments},
            }]},
            {"role": "tool", "tool_call_id": "call_00001", "content": "result"},
        ],
        "tools": [_scored_tool()],
        "tool_choice": "auto",
    }
    with pytest.raises(ReplayContractError):
        replay._validate_base_request(request)


@pytest.mark.parametrize("messages", [
    [
        {"role": "user", "content": "Synthetic request."},
        {
            "role": "assistant", "content": None,
            "tool_calls": [{
                "id": "call_00001", "type": "function",
                "function": {"name": "python", "arguments": "{\"code\":\"a\"}"},
            }],
        },
    ],
    [
        {"role": "user", "content": "Synthetic request."},
        {
            "role": "assistant", "content": None,
            "tool_calls": [
                {"id": "call_00001", "type": "function", "function": {
                    "name": "python", "arguments": "{\"code\":\"a\"}"}},
                {"id": "call_00002", "type": "function", "function": {
                    "name": "python", "arguments": "{\"code\":\"b\"}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_00002", "content": "second"},
        {"role": "tool", "tool_call_id": "call_00001", "content": "first"},
    ],
    [
        {"role": "user", "content": "Synthetic request."},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_00001", "type": "function", "function": {
                "name": "python", "arguments": "{\"code\":\"a\"}"},
        }]},
        {"role": "user", "content": "Inserted before tool result."},
        {"role": "tool", "tool_call_id": "call_00001", "content": "late"},
    ],
    [
        {"role": "user", "content": "Synthetic request."},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_00001", "type": "function", "function": {
                "name": "python", "arguments": "{\"code\":\"a\"}"},
        }]},
        {"role": "tool", "tool_call_id": "call_00001", "content": "first"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_00001", "type": "function", "function": {
                "name": "python", "arguments": "{\"code\":\"b\"}"},
        }]},
        {"role": "tool", "tool_call_id": "call_00001", "content": "reused"},
    ],
])
def test_request_projection_rejects_unresolved_and_out_of_order_tool_history(
    messages: list[dict[str, object]],
) -> None:
    request = {"model": "Qwen/Qwen3.8-27B-FP8", "messages": messages}
    with pytest.raises(ReplayContractError):
        replay._validate_base_request(request)


def test_manifest_requires_exactly_ten_prompts_and_120_rows() -> None:
    with pytest.raises(ReplayContractError):
        _manifest_for_corpus(_protected_corpus(11))
    assert len(_manifest()["request_order"]) == 120


def test_png_validation_requires_complete_crc_checked_positive_bounded_image() -> None:
    replay._validate_data_image(
        VALID_PNG_DATA_URL
    )
    with pytest.raises(ReplayContractError):
        replay._validate_data_image("data:image/png;base64,iVBORw0KGgo=")


@pytest.mark.parametrize("idat", [
    b"",
    zlib.compress(b""),
    zlib.compress(b"\x05\x00\x00"),
    zlib.compress(b"\x00\x00"),
])
def test_png_validation_rejects_undecodable_or_invalid_scanlines(idat: bytes) -> None:
    with pytest.raises(ReplayContractError):
        replay._validate_data_image(_png_data_url(idat=idat))


def test_png_validation_rejects_decompression_expansion() -> None:
    expanded = zlib.compress(b"\x00" * 1_100_000)
    with pytest.raises(ReplayContractError):
        replay._validate_data_image(_png_data_url(idat=expanded))


def test_png_validation_accepts_exact_bounded_adam7_scanlines() -> None:
    replay._validate_data_image(_png_data_url(
        idat=zlib.compress(b"\x00\x11\x22"), interlace=1))


@pytest.mark.parametrize(("chunk_type", "data"), [
    (b"tEXt", b"Authorization: Bearer reusable-secret"),
    (b"zTXt", b"secret\x00\x00compressed"),
    (b"iTXt", b"secret\x00\x00\x00\x00\x00reusable"),
    (b"eXIf", b"credential metadata"),
    (b"ABCD", b"unknown critical"),
])
def test_png_validation_rejects_metadata_and_unknown_chunks(
    chunk_type: bytes, data: bytes,
) -> None:
    url = _png_data_url_from_chunks([
        (chunk_type, data),
        (b"IDAT", zlib.compress(b"\x00\x11\x22")),
        (b"IEND", b""),
    ])
    with pytest.raises(ReplayContractError):
        replay._validate_data_image(url)


def test_png_validation_rejects_nonconsecutive_idat_chunks() -> None:
    compressed = zlib.compress(b"\x00\x11\x22")
    midpoint = len(compressed) // 2
    url = _png_data_url_from_chunks([
        (b"IDAT", compressed[:midpoint]),
        (b"tEXt", b"interleaved"),
        (b"IDAT", compressed[midpoint:]),
        (b"IEND", b""),
    ])
    with pytest.raises(ReplayContractError):
        replay._validate_data_image(url)


@pytest.mark.parametrize("attack", [
    "missing", "duplicate", "forbidden", "late", "index_out_of_range",
])
def test_png_validation_enforces_palette_rules(attack: str) -> None:
    palette = b"\x00\x00\x00"
    color_type = 3
    raw = b"\x00\x00"
    chunks: list[tuple[bytes, bytes]] = [
        (b"PLTE", palette), (b"IDAT", zlib.compress(raw)), (b"IEND", b""),
    ]
    if attack == "missing":
        chunks.pop(0)
    elif attack == "duplicate":
        chunks.insert(1, (b"PLTE", palette))
    elif attack == "forbidden":
        color_type = 0
    elif attack == "late":
        chunks[0], chunks[1] = chunks[1], chunks[0]
    else:
        raw = b"\x00\x01"
        chunks[1] = (b"IDAT", zlib.compress(raw))
    with pytest.raises(ReplayContractError):
        replay._validate_data_image(_png_data_url_from_chunks(
            chunks, bit_depth=8, color_type=color_type))


def test_png_validation_accepts_bounded_indexed_image_with_palette() -> None:
    replay._validate_data_image(_png_data_url_from_chunks([
        (b"PLTE", b"\x00\x00\x00"),
        (b"IDAT", zlib.compress(b"\x00\x00")),
        (b"IEND", b""),
    ], bit_depth=8, color_type=3))


@pytest.mark.parametrize("secret_text", [
    "Authorization: Bearer synthetic-credential",
    "Authorization=Basic dXNlcjpwYXNz",
    "api_key=sk-synthetic-secret",
    "api key = synthetic-value",
    "password: synthetic-password",
    "passphrase = synthetic-passphrase",
    "credentials: synthetic-user:synthetic-password",
    "private key: synthetic-private-material",
    "-----BEGIN PRIVATE KEY-----\nsynthetic-material\n-----END PRIVATE KEY-----",
    "token=Q2hhdEdQVF9yZXBsYXlfdG9rZW5fMTIzNDU2Nzg5MA==",
    "Q2hhdEdQVF9yZXBsYXlfdG9rZW5fMTIzNDU2Nzg5MA==",
    "secret=reusable-password",
    "passwd=hunter2",
    "api.key=value-123",
    "Authorization Basic dXNlcjpwYXNz",
    "client secret is reusable-password",
])
def test_public_synthetic_message_policy_rejects_secret_bearing_strings(
    secret_text: str,
) -> None:
    request = {"model": "Qwen/Qwen3.8-27B-FP8",
               "messages": [{"role": "user", "content": secret_text}]}
    with pytest.raises(ReplayContractError):
        replay._validate_base_request(request, public_synthetic=True)


@pytest.mark.parametrize("benign_text", [
    "Document an API key rotation policy.",
    "Credentials should never be stored in public artifacts.",
    "Explain Basic authorization concepts without including a value.",
    "A client secret is sensitive and must not be stored.",
])
def test_public_synthetic_secret_policy_keeps_benign_discussion(
    benign_text: str,
) -> None:
    request = {"model": "Qwen/Qwen3.8-27B-FP8",
               "messages": [{"role": "user", "content": benign_text}]}
    assert replay._validate_base_request(request, public_synthetic=True) == request


@pytest.mark.parametrize("secret_id", [
    "sk-abcdefgh123456",
    "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
    "AKIAIOSFODNN7EXAMPLE",
    "ASIAIOSFODNN7EXAMPLE",
    "github_pat_11AA0_example_token_value",
    "passwd-hunter2",
])
def test_public_synthetic_policy_scans_tool_call_identifiers(secret_id: str) -> None:
    request = {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [
            {"role": "user", "content": "Synthetic request."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": secret_id, "type": "function", "function": {
                    "name": "python", "arguments": "{\"code\":\"print(1)\"}"},
            }]},
            {"role": "tool", "tool_call_id": secret_id, "content": "result"},
        ],
        "tools": [_scored_tool()], "tool_choice": "auto",
    }
    with pytest.raises(ReplayContractError):
        replay._validate_base_request(request, public_synthetic=True)


@pytest.mark.parametrize("field", ["prompt_id", "game"])
def test_public_synthetic_policy_scans_corpus_identifiers(field: str) -> None:
    request = _base_request()
    prompt = {
        "prompt_id": "public-1", "request_sha256": canonical_json_sha256(request),
        "strata": {"game": "synthetic", "turn": "first",
                   "prompt_length_quartile": 1, "phase": "inspect"},
        "request": request,
    }
    if field == "prompt_id":
        prompt["prompt_id"] = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"
    else:
        prompt["strata"]["game"] = "sk-abcdefgh123456"
    corpus = {"schema_version": 1, "corpus_role": "public_synthetic",
              "prompts": [prompt]}
    authority = _public_authority(corpus)
    with pytest.raises(ReplayContractError):
        validate_corpus_document(
            corpus, public_synthetic_authority=authority,
            expected_public_synthetic_authority_sha256=canonical_json_sha256(
                authority))


def test_outcome_derivation_parses_tool_arguments_and_finish_reason_consistency() -> None:
    malformed = _response()
    malformed["choices"][0]["finish_reason"] = "tool_calls"
    malformed["choices"][0]["message"] = {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "call_00001", "type": "function",
                        "function": {"name": "python", "arguments": "{"}}],
    }
    assert replay._derive_outcome_class(
        malformed, request_payload=_base_request()) == "parse_error"

    inconsistent = copy.deepcopy(malformed)
    inconsistent["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{}"
    inconsistent["choices"][0]["finish_reason"] = "stop"
    assert replay._derive_outcome_class(
        inconsistent, request_payload=_base_request()) == "parse_error"

    truncated_empty = _response()
    truncated_empty["choices"][0]["finish_reason"] = "length"
    truncated_empty["choices"][0]["message"]["content"] = ""
    assert replay._derive_outcome_class(
        truncated_empty, request_payload=_base_request()) == "parse_error"

    filtered_content = _response()
    filtered_content["choices"][0]["finish_reason"] = "content_filter"
    assert replay._derive_outcome_class(
        filtered_content, request_payload=_base_request()) == "parse_error"


@pytest.mark.parametrize("finish_reason", [
    "stop", "length", "tool_calls", "content_filter",
])
@pytest.mark.parametrize("malformation", ["missing", "null", "list", "string"])
def test_every_finish_reason_with_missing_or_malformed_message_is_parse_error(
    finish_reason: str, malformation: str,
) -> None:
    response = _response()
    response["choices"][0]["finish_reason"] = finish_reason
    if malformation == "missing":
        response["choices"][0].pop("message")
    else:
        response["choices"][0]["message"] = {
            "null": None, "list": [], "string": "malformed",
        }[malformation]
    assert replay._derive_outcome_class(
        response, request_payload=_base_request()) == "parse_error"


def _response_tool_call(call_id: str = "call_00001") -> dict[str, object]:
    return {
        "id": call_id, "type": "function",
        "function": {"name": "python", "arguments": "{\"code\":\"print(1)\"}"},
    }


def _declared_tool_request() -> dict[str, object]:
    request = _base_request()
    request["tools"] = [_scored_tool()]
    request["tool_choice"] = "auto"
    return request


@pytest.mark.parametrize(("request_mutation", "expected"), [
    ("no_tools", "parse_error"),
    ("mismatched_declaration", "parse_error"),
    ("declared_python", "success_tool_call"),
])
def test_tool_call_outcome_requires_exact_request_declaration(
    request_mutation: str, expected: str,
) -> None:
    request = _base_request()
    if request_mutation != "no_tools":
        request["tools"] = [_scored_tool()]
        request["tool_choice"] = "auto"
    if request_mutation == "mismatched_declaration":
        request["tools"][0]["function"]["name"] = "other"
    response = _response()
    response["choices"][0]["finish_reason"] = "tool_calls"
    response["choices"][0]["message"] = {
        "role": "assistant", "content": None,
        "tool_calls": [_response_tool_call()],
    }

    assert replay._derive_outcome_class(
        response, request_payload=request) == expected


def test_server_and_client_share_request_aware_tool_call_claims() -> None:
    request = _declared_tool_request()
    controlled_request = {
        **request, "stream": False, "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": True},
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 17,
    }
    response = _response()
    response["choices"][0]["finish_reason"] = "tool_calls"
    response["choices"][0]["message"] = {
        "role": "assistant", "content": None,
        "tool_calls": [_response_tool_call()],
    }

    digest = replay.response_trace_claims_sha256(controlled_request, response)
    evidence = extract_exact_vllm_token_ids(controlled_request, response)
    assert digest == replay._trace_claims_sha256(
        evidence, "success_tool_call",
        replay.response_diagnostics_v1(controlled_request, response))


@pytest.mark.parametrize(("message", "finish_reason"), [
    ({}, "stop"),
    ({"role": "user", "content": "x"}, "stop"),
    ({"role": "assistant", "content": []}, "stop"),
    ({"content": "x"}, "length"),
    ({"role": "assistant", "content": "x", "unknown": "value"}, "stop"),
    ({"role": "assistant", "content": "x", "reasoning": []}, "stop"),
    ({"role": "assistant", "content": None}, "stop"),
    ({"role": "user", "content": None,
      "tool_calls": [_response_tool_call()]}, "tool_calls"),
    ({"role": "assistant", "content": None,
      "tool_calls": [_response_tool_call(), _response_tool_call()]}, "tool_calls"),
    ({"role": "assistant", "content": None,
      "tool_calls": [_response_tool_call(f"call_{index:05d}") for index in range(9)]},
     "tool_calls"),
])
def test_outcome_requires_exact_assistant_message_schema(
    message: dict[str, object], finish_reason: str,
) -> None:
    response = _response()
    response["choices"][0]["message"] = message
    response["choices"][0]["finish_reason"] = finish_reason
    assert replay._derive_outcome_class(
        response, request_payload=_base_request()) == "parse_error"


@pytest.mark.parametrize("arguments", [
    "[]",
    "{}",
    "{\"script\":\"print(1)\"}",
    "{\"code\":1}",
    "{\"code\":\"print(1)\",\"extra\":true}",
    "{\"code\":\"\"}",
    "{\"code\":\" \"}",
    "{\"code\":\"\\n\"}",
])
def test_success_tool_call_requires_exact_python_code_arguments(arguments: str) -> None:
    request = _declared_tool_request()
    response = _response()
    response["choices"][0]["finish_reason"] = "tool_calls"
    response["choices"][0]["message"] = {
        "role": "assistant", "content": None,
        "tool_calls": [{
            "id": "call_00001", "type": "function",
            "function": {"name": "python", "arguments": arguments},
        }],
    }
    assert replay._derive_outcome_class(
        response, request_payload=request) == "parse_error"

    response["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"] = "{\"code\":\"print(1)\"}"
    assert replay._derive_outcome_class(
        response, request_payload=request) == "success_tool_call"


def test_safe_read_rejects_symlinked_ancestor(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (real / "document.json").write_text("{}", encoding="utf-8")
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)

    with pytest.raises(ReplayContractError):
        replay._strict_json_file(alias / "document.json")


def test_safe_read_rejects_same_name_swap_after_fd_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "document.json"
    path.write_text('{"a":1}', encoding="utf-8")
    original_inode = path.stat().st_ino
    real_read = os.read
    swapped = False

    def swapping_read(fd: int, count: int) -> bytes:
        nonlocal swapped
        data = real_read(fd, count)
        if not swapped and os.fstat(fd).st_ino == original_inode:
            swapped = True
            path.rename(tmp_path / "old.json")
            path.write_text('{"b":2}', encoding="utf-8")
        return data

    monkeypatch.setattr(os, "read", swapping_read)
    with pytest.raises(ReplayContractError):
        replay._strict_json_file(path)


def test_ed25519_receipts_are_publicly_verifiable_and_mutation_fails() -> None:
    receipts = importlib.import_module("offkaggle.qwen38_replay_receipt")
    public_key = receipts.public_key_v1_from_private_hex(RECEIPT_PRIVATE_KEY_HEX)
    payload = {
        "schema_version": 1,
        "domain": "arc3-qwen38-response-receipt-v1",
        "sequence": 0,
        "response_body_sha256": "a" * 64,
    }
    signed = receipts.sign_document_v1(RECEIPT_PRIVATE_KEY_HEX, payload)

    assert receipts.verify_document_v1(public_key, signed) == payload
    encoded = receipts.encode_header_document(signed)
    assert receipts.decode_header_document(encoded) == signed
    forged = copy.deepcopy(signed)
    forged["payload"]["sequence"] = 1
    with pytest.raises(ValueError):
        receipts.verify_document_v1(public_key, forged)


@pytest.mark.parametrize(
    "attack", ["body", "signature", "sequence", "capability", "replay"])
def test_direct_writer_rejects_unsigned_fabricated_or_replayed_response(
    tmp_path: Path, attack: str,
) -> None:
    manifest = _manifest()
    request = _request_for_order(manifest, 0)
    body = _response_body()
    authority = _session_authority(manifest)
    receipt = _response_receipt(manifest, "1" * 64, 0, request, body)
    if attack == "body":
        changed = _response()
        changed["prompt_token_ids"] = [99, 11, 12]
        body = _response_body(changed)
    elif attack == "signature":
        receipt["signature_base64"] = "A" * 88
    elif attack == "sequence":
        receipt = _response_receipt(manifest, "1" * 64, 1, request, body)
    append_capability = "d" * 64 if attack == "capability" else "e" * 64

    log = AtomicTraceLog(tmp_path / "trace", manifest["manifest_sha256"])
    if attack == "replay":
        append_exact_trace_response(
            log=log, manifest=manifest, order_index=0, request=request,
            response_body=body, latency_monotonic_seconds=1.0,
            session_authority_v1=authority, response_receipt_v1=receipt,
            append_capability=append_capability,
            realized_server_identity_v1=_identity(),
        )
        with pytest.raises(ReplayContractError):
            append_exact_trace_response(
                log=log, manifest=manifest, order_index=1,
                request=_request_for_order(manifest, 1),
                response_body=body, latency_monotonic_seconds=1.0,
                session_authority_v1=authority, response_receipt_v1=receipt,
                append_capability=append_capability,
                realized_server_identity_v1=_identity(),
            )
    else:
        with pytest.raises(ReplayContractError):
            append_exact_trace_response(
                log=log, manifest=manifest, order_index=0, request=request,
                response_body=body, latency_monotonic_seconds=1.0,
                session_authority_v1=authority, response_receipt_v1=receipt,
                append_capability=append_capability,
                realized_server_identity_v1=_identity(),
            )
