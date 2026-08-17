from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from offkaggle import run_wave
from offkaggle import test_qwen38_result_contract as result_fixtures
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
                "request_sha256": hashlib.sha256(f"request-{index}".encode()).hexdigest(),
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


def _manifest() -> dict[str, object]:
    corpus = _protected_corpus()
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
        token_id_capture_authority={
            "schema_version": 1,
            "authority_type": "audited_replay_token_ids_v1",
            "corpus_sha256": canonical_json_sha256(corpus),
        },
    )


def _request(arm_id: str = "A") -> dict[str, object]:
    values = {
        "A": ("inherit", None), "B": ("medium", None),
        "C": ("inherit", 8192), "D": ("medium", 8192),
    }
    effort, cap = values[arm_id]
    request: dict[str, object] = {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [{"role": "user", "content": "synthetic"}],
        "stream": False,
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": True},
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 17,
    }
    if effort != "inherit":
        request["chat_template_kwargs"]["reasoning_effort"] = effort
    if cap is not None:
        request["max_tokens"] = cap
    return request


def _response() -> dict[str, object]:
    return {
        "id": "chatcmpl-public-1",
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
        "response_id": "chatcmpl-public-1",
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

    assert manifest["schema_version"] == 1
    assert manifest["capture_protocol"] == "exact_vllm_token_ids_v1"
    assert manifest["seeds"] == [17, 29, 43]
    assert [arm["arm_id"] for arm in manifest["arms"]] == ["A", "B", "C", "D"]
    assert len(manifest["request_order"]) == 120
    assert [item["prompt_id"] for item in manifest["corpus"]["ordered_prompts"]] == [
        f"p-{index:02d}" for index in range(10)
    ]
    assert manifest["server_identity_sha256"] == canonical_json_sha256(_identity())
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
    request = {"messages": [{"role": "user", "content": "hello"}]}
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
    digest = canonical_json_sha256(corpus)
    authority = {
        "schema_version": 1,
        "authority_type": "audited_local_public_synthetic_v1",
        "corpus_sha256": digest,
    }

    with pytest.raises(ReplayContractError):
        validate_corpus_document(corpus)
    assert validate_corpus_document(corpus, public_synthetic_authority=authority)[
        "corpus_role"
    ] == "public_synthetic"
    authority["corpus_sha256"] = "b" * 64
    with pytest.raises(ReplayContractError):
        validate_corpus_document(corpus, public_synthetic_authority=authority)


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
    authority = {"schema_version": 1,
                 "authority_type": "audited_local_public_synthetic_v1",
                 "corpus_sha256": canonical_json_sha256(corpus)}

    with pytest.raises(ReplayContractError):
        validate_corpus_document(corpus, public_synthetic_authority=authority)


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
    authority = {"schema_version": 1,
                 "authority_type": "audited_local_public_synthetic_v1",
                 "corpus_sha256": canonical_json_sha256(corpus)}
    with pytest.raises(ReplayContractError):
        validate_corpus_document(corpus, public_synthetic_authority=authority)


def test_atomic_hash_chained_trace_round_trip_contains_only_allowlisted_evidence(
    tmp_path: Path,
) -> None:
    manifest = _manifest()
    log = AtomicTraceLog(tmp_path / "trace", manifest["manifest_sha256"])

    first = append_exact_trace_response(
        log=log, manifest=manifest, order_index=0, request=_request(), response=_response(),
        latency_monotonic_seconds=1.25, outcome_class="success_content",
    )
    second_response = _response()
    second_response["id"] = "chatcmpl-public-2"
    second = append_exact_trace_response(
        log=log, manifest=manifest, order_index=1, request=_request("B"),
        response=second_response, latency_monotonic_seconds=0.75,
        outcome_class="success_tool_call",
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
        "outcome_class",
    }
    encoded = json.dumps(records, sort_keys=True)
    for forbidden in ("Authorization", "Bearer", "https://", "messages", "backend_exception"):
        assert forbidden not in encoded


def test_trace_validation_rejects_tampering_missing_records_and_partial_writes(
    tmp_path: Path,
) -> None:
    manifest = _manifest()
    trace_dir = tmp_path / "trace"
    log = AtomicTraceLog(trace_dir, manifest["manifest_sha256"])
    append_exact_trace_response(
        log=log, manifest=manifest, order_index=0, request=_request(), response=_response(),
        latency_monotonic_seconds=1.0, outcome_class="success_content",
    )
    append_exact_trace_response(
        log=log, manifest=manifest, order_index=1, request=_request("B"), response=_response(),
        latency_monotonic_seconds=1.0, outcome_class="success_content",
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
        append_exact_trace_response(
            log=log, manifest=manifest, order_index=order_index, request=request,
            response=_response(), latency_monotonic_seconds=1.0,
            outcome_class="success_content",
        )
    assert not list((tmp_path / "trace").glob("0*.json"))


def test_preflight_only_cli_validates_manifest_and_corpus_offline(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    corpus_path = tmp_path / "corpus.json"
    manifest_path.write_text(json.dumps(_manifest()), encoding="utf-8")
    corpus_path.write_text(json.dumps(_protected_corpus()), encoding="utf-8")

    completed = subprocess.run(
        [sys.executable, str(REPO / "offkaggle/qwen38_replay_trace.py"),
         "--preflight-only", "--manifest", str(manifest_path),
         "--expected-manifest-sha256", _manifest()["manifest_sha256"],
         "--corpus", str(corpus_path)],
        cwd=REPO, text=True, capture_output=True, check=False,
        env={**os.environ, "NO_PROXY": "*", "no_proxy": "*"},
    )

    assert completed.returncode == 0, completed.stderr
    output = json.loads(completed.stdout)
    assert output == {
        "manifest_sha256": _manifest()["manifest_sha256"],
        "preflight": "valid_offline",
        "requests": 120,
    }
