from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest


def load_contract_module():
    path = Path(__file__).with_name("qwen38_result_contract.py")
    assert path.is_file(), f"missing result contract: {path}"
    spec = importlib.util.spec_from_file_location("qwen38_test_result_contract", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _expectations(contract, tmp_path: Path):
    block_root = tmp_path / "block"
    arms = []
    for index, name in enumerate(("control", "candidate")):
        arm_root = block_root / name
        result_path = arm_root / "result.json"
        arm_root.mkdir(parents=True)
        arms.append(contract.ArmExpectation(
            experimental_arm=name,
            runner_arm="shipped",
            block_id="block-20260816",
            run_id=f"run-{index}",
            source_ids=("full/ar25.json", "full/cd82.json"),
            environment_ids=("full/ar25.json", "full/cd82.json", "full/zz99.json"),
            clone_map=((f"{name}-0", "full/ar25.json"), (f"{name}-1", "full/cd82.json")),
            geometry={"clones": 2, "concurrency": 2, "per_game_s": 3600},
            model="Qwen/Qwen3.8-27B-FP8",
            config={
                "model": "Qwen/Qwen3.8-27B-FP8",
                "tool_schema_sha256": "259b74e297c3ac5bf018d43c8f14dc217807a3e4423468ea4d318f0528b035a7",
                "system_prompt_sha256": hashlib.sha256(b"system prompt").hexdigest(),
                "request_schema_version": 1,
                "message_schema_version": 1,
                "image_schema_version": 1,
                "image_count": 1,
                "request_payload_keys": [
                    "chat_template_kwargs", "messages", "model", "seed", "stream",
                    "temperature", "tool_choice", "tools", "top_k", "top_p",
                ],
                "stream": True,
                "tool_choice": "auto",
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "seed": 38101,
                "thinking": True,
                "context_window": 32768,
                "max_output_tokens": None,
                "stop_tokens": [],
                "multimodal_upscale": 4,
                "request_timeout_s": 900.0,
                "policy": {
                    "retry_policy": "context_overflow_trim_retry",
                    "cancellation_policy": "benchmark_no_soft_end_time",
                    "scorecard_cleanup_mode": "local_server_no_cleanup_loop",
                },
            },
            mandatory_hashes={
                "driver": "a" * 64,
                "environment_manifest_sha256": "b" * 64,
                "toolkit_revision_sha256": hashlib.sha256(b"toolkit-rev").hexdigest(),
            },
            arm_root=arm_root,
            result_root=arm_root,
            endpoint=f"https://{name}.example/v1",
            endpoint_fingerprint=contract.canonical_endpoint_fingerprint(
                f"https://{name}.example/v1"),
            endpoint_policy="unique",
            run_start_utc="2026-08-16T12:00:00Z",
            run_end_utc="2026-08-16T13:00:00Z",
        ))
    block = contract.BlockExpectation(
        block_id="block-20260816",
        purpose="quality",
        created_utc="2026-08-16T11:59:00Z",
        block_root=block_root,
        arm_roots={arm.experimental_arm: arm.arm_root for arm in arms},
        environment_ids=("full/ar25.json", "full/cd82.json", "full/zz99.json"),
        arms=tuple(arms),
        allow_deadline_cancellation=False,
        promotion_mode=False,
    )
    for arm in arms:
        object.__setattr__(arm, "_test_block", block)
    return block


def _block_for_arm(_contract, arm):
    return arm._test_block


def test_block_digest_is_mapping_order_independent_but_root_exact(
    tmp_path: Path,
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    original_digest = contract.canonical_block_contract_sha256(expectation)

    reordered = copy.copy(expectation)
    object.__setattr__(
        reordered, "arm_roots", dict(reversed(tuple(expectation.arm_roots.items()))),
    )
    assert contract.canonical_block_contract_sha256(reordered) == original_digest

    changed = copy.copy(expectation)
    changed_roots = dict(expectation.arm_roots)
    changed_roots["candidate"] = expectation.block_root / "different-candidate"
    object.__setattr__(changed, "arm_roots", changed_roots)
    assert contract.canonical_block_contract_sha256(changed) != original_digest


def _message_schema_evidence() -> tuple[list[dict[str, object]], str]:
    schema: list[dict[str, object]] = [
        {"role": "system", "keys": ["content", "role"], "content": {"kind": "text"}},
        {
            "role": "user", "keys": ["content", "role"],
            "content": {"kind": "parts", "parts": [
                {"type": "text", "keys": ["text", "type"], "text": "text"},
                {
                    "type": "image_url", "keys": ["image_url", "type"],
                    "image_url": {"keys": ["url"], "url": "png_data_url"},
                },
            ]},
        },
    ]
    raw = json.dumps(
        schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")
    return schema, hashlib.sha256(raw).hexdigest()


def _result(contract, arm):
    rows = [
        {
            "clone_id": clone_id,
            "source_id": source_id,
            "levels_completed": 1,
            "levels_total": 2,
            "actions_per_level": [3, 0],
            "actions_total": 3,
            "apl_sum_matches_history": True,
            "action_count": 3,
            "state": "completed",
            "wallclock_s": 1.5,
            "score": 12.5,
        }
        for clone_id, source_id in arm.clone_map
    ]
    artifacts = arm.arm_root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    sessions = []
    for index in range(arm.geometry["clones"]):
        nonce_path = arm.arm_root / f"{arm.experimental_arm}-{index}.run-nonce"
        nonce = f"nonce-{arm.experimental_arm}-{index}"
        nonce_path.write_text(nonce, encoding="ascii")
        state_path = artifacts / f"state-{index}.json"
        transcript_path = artifacts / f"transcript-{index}.txt"
        viewer_path = artifacts / f"viewer-{index}.json"
        request_log_path = artifacts / f"requests-{index}.jsonl"
        for path, content in (
            (state_path, "{}"), (transcript_path, "transcript"),
            (viewer_path, "{}"), (request_log_path, "{}\n"),
        ):
            path.write_text(content, encoding="utf-8")
        sessions.append({
            "played_solver_root": str(artifacts),
            "runtime_state_path": str(state_path),
            "transcript_path": str(transcript_path),
            "viewer_path": str(viewer_path),
            "request_log_path": str(request_log_path),
            "nonce_path": str(nonce_path),
            "nonce": nonce,
            "nonce_reread": True,
        })
    nested_schema, nested_schema_sha256 = _message_schema_evidence()
    request_record = {
        "request_schema_version": 1,
        "endpoint": contract.canonical_endpoint_fingerprint(arm.endpoint + "/chat/completions"),
        "authorization_present": True,
        "header_names": ["Content-Type"],
        "transport_header_names": ["authorization", "content-type"],
        "content_type_json": True,
        "authorization_bearer": True,
        "payload": {
            "raw_keys": list(arm.config["request_payload_keys"]),
            "model": arm.model, "stream": True, "temperature": 0.6,
            "top_p": 0.95, "top_k": 20, "seed": 38101, "max_tokens": None,
            "thinking": True, "tool_choice": "auto",
            "message_schema_version": 1,
            "message_roles": ["system", "user"],
            "message_content_kinds": ["text", "text+image_url"],
            "message_nested_schema": copy.deepcopy(nested_schema),
            "message_nested_schema_sha256": nested_schema_sha256,
            "system_prompt_sha256": arm.config["system_prompt_sha256"],
            "tool_names": ["python"],
            "tool_schema_sha256": arm.config["tool_schema_sha256"],
        },
        "image_schema_version": 1,
        "images": [{"width": 12, "height": 8, "png_bytes": 71}],
        "request_timeout_s": 900.0,
    }
    request_line = (json.dumps(
        {"request": request_record, "sequence": 0}, sort_keys=True,
        separators=(",", ":"), ensure_ascii=True,
    ) + "\n").encode("ascii")
    attestation_path = arm.arm_root / "request-attestation.jsonl"
    attestation_path.write_bytes(request_line)
    request_digest = hashlib.sha256(request_line).hexdigest()
    request_stat = attestation_path.stat()
    return {
        "schema_version": 2,
        "block_id": arm.block_id,
        "block_contract_sha256": contract.canonical_block_contract_sha256(
            _block_for_arm(contract, arm)),
        "run_id": arm.run_id,
        "experimental_arm": arm.experimental_arm,
        "runner_arm": arm.runner_arm,
        "contract_sha256": contract.canonical_contract_sha256(arm),
        "started_utc": "2026-08-16T12:00:01Z",
        "ended_utc": "2026-08-16T12:00:03Z",
        "started_monotonic_s": 100.0,
        "ended_monotonic_s": 102.0,
        "stage": "done",
        "error": None,
        "geometry": dict(arm.geometry),
        "identity": {
            "model": arm.model,
            "config": {key: value for key, value in arm.config.items() if key != "policy"},
            "policy": {
                "configured": dict(arm.config["policy"]),
                "observed": dict(arm.config["policy"]),
            },
            "serving": {
                "endpoint": dict(arm.endpoint_fingerprint),
                "configured": {"model": arm.model},
                "observed": {
                    "expected_model_present": True,
                    "served_id_count": 1,
                    "served_ids_sha256": hashlib.sha256(
                        json.dumps([arm.model], separators=(",", ":")).encode()
                    ).hexdigest(),
                },
                "unknown": {
                    "fields": [
                        "chat_template_sha256", "dtype", "launch_flags",
                        "processor_sha256", "quantization", "reasoning_parser",
                        "runtime_versions", "tokenizer_sha256", "tool_parser",
                    ],
                    "status": "ineligible_unknown_remote_runtime",
                },
            },
            "request_sample": {
                "request_schema_version": 1,
                "endpoint": contract.canonical_endpoint_fingerprint(
                    arm.endpoint + "/chat/completions"),
                "payload": {
                    "raw_keys": list(arm.config["request_payload_keys"]),
                    "model": arm.model,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "top_k": 20,
                    "seed": 38101,
                    "max_tokens": None,
                    "thinking": True,
                    "stream": True,
                    "tool_choice": "auto",
                    "message_schema_version": 1,
                    "message_roles": ["system", "user"],
                    "message_content_kinds": ["text", "text+image_url"],
                    "message_nested_schema": copy.deepcopy(nested_schema),
                    "message_nested_schema_sha256": nested_schema_sha256,
                    "system_prompt_sha256": arm.config["system_prompt_sha256"],
                    "tool_names": ["python"],
                    "tool_schema_sha256": arm.config["tool_schema_sha256"],
                },
                "image_schema_version": 1,
                "images": [{"width": 12, "height": 8, "png_bytes": 71}],
                "tokens": {"input": 123, "visual": None, "output": 45, "total": 168,
                           "visual_status": "unknown_not_reported_by_endpoint"},
                "authorization_present": True,
                "header_names": ["Content-Type"],
            },
            "requests": {
                "count": 1,
                "rolling_sha256": request_digest,
                "log_path": str(attestation_path),
                "log_sha256": request_digest,
                "log_device": request_stat.st_dev,
                "log_inode": request_stat.st_ino,
                "log_size": request_stat.st_size,
                "log_mtime_ns": request_stat.st_mtime_ns,
                "log_ctime_ns": request_stat.st_ctime_ns,
                "log_nlink": request_stat.st_nlink,
            },
            "runtime": {
                "scorecard_cleanup_mode": "local_server_does_not_start_cleanup_loop",
                "post_construction": {
                    "outer_solver_root": str(arm.arm_root / "artifacts"),
                    "wave_benchmark_root": str(arm.arm_root / "artifacts"),
                    "wave_solver_root": str(arm.arm_root / "artifacts"),
                },
                "post_run": {
                    "wave_benchmark_root": str(arm.arm_root / "artifacts"),
                    "wave_solver_root": str(arm.arm_root / "artifacts"),
                    "sessions": sessions,
                },
            },
            "code": {
                "pre_setup": dict(arm.mandatory_hashes),
                "post_construction": dict(arm.mandatory_hashes),
                "post_run": dict(arm.mandatory_hashes),
            },
            "environment": {
                "manifest_sha256": arm.mandatory_hashes["environment_manifest_sha256"],
                "toolkit_revision": "toolkit-rev",
                "full_game_ids": list(arm.environment_ids),
            },
        },
        "hashes": dict(arm.mandatory_hashes),
        "rows": rows,
        "rows_by_source": {
            "full/ar25.json": {"levels": 1, "levels_total": 2, "n_clones": 1,
                               "actions_total": 3, "clone_ids": [arm.clone_map[0][0]]},
            "full/cd82.json": {"levels": 1, "levels_total": 2, "n_clones": 1,
                               "actions_total": 3, "clone_ids": [arm.clone_map[1][0]]},
        },
        "adoption": {"actions_total": 6},
    }


def _write(path: Path, result: dict) -> None:
    path.write_text(json.dumps(result), encoding="utf-8")


@pytest.mark.parametrize("mutate,fragment", [
    (lambda result: result["identity"]["serving"]["observed"].update(
        {"expected_model_present": False}), "serving.observed.expected_model_present"),
    (lambda result: result["identity"]["request_sample"]["payload"].update(
        {"temperature": 1.0}), "request_sample.payload.temperature"),
    (lambda result: result["identity"]["request_sample"]["payload"].update(
        {"stream": 1}), "request_sample.payload.stream"),
    (lambda result: result["identity"]["request_sample"]["payload"].update(
        {"seed": 38101.0}), "request_sample.payload.seed"),
    (lambda result: result["identity"]["serving"]["configured"].update(
        {"model": "wrong"}), "serving.configured.model"),
    (lambda result: result["identity"]["environment"].update(
        {"manifest_sha256": "0" * 64}), "environment.manifest_sha256"),
    (lambda result: result["identity"]["environment"].update(
        {"toolkit_revision": "other"}), "environment.toolkit_revision"),
    (lambda result: result["identity"]["code"]["post_run"].update({"driver": "0" * 64}),
     "identity.code"),
    (lambda result: result["identity"]["config"].update({"request_timeout_s": 30.0}),
     "identity.config"),
    (lambda result: result["identity"]["config"].update({"seed": 38101.0}),
     "identity.config"),
    (lambda result: result["identity"]["runtime"]["post_run"].update(
        {"wave_solver_root": "/tmp/shared"}), "runtime.post_run.wave_solver_root"),
])
def test_arm_contract_rejects_effective_identity_drift(
    tmp_path: Path, mutate, fragment: str
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    mutate(result)

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json"
    )

    assert any(fragment in violation for violation in violations), violations


def _server_identity_v1() -> dict[str, object]:
    return {
        "model_revision": "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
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


def _realized_server_result(contract, tmp_path: Path):
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    config = dict(arm.config)
    config["server_identity_v1"] = _server_identity_v1()
    object.__setattr__(arm, "config", config)
    result = _result(contract, arm)
    result["identity"]["serving"] = {
        "endpoint": dict(arm.endpoint_fingerprint),
        "configured": {"model": arm.model},
        "realized": copy.deepcopy(config["server_identity_v1"]),
    }
    return expectation, arm, result


def test_result_contract_accepts_exact_realized_server_identity_from_manifest(
    tmp_path: Path,
) -> None:
    contract = load_contract_module()
    expectation, arm, result = _realized_server_result(contract, tmp_path)

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json",
    )

    assert not [
        item for item in violations
        if "serving" in item or item.startswith(contract.INELIGIBLE_PREFIX)
    ], violations


@pytest.mark.parametrize("mutation", [
    lambda value: value.update({"model_revision": "0" * 40}),
    lambda value: value.update({"tokenizer_sha256": "0" * 64}),
    lambda value: value.update({"chat_template_sha256": "0" * 64}),
    lambda value: value["runtime_versions"].update({"vllm": "0.20.0"}),
    lambda value: value.update({"reasoning_parser": "other"}),
    lambda value: value.update({"tool_parser": "other"}),
    lambda value: value["default_chat_template_kwargs"].update(
        {"preserve_thinking": False}),
    lambda value: value.update({"max_model_len": 32768}),
    lambda value: value.update({"kv_cache_dtype": "fp8"}),
    lambda value: value["mtp"].update({"enabled": True}),
])
def test_result_contract_rejects_realized_server_identity_drift(
    tmp_path: Path, mutation,
) -> None:
    contract = load_contract_module()
    expectation, arm, result = _realized_server_result(contract, tmp_path)
    mutation(result["identity"]["serving"]["realized"])

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json",
    )

    assert any("serving.realized does not match manifest" in item for item in violations)


@pytest.mark.parametrize("mutation", [
    lambda value: value.update({"secret": "Bearer reusable-value"}),
    lambda value: value.pop("mtp"),
    lambda value: value.update({
        "runtime_versions": type("DictSubclass", (dict,), {})(
            value["runtime_versions"]),
    }),
])
def test_result_contract_rejects_nonexact_realized_server_identity_secret_free(
    tmp_path: Path, mutation,
) -> None:
    contract = load_contract_module()
    expectation, arm, result = _realized_server_result(contract, tmp_path)
    mutation(result["identity"]["serving"]["realized"])

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json",
    )

    assert any("serving.realized" in item for item in violations)
    assert "reusable-value" not in json.dumps(violations)


@pytest.mark.parametrize("mutation", [
    lambda value, subclass: value.update({"tool_parser": subclass("qwen3_coder")}),
    lambda value, subclass: value["runtime_versions"].update({
        "torch": subclass("2.10.0"),
    }),
    lambda value, subclass: value.update({
        subclass("kv_cache_dtype"): value.pop("kv_cache_dtype"),
    }),
])
def test_result_contract_rejects_server_identity_scalar_and_key_subclasses(
    tmp_path: Path, mutation,
) -> None:
    contract = load_contract_module()
    expectation, arm, result = _realized_server_result(contract, tmp_path)
    subclass = type("StringSubclass", (str,), {})
    mutation(arm.config["server_identity_v1"], subclass)
    result["identity"]["config"]["server_identity_v1"] = copy.deepcopy(
        arm.config["server_identity_v1"])
    result["identity"]["serving"]["realized"] = copy.deepcopy(
        arm.config["server_identity_v1"])

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json",
    )

    assert any("manifest server identity is invalid" in item for item in violations)


@pytest.mark.parametrize("mutation", ["extra", "null"])
def test_result_contract_rejects_self_consistent_malformed_manifest_server_identity(
    tmp_path: Path, mutation: str,
) -> None:
    contract = load_contract_module()
    expectation, arm, result = _realized_server_result(contract, tmp_path)
    if mutation == "extra":
        arm.config["server_identity_v1"]["authorization"] = "Bearer reusable-value"
        result["identity"]["serving"]["realized"]["authorization"] = (
            "Bearer reusable-value")
    else:
        arm.config["server_identity_v1"] = None
        result["identity"]["config"]["server_identity_v1"] = None
        result["identity"]["serving"]["realized"] = None

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json",
    )

    assert any("manifest server identity is invalid" in item for item in violations)
    assert "reusable-value" not in json.dumps(violations)


@pytest.mark.parametrize("field,value", [
    ("block_id", "old-block"),
    ("run_id", "old-run"),
    ("contract_sha256", "0" * 64),
])
def test_arm_contract_rejects_copied_or_changed_immutable_ids(
    tmp_path: Path, field: str, value: str
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    result[field] = value

    violations = contract.validate_arm_result(expectation, arm, result, arm.result_root / "result.json")

    assert any(field in violation for violation in violations)


@pytest.mark.parametrize("score", [None, float("nan"), float("inf"), -0.1, 100.1])
def test_arm_contract_rejects_missing_nonfinite_or_out_of_range_scores(
    tmp_path: Path, score: float | None
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    result["rows"][0]["score"] = score

    violations = contract.validate_arm_result(expectation, arm, result, arm.result_root / "result.json")

    assert any("score" in violation for violation in violations)


@pytest.mark.parametrize("mutate,fragment", [
    (lambda result: result.update({"schema_version": 1}), "schema_version"),
    (lambda result: result.update({"stage": "crashed"}), "stage"),
    (lambda result: result.update({"error": "boom"}), "error"),
    (lambda result: result.update({"ended_utc": "2026-08-16T11:58:59Z"}), "created_utc"),
])
def test_arm_contract_rejects_bad_run_status_and_time(
    tmp_path: Path, mutate, fragment: str
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    mutate(result)

    violations = contract.validate_arm_result(expectation, arm, result, arm.result_root / "result.json")

    assert any(fragment in violation for violation in violations)


def test_arm_contract_reconciles_exact_clone_source_rows_and_aggregates(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    result["rows"].append(copy.deepcopy(result["rows"][0]))
    result["rows_by_source"]["full/ar25.json"]["n_clones"] = 2

    violations = contract.validate_arm_result(expectation, arm, result, arm.result_root / "result.json")

    assert any("clone_id" in violation for violation in violations)
    assert any("rows_by_source" in violation for violation in violations)


def test_arm_contract_rejects_bad_action_accounting_and_deadline_cancellation(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    result["rows"][0].update({
        "actions_per_level": [3], "actions_total": 4,
        "apl_sum_matches_history": 1, "state": "cancelled",
    })

    violations = contract.validate_arm_result(expectation, arm, result, arm.result_root / "result.json")

    assert any("actions_per_level" in violation for violation in violations)
    assert any("apl_sum_matches_history" in violation for violation in violations)
    assert any("cancelled" in violation for violation in violations)


def test_block_contract_rejects_root_alias_overlap_and_quarantine(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    first, second = expectation.arms
    result_paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}
    first.arm_root.joinpath("INVALID.md").write_text("quarantine", encoding="utf-8")
    results[second.experimental_arm]["started_utc"] = "2026-08-16T12:30:00Z"
    results[second.experimental_arm]["ended_utc"] = "2026-08-16T12:45:00Z"

    violations = contract.validate_block_results(expectation, results, result_paths)

    assert any("INVALID.md" in violation for violation in violations)
    assert any("overlap" in violation for violation in violations)


def test_block_contract_rejects_shared_or_symlinked_arm_roots(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    first, second = expectation.arms
    alias = expectation.block_root / "alias"
    alias.symlink_to(first.arm_root, target_is_directory=True)
    second.arm_root.rmdir()
    object.__setattr__(second, "arm_root", alias)
    object.__setattr__(second, "result_root", alias)
    result_paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}

    violations = contract.validate_block_results(expectation, results, result_paths)

    assert any("shared" in violation or "alias" in violation for violation in violations)


def test_quarantine_stops_at_block_root(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    expectation.block_root.parent.joinpath("INVALID.md").write_text("outside", encoding="utf-8")
    arm = expectation.arms[0]

    violations = contract.validate_arm_result(expectation, arm, _result(contract, arm), arm.result_root / "result.json")

    assert not any("INVALID.md" in violation for violation in violations)


def test_lifecycle_prevents_stale_success_and_only_consumes_matching_complete_state(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    state_path = expectation.block_root / "screen_summary.json"
    state_path.parent.mkdir(exist_ok=True)
    state_path.write_text(json.dumps({"block_id": "old", "status": "complete_valid"}), encoding="utf-8")

    contract.create_running_state(expectation, state_path)
    running = json.loads(state_path.read_text(encoding="utf-8"))
    assert running == {"block_id": expectation.block_id, "status": "running/incomplete"}
    assert contract.is_consumable_summary(state_path, expectation.block_id) is False

    contract.write_complete_valid_summary(state_path, expectation.block_id, {"arms": {}})
    complete = json.loads(state_path.read_text(encoding="utf-8"))
    assert complete["status"] == "complete_valid"
    assert contract.is_consumable_summary(state_path, expectation.block_id) is False
    assert contract.is_consumable_summary(state_path, "other-block") is False


def test_block_contract_rejects_arm_expectation_with_copied_block_id(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    copied = expectation.arms[0]
    object.__setattr__(copied, "block_id", "copied-old-block")
    result_paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}

    violations = contract.validate_block_results(expectation, results, result_paths)

    assert any("block_id" in violation and "copied-old-block" in violation for violation in violations)


def test_manifest_deserialization_rejects_copied_arm_block_id(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    payload = contract.expectation_to_dict(expectation)
    payload["arms"][0]["block_id"] = "copied-old-block"

    with pytest.raises(ValueError, match="block_id"):
        contract.block_expectation_from_dict(payload)


def test_arm_contract_requires_result_roots_and_paths_beneath_arm_root(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    nested = arm.arm_root / "nested"
    nested.mkdir()
    nested_path = nested / "result.json"
    arm.arm_root.joinpath("INVALID.md").write_text("quarantine", encoding="utf-8")

    nested_violations = contract.validate_arm_result(expectation, arm, _result(contract, arm), nested_path)
    assert any("INVALID.md" in violation for violation in nested_violations)

    outside_root = expectation.block_root / "outside"
    outside_root.mkdir()
    object.__setattr__(arm, "result_root", outside_root)
    outside_path = outside_root / "result.json"
    violations = contract.validate_block_results(
        expectation,
        {item.experimental_arm: _result(contract, item) for item in expectation.arms},
        {item.experimental_arm: (outside_path if item is arm else item.result_root / "result.json")
         for item in expectation.arms},
    )

    assert any("arm_root" in violation for violation in violations)


def test_complete_valid_summary_never_preserves_promotion_ready(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    state_path = expectation.block_root / "screen_summary.json"

    contract.write_complete_valid_summary(
        state_path, expectation.block_id, {"promotion_ready": True, "arms": {}}
    )

    summary = json.loads(state_path.read_text(encoding="utf-8"))
    assert summary["promotion_ready"] is False


@pytest.mark.parametrize("mutation", [
    "promotion_mode", "purpose", "deadline_cancellation", "created_utc",
    "declared_root", "arm_order",
])
def test_arm_result_echo_binds_complete_block_contract(
    tmp_path: Path, mutation: str,
) -> None:
    """A result valid for one block declaration cannot survive block mutation."""
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    result["block_contract_sha256"] = contract.canonical_block_contract_sha256(expectation)

    if mutation == "promotion_mode":
        object.__setattr__(expectation, "promotion_mode", True)
    elif mutation == "purpose":
        object.__setattr__(expectation, "purpose", "queue_stress")
    elif mutation == "deadline_cancellation":
        object.__setattr__(expectation, "allow_deadline_cancellation", True)
    elif mutation == "created_utc":
        object.__setattr__(expectation, "created_utc", "2026-08-16T11:58:00Z")
    elif mutation == "declared_root":
        object.__setattr__(expectation, "block_root", expectation.block_root / ".")
        object.__setattr__(expectation, "block_root", Path(str(expectation.block_root) + "-renamed"))
    else:
        object.__setattr__(expectation, "arms", tuple(reversed(expectation.arms)))

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")

    assert any("block_contract_sha256" in item for item in violations), violations


def test_block_contract_rejects_nested_arm_roots(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    first, second = expectation.arms
    nested = first.arm_root / "nested-candidate"
    second.arm_root.rmdir()
    nested.mkdir()
    object.__setattr__(second, "arm_root", nested)
    object.__setattr__(second, "result_root", nested)
    expectation.arm_roots[second.experimental_arm] = nested
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}
    paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}

    violations = contract.validate_block_results(expectation, results, paths)

    assert any("nested" in item or "ancestor" in item for item in violations), violations


@pytest.mark.parametrize("mutation", [
    "empty_arms", "missing_arm_root", "extra_arm_root", "missing_result",
    "extra_result", "missing_result_path", "extra_result_path",
])
def test_block_contract_requires_nonempty_exact_arm_result_and_root_sets(
    tmp_path: Path, mutation: str,
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}
    paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    if mutation == "empty_arms":
        object.__setattr__(expectation, "arms", ())
        expectation.arm_roots.clear()
        results.clear()
        paths.clear()
    elif mutation == "missing_arm_root":
        expectation.arm_roots.pop("candidate")
    elif mutation == "extra_arm_root":
        expectation.arm_roots["extra"] = expectation.block_root / "extra"
    elif mutation == "missing_result":
        results.pop("candidate")
    elif mutation == "extra_result":
        results["extra"] = results["candidate"]
    elif mutation == "missing_result_path":
        paths.pop("candidate")
    else:
        paths["extra"] = expectation.block_root / "extra.json"

    violations = contract.validate_block_results(expectation, results, paths)

    assert any("arm" in item or "result" in item for item in violations), violations


@pytest.mark.parametrize("evidence_key", ["nonce_path", "runtime_state_path", "request_log_path"])
def test_block_contract_rejects_cross_arm_hard_linked_session_evidence(
    tmp_path: Path, evidence_key: str,
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}
    paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    first, second = expectation.arms
    first_path = Path(results[first.experimental_arm]["identity"]["runtime"]["post_run"]
                      ["sessions"][0][evidence_key])
    second_path = Path(results[second.experimental_arm]["identity"]["runtime"]["post_run"]
                       ["sessions"][0][evidence_key])
    first_path.parent.mkdir(parents=True, exist_ok=True)
    second_path.parent.mkdir(parents=True, exist_ok=True)
    if not first_path.exists():
        first_path.write_text(
            results[first.experimental_arm]["identity"]["runtime"]["post_run"]
            ["sessions"][0].get("nonce", "evidence"), encoding="utf-8")
    if second_path.exists():
        second_path.unlink()
    second_path.hardlink_to(first_path)
    if evidence_key == "nonce_path":
        second_session = results[second.experimental_arm]["identity"]["runtime"]["post_run"][
            "sessions"
        ][0]
        second_session["nonce"] = first_path.read_text(encoding="utf-8")

    violations = contract.validate_block_results(expectation, results, paths)

    assert any("hard link" in item or "inode" in item or "artifact alias" in item
               for item in violations), violations


@pytest.mark.parametrize("mutation", [
    "stream", "tool_choice", "roles", "tool_description", "image_count",
    "unknown_payload_key", "message_content_kinds", "message_nested_schema",
    "stream_int_one", "thinking_int_one", "seed_float", "top_k_float",
    "request_timeout_int", "request_schema_float", "message_schema_float",
    "image_schema_float", "sequence_bool", "image_first_rehashed",
    "user_before_tool_rehashed", "tool_results_out_of_order_rehashed",
])
def test_result_contract_revalidates_every_recorded_request_exactly(
    tmp_path: Path, mutation: str,
) -> None:
    """A self-rehashed request log cannot legalize model-visible drift."""
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    log_path = Path(result["identity"]["requests"]["log_path"])
    record = json.loads(log_path.read_text(encoding="ascii"))
    payload = record["request"]["payload"]
    if mutation == "stream":
        payload["stream"] = False
    elif mutation == "stream_int_one":
        payload["stream"] = 1
    elif mutation == "thinking_int_one":
        payload["thinking"] = 1
    elif mutation == "seed_float":
        payload["seed"] = 38101.0
    elif mutation == "top_k_float":
        payload["top_k"] = 20.0
    elif mutation == "request_timeout_int":
        record["request"]["request_timeout_s"] = 900
    elif mutation == "request_schema_float":
        record["request"]["request_schema_version"] = 1.0
    elif mutation == "message_schema_float":
        payload["message_schema_version"] = 1.0
    elif mutation == "image_schema_float":
        record["request"]["image_schema_version"] = 1.0
    elif mutation == "sequence_bool":
        record["sequence"] = False
    elif mutation == "tool_choice":
        payload["tool_choice"] = "none"
    elif mutation == "roles":
        payload["message_roles"] = ["user"]
    elif mutation == "tool_description":
        payload["tool_schema_sha256"] = "f" * 64
    elif mutation == "image_count":
        record["request"]["images"] = []
    elif mutation == "message_content_kinds":
        payload["message_content_kinds"] = ["text", "text"]
    elif mutation == "message_nested_schema":
        payload["message_nested_schema"][1]["content"] = {"kind": "text"}
    elif mutation == "image_first_rehashed":
        parts = payload["message_nested_schema"][1]["content"]["parts"]
        parts.reverse()
        payload["message_content_kinds"][1] = "image_url+text"
        payload["message_nested_schema_sha256"] = hashlib.sha256(json.dumps(
            payload["message_nested_schema"], sort_keys=True, separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")).hexdigest()
    elif mutation in {"user_before_tool_rehashed", "tool_results_out_of_order_rehashed"}:
        call_count = 2 if mutation == "tool_results_out_of_order_rehashed" else 1
        calls = [{
            "keys": ["function", "id", "type"], "id": f"call_{index}",
            "type": "function", "function": {
                "keys": ["arguments", "name"], "name": "python", "arguments": "text",
            },
        } for index in range(call_count)]
        assistant = {
            "role": "assistant", "keys": ["content", "role", "tool_calls"],
            "content": {"kind": "none"}, "reasoning": {"kind": "absent"},
            "tool_calls": {"kind": "list", "count": len(calls), "items": calls},
        }

        def tool(call_ref: str) -> dict[str, object]:
            return {
                "role": "tool", "keys": ["content", "role", "tool_call_id"],
                "tool_call_id": call_ref, "function_name": "python",
                "content": {"kind": "text"},
            }

        if mutation == "user_before_tool_rehashed":
            added = [assistant, {
                "role": "user", "keys": ["content", "role"],
                "content": {"kind": "text"},
            }, tool("call_0")]
            added_kinds = ["none", "text", "text"]
        else:
            added = [assistant, tool("call_1"), tool("call_0")]
            added_kinds = ["none", "text", "text"]
        payload["message_nested_schema"].extend(added)
        payload["message_roles"].extend(item["role"] for item in added)
        payload["message_content_kinds"].extend(added_kinds)
        payload["message_nested_schema_sha256"] = hashlib.sha256(json.dumps(
            payload["message_nested_schema"], sort_keys=True, separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")).hexdigest()
    else:
        payload["unexpected_control"] = True
    raw = (json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ) + "\n").encode("ascii")
    log_path.write_bytes(raw)
    request_stat = log_path.stat()
    evidence = result["identity"]["requests"]
    evidence.update({
        "rolling_sha256": hashlib.sha256(raw).hexdigest(),
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "log_device": request_stat.st_dev,
        "log_inode": request_stat.st_ino,
        "log_size": request_stat.st_size,
        "log_mtime_ns": request_stat.st_mtime_ns,
        "log_ctime_ns": request_stat.st_ctime_ns,
        "log_nlink": request_stat.st_nlink,
    })

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")

    assert any("requests[0]" in item for item in violations), violations


@pytest.mark.parametrize(("target", "mutation"), [
    (None, None),
    ("record", "effort"),
    ("record", "cap_presence"),
    ("record", "thinking_source"),
    ("record", "reserve"),
    ("record", "sampling"),
    ("sample", "enable_thinking"),
    ("sample", "max_tokens_present"),
    ("sample", "max_tokens_value"),
])
def test_result_contract_consumes_schema_v2_request_controls_fail_closed(
    tmp_path: Path, target: str | None, mutation: str | None,
) -> None:
    """Schema v2 proves the derived request rather than trusting its log digest."""
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    arm.config.update({
        "request_schema_version": 2,
        "max_output_tokens": 8192,
        "request_payload_keys": [
            "chat_template_kwargs", "max_tokens", "messages", "model", "seed",
            "stream", "temperature", "tool_choice", "tools", "top_k", "top_p",
        ],
        "request_controls_v1": {
            "enabled": True,
            "reasoning_effort": "medium",
            "max_output_tokens": 8192,
            "token_trace": "disabled",
            "prompt_reply_reserve_tokens": 512,
        },
    })
    result = _result(contract, arm)
    result["contract_sha256"] = contract.canonical_contract_sha256(arm)
    result["block_contract_sha256"] = contract.canonical_block_contract_sha256(expectation)
    result["identity"]["config"] = {
        key: value for key, value in arm.config.items() if key != "policy"
    }

    def upgrade(payload: dict[str, object]) -> None:
        payload.update({
            "raw_keys": list(arm.config["request_payload_keys"]),
            "max_tokens": 8192,
            "reasoning_effort": "medium",
            "max_tokens_present": True,
            "enable_thinking": True,
            "enable_thinking_source": "preserved_base_request",
            "prompt_reply_reserve_tokens": 512,
            "omitted_sampling_controls": [
                "min_p", "presence_penalty", "repetition_penalty",
            ],
        })

    sample = result["identity"]["request_sample"]
    sample["request_schema_version"] = 2
    upgrade(sample["payload"])
    log_path = Path(result["identity"]["requests"]["log_path"])
    record = json.loads(log_path.read_text(encoding="ascii"))
    record["request"]["request_schema_version"] = 2
    upgrade(record["request"]["payload"])
    if target == "record" and mutation == "effort":
        record["request"]["payload"]["reasoning_effort"] = "high"
    elif target == "record" and mutation == "cap_presence":
        record["request"]["payload"]["max_tokens_present"] = False
    elif target == "record" and mutation == "thinking_source":
        record["request"]["payload"]["enable_thinking_source"] = "injected"
    elif target == "record" and mutation == "reserve":
        record["request"]["payload"]["prompt_reply_reserve_tokens"] = 256
    elif target == "record" and mutation == "sampling":
        record["request"]["payload"]["omitted_sampling_controls"] = []
    elif target == "sample" and mutation == "enable_thinking":
        sample["payload"]["enable_thinking"] = False
    elif target == "sample" and mutation == "max_tokens_present":
        sample["payload"]["max_tokens_present"] = False
    elif target == "sample" and mutation == "max_tokens_value":
        sample["payload"]["max_tokens"] = 4096
    raw = (json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("ascii")
    log_path.write_bytes(raw)
    stat = log_path.stat()
    result["identity"]["requests"].update({
        "rolling_sha256": hashlib.sha256(raw).hexdigest(),
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "log_device": stat.st_dev, "log_inode": stat.st_ino, "log_size": stat.st_size,
        "log_mtime_ns": stat.st_mtime_ns, "log_ctime_ns": stat.st_ctime_ns,
        "log_nlink": stat.st_nlink,
    })

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")

    if target is None:
        assert violations == [
            "INELIGIBLE: control: mandatory remote identity is unknown",
        ]
    elif target == "record":
        assert any("requests[0].payload" in item for item in violations), violations
        assert not any("request_sample.payload" in item for item in violations), violations
    else:
        assert any("request_sample.payload" in item for item in violations), violations
        assert not any("requests[0].payload" in item for item in violations), violations


@pytest.mark.parametrize("mutation", [
    "seed_nan", "seed_infinity", "seed_negative_infinity", "raw_keys_integer",
    "request_timeout_nan", "image_width_infinity", "request_timeout_list",
    "message_roles_nested", "message_content_kinds_integer",
    "message_nested_schema_mapping", "transport_headers_integer",
    "nested_role_list", "assistant_keys_mixed", "images_mapping",
    "tool_names_mapping", "header_names_mapping",
])
def test_validate_arm_result_is_total_for_malformed_request_log_evidence(
    tmp_path: Path, mutation: str,
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    log_path = Path(result["identity"]["requests"]["log_path"])
    record = json.loads(log_path.read_text(encoding="ascii"))
    request = record["request"]
    payload = request["payload"]
    if mutation == "seed_nan":
        payload["seed"] = float("nan")
    elif mutation == "seed_infinity":
        payload["seed"] = float("inf")
    elif mutation == "seed_negative_infinity":
        payload["seed"] = float("-inf")
    elif mutation == "request_timeout_nan":
        request["request_timeout_s"] = float("nan")
    elif mutation == "image_width_infinity":
        request["images"][0]["width"] = float("inf")
    elif mutation == "request_timeout_list":
        request["request_timeout_s"] = [900.0]
    elif mutation == "raw_keys_integer":
        payload["raw_keys"] = 7
    elif mutation == "message_roles_nested":
        payload["message_roles"] = ["system", "user", ["assistant"]]
    elif mutation == "message_content_kinds_integer":
        payload["message_content_kinds"] = 7
    elif mutation == "message_nested_schema_mapping":
        payload["message_nested_schema"] = {"schema": "invalid"}
        payload["message_nested_schema_sha256"] = hashlib.sha256(json.dumps(
            payload["message_nested_schema"], sort_keys=True, separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")).hexdigest()
    elif mutation == "transport_headers_integer":
        request["transport_header_names"] = 7
    elif mutation == "nested_role_list":
        payload["message_nested_schema"][0]["role"] = ["system"]
        payload["message_roles"][0] = ["system"]
    elif mutation == "assistant_keys_mixed":
        payload["message_nested_schema"].append({
            "role": "assistant", "keys": [1, "role"],
            "content": {"kind": "text"}, "reasoning": {"kind": "absent"},
            "tool_calls": {"kind": "absent"},
        })
        payload["message_roles"].append("assistant")
        payload["message_content_kinds"].append("text")
    elif mutation == "images_mapping":
        request["images"] = {"width": 12, "height": 8, "png_bytes": 71}
    elif mutation == "tool_names_mapping":
        payload["tool_names"] = {"python": True}
    else:
        request["header_names"] = {"Content-Type": True}
    if mutation in {"nested_role_list", "assistant_keys_mixed"}:
        payload["message_nested_schema_sha256"] = hashlib.sha256(json.dumps(
            payload["message_nested_schema"], sort_keys=True, separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")).hexdigest()
    raw = (json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ) + "\n").encode("ascii")
    log_path.write_bytes(raw)
    request_stat = log_path.stat()
    evidence = result["identity"]["requests"]
    evidence.update({
        "rolling_sha256": hashlib.sha256(raw).hexdigest(),
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "log_device": request_stat.st_dev,
        "log_inode": request_stat.st_ino,
        "log_size": request_stat.st_size,
        "log_mtime_ns": request_stat.st_mtime_ns,
        "log_ctime_ns": request_stat.st_ctime_ns,
        "log_nlink": request_stat.st_nlink,
    })

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")

    assert any("requests[0]" in item for item in violations), violations


def test_validate_arm_result_is_total_for_request_sample_status_container(
    tmp_path: Path,
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    result["identity"]["request_sample"]["tokens"]["visual_status"] = ["reported"]

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")

    assert any("request_sample.tokens.visual_status" in item for item in violations)


@pytest.mark.parametrize("mutation", ["clone_id_list", "source_id_list", "state_list"])
def test_validate_arm_result_is_total_for_unhashable_row_fields(
    tmp_path: Path, mutation: str,
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    field = mutation.removesuffix("_list")
    result["rows"][0][field] = [result["rows"][0][field]]

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")

    assert any(f"rows[0].{field}" in item or "rows do not exactly match" in item
               for item in violations), violations


@pytest.mark.parametrize("role", ["transcript_path", "viewer_path"])
def test_block_contract_rejects_same_arm_reused_file_evidence(
    tmp_path: Path, role: str,
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}
    paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    first = expectation.arms[0]
    sessions = results[first.experimental_arm]["identity"]["runtime"]["post_run"]["sessions"]
    sessions[1][role] = sessions[0][role]

    violations = contract.validate_block_results(expectation, results, paths)

    assert any("artifact" in item and ("alias" in item or "inode" in item)
               for item in violations), violations


def test_consumable_summary_fails_closed_without_revalidation_context(tmp_path: Path) -> None:
    contract = load_contract_module()
    state_path = tmp_path / "summary.json"
    state_path.write_text(json.dumps({
        "block_id": "block-20260816", "status": "complete_valid",
    }), encoding="utf-8")

    assert contract.is_consumable_summary(state_path, "block-20260816") is False


def _consumable_fixture(contract, tmp_path: Path, monkeypatch, *, with_replays: bool = False):
    expectation = _expectations(contract, tmp_path)
    object.__setattr__(expectation, "purpose", "queue_stress")
    for arm in expectation.arms:
        object.__setattr__(arm, "endpoint_policy", "shared_allowed")
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}
    paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    digest = contract.canonical_block_contract_sha256(expectation)
    for arm in expectation.arms:
        results[arm.experimental_arm]["block_contract_sha256"] = digest
        _write(paths[arm.experimental_arm], results[arm.experimental_arm])
    manifest_path = expectation.block_root / "screen_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": 2,
        "block_contract_schema_version": 1,
        "block_contract_sha256": digest,
        "contract": contract.expectation_to_dict(expectation),
    }), encoding="utf-8")
    monkeypatch.setattr(contract, "_validate_effective_identity", lambda arm, identity: [])
    assert contract.validate_block_results(expectation, results, paths) == []
    replay_paths = None
    if with_replays:
        replay_paths = {}
        for arm in expectation.arms:
            replay_path = arm.arm_root / "replay-sidecar.json"
            replay_path.write_text(json.dumps({"arm": arm.experimental_arm}), encoding="utf-8")
            replay_paths[arm.experimental_arm] = replay_path
    provenance = contract.build_summary_provenance(
        expectation, manifest_path=manifest_path, result_paths=paths,
        replay_paths=replay_paths, results=results,
    )
    state_path = expectation.block_root / "screen_summary.json"
    contract.write_complete_valid_summary(
        state_path, expectation.block_id, {
            "provenance": provenance,
            "block_contract_sha256": digest,
            "screen_type": "seven-game-subset-not-certification",
            "arms": {
                name: {
                    "mean_score": 12.5, "completed_levels": 2,
                    "nonzero_games": 2, "games_l1": 2, "games_l2": 0,
                    "actions_total": 6, "generated_tokens": 0, "llm_turns": 0,
                }
                for name in ("candidate", "control")
            },
            "per_game": {
                name: {
                    "full/ar25.json": {"score": 12.5, "levels": 1},
                    "full/cd82.json": {"score": 12.5, "levels": 1},
                } for name in ("candidate", "control")
            },
            "paired_vs_control": {
                "candidate": {
                    "n_games": 2, "mean_score_delta": 0.0,
                    "completed_levels_delta": 0, "games_better_score": 0,
                    "games_worse_score": 0,
                },
            },
            "replay_status": "not_run",
            "remaining_global_gates": [
                "one-use finalist evaluation", "protected holdout decision",
                "GPU saturation and runtime attestation",
                "competition submission evidence",
            ],
            "replay_sidecar_sha256": {
                name: identity["sha256"]
                for name, identity in provenance["replay_sidecars"].items()
            },
        })
    assert contract.is_consumable_summary(
        state_path, expectation.block_id,
        manifest_path=manifest_path, result_paths=paths, replay_paths=replay_paths,
    ) is True
    return expectation, state_path, manifest_path, paths, results, replay_paths


@pytest.mark.parametrize("mutation", [
    "score", "per_game_score", "missing_arm_metric", "paired_delta", "screen_type",
    "replay_status", "remaining_gates", "extra_field",
])
def test_consumable_summary_recomputes_all_derived_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    contract = load_contract_module()
    expectation, state_path, manifest_path, paths, _, _ = _consumable_fixture(
        contract, tmp_path, monkeypatch)
    summary = json.loads(state_path.read_text(encoding="utf-8"))
    if mutation == "score":
        summary["arms"]["control"]["mean_score"] = 999999
    elif mutation == "per_game_score":
        summary["per_game"]["control"]["full/ar25.json"]["score"] = 999999
    elif mutation == "missing_arm_metric":
        del summary["arms"]["candidate"]["actions_total"]
    elif mutation == "paired_delta":
        summary["paired_vs_control"]["candidate"]["mean_score_delta"] = 999999
    elif mutation == "screen_type":
        summary["screen_type"] = "certified"
    elif mutation == "replay_status":
        summary["replay_status"] = "complete"
    elif mutation == "remaining_gates":
        summary["remaining_global_gates"] = []
    else:
        summary["unregistered_derived_field"] = True
    state_path.write_text(json.dumps(summary), encoding="utf-8")

    assert contract.is_consumable_summary(
        state_path, expectation.block_id,
        manifest_path=manifest_path, result_paths=paths,
    ) is False


@pytest.mark.parametrize("mutation", [
    "delete_result", "mutate_result", "replace_result", "symlink_result",
    "hardlink_result", "mutate_manifest", "later_block_quarantine",
    "later_arm_quarantine", "mutate_request_log", "delete_nonce",
])
def test_consumable_summary_reopens_and_revalidates_complete_evidence_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    contract = load_contract_module()
    expectation, state_path, manifest_path, paths, results, _ = _consumable_fixture(
        contract, tmp_path, monkeypatch)
    first = expectation.arms[0]
    result_path = paths[first.experimental_arm]
    original = result_path.read_bytes()
    if mutation == "delete_result":
        result_path.unlink()
    elif mutation == "mutate_result":
        result_path.write_bytes(original + b" ")
    elif mutation == "replace_result":
        replacement = result_path.with_suffix(".replacement")
        replacement.write_bytes(original)
        replacement.replace(result_path)
    elif mutation == "symlink_result":
        target = result_path.with_suffix(".target")
        target.write_bytes(original)
        result_path.unlink()
        result_path.symlink_to(target)
    elif mutation == "hardlink_result":
        target = result_path.with_suffix(".target")
        target.write_bytes(original)
        result_path.unlink()
        result_path.hardlink_to(target)
    elif mutation == "mutate_manifest":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["contract"]["purpose"] = "quality"
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    elif mutation == "later_block_quarantine":
        expectation.block_root.joinpath("INVALID.md").write_text("later", encoding="utf-8")
    elif mutation == "later_arm_quarantine":
        first.arm_root.joinpath("INVALID.md").write_text("later", encoding="utf-8")
    elif mutation == "mutate_request_log":
        request_path = Path(results[first.experimental_arm]["identity"]["requests"]["log_path"])
        request_path.write_text(request_path.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    else:
        nonce_path = Path(results[first.experimental_arm]["identity"]["runtime"]["post_run"]
                          ["sessions"][0]["nonce_path"])
        nonce_path.unlink()

    assert contract.is_consumable_summary(
        state_path, expectation.block_id,
        manifest_path=manifest_path, result_paths=paths,
    ) is False


@pytest.mark.parametrize("mutation", ["delete", "mutate", "replace", "symlink"])
def test_consumable_summary_revalidates_replay_sidecar_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    contract = load_contract_module()
    expectation, state_path, manifest_path, paths, _, replay_paths = _consumable_fixture(
        contract, tmp_path, monkeypatch, with_replays=True)
    assert replay_paths is not None
    replay_path = replay_paths[expectation.arms[0].experimental_arm]
    original = replay_path.read_bytes()
    if mutation == "delete":
        replay_path.unlink()
    elif mutation == "mutate":
        replay_path.write_bytes(original + b" ")
    elif mutation == "replace":
        replacement = replay_path.with_suffix(".replacement")
        replacement.write_bytes(original)
        replacement.replace(replay_path)
    else:
        target = replay_path.with_suffix(".target")
        target.write_bytes(original)
        replay_path.unlink()
        replay_path.symlink_to(target)

    assert contract.is_consumable_summary(
        state_path, expectation.block_id, manifest_path=manifest_path,
        result_paths=paths, replay_paths=replay_paths,
    ) is False


def test_consumable_summary_rejects_external_hardlink_to_live_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = load_contract_module()
    expectation, state_path, manifest_path, paths, _, replay_paths = _consumable_fixture(
        contract, tmp_path, monkeypatch, with_replays=True)
    assert replay_paths is not None
    replay_path = replay_paths[expectation.arms[0].experimental_arm]
    replay_path.with_suffix(".external-link").hardlink_to(replay_path)

    assert contract.is_consumable_summary(
        state_path, expectation.block_id, manifest_path=manifest_path,
        result_paths=paths, replay_paths=replay_paths,
    ) is False


def test_summary_provenance_rejects_replay_with_symlinked_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    object.__setattr__(expectation, "purpose", "queue_stress")
    for arm in expectation.arms:
        object.__setattr__(arm, "endpoint_policy", "shared_allowed")
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}
    paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    digest = contract.canonical_block_contract_sha256(expectation)
    for arm in expectation.arms:
        results[arm.experimental_arm]["block_contract_sha256"] = digest
        _write(paths[arm.experimental_arm], results[arm.experimental_arm])
    manifest_path = expectation.block_root / "screen_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": 2, "block_contract_schema_version": 1,
        "block_contract_sha256": digest,
        "contract": contract.expectation_to_dict(expectation),
    }), encoding="utf-8")
    monkeypatch.setattr(contract, "_validate_effective_identity", lambda arm, identity: [])
    replay_paths = {}
    for arm in expectation.arms:
        real_parent = tmp_path / f"real-{arm.experimental_arm}"
        real_parent.mkdir()
        replay = real_parent / "replay.json"
        replay.write_text("{}", encoding="utf-8")
        alias_parent = arm.arm_root / "replay-parent"
        alias_parent.symlink_to(real_parent, target_is_directory=True)
        replay_paths[arm.experimental_arm] = alias_parent / "replay.json"

    with pytest.raises((OSError, ValueError), match="symlink"):
        contract.build_summary_provenance(
            expectation, manifest_path=manifest_path, result_paths=paths,
            replay_paths=replay_paths, results=results,
        )


def test_stable_file_identity_rejects_same_size_in_place_mutation_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = load_contract_module()
    path = tmp_path / "evidence.bin"
    path.write_bytes(b"A" * 64)
    real_read = contract.os.read
    mutated = False

    def mutating_read(descriptor: int, count: int) -> bytes:
        nonlocal mutated
        chunk = real_read(descriptor, count)
        if chunk and not mutated:
            mutated = True
            path.write_bytes(b"B" * 64)
        return chunk

    monkeypatch.setattr(contract.os, "read", mutating_read)

    with pytest.raises(OSError, match="changed during read"):
        contract._stable_file_identity(path)


def test_consumable_summary_reopens_authoritative_replay_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = load_contract_module()
    expectation, _, manifest_path, paths, results, replay_paths = _consumable_fixture(
        contract, tmp_path, monkeypatch, with_replays=True)
    assert replay_paths is not None
    dependencies = {}
    for role in (
        "benchmark:control", "environment:source", "environment:metadata",
        "replay_code", "toolkit_scorecard", "arcengine:__init__.py",
    ):
        path = expectation.block_root / "dependencies" / role.replace(":", "-")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(role, encoding="utf-8")
        dependencies[role] = path
    provenance = contract.build_summary_provenance(
        expectation, manifest_path=manifest_path, result_paths=paths,
        replay_paths=replay_paths, dependency_paths=dependencies, results=results,
    )
    state_path = expectation.block_root / "dependency-summary.json"
    contract.write_complete_valid_summary(
        state_path, expectation.block_id, {
            "provenance": provenance,
            "block_contract_sha256": contract.canonical_block_contract_sha256(expectation),
            "screen_type": "seven-game-subset-not-certification",
            "arms": {
                name: {
                    "mean_score": 12.5, "completed_levels": 2,
                    "nonzero_games": 2, "games_l1": 2, "games_l2": 0,
                    "actions_total": 6, "generated_tokens": 0, "llm_turns": 0,
                } for name in ("candidate", "control")
            },
            "per_game": {
                name: {
                    "full/ar25.json": {"score": 12.5, "levels": 1},
                    "full/cd82.json": {"score": 12.5, "levels": 1},
                } for name in ("candidate", "control")
            },
            "paired_vs_control": {"candidate": {
                "n_games": 2, "mean_score_delta": 0.0,
                "completed_levels_delta": 0, "games_better_score": 0,
                "games_worse_score": 0,
            }},
            "replay_status": "not_run",
            "remaining_global_gates": [
                "one-use finalist evaluation", "protected holdout decision",
                "GPU saturation and runtime attestation",
                "competition submission evidence",
            ],
            "replay_sidecar_sha256": {
                name: value["sha256"]
                for name, value in provenance["replay_sidecars"].items()
            },
        },
    )
    dependencies["benchmark:control"].write_text("changed benchmark", encoding="utf-8")

    assert contract.is_consumable_summary(
        state_path, expectation.block_id, manifest_path=manifest_path,
        result_paths=paths, replay_paths=replay_paths,
        dependency_paths=dependencies,
    ) is False


def test_promotion_consumer_rejects_caller_selected_fake_replay_authorities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller-selected file map cannot become a promotion trust anchor."""
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    object.__setattr__(expectation, "promotion_mode", True)
    candidate = expectation.arms[1]
    object.__setattr__(candidate, "run_start_utc", "2026-08-16T13:01:00Z")
    object.__setattr__(candidate, "run_end_utc", "2026-08-16T14:00:00Z")
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}
    results[candidate.experimental_arm]["started_utc"] = "2026-08-16T13:01:01Z"
    results[candidate.experimental_arm]["ended_utc"] = "2026-08-16T13:01:03Z"
    results[candidate.experimental_arm]["started_monotonic_s"] = 200.0
    results[candidate.experimental_arm]["ended_monotonic_s"] = 202.0
    paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    digest = contract.canonical_block_contract_sha256(expectation)
    for arm in expectation.arms:
        results[arm.experimental_arm]["block_contract_sha256"] = digest
        _write(paths[arm.experimental_arm], results[arm.experimental_arm])
    manifest_path = expectation.block_root / "screen_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": 2, "block_contract_schema_version": 1,
        "block_contract_sha256": digest,
        "contract": contract.expectation_to_dict(expectation),
    }), encoding="utf-8")
    monkeypatch.setattr(contract, "_validate_effective_identity", lambda arm, identity: [])
    replay_paths = {}
    for arm in expectation.arms:
        replay = arm.arm_root / "replay.json"
        replay.write_text(json.dumps({"arm": arm.experimental_arm}), encoding="utf-8")
        replay_paths[arm.experimental_arm] = replay
    fake = expectation.block_root / "fake-authority.txt"
    fake.write_text("caller selected", encoding="utf-8")
    dependency_paths = {"fake": fake}
    with pytest.raises(ValueError, match="trusted factory|test authority"):
        contract.ReplayAuthority(
            environments_dir=tmp_path,
            environment_manifest_sha256="e" * 64,
            toolkit_revision="revision",
            replay_code_path=fake,
            arcengine_version="test",
        )
    with pytest.raises(ValueError, match="cannot be caller supplied"):
        contract.build_summary_provenance(
            expectation, manifest_path=manifest_path, result_paths=paths,
            replay_paths=replay_paths, dependency_paths=dependency_paths,
            replay_authority=contract.ReplayAuthority(
                environments_dir=tmp_path,
                environment_manifest_sha256="e" * 64,
                toolkit_revision="revision",
                replay_code_path=fake,
                arcengine_version="test",
                test_authority=contract.TEST_ONLY_REPLAY_AUTHORITY,
            ),
            results=results,
        )


def test_promotion_consumer_rederives_and_semantically_revalidates_replay_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Promotion consumption requires trusted fresh replay facts, not hashes alone."""
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    object.__setattr__(expectation, "promotion_mode", True)
    candidate = expectation.arms[1]
    object.__setattr__(candidate, "run_start_utc", "2026-08-16T13:01:00Z")
    object.__setattr__(candidate, "run_end_utc", "2026-08-16T14:00:00Z")
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}
    results[candidate.experimental_arm].update({
        "started_utc": "2026-08-16T13:01:01Z",
        "ended_utc": "2026-08-16T13:01:03Z",
        "started_monotonic_s": 200.0,
        "ended_monotonic_s": 202.0,
    })
    paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    digest = contract.canonical_block_contract_sha256(expectation)
    for arm in expectation.arms:
        results[arm.experimental_arm]["block_contract_sha256"] = digest
        _write(paths[arm.experimental_arm], results[arm.experimental_arm])
    manifest_path = expectation.block_root / "screen_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": 2, "block_contract_schema_version": 1,
        "block_contract_sha256": digest,
        "contract": contract.expectation_to_dict(expectation),
    }), encoding="utf-8")
    monkeypatch.setattr(contract, "_validate_effective_identity", lambda arm, identity: [])
    replay_paths = {}
    for arm in expectation.arms:
        replay = arm.arm_root / "replay.json"
        replay.write_text(json.dumps({"arm": arm.experimental_arm}), encoding="utf-8")
        replay_paths[arm.experimental_arm] = replay

    dependency_root = expectation.block_root / "authorities"
    dependency_root.mkdir()
    source_ids = sorted({source for arm in expectation.arms for _, source in arm.clone_map})
    static_roles = [
        *(f"environment:{source}:source" for source in source_ids),
        *(f"environment:{source}:metadata" for source in source_ids),
        "toolkit_scorecard", "replay_code", "replay_attestor", "arcengine:__init__.py",
    ]
    static_dependencies = {}
    for index, role in enumerate(static_roles):
        path = dependency_root / f"dependency-{index}.py"
        path.write_text(role, encoding="utf-8")
        static_dependencies[role] = path

    def dependency_resolver(**kwargs: object) -> dict[str, Path]:
        benchmarks = dict(kwargs["benchmark_paths"])
        for path in benchmarks.values():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            if not Path(path).exists():
                Path(path).write_text('{"game_runs": []}', encoding="utf-8")
        return {
            **static_dependencies,
            **{f"benchmark:{name}": Path(path) for name, path in benchmarks.items()},
        }

    def clean_validator(**kwargs: object):
        result_path = Path(kwargs["result_path"])
        replay_path = Path(kwargs["replay_path"])
        return type("Validation", (), {
            "violations": (),
            "result_payload": json.loads(result_path.read_text(encoding="utf-8")),
            "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
            "sidecar_sha256": hashlib.sha256(replay_path.read_bytes()).hexdigest(),
        })()

    authority_kwargs = {
        "environments_dir": dependency_root,
        "environment_manifest_sha256": "e" * 64,
        "toolkit_revision": "revision",
        "replay_code_path": static_dependencies["replay_code"],
        "arcengine_version": "test",
        "dependency_resolver": dependency_resolver,
        "test_authority": contract.TEST_ONLY_REPLAY_AUTHORITY,
    }
    authority = contract.ReplayAuthority(
        **authority_kwargs, replay_validator=clean_validator,
    )
    provenance = contract.build_summary_provenance(
        expectation, manifest_path=manifest_path, result_paths=paths,
        replay_paths=replay_paths, replay_authority=authority, results=results,
    )
    replay_digests = {
        name: identity["sha256"] for name, identity in provenance["replay_sidecars"].items()
    }
    summary = contract.complete_summary_projection(expectation, results, replay_digests)
    summary["provenance"] = provenance
    state_path = expectation.block_root / "promotion-summary.json"
    contract.write_complete_valid_summary(state_path, expectation.block_id, summary)

    assert contract.is_consumable_summary(
        state_path, expectation.block_id, manifest_path=manifest_path,
        result_paths=paths, replay_paths=replay_paths,
    ) is False
    bad_authority = contract.ReplayAuthority(
        **authority_kwargs,
        replay_validator=lambda **kwargs: type("Validation", (), {
            "violations": ("fresh facts differ",), "result_payload": None,
            "result_sha256": None, "sidecar_sha256": None,
        })(),
    )
    assert contract.is_consumable_summary(
        state_path, expectation.block_id, manifest_path=manifest_path,
        result_paths=paths, replay_paths=replay_paths,
        replay_authority=bad_authority,
    ) is False
    assert contract.is_consumable_summary(
        state_path, expectation.block_id, manifest_path=manifest_path,
        result_paths=paths, replay_paths=replay_paths,
        replay_authority=authority,
    ) is True


def test_core_contract_rejects_queue_stress_promotion_before_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct lifecycle calls cannot bypass the registered promotion purpose."""
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    object.__setattr__(expectation, "purpose", "queue_stress")
    object.__setattr__(expectation, "promotion_mode", True)
    for arm in expectation.arms:
        object.__setattr__(arm, "endpoint_policy", "shared_allowed")
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}
    paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    digest = contract.canonical_block_contract_sha256(expectation)
    for arm in expectation.arms:
        results[arm.experimental_arm]["block_contract_sha256"] = digest
        _write(paths[arm.experimental_arm], results[arm.experimental_arm])
    monkeypatch.setattr(contract, "_validate_effective_identity", lambda arm, identity: [])

    violations = contract.validate_block_results(expectation, results, paths)

    assert any("promotion" in item and "quality" in item for item in violations), violations
    with pytest.raises(ValueError, match="promotion.*quality"):
        contract.complete_summary_projection(
            expectation, results, {name: "a" * 64 for name in paths},
        )


@pytest.mark.parametrize("section", ["serving", "request_sample"])
def test_arm_contract_binds_sanitized_endpoints_to_manifest(
    tmp_path: Path, section: str
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    result["identity"][section]["endpoint"]["authority_sha256"] = "0" * 64

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")

    assert any(f"{section}.endpoint" in item for item in violations), violations


@pytest.mark.parametrize("url", [
    "https://user:secret@example.test/v1",
    "https://example.test/v1?token=secret",
    "https://example.test/v1#secret",
])
def test_endpoint_fingerprint_rejects_secret_bearing_urls(url: str) -> None:
    contract = load_contract_module()

    with pytest.raises(ValueError):
        contract.canonical_endpoint_fingerprint(url)


def test_endpoint_fingerprint_collapses_host_default_port_and_path_aliases() -> None:
    contract = load_contract_module()

    assert contract.canonical_endpoint_fingerprint(
        "HTTPS://EXAMPLE.TEST:443/v1//") == contract.canonical_endpoint_fingerprint(
        "https://example.test/v1")


def test_quality_block_rejects_canonical_shared_endpoint_alias(tmp_path: Path) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    first, second = expectation.arms
    object.__setattr__(second, "endpoint", "HTTPS://CONTROL.EXAMPLE:443/v1/")
    object.__setattr__(second, "endpoint_fingerprint", dict(first.endpoint_fingerprint))
    paths = {arm.experimental_arm: arm.result_root / "result.json" for arm in expectation.arms}
    results = {arm.experimental_arm: _result(contract, arm) for arm in expectation.arms}

    violations = contract.validate_block_results(expectation, results, paths)

    assert any("shared endpoint" in item for item in violations), violations


@pytest.mark.parametrize("mutation", ["reorder", "omit", "add"])
def test_arm_contract_requires_exact_ordered_full_environment_ids(
    tmp_path: Path, mutation: str
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    ids = result["identity"]["environment"]["full_game_ids"]
    if mutation == "reorder":
        ids.reverse()
    elif mutation == "omit":
        ids.pop()
    else:
        ids.append("full/extra.json")

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")

    assert any("full_game_ids" in item for item in violations), violations


def test_arm_contract_rejects_extra_identity_evidence_and_marks_unknown_remote_ineligible(
    tmp_path: Path
) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")
    assert any(item.startswith(contract.INELIGIBLE_PREFIX) for item in violations), violations

    result["identity"]["serving"]["observed"]["unsafe"] = "secret prompt"
    result["identity"]["request_sample"]["payload"]["prompt"] = "secret prompt"
    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")

    assert any("serving.observed schema" in item for item in violations), violations
    assert any("request_sample.payload schema" in item for item in violations), violations


@pytest.mark.parametrize("name", [
    "retry_policy", "cancellation_policy", "scorecard_cleanup_mode",
])
def test_arm_contract_rejects_observed_policy_drift(tmp_path: Path, name: str) -> None:
    contract = load_contract_module()
    expectation = _expectations(contract, tmp_path)
    arm = expectation.arms[0]
    result = _result(contract, arm)
    result["identity"]["policy"]["observed"][name] = "drifted"

    violations = contract.validate_arm_result(
        expectation, arm, result, arm.result_root / "result.json")

    assert any(f"policy.observed.{name}" in item for item in violations), violations


def _b4_real_sealed_candidate(
    artifact_root: Path,
) -> tuple[list[Path], dict[str, object]]:
    """Create a canonical B3 graph through the committed live runtime."""
    from offkaggle.stage1_adoption import CandidateAdoptionEvaluator
    from submission._qwen38_stage1 import test_stage1_patch as fixtures

    stage1 = fixtures._module()
    holder = fixtures._transaction_modules("action_error")
    tool_agent = holder["tool_agent"]
    update = fixtures._empty_update()
    update["planned_action_prefix"] = [{"action": "UP"}]
    update["predicted_effect"] = "avatar moves"
    holder["chat_message"] = {
        "tool_calls": [{
            "id": "decision",
            "type": "function",
            "function": {
                "name": "python",
                "arguments": json.dumps({"code": "pass", "state_update": update}),
            },
        }]
    }

    class Session:
        def __init__(self, state_path: Path, game_id: str) -> None:
            self.state_path = state_path
            self.grid = [[0]]
            self.game = SimpleNamespace(
                game_id=game_id,
                current_state=SimpleNamespace(levels_completed=0),
            )
            self.analyzer = tool_agent.ToolAgent()
            self.analyzer._action_handler = self._handle_action

        def current_frame(self):
            return SimpleNamespace(grid=self.grid, level=1)

        def play(self):
            self.analyzer.analyze(self.state_path, 0)

        def _handle_action(self, actions):
            action = SimpleNamespace(id=SimpleNamespace(name="ACTION1"), data={})
            payload = self._execute_action(action, batch_index=1, batch_size=1)
            return {
                "action_result": payload,
                "state": {"current_frame": self.grid, "history": [],
                          "valid_actions": ["UP"]},
            }

        def _execute_action(self, action, **kwargs):
            self.grid = [[1]]
            return {
                "executed": True, "action_name": "ACTION1", "action_data": {},
                "level": 1, "score": 0, "reward": 0.0,
                "valid_actions": ["UP"], "done": False, "game_over": False,
                "level_completed": False, "run_complete": False,
                "batch_index": kwargs["batch_index"],
                "batch_size": kwargs["batch_size"],
            }

        def _execute_auto_reset(self):
            return None

        def step_env(self, arguments):
            return {}

    holder["solver"]._HarnessGameSession = Session
    stage1.install(
        enabled=True,
        tool_agent_module=tool_agent,
        solver_module=holder["solver"],
        sandbox_module=holder["sandbox"],
        artifact_root=artifact_root,
    )
    sessions = [
        Session(artifact_root.parent / f"candidate-{index}.json", f"candidate-{index}")
        for index in range(2)
    ]
    for session in sessions:
        session.play()
    roots = [session._stage1_artifact_dir for session in sessions]
    projection = Session._qwen38_stage1_context_holder.project_sealed_sessions(
        CandidateAdoptionEvaluator()
    )
    assert projection["sessions"][0]["game_id"] == "candidate-0"
    assert {
        item["session_seal_sha256"] for item in projection["sessions"]
    } == {
        hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
        for root in roots
    }
    return roots, projection


def _b4_signed_bundle(
    contract,
    tmp_path: Path,
    *,
    result_mutator=None,
    payload_mutator=None,
    graph_mutator=None,
):
    from offkaggle.qwen38_attestation import generate_arm_signer, read_one_shot_signer

    block = _expectations(contract, tmp_path)
    arm = block.arms[1]
    roots, projection = _b4_real_sealed_candidate(arm.arm_root / "stage1")
    if graph_mutator is not None:
        graph_mutator(roots, projection)
    authority = generate_arm_signer()
    public = authority.public_contract()
    seed = authority.raw_seed_once()
    os_module = __import__("os")
    read_fd, write_fd = os_module.pipe()
    os_module.write(write_fd, bytes(seed))
    seed[:] = b"\0" * len(seed)
    os_module.close(write_fd)
    signer = read_one_shot_signer(read_fd, public)

    object.__setattr__(arm, "runner_arm", "stage1")
    config = copy.deepcopy(dict(arm.config))
    config.update({
        "stage1_enabled": True,
        "stage1_schema_version": 1,
        "stage1_source_sha256": hashlib.sha256(
            Path("submission/_qwen38_stage1/stage1_patch.py").read_bytes()
        ).hexdigest(),
        "stage1_adoption_v1": {"attestation_public_contract": public},
    })
    object.__setattr__(arm, "config", config)
    hashes = dict(arm.mandatory_hashes)
    hashes["stage1_adoption"] = hashlib.sha256(
        Path("offkaggle/stage1_adoption.py").read_bytes()
    ).hexdigest()
    hashes["stage1_typed_state"] = hashlib.sha256(
        Path("submission/_qwen38_stage1/typed_state.py").read_bytes()
    ).hexdigest()
    object.__setattr__(arm, "mandatory_hashes", hashes)

    result = _result(contract, arm)
    result["runner_arm"] = "stage1"
    result["contract_sha256"] = contract.canonical_contract_sha256(arm)
    result["block_contract_sha256"] = contract.canonical_block_contract_sha256(block)
    result["identity"]["config"] = {
        key: value for key, value in config.items() if key != "policy"
    }
    for index, (session, root) in enumerate(zip(
        result["identity"]["runtime"]["post_run"]["sessions"], roots,
    )):
        session.update({
            "clone_id": f"candidate-{index}",
            "stage1_artifact_root": str(root),
        })
    if result_mutator is not None:
        result_mutator(result, roots)
    unsigned = json.loads(json.dumps(
        result, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ))
    payload = {
        "schema_version": 1,
        "domain": "arcagi3.qwen38.arm-projection.v1",
        "block_id": block.block_id,
        "block_contract_sha256": contract.canonical_block_contract_sha256(block),
        "run_id": arm.run_id,
        "experimental_arm": arm.experimental_arm,
        "runner_arm": "stage1",
        "arm_contract_sha256": contract.canonical_contract_sha256(arm),
        "unsigned_result_sha256": hashlib.sha256(json.dumps(
            unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")).hexdigest(),
        "projection": projection,
    }
    if payload_mutator is not None:
        payload_mutator(payload)
    result["authenticated_projection"] = signer.sign(payload)
    manifest_path = block.block_root / "screen_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": 2,
        "block_contract_schema_version": 1,
        "block_contract_sha256": contract.canonical_block_contract_sha256(block),
        "contract": contract.expectation_to_dict(block),
    }, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    result_path = arm.result_root / "result.json"
    snapshot = result_path.parent / ".verified_source_snapshot"
    (snapshot / "offkaggle").mkdir(parents=True)
    (snapshot / "submission/_qwen38_stage1").mkdir(parents=True)
    (snapshot / "offkaggle/stage1_adoption.py").write_bytes(
        Path("offkaggle/stage1_adoption.py").read_bytes()
    )
    (snapshot / "submission/_qwen38_stage1/typed_state.py").write_bytes(
        Path("submission/_qwen38_stage1/typed_state.py").read_bytes()
    )
    result_path.write_text(json.dumps(
        result, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ), encoding="utf-8")
    return manifest_path, result_path, roots, projection


def test_b4_standalone_consumer_recomputes_real_sealed_candidate_before_signature(
    tmp_path: Path,
) -> None:
    contract = load_contract_module()
    manifest_path, result_path, _root, projection = _b4_signed_bundle(contract, tmp_path)

    verified = contract.verify_stage1_result_bundle(manifest_path, result_path)

    assert verified == projection


@pytest.mark.parametrize("relative_path", [
    "attempts.jsonl", "turns.jsonl", "issued_receipt_registry.json",
    "evidence_owners.json", "events.jsonl", "manifest.json",
    "evidence/evidence.sqlite3", "evidence/evidence.seal.json",
])
def test_b4_standalone_consumer_rejects_each_real_graph_mutation_even_if_echo_changes(
    tmp_path: Path, relative_path: str,
) -> None:
    contract = load_contract_module()
    manifest_path, result_path, roots, _projection = _b4_signed_bundle(contract, tmp_path)
    with (roots[0] / relative_path).open("ab") as handle:
        handle.write(b"x")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["authenticated_projection"]["payload"]["projection"]["local_gates"][
        "overall_usefulness"
    ] = False
    result_path.write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(manifest_path, result_path)


@pytest.mark.parametrize("target", ["result", "manifest", "attempts"])
def test_b4_standalone_consumer_rejects_duplicate_json_keys(
    tmp_path: Path, target: str,
) -> None:
    contract = load_contract_module()
    manifest_path, result_path, roots, _projection = _b4_signed_bundle(contract, tmp_path)
    path = {"result": result_path, "manifest": manifest_path,
            "attempts": roots[0] / "attempts.jsonl"}[target]
    raw = path.read_bytes()
    if target == "attempts":
        raw = raw.replace(b'{"', b'{"schema_version":1,"', 1)
    else:
        raw = raw.replace(b"{", b'{"schema_version":1,', 1)
    path.write_bytes(raw)

    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(manifest_path, result_path)


@pytest.mark.parametrize("mutation", [
    lambda result, _roots: result["identity"]["runtime"]["post_run"]["sessions"][0]
        .update({"clone_id": "wrong-clone"}),
    lambda result, _roots: result["identity"]["runtime"]["post_run"]["sessions"][0]
        .update({"stage1_artifact_root": "/tmp/repointed"}),
    lambda result, _roots: result["identity"]["runtime"]["post_run"]["sessions"][0]
        .pop("stage1_artifact_root"),
    lambda result, _roots: result["identity"]["runtime"]["post_run"]["sessions"][1]
        .update({"clone_id": "candidate-0"}),
    lambda result, roots: result["identity"]["runtime"]["post_run"]["sessions"][1]
        .update({"stage1_artifact_root": str(roots[0])}),
    lambda result, roots: (
        result["identity"]["runtime"]["post_run"]["sessions"][0]
            .update({"stage1_artifact_root": str(roots[1])}),
        result["identity"]["runtime"]["post_run"]["sessions"][1]
            .update({"stage1_artifact_root": str(roots[0])}),
    ),
])
def test_b4_standalone_consumer_rejects_validly_signed_bad_runtime_graph(
    tmp_path: Path, mutation,
) -> None:
    contract = load_contract_module()
    manifest_path, result_path, _root, _projection = _b4_signed_bundle(
        contract, tmp_path, result_mutator=mutation,
    )

    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(manifest_path, result_path)


def test_b4_standalone_consumer_rejects_validly_signed_wrong_projection(
    tmp_path: Path,
) -> None:
    contract = load_contract_module()

    def mutate(payload):
        payload["projection"]["projection_type"] = "comparative_pass"

    manifest_path, result_path, _roots, _projection = _b4_signed_bundle(
        contract, tmp_path, payload_mutator=mutate,
    )

    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(manifest_path, result_path)


@pytest.mark.parametrize("relative", [
    "offkaggle/stage1_adoption.py",
    "submission/_qwen38_stage1/typed_state.py",
])
def test_b4_standalone_consumer_rejects_verified_snapshot_tamper(
    tmp_path: Path, relative: str,
) -> None:
    contract = load_contract_module()
    manifest_path, result_path, _roots, _projection = _b4_signed_bundle(
        contract, tmp_path,
    )
    snapshot_file = result_path.parent / ".verified_source_snapshot" / relative
    snapshot_file.write_bytes(snapshot_file.read_bytes() + b"\n# tampered\n")

    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(manifest_path, result_path)


def test_b4_standalone_consumer_does_not_execute_live_adoption_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import offkaggle.stage1_adoption as live_adoption

    contract = load_contract_module()
    manifest_path, result_path, _roots, projection = _b4_signed_bundle(
        contract, tmp_path,
    )
    monkeypatch.setattr(
        live_adoption, "evaluate_candidate_adoption",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("live evaluator executed")
        ),
    )
    monkeypatch.setattr(
        live_adoption, "aggregate_candidate_reports",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("live aggregate executed")
        ),
    )

    assert contract.verify_stage1_result_bundle(manifest_path, result_path) == projection


@pytest.mark.parametrize("field,mutate", [
    ("session_id", lambda _value: "attacker-session"),
    ("session_id", lambda _value: 7),
    ("transition_count", lambda _value: True),
    ("transition_count", lambda value: float(value)),
    ("event_count", lambda value: float(value)),
])
def test_b4_rejects_validly_signed_manifest_report_identity_or_type_mismatch(
    tmp_path: Path, field: str, mutate,
) -> None:
    contract = load_contract_module()

    def mutate_graph(roots, projection):
        manifest_path = roots[0] / "manifest.json"
        original_raw = manifest_path.read_bytes()
        original_digest = hashlib.sha256(original_raw).hexdigest()
        manifest = json.loads(original_raw)
        payload = manifest["session_seal_payload"]
        payload[field] = mutate(payload[field])
        rewritten = json.dumps(
            manifest, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
        manifest_path.write_bytes(rewritten)
        replacement_digest = hashlib.sha256(rewritten).hexdigest()
        for session in projection["sessions"]:
            if session["session_seal_sha256"] == original_digest:
                session["session_seal_sha256"] = replacement_digest

    manifest_path, result_path, _roots, _projection = _b4_signed_bundle(
        contract, tmp_path, graph_mutator=mutate_graph,
    )

    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(manifest_path, result_path)


@pytest.mark.parametrize("mutation", [
    lambda result, _roots: result["rows"][0].update({"score": 101.0}),
    lambda result, _roots: result["identity"]["request_sample"]["payload"]
        .update({"temperature": 1.0}),
    lambda result, _roots: result["hashes"].update({"driver": "0" * 64}),
    lambda result, _roots: result.update({"ended_utc": "2026-08-17T00:00:00Z"}),
    lambda result, _roots: result["rows"][0].update({"source_id": "full/other.json"}),
])
def test_b4_rejects_validly_signed_invalid_final_result_semantics(
    tmp_path: Path, mutation,
) -> None:
    contract = load_contract_module()
    manifest_path, result_path, _roots, _projection = _b4_signed_bundle(
        contract, tmp_path, result_mutator=mutation,
    )

    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(manifest_path, result_path)


def test_b4_stage1_final_keeps_structural_failure_alongside_ineligibility(
    tmp_path: Path,
) -> None:
    contract = load_contract_module()
    manifest_path, result_path, _roots, _projection = _b4_signed_bundle(
        contract,
        tmp_path,
        result_mutator=lambda result, _roots: result["rows"][0].update(
            {"score": 101.0}
        ),
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    block = contract.block_expectation_from_dict(manifest["contract"])
    arm = next(item for item in block.arms if item.experimental_arm == "candidate")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    violations = contract.validate_arm_result(block, arm, result, result_path)

    assert any(item.startswith("INELIGIBLE:") for item in violations)
    assert any("score must be finite" in item for item in violations)
    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(manifest_path, result_path)


def test_b4_accepts_only_authorized_whole_block_relocation(tmp_path: Path) -> None:
    contract = load_contract_module()
    original = tmp_path / "original"
    manifest_path, result_path, _roots, projection = _b4_signed_bundle(
        contract, original,
    )
    relocated_root = tmp_path / "relocated-block"
    shutil.copytree(manifest_path.parent, relocated_root)
    relocated_manifest = relocated_root / manifest_path.relative_to(manifest_path.parent)
    relocated_result = relocated_root / result_path.relative_to(manifest_path.parent)

    verified = contract.verify_stage1_result_bundle(
        relocated_manifest,
        relocated_result,
        trusted_relocations={str(manifest_path.parent): str(relocated_root)},
    )

    assert verified == projection


@pytest.mark.parametrize("relocation_factory", [
    lambda old, new: {str(old / "candidate"): str(new / "candidate")},
    lambda old, new: {
        str(old): str(new),
        str(old / "candidate"): str(new / "candidate"),
    },
    lambda old, new: {
        str(old): str(new),
        str(old / "candidate/stage1/candidate-0"):
            str(new / "candidate/stage1/candidate-0"),
    },
])
def test_b4_rejects_partial_multiple_or_session_root_relocation_authority(
    tmp_path: Path, relocation_factory,
) -> None:
    contract = load_contract_module()
    original = tmp_path / "original"
    manifest_path, result_path, _roots, _projection = _b4_signed_bundle(
        contract, original,
    )
    relocated_root = tmp_path / "relocated-block"
    shutil.copytree(manifest_path.parent, relocated_root)

    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(
            relocated_root / manifest_path.relative_to(manifest_path.parent),
            relocated_root / result_path.relative_to(manifest_path.parent),
            trusted_relocations=relocation_factory(manifest_path.parent, relocated_root),
        )


def test_b4_rejects_hardlinked_stage1_authority(tmp_path: Path) -> None:
    contract = load_contract_module()
    manifest_path, result_path, roots, _projection = _b4_signed_bundle(contract, tmp_path)
    authority = roots[0] / "attempts.jsonl"
    alias = roots[0] / "attempts.alias"
    __import__("os").link(authority, alias)

    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(manifest_path, result_path)


@pytest.mark.parametrize("relative", ["EXTRA", "evidence/evidence.sqlite3-wal",
                                       "evidence/evidence.sqlite3-shm"])
def test_b4_rejects_extra_or_sqlite_sidecar(tmp_path: Path, relative: str) -> None:
    contract = load_contract_module()
    manifest_path, result_path, roots, _projection = _b4_signed_bundle(contract, tmp_path)
    (roots[0] / relative).write_bytes(b"unexpected")

    with pytest.raises(ValueError, match="Stage1 result bundle is invalid"):
        contract.verify_stage1_result_bundle(manifest_path, result_path)
