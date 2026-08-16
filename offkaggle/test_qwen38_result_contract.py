from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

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
                "tool_schema_sha256": "0e9b0d2e2767a0e9e599c59853bc42f453e939048c986d927cec3d4859dd92e8",
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "seed": 38101,
                "thinking": True,
                "context_window": 32768,
                "max_output_tokens": None,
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
    request_record = {
        "endpoint": contract.canonical_endpoint_fingerprint(arm.endpoint + "/chat/completions"),
        "authorization_present": True,
        "header_names": ["Content-Type"],
        "payload": {
            "model": arm.model, "stream": True, "temperature": 0.6,
            "top_p": 0.95, "top_k": 20, "seed": 38101, "max_tokens": None,
            "thinking": True, "tool_choice": "auto",
            "message_roles": ["system", "user"], "tool_names": ["python"],
            "tool_schema_sha256": arm.config["tool_schema_sha256"],
        },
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
                "endpoint": contract.canonical_endpoint_fingerprint(
                    arm.endpoint + "/chat/completions"),
                "payload": {
                    "model": arm.model,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "top_k": 20,
                    "seed": 38101,
                    "max_tokens": None,
                    "thinking": True,
                    "stream": True,
                    "tool_choice": "auto",
                    "message_roles": ["system", "user"],
                    "tool_names": ["python"],
                    "tool_schema_sha256": arm.config["tool_schema_sha256"],
                },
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
