"""Fail-closed provenance contract for Qwen3.8 experiment blocks.

The manifest is the authority.  Result files only attest to it; none of their
echoed values are used to construct the contract hash or relax validation.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import posixpath
from pathlib import Path
import tempfile
from typing import Any, Mapping
from urllib.parse import urlsplit


RESULT_SCHEMA_VERSION = 2
RUNNING_STATUS = "running/incomplete"
COMPLETE_VALID_STATUS = "complete_valid"
INELIGIBLE_STATUS = "ineligible"
INELIGIBLE_PREFIX = "INELIGIBLE:"
REMOTE_UNKNOWN_FIELDS = (
    "chat_template_sha256", "dtype", "launch_flags", "processor_sha256",
    "quantization", "reasoning_parser", "runtime_versions", "tokenizer_sha256",
    "tool_parser",
)


def canonical_endpoint_fingerprint(url: str) -> dict[str, str]:
    """Return a credential-free endpoint identity suitable for immutable manifests."""
    raw = str(url)
    if any(char.isspace() for char in raw):
        raise ValueError("endpoint contains whitespace")
    parsed = urlsplit(raw)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("endpoint must be an absolute HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("endpoint must not contain credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("endpoint must not contain query or fragment data")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("endpoint has malformed authority") from exc
    authority = parsed.hostname.lower()
    if port is not None and port != {"http": 80, "https": 443}[parsed.scheme.lower()]:
        authority = f"{authority}:{port}"
    path = "/" + posixpath.normpath("/" + parsed.path.lstrip("/")).lstrip("/")
    while "//" in path:
        path = path.replace("//", "/")
    return {
        "scheme": parsed.scheme.lower(),
        "path": path.rstrip("/") or "/",
        "authority_sha256": hashlib.sha256(authority.encode("utf-8")).hexdigest(),
    }


@dataclass(frozen=True)
class ArmExpectation:
    experimental_arm: str
    runner_arm: str
    block_id: str
    run_id: str
    source_ids: tuple[str, ...]
    environment_ids: tuple[str, ...]
    clone_map: tuple[tuple[str, str], ...]
    geometry: Mapping[str, Any]
    model: str
    config: Mapping[str, Any]
    mandatory_hashes: Mapping[str, str]
    arm_root: Path
    result_root: Path
    endpoint: str
    endpoint_fingerprint: Mapping[str, str]
    endpoint_policy: str
    run_start_utc: str
    run_end_utc: str


@dataclass(frozen=True)
class BlockExpectation:
    block_id: str
    purpose: str
    created_utc: str
    block_root: Path
    arm_roots: Mapping[str, Path]
    environment_ids: tuple[str, ...]
    arms: tuple[ArmExpectation, ...]
    allow_deadline_cancellation: bool = False
    promotion_mode: bool = False


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def expectation_to_dict(expectation: ArmExpectation | BlockExpectation) -> dict[str, Any]:
    return _jsonable(asdict(expectation))


def block_expectation_from_dict(payload: Mapping[str, Any]) -> BlockExpectation:
    """Deserialize an on-disk manifest without deriving values from results."""
    arms = tuple(
        ArmExpectation(
            experimental_arm=item["experimental_arm"], runner_arm=item["runner_arm"],
            block_id=item["block_id"], run_id=item["run_id"],
            source_ids=tuple(item["source_ids"]),
            environment_ids=tuple(item["environment_ids"]),
            clone_map=tuple(tuple(pair) for pair in item["clone_map"]),
            geometry=dict(item["geometry"]), model=item["model"],
            config=dict(item["config"]), mandatory_hashes=dict(item["mandatory_hashes"]),
            arm_root=Path(item["arm_root"]), result_root=Path(item["result_root"]),
            endpoint=item["endpoint"], endpoint_policy=item["endpoint_policy"],
            endpoint_fingerprint=dict(item["endpoint_fingerprint"]),
            run_start_utc=item["run_start_utc"], run_end_utc=item["run_end_utc"],
        )
        for item in payload["arms"]
    )
    block = BlockExpectation(
        block_id=payload["block_id"], purpose=payload["purpose"],
        created_utc=payload["created_utc"], block_root=Path(payload["block_root"]),
        arm_roots={name: Path(root) for name, root in payload["arm_roots"].items()},
        environment_ids=tuple(payload["environment_ids"]),
        arms=arms, allow_deadline_cancellation=payload.get("allow_deadline_cancellation", False),
        promotion_mode=payload.get("promotion_mode", False),
    )
    mismatched = [arm.experimental_arm for arm in block.arms if arm.block_id != block.block_id]
    if mismatched:
        raise ValueError(
            f"manifest arm block_id differs from block block_id for {sorted(mismatched)}")
    return block


def canonical_contract_sha256(expectation: ArmExpectation) -> str:
    """Hash canonical JSON from the external ArmExpectation, never a result."""
    payload = json.dumps(
        expectation_to_dict(expectation), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _utc(value: Any, label: str, violations: list[str]) -> datetime | None:
    if not isinstance(value, str):
        violations.append(f"{label} must be an RFC3339 UTC string")
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        violations.append(f"{label} is not RFC3339: {value!r}")
        return None
    if parsed.tzinfo is None:
        violations.append(f"{label} lacks timezone: {value!r}")
        return None
    return parsed.astimezone(timezone.utc)


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
    except ValueError:
        return False
    return True


def _quarantine_violations(block: BlockExpectation, arm: ArmExpectation, result_path: Path) -> list[str]:
    """Check only the bounded ancestry from result directory to block root."""
    violations: list[str] = []
    block_root = block.block_root.resolve(strict=False)
    arm_root = arm.arm_root.resolve(strict=False)
    result_root = arm.result_root.resolve(strict=False)
    if not _under(result_root, arm_root):
        return [f"{arm.experimental_arm}: result_root escapes arm_root"]
    if not _under(result_root, block_root):
        return [f"{arm.experimental_arm}: result_root escapes block_root"]
    current = result_path.parent.resolve(strict=False)
    if not _under(result_path, arm_root):
        return [f"{arm.experimental_arm}: result path escapes arm_root"]
    if not _under(current, block_root):
        return [f"{arm.experimental_arm}: result path escapes block_root"]
    while True:
        marker = current / "INVALID.md"
        if marker.is_file():
            violations.append(f"{arm.experimental_arm}: quarantined by {marker}")
        if current == block_root:
            break
        parent = current.parent
        if parent == current or not _under(parent, block_root):
            violations.append(f"{arm.experimental_arm}: cannot reach bounded block_root")
            break
        current = parent
    return violations


def _derived_rows_by_source(rows: list[Any]) -> dict[str, dict[str, Any]]:
    derived: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        source_id = row.get("source_id")
        if not isinstance(source_id, str):
            continue
        slot = derived.setdefault(source_id, {
            "levels": 0, "levels_total": 0, "n_clones": 0,
            "actions_total": 0, "clone_ids": [],
        })
        levels = row.get("levels_completed")
        total = row.get("levels_total")
        actions = row.get("actions_total")
        clone_id = row.get("clone_id")
        if _integer(levels):
            slot["levels"] = max(slot["levels"], levels)
        if _integer(total):
            slot["levels_total"] = max(slot["levels_total"], total)
        if _integer(actions):
            slot["actions_total"] += actions
        slot["n_clones"] += 1
        slot["clone_ids"].append(clone_id)
    return derived


def _validate_row(
    block: BlockExpectation, arm: ArmExpectation, row: Any, index: int
) -> list[str]:
    prefix = f"{arm.experimental_arm}: rows[{index}]"
    violations: list[str] = []
    if not isinstance(row, Mapping):
        return [f"{prefix} is not an object"]
    for field in ("clone_id", "source_id"):
        if not isinstance(row.get(field), str) or not row[field]:
            violations.append(f"{prefix}.{field} must be a nonempty string")
    score = row.get("score")
    if not _finite_number(score) or not 0 <= score <= 100:
        violations.append(f"{prefix}.score must be finite and in [0, 100]")
    wallclock = row.get("wallclock_s")
    if not _finite_number(wallclock) or wallclock < 0:
        violations.append(f"{prefix}.wallclock_s must be finite and nonnegative")
    levels = row.get("levels_completed")
    levels_total = row.get("levels_total")
    if not _integer(levels) or levels < 0:
        violations.append(f"{prefix}.levels_completed must be a nonnegative integer")
    if not _integer(levels_total) or levels_total < 0:
        violations.append(f"{prefix}.levels_total must be a nonnegative integer")
    if _integer(levels) and _integer(levels_total) and levels > levels_total:
        violations.append(f"{prefix}.levels_completed exceeds levels_total")
    apl = row.get("actions_per_level")
    if not isinstance(apl, list) or any(not _integer(value) or value < 0 for value in apl):
        violations.append(f"{prefix}.actions_per_level must contain nonnegative integers")
    elif _integer(levels_total) and len(apl) != levels_total:
        violations.append(f"{prefix}.actions_per_level length does not equal levels_total")
    actions_total = row.get("actions_total")
    action_count = row.get("action_count")
    if not _integer(actions_total) or actions_total < 0:
        violations.append(f"{prefix}.actions_total must be a nonnegative integer")
    if not _integer(action_count) or action_count < 0:
        violations.append(f"{prefix}.action_count must be a nonnegative integer")
    if isinstance(apl, list) and all(_integer(value) and value >= 0 for value in apl):
        if _integer(actions_total) and sum(apl) != actions_total:
            violations.append(f"{prefix}.actions_total does not equal actions_per_level sum")
    if _integer(actions_total) and _integer(action_count) and actions_total != action_count:
        violations.append(f"{prefix}.action_count does not equal actions_total")
    if row.get("apl_sum_matches_history") is not True:
        violations.append(f"{prefix}.apl_sum_matches_history is not literal True")
    state = row.get("state")
    if state in {"crashed", "cancelled"}:
        if not (state == "cancelled" and block.purpose == "queue_stress"
                and block.allow_deadline_cancellation and not block.promotion_mode):
            violations.append(f"{prefix}.state {state!r} is not permitted")
    elif state != "completed":
        violations.append(f"{prefix}.state must be 'completed'")
    return violations


def _validate_effective_identity(
    arm: ArmExpectation, identity: Mapping[str, Any]
) -> list[str]:
    prefix = f"{arm.experimental_arm}: identity"
    violations: list[str] = []
    for section in (
        "config", "policy", "serving", "request_sample", "runtime", "code", "environment"
    ):
        if not isinstance(identity.get(section), Mapping):
            violations.append(f"{prefix}.{section} is missing")

    serving = identity.get("serving")
    if isinstance(serving, Mapping):
        if set(serving) != {"endpoint", "configured", "observed", "unknown"}:
            violations.append(f"{prefix}.serving schema is not exact")
        endpoint = serving.get("endpoint")
        if endpoint != dict(arm.endpoint_fingerprint):
            violations.append(f"{prefix}.serving.endpoint does not match manifest")
        configured = serving.get("configured")
        if not isinstance(configured, Mapping) or set(configured) != {"model"}:
            violations.append(f"{prefix}.serving.configured schema is not exact")
        elif configured.get("model") != arm.model:
            violations.append(f"{prefix}.serving.configured.model does not match manifest")
        observed = serving.get("observed")
        if not isinstance(observed, Mapping) or set(observed) != {
            "expected_model_present", "served_id_count", "served_ids_sha256"
        }:
            violations.append(f"{prefix}.serving.observed schema is not exact")
        else:
            if observed.get("expected_model_present") is not True:
                violations.append(
                    f"{prefix}.serving.observed.expected_model_present is not literal True")
            if not _integer(observed.get("served_id_count")) or observed["served_id_count"] < 1:
                violations.append(f"{prefix}.serving.observed.served_id_count is invalid")
            digest = observed.get("served_ids_sha256")
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                violations.append(f"{prefix}.serving.observed.served_ids_sha256 is invalid")
        unknown = serving.get("unknown")
        if not isinstance(unknown, Mapping) or set(unknown) != {"fields", "status"}:
            violations.append(f"{prefix}.serving.unknown schema is not exact")
        else:
            if unknown.get("fields") != list(REMOTE_UNKNOWN_FIELDS):
                violations.append(f"{prefix}.serving.unknown.fields is not the mandatory set")
            if unknown.get("status") != "ineligible_unknown_remote_runtime":
                violations.append(f"{prefix}.serving.unknown.status is invalid")
            violations.append(
                f"{INELIGIBLE_PREFIX} {arm.experimental_arm}: mandatory remote identity is unknown")

    request = identity.get("request_sample")
    config = {key: value for key, value in arm.config.items() if key != "policy"}
    policy = identity.get("policy")
    expected_policy = arm.config.get("policy")
    if isinstance(policy, Mapping):
        if set(policy) != {"configured", "observed"}:
            violations.append(f"{prefix}.policy schema is not exact")
        configured = policy.get("configured")
        observed = policy.get("observed")
        if configured != expected_policy:
            violations.append(f"{prefix}.policy.configured does not match manifest")
        if not isinstance(observed, Mapping) or set(observed) != set(expected_policy or {}):
            violations.append(f"{prefix}.policy.observed schema is not exact")
        elif isinstance(expected_policy, Mapping):
            for name, expected in expected_policy.items():
                if observed.get(name) != expected:
                    violations.append(
                        f"{prefix}.policy.observed.{name} does not match configured policy")
    if isinstance(request, Mapping):
        if set(request) != {
            "endpoint", "authorization_present", "header_names", "payload", "images", "tokens"
        }:
            violations.append(f"{prefix}.request_sample schema is not exact")
        expected_request_endpoint = dict(arm.endpoint_fingerprint)
        expected_request_endpoint["path"] = (
            expected_request_endpoint["path"].rstrip("/") + "/chat/completions")
        if request.get("endpoint") != expected_request_endpoint:
            violations.append(f"{prefix}.request_sample.endpoint does not match manifest")
        if request.get("authorization_present") is not True:
            violations.append(f"{prefix}.request_sample.authorization_present is not literal True")
        payload = request.get("payload")
        if not isinstance(payload, Mapping):
            violations.append(f"{prefix}.request_sample.payload is missing")
        else:
            if set(payload) != {
                "model", "stream", "temperature", "top_p", "top_k", "seed", "max_tokens",
                "thinking", "tool_choice", "message_roles", "tool_names"
            }:
                violations.append(f"{prefix}.request_sample.payload schema is not exact")
            request_to_config = {
                "model": "model", "temperature": "temperature", "top_p": "top_p",
                "top_k": "top_k", "seed": "seed", "max_tokens": "max_output_tokens",
                "thinking": "thinking",
            }
            for request_key, config_key in request_to_config.items():
                if config_key in config and payload.get(request_key) != config[config_key]:
                    violations.append(
                        f"{prefix}.request_sample.payload.{request_key} does not match manifest")
            roles = payload.get("message_roles")
            if (not isinstance(roles, list) or not roles
                    or any(role not in {"system", "user", "assistant", "tool"} for role in roles)):
                violations.append(f"{prefix}.request_sample.payload.message_roles is invalid")
            names = payload.get("tool_names")
            if not isinstance(names, list) or any(name != "python" for name in names):
                violations.append(f"{prefix}.request_sample.payload.tool_names is invalid")
            if payload.get("stream") not in {True, False}:
                violations.append(f"{prefix}.request_sample.payload.stream is invalid")
            if payload.get("tool_choice") not in {None, "auto", "none", "required"}:
                violations.append(f"{prefix}.request_sample.payload.tool_choice is invalid")
        images = request.get("images")
        if not isinstance(images, list) or not images:
            violations.append(f"{prefix}.request_sample.images has no encoded image evidence")
        else:
            for index, image in enumerate(images):
                if (not isinstance(image, Mapping) or set(image) != {"width", "height", "png_bytes"}
                        or any(not _integer(image.get(key)) or image[key] <= 0
                               for key in ("width", "height", "png_bytes"))):
                    violations.append(
                        f"{prefix}.request_sample.images[{index}] has invalid dimensions/accounting")
        tokens = request.get("tokens")
        if not isinstance(tokens, Mapping):
            violations.append(f"{prefix}.request_sample.tokens is missing")
        else:
            if set(tokens) != {"input", "visual", "output", "total", "visual_status"}:
                violations.append(f"{prefix}.request_sample.tokens schema is not exact")
            for key in ("input", "output", "total"):
                if not _integer(tokens.get(key)) or tokens[key] < 0:
                    violations.append(f"{prefix}.request_sample.tokens.{key} is invalid")
            visual = tokens.get("visual")
            if visual is not None and (not _integer(visual) or visual < 0):
                violations.append(f"{prefix}.request_sample.tokens.visual is invalid")
            if tokens.get("visual_status") not in {
                "reported", "unknown_not_reported_by_endpoint"
            }:
                violations.append(f"{prefix}.request_sample.tokens.visual_status is invalid")
        header_names = request.get("header_names")
        if header_names != ["Content-Type"]:
            violations.append(f"{prefix}.request_sample.header_names is not the exact allowlist")

    code = identity.get("code")
    if isinstance(code, Mapping):
        if set(code) != {"pre_setup", "post_construction", "post_run"} or any(
            code.get(phase) != dict(arm.mandatory_hashes)
            for phase in ("pre_setup", "post_construction", "post_run")
        ):
            violations.append(f"{prefix}.code does not match manifest mandatory_hashes")

    environment = identity.get("environment")
    if isinstance(environment, Mapping):
        expected_manifest = arm.mandatory_hashes.get("environment_manifest_sha256")
        if environment.get("manifest_sha256") != expected_manifest:
            violations.append(f"{prefix}.environment.manifest_sha256 does not match manifest")
        revision = environment.get("toolkit_revision")
        revision_digest = (
            hashlib.sha256(revision.encode("utf-8")).hexdigest()
            if isinstance(revision, str) else None
        )
        if revision_digest != arm.mandatory_hashes.get("toolkit_revision_sha256"):
            violations.append(f"{prefix}.environment.toolkit_revision does not match manifest")
        full_ids = environment.get("full_game_ids")
        if full_ids != list(arm.environment_ids):
            violations.append(f"{prefix}.environment.full_game_ids is not the exact ordered manifest sequence")

    runtime = identity.get("runtime")
    if isinstance(runtime, Mapping):
        for phase, required_paths in (
            ("post_construction", ("outer_solver_root", "wave_benchmark_root", "wave_solver_root")),
            ("post_run", ("wave_benchmark_root", "wave_solver_root")),
        ):
            snapshot = runtime.get(phase)
            if not isinstance(snapshot, Mapping):
                violations.append(f"{prefix}.runtime.{phase} is missing")
                continue
            for key in required_paths:
                raw_path = snapshot.get(key)
                if not isinstance(raw_path, str) or not _under(Path(raw_path), arm.arm_root):
                    violations.append(f"{prefix}.runtime.{phase}.{key} escapes arm root")
        post_run = runtime.get("post_run")
        sessions = post_run.get("sessions") if isinstance(post_run, Mapping) else None
        if not isinstance(sessions, list) or len(sessions) != arm.geometry.get("clones"):
            violations.append(f"{prefix}.runtime.post_run.sessions does not match clone count")
        else:
            nonces: list[str] = []
            for index, session in enumerate(sessions):
                if not isinstance(session, Mapping):
                    violations.append(f"{prefix}.runtime.post_run.sessions[{index}] is invalid")
                    continue
                for key in ("played_solver_root", "runtime_state_path", "transcript_path",
                            "viewer_path", "request_log_path", "nonce_path"):
                    raw_path = session.get(key)
                    if not isinstance(raw_path, str) or not _under(Path(raw_path), arm.arm_root):
                        violations.append(
                            f"{prefix}.runtime.post_run.sessions[{index}].{key} escapes arm root")
                nonce = session.get("nonce")
                nonce_path = session.get("nonce_path")
                if not isinstance(nonce, str) or not nonce:
                    violations.append(f"{prefix}.runtime.post_run.sessions[{index}].nonce is missing")
                else:
                    nonces.append(nonce)
                if session.get("nonce_reread") is not True:
                    violations.append(
                        f"{prefix}.runtime.post_run.sessions[{index}].nonce_reread is not true")
                try:
                    reread = Path(nonce_path).read_text(encoding="ascii")
                except (OSError, TypeError):
                    reread = None
                if reread != nonce:
                    violations.append(
                        f"{prefix}.runtime.post_run.sessions[{index}].nonce file differs")
            if len(nonces) != len(set(nonces)):
                violations.append(f"{prefix}.runtime.post_run.sessions has duplicate nonces")
    return violations


def validate_arm_result(
    block: BlockExpectation, arm: ArmExpectation, result: Any, result_path: Path
) -> list[str]:
    """Return every observed arm-contract violation without raising."""
    violations = _quarantine_violations(block, arm, result_path)
    prefix = f"{arm.experimental_arm}:"
    if not isinstance(result, Mapping):
        return [*violations, f"{prefix} result is not an object"]
    required = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "block_id": arm.block_id,
        "run_id": arm.run_id,
        "experimental_arm": arm.experimental_arm,
        "runner_arm": arm.runner_arm,
        "contract_sha256": canonical_contract_sha256(arm),
        "stage": "done",
        "error": None,
        "geometry": dict(arm.geometry),
    }
    for field, expected in required.items():
        if result.get(field) != expected:
            violations.append(f"{prefix} {field} {result.get(field)!r} != {expected!r}")
    identity = result.get("identity")
    if not isinstance(identity, Mapping):
        violations.append(f"{prefix} identity is missing")
    else:
        if identity.get("model") != arm.model:
            violations.append(f"{prefix} identity.model does not match manifest")
        expected_config = {key: value for key, value in arm.config.items() if key != "policy"}
        if identity.get("config") != expected_config:
            violations.append(f"{prefix} identity.config does not match manifest")
        violations.extend(_validate_effective_identity(arm, identity))
    if result.get("hashes") != dict(arm.mandatory_hashes):
        violations.append(f"{prefix} hashes do not match manifest mandatory_hashes")
    created = _utc(block.created_utc, f"{prefix} manifest created_utc", violations)
    expected_start = _utc(arm.run_start_utc, f"{prefix} manifest run_start_utc", violations)
    expected_end = _utc(arm.run_end_utc, f"{prefix} manifest run_end_utc", violations)
    started = _utc(result.get("started_utc"), f"{prefix} started_utc", violations)
    ended = _utc(result.get("ended_utc"), f"{prefix} ended_utc", violations)
    if started is not None and ended is not None and ended < started:
        violations.append(f"{prefix} ended_utc precedes started_utc")
    started_monotonic = result.get("started_monotonic_s")
    ended_monotonic = result.get("ended_monotonic_s")
    if (not _finite_number(started_monotonic)
            or not _finite_number(ended_monotonic)
            or ended_monotonic < started_monotonic):
        violations.append(f"{prefix} monotonic start/end times are invalid")
    for label, observed in (("started_utc", started), ("ended_utc", ended)):
        if observed is not None and created is not None and observed < created:
            violations.append(f"{prefix} {label} precedes manifest created_utc")
        if observed is not None and expected_start is not None and observed < expected_start:
            violations.append(f"{prefix} {label} precedes declared run_start_utc")
        if observed is not None and expected_end is not None and observed > expected_end:
            violations.append(f"{prefix} {label} exceeds declared run_end_utc")
    rows = result.get("rows")
    if not isinstance(rows, list):
        violations.append(f"{prefix} rows must be a list")
        return violations
    expected_pairs = list(arm.clone_map)
    actual_pairs = [(row.get("clone_id"), row.get("source_id"))
                    for row in rows if isinstance(row, Mapping)]
    if actual_pairs != expected_pairs:
        violations.append(f"{prefix} rows do not exactly match manifest clone_map")
    clone_ids = [pair[0] for pair in actual_pairs]
    if len(clone_ids) != len(set(clone_ids)):
        violations.append(f"{prefix} clone_id values are not unique")
    actual_sources = [pair[1] for pair in actual_pairs]
    if Counter(actual_sources) != Counter(source for _, source in expected_pairs):
        violations.append(f"{prefix} source_id multiplicities do not match clone_map")
    if tuple(actual_sources) != tuple(source for _, source in expected_pairs):
        violations.append(f"{prefix} source_id order does not match manifest clone_map")
    if set(actual_sources) != set(arm.source_ids):
        violations.append(f"{prefix} full source_id set does not match manifest")
    for index, row in enumerate(rows):
        violations.extend(_validate_row(block, arm, row, index))
    derived = _derived_rows_by_source(rows)
    if result.get("rows_by_source") != derived:
        violations.append(f"{prefix} rows_by_source is not independently derived from rows")
    adoption = result.get("adoption")
    expected_actions = sum(row.get("actions_total", 0) for row in rows if isinstance(row, Mapping)
                           and _integer(row.get("actions_total")))
    if not isinstance(adoption, Mapping) or adoption.get("actions_total") != expected_actions:
        violations.append(f"{prefix} adoption.actions_total does not equal row action totals")
    return violations


def _same_root(left: Path, right: Path) -> bool:
    try:
        if left.samefile(right):
            return True
    except FileNotFoundError:
        pass
    try:
        left_stat, right_stat = left.stat(), right.stat()
        return (left_stat.st_dev, left_stat.st_ino) == (right_stat.st_dev, right_stat.st_ino)
    except FileNotFoundError:
        return left.resolve(strict=False) == right.resolve(strict=False)


def validate_block_results(
    block: BlockExpectation,
    results: Mapping[str, Any],
    result_paths: Mapping[str, Path],
) -> list[str]:
    """Validate every arm and cross-arm isolation before calculating metrics."""
    violations: list[str] = []
    if block.purpose not in {"quality", "queue_stress"}:
        violations.append(f"block purpose {block.purpose!r} is invalid")
    if len({arm.experimental_arm for arm in block.arms}) != len(block.arms):
        violations.append("block has duplicate experimental arm names")
    if len({arm.run_id for arm in block.arms}) != len(block.arms):
        violations.append("block has duplicate run IDs")
    block_root = block.block_root.resolve(strict=False)
    roots: list[tuple[ArmExpectation, Path]] = []
    canonical_endpoints: list[tuple[tuple[str, str], ...]] = []
    for arm in block.arms:
        if arm.block_id != block.block_id:
            violations.append(
                f"{arm.experimental_arm}: arm block_id {arm.block_id!r} != "
                f"block block_id {block.block_id!r}")
        if arm.environment_ids != block.environment_ids:
            violations.append(
                f"{arm.experimental_arm}: ordered environment_ids differ from block manifest")
        try:
            expected_endpoint = canonical_endpoint_fingerprint(arm.endpoint)
        except ValueError:
            violations.append(f"{arm.experimental_arm}: manifest endpoint is unsafe or invalid")
        else:
            canonical_endpoints.append(tuple(sorted(expected_endpoint.items())))
            if dict(arm.endpoint_fingerprint) != expected_endpoint:
                violations.append(
                    f"{arm.experimental_arm}: endpoint_fingerprint differs from manifest endpoint")
        declared_root = block.arm_roots.get(arm.experimental_arm)
        if declared_root != arm.arm_root:
            violations.append(f"{arm.experimental_arm}: block arm_roots disagrees with arm_root")
        if not _under(arm.arm_root, block_root) or not _under(arm.result_root, block_root):
            violations.append(f"{arm.experimental_arm}: arm/result root escapes block root")
        if not _under(arm.result_root, arm.arm_root):
            violations.append(f"{arm.experimental_arm}: result_root escapes arm_root")
        roots.append((arm, arm.arm_root))
        path = result_paths.get(arm.experimental_arm)
        if path is None:
            violations.append(f"{arm.experimental_arm}: explicit result path is missing")
            continue
        if not _under(path, arm.result_root):
            violations.append(f"{arm.experimental_arm}: result path escapes result_root")
        if arm.experimental_arm not in results:
            violations.append(f"{arm.experimental_arm}: result is missing")
            continue
        violations.extend(validate_arm_result(block, arm, results[arm.experimental_arm], path))
    for index, (left_arm, left_root) in enumerate(roots):
        for right_arm, right_root in roots[index + 1:]:
            if _same_root(left_root, right_root):
                violations.append(
                    f"{left_arm.experimental_arm}/{right_arm.experimental_arm}: shared root or alias")
    if block.purpose == "quality":
        if any(arm.endpoint_policy != "unique" for arm in block.arms):
            violations.append("quality block requires endpoint_policy='unique'")
        if len(canonical_endpoints) != len(set(canonical_endpoints)):
            violations.append("quality block has shared endpoint")
        intervals: list[tuple[str, datetime, datetime]] = []
        for arm in block.arms:
            local: list[str] = []
            start = _utc(arm.run_start_utc, f"{arm.experimental_arm}: run_start_utc", local)
            end = _utc(arm.run_end_utc, f"{arm.experimental_arm}: run_end_utc", local)
            violations.extend(local)
            if start is not None and end is not None:
                intervals.append((arm.experimental_arm, start, end))
        for index, (left_name, left_start, left_end) in enumerate(intervals):
            for right_name, right_start, right_end in intervals[index + 1:]:
                if max(left_start, right_start) < min(left_end, right_end):
                    violations.append(f"{left_name}/{right_name}: quality run intervals overlap")
    elif any(arm.endpoint_policy not in {"unique", "shared_allowed"} for arm in block.arms):
        violations.append("queue_stress block has invalid endpoint policy")
    return violations


def validate_block_quarantine(
    block: BlockExpectation, result_paths: Mapping[str, Path]
) -> list[str]:
    """Bounded, metadata-only quarantine check used before opening result JSON."""
    violations: list[str] = []
    for arm in block.arms:
        path = result_paths.get(arm.experimental_arm)
        if path is None:
            violations.append(f"{arm.experimental_arm}: explicit result path is missing")
            continue
        violations.extend(_quarantine_violations(block, arm, path))
    return violations


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        json.dump(payload, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def create_running_state(block: BlockExpectation, state_path: Path) -> None:
    atomic_write_json(state_path, {"block_id": block.block_id, "status": RUNNING_STATUS})


def write_complete_valid_summary(
    state_path: Path, block_id: str, summary: Mapping[str, Any]
) -> None:
    payload = dict(summary)
    payload.update({
        "block_id": block_id,
        "status": COMPLETE_VALID_STATUS,
        "promotion_ready": False,
    })
    atomic_write_json(state_path, payload)


def is_consumable_summary(state_path: Path, block_id: str) -> bool:
    try:
        summary = json.loads(state_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False
    return (isinstance(summary, Mapping) and summary.get("block_id") == block_id
            and summary.get("status") == COMPLETE_VALID_STATUS)
