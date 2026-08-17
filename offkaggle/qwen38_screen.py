#!/usr/bin/env python3
"""Quota-safe Qwen3.8 subset screen over one shared Modal vLLM server.

This is a screening tool, not a certification runner. Four isolated seven-game
arms share an aggregate concurrency of 28 and differ on exactly one sampling or
vision variable. The manifest is written before any network request.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping
import urllib.error
import urllib.parse
import urllib.request
import uuid

try:  # Direct execution puts offkaggle itself on sys.path.
    from qwen38_result_contract import (  # type: ignore[import-not-found]
        ArmExpectation,
        BlockExpectation,
        COMPLETE_VALID_STATUS,
        INELIGIBLE_PREFIX,
        INELIGIBLE_STATUS,
        ReplayAuthority,
        TEST_ONLY_REPLAY_AUTHORITY,
        _stable_file_identity,
        atomic_write_json,
        block_expectation_from_dict,
        build_summary_provenance,
        canonical_block_contract_sha256,
        canonical_contract_sha256,
        canonical_endpoint_fingerprint,
        complete_summary_projection,
        create_running_state,
        expectation_to_dict,
        production_replay_authority,
        strict_json_loads,
        validate_block_quarantine,
        validate_block_results,
        validate_manifest_contract,
        write_complete_valid_summary,
    )
except ModuleNotFoundError:  # Importlib tests load this file outside the package.
    from offkaggle.qwen38_result_contract import (
        ArmExpectation,
        BlockExpectation,
        COMPLETE_VALID_STATUS,
        INELIGIBLE_PREFIX,
        INELIGIBLE_STATUS,
        ReplayAuthority,
        TEST_ONLY_REPLAY_AUTHORITY,
        _stable_file_identity,
        atomic_write_json,
        block_expectation_from_dict,
        build_summary_provenance,
        canonical_block_contract_sha256,
        canonical_contract_sha256,
        canonical_endpoint_fingerprint,
        complete_summary_projection,
        create_running_state,
        expectation_to_dict,
        production_replay_authority,
        strict_json_loads,
        validate_block_quarantine,
        validate_block_results,
        validate_manifest_contract,
        write_complete_valid_summary,
    )

try:
    from run_wave import (  # type: ignore[import-not-found]
        environment_manifest_sha256,
        full_environment_ids,
        identity_code_hashes,
        identity_code_paths,
        REQUEST_CONTROL_ARM_GRID,
        registered_identity_config,
        resolve_environment_files,
        toolkit_revision,
        validated_server_identity_v1,
        validate_request_control_block,
        _git_common_dir,
    )
except ModuleNotFoundError:
    from offkaggle.run_wave import (
        environment_manifest_sha256,
        full_environment_ids,
        identity_code_hashes,
        identity_code_paths,
        REQUEST_CONTROL_ARM_GRID,
        registered_identity_config,
        resolve_environment_files,
        toolkit_revision,
        validated_server_identity_v1,
        validate_request_control_block,
        _git_common_dir,
    )

try:
    from qwen38_request_controls import RequestControls  # type: ignore[import-not-found]
except ModuleNotFoundError:
    from offkaggle.qwen38_request_controls import RequestControls

try:
    from replay_attestation import (  # type: ignore[import-not-found]
        ReplayValidation,
        revalidate_replay_sidecar_bound,
    )
except ModuleNotFoundError:
    from offkaggle.replay_attestation import (
        ReplayValidation,
        revalidate_replay_sidecar_bound,
    )


REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUNNER = REPO / "offkaggle/run_wave.py"
DEFAULT_RESULTS = REPO / "offkaggle/results"
QWEN38_MODEL = "Qwen/Qwen3.8-27B-FP8"
FOCUS_GAMES = ("ar25", "cd82", "sc25", "vc33", "ft09", "dc22", "tr87")
ARM_VALUES = REQUEST_CONTROL_ARM_GRID
MAX_AGGREGATE_CONCURRENCY = 28
MAX_INITIAL_PER_GAME_S = 3600
RESULT_FILENAME = "patch_closure_result.json"
REMAINING_GLOBAL_GATES = [
    "one-use finalist evaluation",
    "protected holdout decision",
    "GPU saturation and runtime attestation",
    "competition submission evidence",
]


def generate_arm_signer() -> Any:
    """Lazily construct an authority so legacy imports stay crypto-free."""
    try:
        from qwen38_attestation import generate_arm_signer as factory  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        from offkaggle.qwen38_attestation import generate_arm_signer as factory
    return factory()


def _validated_attestation_public_contract(
    contract: Mapping[str, object] | None,
) -> dict[str, object]:
    required = frozenset({
        "schema_version", "algorithm", "public_key", "key_id",
    })
    if type(contract) is not dict or len(contract) != len(required):
        raise ValueError("invalid attestation public contract")
    if any(type(key) is not str or key not in required for key in contract):
        raise ValueError("invalid attestation public contract")
    schema_version = contract.get("schema_version")
    algorithm = contract.get("algorithm")
    public_key = contract.get("public_key")
    key_id = contract.get("key_id")
    if (type(schema_version) is not int or schema_version != 1
            or type(algorithm) is not str or algorithm != "Ed25519"
            or type(public_key) is not str or len(public_key) != 64
            or type(key_id) is not str or len(key_id) != 64):
        raise ValueError("invalid attestation public contract")
    try:
        raw_public = bytes.fromhex(public_key)
    except ValueError:
        raise ValueError("invalid attestation public contract") from None
    if (len(raw_public) != 32
            or raw_public.hex() != public_key
            or key_id != key_id.lower()
            or hashlib.sha256(raw_public).hexdigest() != key_id):
        raise ValueError("invalid attestation public contract")
    return dict(contract)


def _discard_arm_authority(authority: object) -> None:
    try:
        authority.discard()  # type: ignore[attr-defined]
    except BaseException:
        pass


def _discard_arm_authorities(authorities: Mapping[str, object] | None) -> None:
    if authorities is None:
        return
    seen: set[int] = set()
    for authority in authorities.values():
        if id(authority) in seen:
            continue
        seen.add(id(authority))
        _discard_arm_authority(authority)


@dataclass(frozen=True)
class LaunchSpec:
    name: str
    argv: tuple[str, ...]
    env: dict[str, str]
    output_root: Path
    games: tuple[str, ...]
    clones: int
    concurrency: int
    per_game_s: int
    seed: int
    temperature: float
    upscale: int
    request_controls_v1: RequestControls | None = None
    endpoint: str = ""
    runner_arm: str = "shipped"
    attestation_public_contract: Mapping[str, object] | None = None


def validate_screen_budget(specs: list[LaunchSpec]) -> None:
    if len(specs) != 4:
        raise ValueError(f"screen requires exactly four arms, got {len(specs)}")
    aggregate = sum(spec.concurrency for spec in specs)
    if aggregate > MAX_AGGREGATE_CONCURRENCY:
        raise ValueError(
            f"aggregate concurrency {aggregate} exceeds {MAX_AGGREGATE_CONCURRENCY}")
    if len({spec.output_root for spec in specs}) != len(specs):
        raise ValueError("each arm must have a unique output root")
    for spec in specs:
        if spec.runner_arm not in {"shipped", "base", "stage1"}:
            raise ValueError(f"{spec.name}: runner arm is invalid")
        if spec.clones != len(FOCUS_GAMES) or spec.concurrency != spec.clones:
            raise ValueError(f"{spec.name}: expected seven clones at concurrency seven")
        if spec.games != FOCUS_GAMES:
            raise ValueError(f"{spec.name}: focus games drifted from the registered subset")
        if spec.per_game_s <= 0 or spec.per_game_s > MAX_INITIAL_PER_GAME_S:
            raise ValueError(
                f"{spec.name}: initial per-game time must be 1..{MAX_INITIAL_PER_GAME_S}s")
        if spec.env.get("ARC3_WAVE_SERVED_MODEL") != QWEN38_MODEL:
            raise ValueError(f"{spec.name}: served model is not exact Qwen3.8")


def build_screen_commands(
    *,
    python: Path,
    runner: Path,
    base_url: str,
    output_root: Path,
    seed: int,
    per_game_s: int = MAX_INITIAL_PER_GAME_S,
    runner_arm: str = "shipped",
) -> list[LaunchSpec]:
    base_url = base_url.rstrip("/")
    parsed_endpoint = urllib.parse.urlsplit(base_url)
    if parsed_endpoint.username is not None or parsed_endpoint.password is not None:
        raise ValueError("base URL must not contain credentials")
    if parsed_endpoint.query or parsed_endpoint.fragment:
        raise ValueError("base URL must not contain query parameters or fragments")
    if not base_url.endswith("/v1"):
        raise ValueError(f"base URL must end in /v1, got {base_url!r}")
    if per_game_s <= 0 or per_game_s > MAX_INITIAL_PER_GAME_S:
        raise ValueError(f"initial per-game time must be 1..{MAX_INITIAL_PER_GAME_S}s")
    if runner_arm not in {"shipped", "base", "stage1"}:
        raise ValueError("runner_arm must be shipped, base, or stage1")

    specs: list[LaunchSpec] = []
    games_arg = ",".join(FOCUS_GAMES)
    for name, request_controls_v1 in ARM_VALUES:
        arm_out = output_root / name
        argv = (
            str(python),
            str(runner),
            "--arm", runner_arm,
            "--base-url", base_url,
            "--clones", "7",
            "--concurrency", "7",
            "--per-game-s", str(per_game_s),
            "--games", games_arg,
            "--analyzer-temperature", "0.6",
            "--analyzer-seed", str(seed),
            "--multimodal-upscale", "4",
            "--out", str(arm_out),
            "--contract-manifest", str(output_root / "screen_manifest.json"),
            "--experimental-arm", name,
            "--skip-preflight",
        )
        specs.append(
            LaunchSpec(
                name=name,
                argv=argv,
                env={"ARC3_WAVE_SERVED_MODEL": QWEN38_MODEL},
                output_root=arm_out,
                games=FOCUS_GAMES,
                clones=7,
                concurrency=7,
                per_game_s=per_game_s,
                seed=seed,
                temperature=0.6,
                runner_arm=runner_arm,
                upscale=4,
                request_controls_v1=request_controls_v1,
                endpoint=base_url,
            )
        )
    validate_screen_budget(specs)
    return specs


def _arm_metrics(result: dict[str, Any]) -> dict[str, Any]:
    rows = list(result.get("rows") or [])
    scores = [float(row.get("score") or 0.0) for row in rows]
    levels = [int(row.get("levels_completed") or 0) for row in rows]
    actions = [int(row.get("actions_total") or 0) for row in rows]
    generated = [
        int((row.get("analyzer_tokens") or {}).get("generated") or 0) for row in rows
    ]
    return {
        "mean_score": sum(scores) / len(scores) if scores else 0.0,
        "completed_levels": sum(levels),
        "nonzero_games": sum(score > 0 for score in scores),
        "games_l1": sum(depth >= 1 for depth in levels),
        "games_l2": sum(depth >= 2 for depth in levels),
        "actions_total": sum(actions),
        "generated_tokens": sum(generated),
        "llm_turns": int((result.get("adoption") or {}).get("llm_turns") or 0),
    }


def _per_game(result: dict[str, Any]) -> dict[str, dict[str, float | int]]:
    return {
        str(row.get("source_id", row.get("source_game"))): {
            "score": float(row.get("score") or 0.0),
            "levels": int(row.get("levels_completed") or 0),
        }
        for row in result.get("rows") or []
    }


def _summarize_metrics(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Metrics only; intentionally cannot make a validity or promotion claim."""
    metrics: dict[str, dict[str, Any]] = {}
    per_game: dict[str, dict[str, dict[str, float | int]]] = {}
    for name in sorted(results):
        result = results[name]
        metrics[name] = _arm_metrics(result)
        per_game[name] = _per_game(result)

    paired: dict[str, dict[str, Any]] = {}
    control = per_game.get("control", {})
    if control:
        for name in sorted(set(results) - {"control"}):
            candidate = per_game.get(name, {})
            common = sorted(set(control) & set(candidate))
            score_deltas = [
                float(candidate[game]["score"]) - float(control[game]["score"])
                for game in common
            ]
            level_deltas = [
                int(candidate[game]["levels"]) - int(control[game]["levels"])
                for game in common
            ]
            paired[name] = {
                "n_games": len(common),
                "mean_score_delta": (
                    sum(score_deltas) / len(score_deltas) if score_deltas else 0.0),
                "completed_levels_delta": sum(level_deltas),
                "games_better_score": sum(delta > 0 for delta in score_deltas),
                "games_worse_score": sum(delta < 0 for delta in score_deltas),
            }

    return {
        "screen_type": "seven-game-subset-not-certification",
        "arms": metrics,
        "paired_vs_control": paired,
    }


def summarize_block(
    expectation: BlockExpectation, result_paths: dict[str, Path],
    replay_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Fail-closed production summary from an immutable manifest and paths."""
    replay_status = "not_run"
    replay_violations: list[str] = []
    global_violations: list[str] = validate_manifest_contract(
        expectation, expectation.block_root / "screen_manifest.json")
    replay_results: dict[str, Mapping[str, Any]] = {}
    replay_digests: dict[str, str] = {}
    replay_authority: ReplayAuthority | None = None
    if expectation.promotion_mode:
        if expectation.purpose == "queue_stress":
            global_violations.append("queue-stress screens are structurally non-promotion")
        expected_arms = {arm.experimental_arm for arm in expectation.arms}
        if replay_paths is None:
            replay_violations.append("promotion mode requires explicit replay sidecars")
            replay_status = "incomplete"
        else:
            missing = sorted(expected_arms - set(replay_paths))
            extra = sorted(set(replay_paths) - expected_arms)
            replay_violations.extend(f"missing replay sidecar: {name}" for name in missing)
            replay_violations.extend(f"extra replay sidecar: {name}" for name in extra)
            replay_status = "incomplete" if missing or extra else "complete"
            if not missing and not extra:
                try:
                    replay_authority = production_replay_authority()
                    environment_root = replay_authority.environments_dir
                    arcengine_version = replay_authority.arcengine_version
                    for arm in expectation.arms:
                        result_path = result_paths.get(arm.experimental_arm)
                        if result_path is None:
                            replay_violations.append(
                                f"{arm.experimental_arm}: explicit result path is missing")
                            continue
                        validation = revalidate_replay_sidecar_bound(
                                replay_path=replay_paths[arm.experimental_arm],
                                result_path=result_path,
                                benchmark_path=(result_path.parent /
                                                "taaf_harness_artifacts/benchmark.json"),
                                arm_root=arm.arm_root,
                                block_id=arm.block_id,
                                run_id=arm.run_id,
                                experimental_arm=arm.experimental_arm,
                                clone_map=arm.clone_map,
                                environments_dir=environment_root,
                                environment_seed=int(arm.config["seed"]),
                                environment_manifest_sha256=(
                                    replay_authority.environment_manifest_sha256),
                                toolkit_revision=replay_authority.toolkit_revision,
                                replay_code_path=replay_authority.replay_code_path,
                                arcengine_version=arcengine_version,
                            )
                        replay_violations.extend(
                            f"{arm.experimental_arm}: {item}"
                            for item in validation.violations)
                        if validation.result_payload is not None:
                            replay_results[arm.experimental_arm] = validation.result_payload
                        else:
                            replay_violations.append(
                                f"{arm.experimental_arm}: bound result snapshot is unavailable")
                        if validation.sidecar_sha256 is not None:
                            replay_digests[arm.experimental_arm] = validation.sidecar_sha256
                except (
                    ArithmeticError, ImportError, KeyError, OSError, RuntimeError,
                    TypeError, ValueError,
                ) as exc:
                    replay_violations.append(
                        f"replay dependency attestation failed:{type(exc).__name__}")
                if replay_violations:
                    replay_status = "invalid"
    quarantine = validate_block_quarantine(expectation, result_paths)
    if quarantine:
        return {
            "block_id": expectation.block_id,
            "status": "invalid",
            "promotion_ready": False,
            "replay_status": replay_status,
            "replay_sidecar_sha256": dict(sorted(replay_digests.items())),
            "remaining_global_gates": list(REMAINING_GLOBAL_GATES),
            "violations": [*global_violations, *replay_violations, *quarantine],
        }
    results: dict[str, dict[str, Any]] = {}
    read_errors: list[str] = []
    for arm in expectation.arms:
        if arm.experimental_arm in replay_results:
            results[arm.experimental_arm] = dict(replay_results[arm.experimental_arm])
            continue
        path = result_paths.get(arm.experimental_arm)
        if path is None:
            read_errors.append(f"{arm.experimental_arm}: explicit result path is missing")
            continue
        try:
            decoded = strict_json_loads(_stable_file_identity(path)[0])
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            read_errors.append(
                f"{arm.experimental_arm}: result_read_failed:{type(exc).__name__}")
            continue
        results[arm.experimental_arm] = decoded
    try:
        result_violations = validate_block_results(expectation, results, result_paths)
    except (ArithmeticError, TypeError, ValueError) as exc:
        result_violations = [f"result validation failed:{type(exc).__name__}"]
    violations = [
        *global_violations, *replay_violations, *read_errors,
        *result_violations,
    ]
    if violations:
        status = (INELIGIBLE_STATUS if all(
            item.startswith(INELIGIBLE_PREFIX) for item in violations
        ) else "invalid")
        return {
            "block_id": expectation.block_id,
            "status": status,
            "promotion_ready": False,
            "replay_status": replay_status,
            "replay_sidecar_sha256": dict(sorted(replay_digests.items())),
            "remaining_global_gates": list(REMAINING_GLOBAL_GATES),
            "violations": violations,
        }
    try:
        provenance = build_summary_provenance(
            expectation,
            manifest_path=expectation.block_root / "screen_manifest.json",
            result_paths=result_paths,
            replay_paths=replay_paths,
            replay_authority=replay_authority,
            results=results,
        )
    except (OSError, TypeError, ValueError) as exc:
        return {
            "block_id": expectation.block_id,
            "status": "invalid",
            "promotion_ready": False,
            "replay_status": replay_status,
            "replay_sidecar_sha256": dict(sorted(replay_digests.items())),
            "remaining_global_gates": list(REMAINING_GLOBAL_GATES),
            "violations": [f"summary provenance failed:{type(exc).__name__}"],
        }
    summary = complete_summary_projection(expectation, results, replay_digests)
    summary["provenance"] = provenance
    return summary


def build_block_expectation(
    specs: list[LaunchSpec], *, block_id: str | None = None, created_utc: str | None = None,
    server_identity_v1: object | None = None,
) -> BlockExpectation:
    """Pre-register a non-promotion queue-stress block before any launch."""
    _validate_launch_spec_roles(specs)
    server_identity = (
        None if server_identity_v1 is None
        else validated_server_identity_v1(server_identity_v1)
    )
    public_contracts: dict[str, dict[str, object]] = {}
    public_keys: set[str] = set()
    key_ids: set[str] = set()
    for spec in specs:
        if spec.attestation_public_contract is None:
            continue
        contract = _validated_attestation_public_contract(
            spec.attestation_public_contract)
        public_key = str(contract["public_key"])
        key_id = str(contract["key_id"])
        if public_key in public_keys or key_id in key_ids:
            raise ValueError("duplicate attestation public identity")
        public_keys.add(public_key)
        key_ids.add(key_id)
        public_contracts[spec.name] = contract
    created = created_utc or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    created_dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    environment = screen_environment_identity()
    by_stem = {game_id.split("-", 1)[0]: game_id
               for game_id in environment["full_game_ids"]}
    missing = [stem for stem in FOCUS_GAMES if stem not in by_stem]
    if missing:
        raise RuntimeError(f"environment manifest lacks focus game IDs: {missing}")
    source_ids = tuple(by_stem[stem] for stem in FOCUS_GAMES)
    environment_ids = tuple(environment["full_game_ids"])
    immutable_block_id = block_id or f"qwen38-{uuid.uuid4()}"
    runner_path = Path(specs[0].argv[1]) if specs else DEFAULT_RUNNER
    if not runner_path.is_absolute():
        runner_path = REPO / runner_path
    arms: list[ArmExpectation] = []
    for spec in specs:
        code_hashes = (
            identity_code_hashes(runner_path)
            if spec.runner_arm == "shipped"
            else identity_code_hashes(runner_path, arm=spec.runner_arm)
        )
        mandatory_hashes = {
            **code_hashes,
            "environment_manifest_sha256": environment["environment_manifest_sha256"],
            "toolkit_revision_sha256": hashlib.sha256(
                environment["toolkit_revision"].encode("utf-8")).hexdigest(),
        }
        start = created_dt
        end = start + timedelta(seconds=MAX_INITIAL_PER_GAME_S * 2)
        arms.append(ArmExpectation(
            experimental_arm=spec.name,
            runner_arm=spec.runner_arm,
            block_id=immutable_block_id,
            run_id=f"{immutable_block_id}-{spec.name}-{uuid.uuid4()}",
            source_ids=source_ids,
            environment_ids=environment_ids,
            clone_map=tuple((f"k{clone:03d}", source_id)
                            for clone, source_id in enumerate(source_ids)),
            geometry={"clones": spec.clones, "concurrency": spec.concurrency,
                      "per_game_s": spec.per_game_s, "games": list(spec.games)},
            model=QWEN38_MODEL,
            config=registered_identity_config(
                temperature=spec.temperature, seed=spec.seed, upscale=spec.upscale,
                per_game_s=spec.per_game_s, concurrency=spec.concurrency,
                **({} if spec.runner_arm == "shipped" else {"arm": spec.runner_arm}),
                **({"attestation_public_contract": public_contracts.get(spec.name)}
                   if spec.runner_arm == "stage1" else {}),
                request_controls_v1=spec.request_controls_v1,
                server_identity_v1=server_identity,
            ),
            mandatory_hashes=mandatory_hashes,
            arm_root=spec.output_root,
            result_root=spec.output_root,
            endpoint=spec.endpoint,
            endpoint_fingerprint=canonical_endpoint_fingerprint(spec.endpoint),
            endpoint_policy="shared_allowed",
            run_start_utc=start.isoformat().replace("+00:00", "Z"),
            run_end_utc=end.isoformat().replace("+00:00", "Z"),
        ))
    block = BlockExpectation(
        block_id=immutable_block_id,
        purpose="queue_stress",
        created_utc=created,
        block_root=specs[0].output_root.parent if specs else Path("."),
        arm_roots={arm.experimental_arm: arm.arm_root for arm in arms},
        environment_ids=environment_ids,
        arms=tuple(arms),
        allow_deadline_cancellation=False,
        promotion_mode=False,
    )
    validate_request_control_block(block)
    return block


def screen_environment_identity() -> dict[str, Any]:
    root = resolve_environment_files(REPO, _git_common_dir(REPO))
    return {
        "full_game_ids": full_environment_ids(root),
        "environment_manifest_sha256": environment_manifest_sha256(root),
        "toolkit_revision": toolkit_revision(),
    }


def load_server_identity_v1(path: Path) -> dict[str, object]:
    """Load a public preregistration file without echoing malformed content."""
    try:
        value = strict_json_loads(Path(path).read_bytes())
        return validated_server_identity_v1(value)
    except (OSError, TypeError, ValueError):
        raise ValueError("server identity is invalid") from None


def manifest_for(
    specs: list[LaunchSpec], expectation: BlockExpectation | None = None
) -> dict[str, Any]:
    expectation = expectation or build_block_expectation(specs)
    return {
        "schema_version": 2,
        "screen_type": "seven-game-subset-not-certification",
        "model": QWEN38_MODEL,
        "aggregate_concurrency": sum(spec.concurrency for spec in specs),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": [
            {
                **{
                    key: value for key, value in asdict(spec).items()
                    if value is not None
                },
                "argv": list(spec.argv),
                "output_root": str(spec.output_root),
                "games": list(spec.games),
            }
            for spec in specs
        ],
        "contract": expectation_to_dict(expectation),
        "block_contract_schema_version": 1,
        "block_contract_sha256": canonical_block_contract_sha256(expectation),
        "arm_contract_sha256": {
            arm.experimental_arm: canonical_contract_sha256(arm) for arm in expectation.arms
        },
    }


def write_manifest(
    output_root: Path, specs: list[LaunchSpec], *, server_identity_v1: object | None = None,
    expectation: BlockExpectation | None = None,
    parent_anchor_out: dict[str, str] | None = None,
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "screen_manifest.json"
    if expectation is None:
        expectation = build_block_expectation(
            specs, server_identity_v1=server_identity_v1)
    elif server_identity_v1 is not None:
        raise ValueError("prepared expectation cannot be combined with server identity")
    parent_anchor = canonical_block_contract_sha256(expectation)
    if parent_anchor_out is not None:
        parent_anchor_out["block_contract_sha256"] = parent_anchor
    create_running_state(expectation, output_root / "screen_summary.json")
    atomic_write_json(path, manifest_for(specs, expectation))
    return path


def load_block_expectation(block_root: Path) -> BlockExpectation:
    manifest_path = block_root / "screen_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        contract = manifest["contract"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeError(f"immutable contract manifest is unavailable: {exc}") from exc
    try:
        expectation = block_expectation_from_dict(contract)
        validate_request_control_block(expectation)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"immutable contract manifest is malformed: {exc}") from exc
    expected_digest = canonical_block_contract_sha256(expectation)
    if manifest.get("schema_version") != 2:
        raise RuntimeError("immutable manifest schema version is invalid")
    if manifest.get("block_contract_schema_version") != 1:
        raise RuntimeError("immutable block contract schema version is invalid")
    if manifest.get("block_contract_sha256") != expected_digest:
        raise RuntimeError("immutable block contract digest does not match contract payload")
    if expectation.block_root.resolve(strict=False) != block_root.resolve(strict=False):
        raise RuntimeError("immutable contract block_root does not match --summarize root")
    return expectation


def parse_result_paths(raw_paths: list[str] | None, expectation: BlockExpectation) -> dict[str, Path]:
    """Parse the explicit ARM=PATH CLI contract; no recursive result search."""
    paths: dict[str, Path] = {}
    for raw in raw_paths or []:
        name, separator, raw_path = raw.partition("=")
        if not separator or not name or not raw_path:
            raise ValueError(f"--result must be ARM=PATH, got {raw!r}")
        if name in paths:
            raise ValueError(f"duplicate explicit result path for {name}")
        paths[name] = Path(raw_path)
    expected_names = {arm.experimental_arm for arm in expectation.arms}
    if set(paths) != expected_names:
        raise ValueError(
            f"explicit result paths must match manifest arms; got={sorted(paths)} "
            f"expected={sorted(expected_names)}")
    return paths


def parse_replay_paths(
    raw_paths: list[str] | None, expectation: BlockExpectation,
) -> dict[str, Path] | None:
    """Parse an explicit exact ARM=PATH replay mapping; never discover sidecars."""
    if raw_paths is None:
        return None
    paths: dict[str, Path] = {}
    by_name = {arm.experimental_arm: arm for arm in expectation.arms}
    for raw in raw_paths:
        name, separator, raw_path = raw.partition("=")
        if not separator or not name or not raw_path:
            raise ValueError(f"--replay must be ARM=PATH, got {raw!r}")
        if name in paths:
            raise ValueError(f"duplicate explicit replay path for {name}")
        paths[name] = Path(raw_path)
    if set(paths) != set(by_name):
        raise ValueError(
            f"explicit replay paths must match manifest arms; got={sorted(paths)} "
            f"expected={sorted(by_name)}")
    for name, path in paths.items():
        try:
            path.resolve(strict=False).relative_to(
                by_name[name].arm_root.resolve(strict=False))
        except ValueError as exc:
            raise ValueError(
                f"explicit replay path for {name} escapes declared arm root") from exc
    return paths


def preflight_qwen38(base_url: str, token: str, timeout_s: float = 3600) -> None:
    base = base_url.rstrip("/")
    deadline = time.monotonic() + timeout_s
    last: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=600) as response:
                models = json.loads(response.read()).get("data", [])
            ids = [item.get("id") for item in models]
            if ids != [QWEN38_MODEL] and QWEN38_MODEL not in ids:
                raise RuntimeError(f"endpoint serves {ids}, expected {QWEN38_MODEL}")
            break
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last = exc
            print(f"[screen] endpoint not ready ({exc!r}); retrying in 15s", flush=True)
            time.sleep(15)
    else:
        raise TimeoutError(f"Qwen3.8 endpoint did not become ready: {last!r}")

    payload = {
        "model": QWEN38_MODEL,
        "messages": [{
            "role": "user",
            "content": "Call the python tool exactly once with code that prints the word ok.",
        }],
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": True},
        "tools": [{
            "type": "function",
            "function": {
                "name": "python",
                "description": "Run Python code.",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            },
        }],
        "tool_choice": "required",
    }
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode(),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        body = json.loads(response.read())
    tool_calls = body["choices"][0]["message"].get("tool_calls") or []
    if len(tool_calls) != 1 or tool_calls[0].get("function", {}).get("name") != "python":
        raise RuntimeError(f"Qwen3.8 tool-call smoke failed: {tool_calls!r}")
    print("[screen] exact Qwen3.8 model and Python tool transport: OK", flush=True)


def _validated_launch_anchor(
    value: str | None, *, required: bool,
) -> str | None:
    if type(required) is not bool:
        raise ValueError("parent anchor requirement is invalid")
    if value is None:
        if required:
            raise ValueError("parent anchor is required")
        return None
    if (type(value) is not str or len(value) != 64 or value == "0" * 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise ValueError("parent anchor is invalid")
    return value


def preflight_host(
    spec: LaunchSpec, expected_block_contract_sha256: str | None = None, *,
    require_parent_anchor: bool = False,
) -> None:
    """Exercise the exact runner/interpreter before waking remote GPU compute."""
    parent_anchor = _validated_launch_anchor(
        expected_block_contract_sha256, required=require_parent_anchor)
    env = os.environ.copy()
    env.update(spec.env)
    runtime_argv = list(spec.argv)
    if parent_anchor is not None:
        runtime_argv.extend([
            "--expected-block-contract-sha256", parent_anchor,
        ])
    runtime_argv.append("--host-check")
    completed = subprocess.run(
        runtime_argv,
        cwd=REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "local runner host preflight failed before GPU launch:\n"
            + completed.stdout)
    print("[screen] local runner host preflight: OK", flush=True)


def _run_legacy_block(
    specs: list[LaunchSpec], expected_block_contract_sha256: str | None,
) -> dict[str, int]:
    processes: dict[str, tuple[subprocess.Popen[str], Any]] = {}
    try:
        for spec in specs:
            spec.output_root.mkdir(parents=True, exist_ok=True)
            log_handle = (spec.output_root / "screen_runner.log").open(
                "w", encoding="utf-8")
            env = os.environ.copy()
            env.update(spec.env)
            runtime_argv = list(spec.argv)
            if expected_block_contract_sha256 is not None:
                runtime_argv.extend([
                    "--expected-block-contract-sha256",
                    expected_block_contract_sha256,
                ])
            process = subprocess.Popen(
                runtime_argv,
                cwd=REPO,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            processes[spec.name] = (process, log_handle)
            print(f"[screen] launched {spec.name} pid={process.pid}", flush=True)
        statuses = {}
        for name, (process, _) in processes.items():
            statuses[name] = process.wait()
            print(f"[screen] {name} exited rc={statuses[name]}", flush=True)
        return statuses
    finally:
        failed = any(process.poll() not in (None, 0) for process, _ in processes.values())
        if failed:
            for process, _ in processes.values():
                if process.poll() is None:
                    process.terminate()
        for _, handle in processes.values():
            handle.close()


def _write_seed_exact(write_fd: int, seed: bytearray) -> None:
    offset = 0
    interrupts = 0
    while offset < len(seed):
        try:
            written = os.write(write_fd, memoryview(seed)[offset:])
        except InterruptedError:
            interrupts += 1
            if interrupts > 4:
                raise OSError("seed write interrupted") from None
            continue
        if type(written) is not int or written <= 0:
            raise OSError("seed write made no progress")
        offset += written


def _validate_signing_authorities(
    specs: list[LaunchSpec], signing_authorities: Mapping[str, object],
) -> None:
    expected = {spec.name for spec in specs if spec.attestation_public_contract is not None}
    if set(signing_authorities) != expected:
        raise ValueError("signing authority mapping must exactly match participating arms")
    seen_authorities: set[int] = set()
    seen_public: set[str] = set()
    seen_key_ids: set[str] = set()
    for spec in specs:
        if spec.name not in expected:
            continue
        authority = signing_authorities[spec.name]
        try:
            observed = _validated_attestation_public_contract(
                authority.public_contract())  # type: ignore[attr-defined]
            expected_contract = _validated_attestation_public_contract(
                spec.attestation_public_contract)
        except BaseException:
            raise ValueError("signing authority public contract is invalid") from None
        if observed != expected_contract:
            raise ValueError("signing authority does not match public contract")
        public_key = str(observed["public_key"])
        key_id = str(observed["key_id"])
        if (id(authority) in seen_authorities or public_key in seen_public
                or key_id in seen_key_ids):
            raise ValueError("duplicate signing authority")
        seen_authorities.add(id(authority))
        seen_public.add(public_key)
        seen_key_ids.add(key_id)


def _validate_launch_spec_roles(specs: list[LaunchSpec]) -> None:
    roles = {spec.runner_arm for spec in specs}
    has_stage1 = "stage1" in roles
    has_legacy = bool(roles.intersection({"shipped", "base"}))
    if has_stage1 and has_legacy:
        raise ValueError("mixed Stage1 and legacy LaunchSpec roles are invalid")
    for spec in specs:
        if spec.runner_arm == "stage1":
            if spec.attestation_public_contract is None:
                raise ValueError("Stage1 LaunchSpec requires a public contract")
            _validated_attestation_public_contract(
                spec.attestation_public_contract)
        elif spec.runner_arm in {"shipped", "base"}:
            if spec.attestation_public_contract is not None:
                raise ValueError("legacy LaunchSpec rejects an attestation contract")
        else:
            raise ValueError("LaunchSpec runner role is invalid")


def run_block(
    specs: list[LaunchSpec],
    *,
    expected_block_contract_sha256: str | None = None,
    require_parent_anchor: bool = False,
    signing_authorities: Mapping[str, object] | None = None,
) -> dict[str, int]:
    parent_anchor = _validated_launch_anchor(
        expected_block_contract_sha256, required=require_parent_anchor)
    try:
        _validate_launch_spec_roles(specs)
    except BaseException:
        _discard_arm_authorities(signing_authorities)
        raise ValueError("LaunchSpec role/contract validation failed") from None
    participating = [
        spec for spec in specs if spec.attestation_public_contract is not None
    ]
    if not participating and signing_authorities is None:
        return _run_legacy_block(specs, parent_anchor)
    authorities = signing_authorities if signing_authorities is not None else {}
    try:
        _validate_signing_authorities(specs, authorities)
    except BaseException:
        _discard_arm_authorities(authorities)
        raise ValueError("signing authority mapping is invalid") from None

    processes: dict[str, tuple[subprocess.Popen[str], Any]] = {}
    status: dict[str, int] = {}
    phase = "launch"
    try:
        for spec in specs:
            if spec.attestation_public_contract is None:
                raise ValueError("mixed legacy and attested launch specs are unsupported")
            spec.output_root.mkdir(parents=True, exist_ok=True)
            log_handle = None
            read_fd: int | None = None
            write_fd: int | None = None
            process: subprocess.Popen[str] | None = None
            seed: bytearray | None = None
            try:
                log_handle = (spec.output_root / "screen_runner.log").open(
                    "w", encoding="utf-8")
                read_fd, write_fd = os.pipe()
                runtime_argv = list(spec.argv)
                if parent_anchor is not None:
                    runtime_argv.extend([
                        "--expected-block-contract-sha256", parent_anchor,
                    ])
                runtime_argv.extend(["--attestation-seed-fd", str(read_fd)])
                process = subprocess.Popen(
                    runtime_argv,
                    cwd=REPO,
                    env={**os.environ, **spec.env},
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                    close_fds=True,
                    pass_fds=(read_fd,),
                )
                processes[spec.name] = (process, log_handle)
                log_handle = None
                owned_read_fd = read_fd
                read_fd = None
                os.close(owned_read_fd)
                phase = "seed"
                seed = authorities[spec.name].raw_seed_once()  # type: ignore[attr-defined]
                if type(seed) is not bytearray or len(seed) != 32:
                    raise OSError("authority returned invalid seed")
                _write_seed_exact(write_fd, seed)
                print(f"[screen] launched {spec.name} pid={process.pid}", flush=True)
                phase = "launch"
            finally:
                if seed is not None:
                    try:
                        seed[:] = b"\x00" * len(seed)
                    except BaseException:
                        pass
                    seed = None
                if read_fd is not None:
                    owned_read_fd = read_fd
                    read_fd = None
                    try:
                        os.close(owned_read_fd)
                    except OSError:
                        pass
                if write_fd is not None:
                    owned_write_fd = write_fd
                    write_fd = None
                    try:
                        os.close(owned_write_fd)
                    except OSError:
                        pass
                if log_handle is not None:
                    log_handle.close()

        for name, (process, _) in processes.items():
            phase = "wait"
            result = process.wait()
            status[name] = result
            print(f"[screen] {name} exited rc={result}", flush=True)
            if result != 0:
                for other_name, (other, _) in processes.items():
                    if other_name != name and other.poll() is None:
                        other.terminate()
                        status[other_name] = other.wait()
                break
        return status
    except BaseException:
        for process, _ in processes.values():
            try:
                if process.poll() is None:
                    process.terminate()
                process.wait()
            except BaseException:
                pass
        if phase == "seed":
            raise RuntimeError("arm seed transfer failed") from None
        if phase == "wait":
            raise RuntimeError("child wait failed") from None
        raise RuntimeError("arm launch failed") from None
    finally:
        _discard_arm_authorities(authorities)
        for _, handle in processes.values():
            handle.close()


def find_arm_result(arm_root: Path, runner_arm: str = "shipped") -> Path:
    if runner_arm not in {"shipped", "base", "stage1"}:
        raise ValueError("runner_arm must be shipped, base, or stage1")
    matches = sorted(arm_root.glob(f"*-{runner_arm}/{RESULT_FILENAME}"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one result under {arm_root}, found {matches}")
    return matches[0]


def load_results(block_root: Path) -> dict[str, dict[str, Any]]:
    results = {}
    for name, _ in ARM_VALUES:
        path = find_arm_result(block_root / name)
        results[name] = json.loads(path.read_text(encoding="utf-8"))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run-block", action="store_true")
    mode.add_argument("--summarize", type=Path, metavar="BLOCK_ROOT")
    parser.add_argument(
        "--result", action="append", metavar="ARM=PATH",
        help="explicit result path for one manifest arm; required with --summarize",
    )
    parser.add_argument(
        "--replay", action="append", metavar="ARM=PATH",
        help="explicit replay sidecar for one manifest arm; no implicit discovery",
    )
    parser.add_argument("--base-url", default="")
    parser.add_argument(
        "--server-identity", type=Path,
        help="pre-registered public server identity JSON; omission retains legacy ineligibility",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--seed", type=int, default=38101)
    parser.add_argument("--per-game-s", type=int, default=MAX_INITIAL_PER_GAME_S)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    parser.add_argument(
        "--runner-arm", choices=("shipped", "base", "stage1"), default="shipped")
    parser.add_argument("--preflight-timeout", type=float, default=3600)
    args = parser.parse_args(argv)

    if args.summarize is not None:
        expectation = load_block_expectation(args.summarize)
        try:
            result_paths = parse_result_paths(args.result, expectation)
            replay_paths = parse_replay_paths(args.replay, expectation)
        except ValueError as exc:
            parser.error(str(exc))
        summary = summarize_block(expectation, result_paths, replay_paths)
        if summary["status"] == COMPLETE_VALID_STATUS:
            write_complete_valid_summary(
                args.summarize / "screen_summary.json", expectation.block_id, summary)
        else:
            atomic_write_json(args.summarize / "screen_summary.json", summary)
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] == COMPLETE_VALID_STATUS else 2

    if not args.base_url:
        parser.error("--base-url is required for --dry-run/--run-block")
    server_identity_v1 = None
    if args.server_identity is not None:
        try:
            server_identity_v1 = load_server_identity_v1(args.server_identity)
        except ValueError as exc:
            parser.error(str(exc))
    output_root = args.output_root or (
        DEFAULT_RESULTS / f"qwen38-screen-{time.strftime('%Y%m%d-%H%M%S')}")
    specs = build_screen_commands(
        python=args.python,
        runner=args.runner,
        base_url=args.base_url,
        output_root=output_root,
        seed=args.seed,
        per_game_s=args.per_game_s,
        runner_arm=args.runner_arm,
    )
    authorities: dict[str, object] | None = None
    if args.runner_arm == "stage1":
        authorities = {}
        try:
            for spec in specs:
                authorities[spec.name] = generate_arm_signer()
            specs = [
                replace(
                    spec,
                    attestation_public_contract=authorities[spec.name].public_contract(),  # type: ignore[attr-defined]
                )
                for spec in specs
            ]
        except BaseException:
            _discard_arm_authorities(authorities)
            raise RuntimeError("attestation authority preparation failed") from None
    try:
        try:
            parent_anchor_out: dict[str, str] = {}
            manifest_path = write_manifest(
                output_root, specs, server_identity_v1=server_identity_v1,
                parent_anchor_out=parent_anchor_out,
            )
            parent_anchor = parent_anchor_out.get("block_contract_sha256")
            if parent_anchor is None:
                raise RuntimeError("manifest publisher omitted parent anchor")
            expectation = load_block_expectation(output_root)
            if (type(expectation) is BlockExpectation
                    and canonical_block_contract_sha256(expectation) != parent_anchor):
                raise RuntimeError("published manifest differs from parent anchor")
        except BaseException:
            if authorities is None:
                raise
            raise RuntimeError("manifest preparation failed") from None
        print(f"[screen] manifest: {manifest_path}")
        if args.dry_run:
            print(json.dumps(manifest_for(specs, expectation), indent=2))
            return 0

        token = os.environ.get("ARC3_VLLM_TOKEN", "")
        if not token:
            parser.error("ARC3_VLLM_TOKEN is required for --run-block")
        try:
            preflight_host(
                specs[0], parent_anchor,
                require_parent_anchor=server_identity_v1 is not None,
            )
            preflight_qwen38(args.base_url, token, timeout_s=args.preflight_timeout)
        except BaseException:
            if authorities is None:
                raise
            raise RuntimeError("screen preflight failed") from None
        statuses = (
            run_block(
                specs, expected_block_contract_sha256=parent_anchor,
                require_parent_anchor=server_identity_v1 is not None,
                signing_authorities=authorities,
            )
            if authorities is not None else run_block(
                specs, expected_block_contract_sha256=parent_anchor,
                require_parent_anchor=server_identity_v1 is not None,
            )
        )
        if any(status != 0 for status in statuses.values()):
            print(f"[screen] failed arm statuses: {statuses}", file=sys.stderr)
            return 2
        result_paths = {
            arm.experimental_arm: find_arm_result(arm.arm_root, arm.runner_arm)
            for arm in expectation.arms
        }
        summary = summarize_block(expectation, result_paths)
        if summary["status"] == COMPLETE_VALID_STATUS:
            write_complete_valid_summary(
                output_root / "screen_summary.json", expectation.block_id, summary)
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] == COMPLETE_VALID_STATUS else 2
    finally:
        _discard_arm_authorities(authorities)


if __name__ == "__main__":
    raise SystemExit(main())
