#!/usr/bin/env python3
"""Off-Kaggle wave runner — ONE patch-closure arm at the frozen eval geometry
against a REMOTE exact-fidelity vLLM endpoint (offkaggle/modal_vllm_serve.py).

This is submission/_ab_patch_closure/dry_run_shipped.py with the mock brain
replaced by the remote endpoint and the mock geometry replaced by the
registered one: the REAL duck harness (scratchpad/taaf_scored_ref bundle), the
REAL CompetitionArcadeServer over environment_files, the REAL pc_driver, the
REAL pickled scored solver (benchmark_initial.pkl: concurrency 28,
max_runtime_s_per_game 7920, analyzer_timeout 900, max_actions_per_game None),
and the REAL behavioural probe. Results are pc_driver's own
patch_closure_result.json, written under offkaggle/results/<ts>-<arm>/ so
classify_shipped.py reads them unchanged.

Arms (one PROCESS per arm — patches are process-global monkey-patches, so the
shipped arm must run in a process that never loads duck_patches):
  shipped — duck-base v2 semantics: NO patch layer, NO TAAF_* pins. The
            builder's exact SHIPPED_PRELUDE is exec'd into the driver
            namespace (the notebook seam) and the clean-process anti-apply
            guard runs first.
  base    — the settled patched comparator: duck_patches loaded EXACTLY as
            the kernel loads it (source exec, no __file__), apply_all with
            the expected-SKIP assertions, BASE_ENV pinned.

Auth: the duck harness natively sends `Authorization: Bearer <key>` on every
analyzer call when LOCAL_ANALYZER_API_KEY is set (tool_agent._headers ->
build_headers). pc_driver's serving probe hits /models WITHOUT auth — the
Modal proxy exempts GET /v1/models for exactly that reason.

Run:
    .venv/bin/python offkaggle/run_wave.py --arm shipped \
        --base-url https://<you>--arc3-vllm-serve.modal.run/v1 \
        --token "$ARC3_VLLM_TOKEN"
    .venv/bin/python offkaggle/run_wave.py --arm base ...  # fresh process

Then classify the pair:
    .venv/bin/python submission/_ab_patch_closure/classify_shipped.py \
        offkaggle/results/<ts>-shipped/patch_closure_result.json \
        offkaggle/results/<ts>-base/patch_closure_result.json

NOTE ON DERATING: --concurrency/--per-game-s/--clones exist for diagnostics,
but the recorded geometry is always the REALIZED one — classify_shipped
refuses any pair whose geometry differs from the registered
{28 clones, 7920 s, concurrency 28} (unless both arms are dry runs). A derated
wave is a plumbing check, never a certification.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import functools
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import pickle
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

try:
    from qwen38_request_controls import (  # type: ignore[import-not-found]
        RequestControls,
        canonical_request_controls_json,
        request_controls_from_dict,
        request_controls_to_dict,
    )
except ModuleNotFoundError:
    from offkaggle.qwen38_request_controls import (
        RequestControls,
        canonical_request_controls_json,
        request_controls_from_dict,
        request_controls_to_dict,
    )

REPO = Path(__file__).resolve().parents[1]
AB = REPO / "submission/_ab_patch_closure"
RIG = REPO / "submission/_rig"
TAAF_ROOT = REPO / "scratchpad/taaf_scored_ref"
TOOLKIT = REPO / "reference/arc-agi-toolkit"
DEFAULT_OUT = REPO / "offkaggle/results"

RESULT_FILENAME = "patch_closure_result.json"  # pc_driver's own artifact name
DEADLINE_REPORT_FILENAME = "deadline_policy_report.json"
ARMS = ("shipped", "base", "stage1")
_ATTESTATION_UNSET = object()
_RUNNER_SETUP_FAILED = object()
_RUNNER_EXECUTION_FAILED = object()


def read_one_shot_signer(fd: int, expected: Mapping[str, object]) -> object:
    """Lazy crypto boundary used only by explicit Stage1 protocol runs."""
    try:
        from offkaggle.qwen38_attestation import read_one_shot_signer as reader
    except ModuleNotFoundError:
        from qwen38_attestation import read_one_shot_signer as reader  # type: ignore[import-not-found]
    return reader(fd, expected)


class _Stage1SignerOwner:
    __slots__ = ("_signer",)

    def __init__(self, signer: object) -> None:
        self._signer: object | None = signer

    def __repr__(self) -> str:
        return "<_Stage1SignerOwner>"

    def sign(self, payload: Mapping[str, object]) -> dict[str, object]:
        signer = self._signer
        if signer is None:
            raise RuntimeError("signer already used") from None
        return signer.sign(payload)  # type: ignore[attr-defined,no-any-return]

    def discard(self) -> None:
        signer = self._signer
        self._signer = None
        if signer is None:
            return
        try:
            signer.discard()  # type: ignore[attr-defined]
        except BaseException:
            pass
        signer = None

# Candidate sensitivity inputs for the local observation sidecar.  These do
# not alter the scored notebook or its registered no-soft-end-time policy.
LOCAL_DEADLINE_TOTAL_S = 32_400.0
LOCAL_SETUP_RESERVE_S = 900.0
LOCAL_FINALIZATION_RESERVE_S = 300.0
LOCAL_REQUEST_RESERVE_S = 900.0
LOCAL_TOOL_RESERVE_S = 30.0
LOCAL_CANCELLATION_GRACE_S = 60.0

# ARC3_WAVE_SERVED_MODEL overrides for candidate-brain waves (e.g. the
# Qwen3.8 arm on arc3-vllm38, 2026-08-15). Default = the scored contract;
# test_offkaggle.py pins the default, not the override.
SERVED_MODEL_NAME = os.environ.get(
    "ARC3_WAVE_SERVED_MODEL", "vrfai/Qwen3.6-27B-FP8")

# ---------------------------------------------------------------------------
# The scored analyzer env block, copied FAITHFULLY from the setup_env dict in
# `git show HEAD:scratchpad/taaf_scored_ref/setup_commands.json` (test-pinned
# by test_offkaggle.py against that blob). Two deliberate deviations, both
# structural, zero behavioural:
#   * PYTHONPATH is omitted — in the blob it prepends the Kaggle wheelhouse
#     target dir; locally the .venv provides the packages.
#   * LOCAL_ANALYZER_BASE_URL / OPENAI_BASE_URL are set at runtime from
#     --base-url (in the blob they point at the kernel-local vLLM).
# ---------------------------------------------------------------------------
SETUP_ENV = {
    "USE_TF": "0",
    "TRANSFORMERS_NO_TF": "1",
    "TRANSFORMERS_NO_TORCHVISION": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "LOCAL_ANALYZER_PROVIDER": "vllm",
    "OPENAI_PROVIDER": "vllm",
    "LOCAL_ANALYZER_MODEL_ID": SERVED_MODEL_NAME,
    "INFERENCE_ANALYZER_MODEL": SERVED_MODEL_NAME,
    "LOCAL_ANALYZER_APP_NAME": "ARC3 Agent Harness",
    "LOCAL_ANALYZER_CONTEXT_WINDOW": "32768",
    "LOCAL_ANALYZER_MAX_OUTPUT": "0",
    "LOCAL_ANALYZER_TOOL_STEPS": "0",
    "LOCAL_ANALYZER_TOOL_TIMEOUT": "30",
    "LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS": "1024",
    "LOCAL_ANALYZER_YIELD_SECONDS": "60",
    "LOCAL_ANALYZER_TEMPERATURE": "0.6",
    "LOCAL_ANALYZER_TOP_P": "0.95",
    "LOCAL_ANALYZER_TOP_K": "20",
    "LOCAL_ANALYZER_ENABLE_THINKING": "true",
    "MULTIMODAL_CONTEXT": "current_grid",
    "MULTIMODAL_UPSCALE": "4",
}
# Keys of the blob's setup_env this runner fills at runtime instead:
OVERRIDDEN_AT_RUNTIME = ("LOCAL_ANALYZER_BASE_URL", "OPENAI_BASE_URL")
# Keys of the blob's setup_env deliberately not reproduced locally:
SETUP_ENV_EXCLUDED = ("PYTHONPATH",)

EXPERIMENT_ENV_KEYS = frozenset({
    "LOCAL_ANALYZER_TEMPERATURE",
    "LOCAL_ANALYZER_SEED",
    "MULTIMODAL_UPSCALE",
})
QWEN38_MODEL_NAME = "Qwen/Qwen3.8-27B-FP8"
QWEN38_MODEL_REVISION = "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
REQUEST_CONTROLS_V1_ENV = "LOCAL_ANALYZER_REQUEST_CONTROLS_V1"
_REQUEST_CONTROLS_V1_KEY = "request_controls_v1"
REQUEST_CONTROL_ARM_GRID = (
    ("A", RequestControls(True, "inherit", None, "disabled", 512)),
    ("B", RequestControls(True, "medium", None, "disabled", 512)),
    ("C", RequestControls(True, "inherit", 8192, "disabled", 512)),
    ("D", RequestControls(True, "medium", 8192, "disabled", 512)),
)


def validated_server_identity_v1(value: object) -> dict[str, object]:
    """Validate the pre-registered, public server identity without coercion."""
    required = {
        "model_revision", "tokenizer_sha256", "chat_template_sha256",
        "runtime_versions", "reasoning_parser", "tool_parser",
        "default_chat_template_kwargs", "max_model_len", "kv_cache_dtype", "mtp",
    }
    if (type(value) is not dict or set(value) != required
            or any(type(key) is not str for key in value)):
        raise ValueError("server identity is invalid")
    digest = lambda item: (type(item) is str and len(item) == 64
                           and all(char in "0123456789abcdef" for char in item))
    runtime = value.get("runtime_versions")
    kwargs = value.get("default_chat_template_kwargs")
    mtp = value.get("mtp")
    if (type(value.get("model_revision")) is not str
            or value.get("model_revision") != QWEN38_MODEL_REVISION
            or not digest(value.get("tokenizer_sha256"))
            or not digest(value.get("chat_template_sha256"))
            or type(runtime) is not dict
            or any(type(key) is not str for key in runtime)
            or any(type(item) is not str for item in runtime.values())
            or runtime != {
                "vllm": "0.19.0", "torch": "2.10.0", "flashinfer": "0.6.6"}
            or type(value.get("reasoning_parser")) is not str
            or value.get("reasoning_parser") != "qwen3"
            or type(value.get("tool_parser")) is not str
            or value.get("tool_parser") != "qwen3_coder"
            or type(kwargs) is not dict
            or any(type(key) is not str for key in kwargs)
            or set(kwargs) != {"preserve_thinking"}
            or kwargs.get("preserve_thinking") is not True
            or type(value.get("max_model_len")) is not int
            or value.get("max_model_len") != 65536
            or type(value.get("kv_cache_dtype")) is not str
            or value.get("kv_cache_dtype") != "auto"
            or type(mtp) is not dict
            or any(type(key) is not str for key in mtp)
            or set(mtp) != {"enabled", "num_speculative_tokens"}
            or mtp.get("enabled") is not False
            or type(mtp.get("num_speculative_tokens")) is not int
            or mtp.get("num_speculative_tokens") != 0):
        raise ValueError("server identity is invalid")
    return {
        "model_revision": value["model_revision"],
        "tokenizer_sha256": value["tokenizer_sha256"],
        "chat_template_sha256": value["chat_template_sha256"],
        "runtime_versions": dict(runtime),
        "reasoning_parser": value["reasoning_parser"],
        "tool_parser": value["tool_parser"],
        "default_chat_template_kwargs": dict(kwargs),
        "max_model_len": value["max_model_len"],
        "kv_cache_dtype": value["kv_cache_dtype"],
        "mtp": dict(mtp),
    }


def request_controls_v1_from_manifest_config(config: object) -> RequestControls | None:
    """Parse the optional manifest control without accepting copied or loose data."""
    if type(config) is not dict:
        raise ValueError("manifest config must be an exact dict")
    if _REQUEST_CONTROLS_V1_KEY not in config:
        return None
    control = request_controls_from_dict(config[_REQUEST_CONTROLS_V1_KEY])
    if not control.enabled:
        raise ValueError("manifest request-control must be enabled when present")
    return control


def validate_request_control_block(block: object) -> None:
    """Fail closed when a controlled A/B/C/D manifest is altered or incomplete."""
    arms = getattr(block, "arms", None)
    if type(arms) is not tuple:
        raise ValueError("request-control manifest arms are invalid")
    names = tuple(getattr(arm, "experimental_arm", None) for arm in arms)
    grid = dict(REQUEST_CONTROL_ARM_GRID)
    uses_grid_names = bool(set(names).intersection(grid))
    has_controls = any(
        type(getattr(arm, "config", None)) is dict
        and _REQUEST_CONTROLS_V1_KEY in arm.config
        for arm in arms
    )
    identity_values = [
        arm.config.get("server_identity_v1")
        for arm in arms
        if type(getattr(arm, "config", None)) is dict
        and "server_identity_v1" in arm.config
    ]
    if identity_values:
        if len(identity_values) != len(arms):
            raise ValueError("server identity is invalid")
        validated = [validated_server_identity_v1(value) for value in identity_values]
        if any(value != validated[0] for value in validated[1:]):
            raise ValueError("server identity is invalid")
    if not uses_grid_names and not has_controls:
        return
    if names != tuple(grid):
        raise ValueError("request-control block must contain the exact A/B/C/D arms")
    for arm_name, expected in REQUEST_CONTROL_ARM_GRID:
        arm = next(arm for arm in arms if arm.experimental_arm == arm_name)
        observed = request_controls_v1_from_manifest_config(arm.config)
        if observed != expected:
            raise ValueError(f"{arm_name}: request-control identity differs from frozen grid")


def endpoint_fingerprint(url: str) -> dict[str, str]:
    try:
        from qwen38_result_contract import canonical_endpoint_fingerprint
    except ModuleNotFoundError:
        from offkaggle.qwen38_result_contract import canonical_endpoint_fingerprint
    return canonical_endpoint_fingerprint(url)


def validate_cli_endpoint(url: str, expected: dict[str, str]) -> str:
    if endpoint_fingerprint(url) != expected:
        raise ValueError("--base-url does not match immutable manifest endpoint")
    if expected.get("path") != "/v1":
        raise ValueError("--base-url canonical path must be /v1")
    return url


def _official_games() -> tuple[str, ...]:
    if "patch_closure_config" not in sys.modules and str(AB) not in sys.path:
        sys.path.insert(0, str(AB))
    from patch_closure_config import OFFICIAL_GAMES

    return tuple(OFFICIAL_GAMES)


def parse_focus_games(raw: str) -> tuple[str, ...]:
    games = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not games:
        raise ValueError("focus selection must contain at least one game")
    if len(set(games)) != len(games):
        raise ValueError(f"focus selection contains duplicate games: {games}")
    unknown = sorted(set(games) - set(_official_games()))
    if unknown:
        raise ValueError(f"unknown focus games: {unknown}")
    return games


def validated_env_overrides(values: dict[str, str]) -> dict[str, str]:
    unknown = sorted(set(values) - EXPERIMENT_ENV_KEYS)
    if unknown:
        raise ValueError(f"unsupported experiment override(s): {unknown}")

    result = {key: str(value) for key, value in values.items()}
    if "LOCAL_ANALYZER_TEMPERATURE" in result:
        try:
            temperature = float(result["LOCAL_ANALYZER_TEMPERATURE"])
        except ValueError as exc:
            raise ValueError("analyzer temperature must be a finite positive number") from exc
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("analyzer temperature must be a finite positive number")
    if "LOCAL_ANALYZER_SEED" in result:
        try:
            int(result["LOCAL_ANALYZER_SEED"])
        except ValueError as exc:
            raise ValueError("analyzer seed must be an integer") from exc
    if "MULTIMODAL_UPSCALE" in result:
        raw_upscale = result["MULTIMODAL_UPSCALE"]
        try:
            upscale = int(raw_upscale)
        except ValueError as exc:
            raise ValueError("multimodal upscale must be a positive integer") from exc
        if str(upscale) != raw_upscale.strip() or upscale <= 0:
            raise ValueError("multimodal upscale must be a positive integer")
    return result


def resolve_checkout_path(repo: Path, git_common_dir: Path, relative: Path) -> Path:
    candidates = (repo / relative, git_common_dir.parent / relative)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"{relative} not found in worktree or main checkout: "
        + ", ".join(str(path) for path in candidates))


def resolve_environment_files(repo: Path, git_common_dir: Path) -> Path:
    return resolve_checkout_path(repo, git_common_dir, Path("environment_files"))


def _git_common_dir(repo: Path) -> Path:
    raw = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--git-common-dir"], text=True).strip()
    path = Path(raw)
    return path if path.is_absolute() else (repo / path).resolve()


def toolkit_revision() -> str:
    """Return the effective toolkit checkout revision used by this runner."""
    toolkit = resolve_checkout_path(
        REPO, _git_common_dir(REPO), Path("reference/arc-agi-toolkit"))
    return subprocess.check_output(
        ["git", "-C", str(toolkit), "rev-parse", "HEAD"], text=True
    ).strip()


def environment_manifest_sha256(root: Path) -> str:
    """Hash canonical environment bytes, full IDs, and toolkit revision."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("environment root must be a real directory")
    root = root.resolve(strict=True)
    entries: list[dict[str, str]] = []
    full_ids = full_environment_ids(root)
    by_id = {}
    for metadata in root.glob("*/*/metadata.json"):
        payload = json.loads(_regular_bytes(metadata).decode("utf-8"))
        by_id[payload.get("game_id")] = metadata
    for game_id in full_ids:
        metadata = by_id[game_id]
        implementation = metadata.parent / f"{game_id.split('-', 1)[0]}.py"
        for path in (metadata, implementation):
            entries.append({
                "path": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(_regular_bytes(path)).hexdigest(),
            })
    if not entries or not full_ids:
        raise ValueError(f"environment manifest is empty or lacks metadata: {root}")
    canonical = json.dumps(
        {
            "files": entries,
            "full_game_ids": list(full_ids),
            "toolkit_revision": toolkit_revision(),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def full_environment_ids(root: Path) -> tuple[str, ...]:
    root = Path(root)
    found: dict[str, str] = {}
    for metadata in root.glob("*/*/metadata.json"):
        payload = json.loads(_regular_bytes(metadata).decode("utf-8"))
        game_id = payload.get("game_id")
        if not isinstance(game_id, str) or not game_id:
            raise ValueError(f"environment metadata lacks full game_id: {metadata}")
        stem = game_id.split("-", 1)[0]
        if stem in found:
            raise ValueError("environment metadata contains duplicate game stems")
        found[stem] = game_id
    official = _official_games()
    if set(found) != set(official):
        missing = sorted(set(official) - set(found))
        extra = sorted(set(found) - set(official))
        raise ValueError(
            f"environment metadata is not the complete official set: missing={missing} extra={extra}")
    ids = tuple(found[stem] for stem in official)
    if len(ids) != len(set(ids)):
        raise ValueError("environment metadata contains duplicate full game IDs")
    if not ids:
        raise ValueError(f"environment manifest is empty or lacks metadata: {root}")
    return ids


def _regular_bytes(path: Path) -> bytes:
    """Read a declared identity input only when lstat proves it is a regular file."""
    path = Path(path)
    current = path.parent
    while current != current.parent:
        if current.is_symlink():
            raise ValueError(f"identity input has symlink ancestor: {current}")
        current = current.parent
    try:
        before = path.lstat()
    except FileNotFoundError:
        raise
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError(f"identity input is not a unique regular file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"identity input cannot be opened safely: {path}") from exc
    try:
        opened = os.fstat(descriptor)
        if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                or (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino)):
            raise ValueError(f"identity input changed during attestation: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_nlink")
    if (any(getattr(opened, field) != getattr(after, field) for field in fields)
            or any(getattr(after, field) != getattr(current, field) for field in fields)
            or not stat.S_ISREG(current.st_mode) or current.st_nlink != 1):
        raise ValueError(f"identity input changed during attestation: {path}")
    content = b"".join(chunks)
    if len(content) != after.st_size:
        raise ValueError(f"identity input size changed during attestation: {path}")
    return content


def _sha256_content(path: Path) -> str:
    return hashlib.sha256(_regular_bytes(Path(path))).hexdigest()


def identity_code_paths(runner: Path, *, arm: str | None = None) -> dict[str, Path]:
    common = _git_common_dir(REPO)
    toolkit = resolve_checkout_path(REPO, common, Path("reference/arc-agi-toolkit"))
    paths = {
        "source": AB / "build_patch_closure.py",
        "build_shipped_screen": AB / "build_shipped_screen.py",
        "dry_run": AB / "dry_run.py",
        "behav_probe": RIG / "behav_probe.py",
        "patch_closure_config": AB / "patch_closure_config.py",
        "shipped_screen_config": AB / "shipped_screen_config.py",
        "duck_patches": REPO / "submission/_duck_patched/duck_patches.py",
        "evaluator": REPO / "offkaggle/qwen38_result_contract.py",
        "deadline_policy": REPO / "offkaggle/deadline_policy.py",
        "driver": AB / "pc_driver.py",
        "notebook": resolve_checkout_path(
            REPO, common, Path("submission/_duck_base/duck-base.ipynb")),
        "bundle": TAAF_ROOT / "setup_commands.json",
        "harness_pickle": resolve_checkout_path(
            REPO, common, Path("scratchpad/taaf_scored_ref/benchmark_initial.pkl")),
        "deploy_target_pickle": resolve_checkout_path(
            REPO, common, Path("scratchpad/taaf_scored_ref/deploy_target.pkl")),
        "replay_code": TAAF_ROOT / "src/ARC3-Inference/inference/framework/geodesic_postpass.py",
        "runner": Path(runner),
        "serving": REPO / "offkaggle/modal_vllm_serve_qwen38.py",
        "tool_agent": TAAF_ROOT / "src/ARC3-Inference/inference/agent/tool_agent.py",
        "python_tool_sandbox": TAAF_ROOT / "src/ARC3-Inference/inference/agent/python_tool_sandbox.py",
        "framework_solver": TAAF_ROOT / "src/ARC3-Inference/inference/framework/solver.py",
        "request_builder": TAAF_ROOT / "src/ARC3-Inference/inference/utils/openai_compat.py",
        "vision_encoder": TAAF_ROOT / "src/ARC3-Inference/inference/agent/vision_context.py",
        "taaf_benchmark": TAAF_ROOT / "src/tufa-arc-agi-framework/src/taaf/benchmark.py",
        "taaf_competition_arcade": (
            TAAF_ROOT / "src/tufa-arc-agi-framework/src/taaf/competition_arcade.py"),
        "taaf_game_api": TAAF_ROOT / "src/tufa-arc-agi-framework/src/taaf/game_api.py",
        "toolkit_api": toolkit / "arc_agi/api.py",
        "toolkit_base": toolkit / "arc_agi/base.py",
        "toolkit_scorecard": toolkit / "arc_agi/scorecard.py",
        "toolkit_server": toolkit / "arc_agi/server.py",
    }
    if arm == "stage1":
        paths["stage1_patch"] = REPO / "submission/_qwen38_stage1/stage1_patch.py"
        paths["stage1_typed_state"] = (
            REPO / "submission/_qwen38_stage1/typed_state.py"
        )
        paths["stage1_adoption"] = REPO / "offkaggle/stage1_adoption.py"
        paths["qwen38_attestation"] = REPO / "offkaggle/qwen38_attestation.py"
        paths["dependency_manifest"] = REPO / "pyproject.toml"
        paths["dependency_lock"] = REPO / "uv.lock"
    return paths


def identity_code_hashes(runner: Path, *, arm: str | None = None) -> dict[str, str]:
    paths = identity_code_paths(runner) if arm is None else identity_code_paths(
        runner, arm=arm)
    hashes = {
        name: _sha256_content(path)
        for name, path in paths.items()
    }
    roots = verified_source_roots() if arm is None else verified_source_roots(arm=arm)
    graph = capture_verified_source_graph(roots)
    hashes["verified_source_graph"] = verified_source_graph_sha256(graph)
    return hashes


def verified_source_roots(*, arm: str | None = None) -> dict[str, Path]:
    toolkit = resolve_checkout_path(REPO, _git_common_dir(REPO), Path("reference/arc-agi-toolkit"))
    roots = {
        "ab": AB, "rig": RIG,
        "inference": TAAF_ROOT / "src/ARC3-Inference",
        "taaf": TAAF_ROOT / "src/tufa-arc-agi-framework/src",
        "toolkit": toolkit,
    }
    if arm == "stage1":
        roots["submission/_qwen38_stage1"] = (
            REPO / "submission/_qwen38_stage1"
        )
    return roots


def verified_source_graph_sha256(captured: dict[str, bytes]) -> str:
    rows = [(name, hashlib.sha256(content).hexdigest()) for name, content in sorted(captured.items())]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def verified_execution_inputs(paths: dict[str, Path]) -> dict[str, bytes]:
    """Snapshot verified regular-file bytes once for subsequent execution/loading."""
    return {name: _regular_bytes(path) for name, path in paths.items()}


def capture_verified_source_graph(roots: dict[str, Path]) -> dict[str, bytes]:
    captured = {}
    for label, root in roots.items():
        root = Path(root)
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"invalid source root: {root}")
        for directory, dirnames, filenames in os.walk(root, followlinks=False):
            base = Path(directory)
            for name in list(dirnames):
                child = base / name
                if child.is_symlink():
                    raise ValueError(f"source graph has symlink directory: {child}")
                if name in {".git", "__pycache__", ".pytest_cache"}:
                    dirnames.remove(name)
            for name in filenames:
                if name.endswith(".py"):
                    path = base / name
                    key = f"{label}/{path.relative_to(root).as_posix()}"
                    captured[key] = _regular_bytes(path)
    return captured


def materialize_verified_source_graph(root: Path, captured: dict[str, bytes]) -> None:
    for relative, content in captured.items():
        target = Path(root) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


_SNAPSHOT_PATH_LABELS = ("ab", "rig", "toolkit", "inference", "taaf")


def _resolved_origin(value: object) -> Path | None:
    """Resolve a real-looking import path; None/pseudo origins have no file."""
    if value is None:
        return None
    try:
        raw = os.fspath(value)
    except TypeError:
        return None
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    if not raw or (raw.startswith("<") and raw.endswith(">")):
        return None
    return Path(raw).resolve(strict=False)


def _is_beneath(path: Path, roots: tuple[Path, ...]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
        except ValueError:
            continue
        return True
    return False


def _module_package_paths(module: object) -> tuple[Path, ...]:
    package_path = getattr(module, "__path__", None)
    if package_path is None:
        return ()
    try:
        values = tuple(package_path)
    except TypeError:
        return ()
    return tuple(path for value in values if (path := _resolved_origin(value)) is not None)


def evict_live_source_modules(live_roots: tuple[Path, ...]) -> None:
    """Remove cached live modules, including packages and namespace packages.

    File-backed modules are live when ``__file__`` resolves beneath a live
    source root. Packages with no file origin are live when any ``__path__``
    entry resolves beneath one. Unrelated modules and modules with neither a
    file nor package-path origin are preserved. Descendants of an evicted live
    package are removed too, and retained parents are detached from evicted
    children so ``from parent import child`` cannot recover a stale object.
    """
    direct: set[str] = set()
    live_packages: set[str] = set()
    for name, module in tuple(sys.modules.items()):
        if module is None:
            continue
        origin = _resolved_origin(getattr(module, "__file__", None))
        package_paths = _module_package_paths(module)
        if ((origin is not None and _is_beneath(origin, live_roots))
                or any(_is_beneath(path, live_roots) for path in package_paths)):
            direct.add(name)
            if getattr(module, "__path__", None) is not None:
                live_packages.add(name)

    evicted = set(direct)
    for name in tuple(sys.modules):
        if any(name.startswith(package + ".") for package in live_packages):
            evicted.add(name)

    for name in sorted(evicted, key=lambda value: value.count("."), reverse=True):
        module = sys.modules.get(name)
        parent_name, separator, child_name = name.rpartition(".")
        parent = sys.modules.get(parent_name) if separator else None
        if parent is not None and getattr(parent, child_name, None) is module:
            try:
                delattr(parent, child_name)
            except (AttributeError, TypeError):
                pass
        sys.modules.pop(name, None)


def _snapshot_top_level_modules(snapshot_root: Path) -> frozenset[str]:
    names: set[str] = set()
    for label in _SNAPSHOT_PATH_LABELS:
        root = snapshot_root / label
        for child in root.iterdir():
            if child.is_file() and child.suffix == ".py" and child.stem != "__init__":
                if child.stem.isidentifier():
                    names.add(child.stem)
            elif child.is_dir() and child.name.isidentifier():
                if any(path.is_file() for path in child.rglob("*.py")):
                    names.add(child.name)
    return frozenset(names)


def verify_loaded_snapshot_modules(snapshot_root: Path) -> None:
    """Fail closed if any loaded module owned by the source graph is unbound.

    Normal packages/submodules need a file beneath the snapshot. A namespace
    package (``__file__`` is None) is accepted only when it has at least one
    path and every path is beneath the snapshot. Other None/non-file origins
    are rejected for relevant names and ignored for unrelated modules.
    """
    root = snapshot_root.resolve(strict=True)
    relevant = _snapshot_top_level_modules(root)
    for name, module in tuple(sys.modules.items()):
        if name.partition(".")[0] not in relevant:
            continue
        if module is None:
            raise RuntimeError(f"module loaded outside verified snapshot: {name}")
        origin = _resolved_origin(getattr(module, "__file__", None))
        if origin is not None:
            if not _is_beneath(origin, (root,)):
                raise RuntimeError(f"module loaded outside verified snapshot: {name}")
            continue
        package_paths = _module_package_paths(module)
        if not package_paths or not all(_is_beneath(path, (root,)) for path in package_paths):
            raise RuntimeError(f"module loaded outside verified snapshot: {name}")


def verify_imported_snapshot_origins(snapshot_root: Path, names: tuple[str, ...]) -> None:
    root = snapshot_root.resolve(strict=True)
    for name in names:
        module = sys.modules.get(name)
        origin = getattr(module, "__file__", None) if module is not None else None
        if not origin:
            raise RuntimeError(f"verified module was not imported: {name}")
        try:
            Path(origin).resolve(strict=False).relative_to(root)
        except ValueError as exc:
            raise RuntimeError(f"module loaded outside verified snapshot: {name}") from exc


def module_from_verified_bytes(name: str, path: Path, source: bytes):
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(path))
    if spec is None:
        raise RuntimeError(f"cannot construct verified module {name}")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102
    return module


def _validated_stage1_public_contract(value: object) -> dict[str, object]:
    required = frozenset({"schema_version", "algorithm", "public_key", "key_id"})
    if type(value) is not dict or len(value) != len(required):
        raise ValueError("invalid Stage1 attestation public contract")
    if any(type(key) is not str or key not in required for key in value):
        raise ValueError("invalid Stage1 attestation public contract")
    if (type(value.get("schema_version")) is not int
            or value.get("schema_version") != 1
            or type(value.get("algorithm")) is not str
            or value.get("algorithm") != "Ed25519"):
        raise ValueError("invalid Stage1 attestation public contract")
    public_key = value.get("public_key")
    key_id = value.get("key_id")
    if (type(public_key) is not str or len(public_key) != 64
            or type(key_id) is not str or len(key_id) != 64
            or public_key != public_key.lower() or key_id != key_id.lower()):
        raise ValueError("invalid Stage1 attestation public contract")
    try:
        raw_public = bytes.fromhex(public_key)
    except ValueError:
        raise ValueError("invalid Stage1 attestation public contract") from None
    if (len(raw_public) != 32
            or raw_public.hex() != public_key
            or hashlib.sha256(raw_public).hexdigest() != key_id):
        raise ValueError("invalid Stage1 attestation public contract")
    return dict(value)


def registered_identity_config(
    *, temperature: float, seed: int, upscale: int, per_game_s: int, concurrency: int,
    arm: str = "shipped",
    attestation_public_contract: object = _ATTESTATION_UNSET,
    request_controls_v1: RequestControls | None = None,
    server_identity_v1: object | None = None,
) -> dict[str, object]:
    """Immutable expectations later checked against effective runtime evidence."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r} (choose from {ARMS})")
    if arm != "stage1" and attestation_public_contract is not _ATTESTATION_UNSET:
        raise ValueError("attestation public contract is Stage1-only")
    if request_controls_v1 is not None:
        if type(request_controls_v1) is not RequestControls:
            raise ValueError("request_controls_v1 must be an exact RequestControls")
        if not request_controls_v1.enabled:
            raise ValueError("request_controls_v1 must be enabled when present")
    server_identity = (
        None if server_identity_v1 is None
        else validated_server_identity_v1(server_identity_v1)
    )
    config = {
        "model": QWEN38_MODEL_NAME,
        "tool_schema_sha256": registered_tool_schema_sha256(arm),
        "system_prompt_sha256": "2ffc92d92f494419d8c97105d9045d203edcbc63bb0970e6a0ce64f9a70f4ccc",
        "request_schema_version": 1,
        "message_schema_version": 1,
        "image_schema_version": 1,
        "image_count": 1,
        "request_payload_keys": [
            "chat_template_kwargs", "messages", "model", "seed", "stream",
            "temperature", "tool_choice", "tools", "top_k", "top_p",
        ],
        "stream": False,
        "tool_choice": "auto",
        "temperature": float(temperature),
        "top_p": 0.95,
        "top_k": 20,
        "seed": int(seed),
        "context_window": 32768,
        "max_output_tokens": None,
        "stop_tokens": [],
        "thinking": True,
        "multimodal_upscale": int(upscale),
        "tool_steps": None,
        "tool_timeout_s": 30,
        "tool_output_tokens": 1024,
        "yield_seconds": 60.0,
        "request_timeout_s": 900.0,
        "per_game_s": float(per_game_s),
        "max_actions_per_game": None,
        "concurrency": int(concurrency),
        "policy": {
            "retry_policy": "context_overflow_trim_retry",
            "cancellation_policy": "benchmark_no_soft_end_time",
            "scorecard_cleanup_mode": "local_server_no_cleanup_loop",
        },
    }
    if arm == "stage1":
        if (attestation_public_contract is _ATTESTATION_UNSET
                or attestation_public_contract is None):
            raise ValueError("Stage1 attestation public contract must be explicit")
        source = _regular_bytes(REPO / "submission/_qwen38_stage1/stage1_patch.py")
        config.update({
            "stage1_enabled": True,
            "stage1_schema_version": 1,
            "stage1_source_sha256": hashlib.sha256(source).hexdigest(),
        })
        contract = _validated_stage1_public_contract(
            attestation_public_contract)
        config["stage1_adoption_v1"] = {
            "attestation_public_contract": contract,
        }
    if request_controls_v1 is not None:
        control = request_controls_to_dict(request_controls_v1)
        exact_trace = request_controls_v1.token_trace == "exact_vllm_token_ids_v1"
        config.update({
            "request_schema_version": 3 if exact_trace else 2,
            "max_output_tokens": request_controls_v1.max_output_tokens,
            "request_payload_keys": [
                "chat_template_kwargs",
                *( ["max_tokens"] if request_controls_v1.max_output_tokens is not None else []),
                "messages", "model",
                *( ["return_token_ids"] if exact_trace else []),
                "seed", "stream", "temperature", "tool_choice", "tools", "top_k", "top_p",
            ],
            _REQUEST_CONTROLS_V1_KEY: control,
        })
    if server_identity is not None:
        config["server_identity_v1"] = server_identity
    return config


def registered_tool_schema() -> list[dict[str, object]]:
    """Return the exact legacy model-visible Python tool schema."""
    return [{
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Run one ephemeral Python snippet against preloaded ASCII game state. Available globals: "
                "`current_frame`, `previous_frame`, `history`, `transitions`, `last_transition`, "
                "`valid_actions`, `last_action_result`, "
                "and `action(actions)` for executing one or more real environment actions. "
                "`current_frame` and each `history[*].frame` expose only `.ascii`, `.segmentation`, `.step`, and `.level`; "
                "`history[-1].frame` is the current post-action frame, not the previous frame. "
                "For before/after diffs, compare `previous_frame` to `current_frame` or use `last_transition.before_frame` and `.after_frame`. "
                "For MOUSE, pass `row` and `col` integer fields; legacy x/y fields are rejected. "
                "The raw numeric grid is not available. Use `.segmentation` as the primary view; use `.ascii` only to read a small, specific region. "
                "Use `print(...)` for compact output or assign final data to `result`."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {
                    "type": "string",
                    "description": (
                        "Python code to run. The snippet is ephemeral and is not saved across tool calls."
                    ),
                }},
                "required": ["code"],
            },
        },
    }]


def registered_tool_schema_sha256(arm: str = "shipped") -> str:
    """Hash the exact arm-specific model-visible tool schema."""
    schema = registered_tool_schema()
    if arm == "stage1":
        source = _regular_bytes(
            REPO / "submission/_qwen38_stage1/stage1_patch.py").decode("utf-8")
        tree = ast.parse(source, filename="stage1_patch.py")
        update_schema = None
        for node in tree.body:
            value = None
            if (isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name)
                            and target.id == "_STATE_UPDATE_SCHEMA"
                            for target in node.targets)):
                value = node.value
            elif (isinstance(node, ast.AnnAssign)
                  and isinstance(node.target, ast.Name)
                  and node.target.id == "_STATE_UPDATE_SCHEMA"):
                value = node.value
            if value is not None:
                update_schema = ast.literal_eval(value)
                break
        if type(update_schema) is not dict:
            raise RuntimeError("Stage 1 source lacks a literal state-update schema")
        function = schema[0]["function"]
        description = function["description"]
        schema = [{
            "type": "function",
            "function": {
                "name": "python",
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "minLength": 1,
                            "description": (
                                "Python code to run. The snippet is ephemeral and is not saved across tool calls."
                            ),
                        },
                        "state_update": update_schema,
                    },
                    "required": ["code"],
                    "additionalProperties": False,
                },
            },
        }]
    elif arm not in {"shipped", "base"}:
        raise ValueError(f"unknown arm {arm!r} (choose from {ARMS})")
    return hashlib.sha256(json.dumps(
        schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")).hexdigest()


_DEADLINE_OBSERVER_GUARD = threading.Lock()
_DEADLINE_OBSERVER_OWNERS: dict[type, object] = {}


class _DeadlineObserver:
    """Own temporary class-level admission and post-semaphore observation seams."""

    def __init__(self, solver: object, budget: object) -> None:
        solver_class = type(solver)
        self._lock = threading.Lock()
        self._errors: list[str] = []
        self._restored = False
        self._owner = object()
        self._solver_class = solver_class

        with _DEADLINE_OBSERVER_GUARD:
            if solver_class in _DEADLINE_OBSERVER_OWNERS:
                raise RuntimeError("deadline observer seam is already owned")
            original_run_games = getattr(solver_class, "_run_games", None)
            original_play_one = getattr(solver_class, "_play_one", None)
            if not callable(original_run_games) or not callable(original_play_one):
                raise TypeError(
                    "solver class must define callable _run_games and _play_one")
            self._original_run_games = original_run_games
            self._original_play_one = original_play_one

            @functools.wraps(original_run_games)
            async def observed_run_games(instance, games, *args, **kwargs):
                submitted = list(games)
                submitted_ids = [
                    getattr(getattr(game, "game_run", None), "game_id", None)
                    for game in submitted
                ]
                expected_ids = budget.fair_job_ids()
                if (any(not isinstance(job_id, str) or not job_id
                        for job_id in submitted_ids)
                        or len(submitted_ids) != len(expected_ids)
                        or len(set(submitted_ids)) != len(submitted_ids)
                        or set(submitted_ids) != set(expected_ids)):
                    self._record_label("admission:invalid_game_ids")
                    raise RuntimeError(
                        "actual games do not exactly match registered job IDs")
                by_id = dict(zip(submitted_ids, submitted, strict=True))
                ordered = [by_id[job_id] for job_id in expected_ids]
                return await original_run_games(instance, ordered, *args, **kwargs)

            @functools.wraps(original_play_one)
            def observed_play_one(instance, game, index, pass_index, local_server=None):
                run = getattr(game, "game_run", None)
                job_id = getattr(run, "game_id", None)
                try:
                    budget.record_launch(job_id)
                except BaseException as exc:  # monitoring must never alter the played call
                    self._record_error("launch", exc)
                try:
                    return original_play_one(
                        instance, game, index, pass_index, local_server)
                finally:
                    try:
                        state = getattr(getattr(game, "game_run", None), "state", None)
                        state = getattr(state, "value", state)
                        if isinstance(state, str) and state.lower() == "cancelled":
                            budget.record_cancellation(
                                job_id, "observed_game_state_cancelled")
                        elif (isinstance(state, str) and state
                              and state.lower() != "playing"):
                            budget.record_completion(job_id, state)
                    except BaseException as exc:  # preserve original return/exception exactly
                        self._record_error("terminal", exc)

            self._run_games_wrapper = observed_run_games
            self._play_one_wrapper = observed_play_one
            _DEADLINE_OBSERVER_OWNERS[solver_class] = self._owner
            try:
                setattr(solver_class, "_run_games", observed_run_games)
                setattr(solver_class, "_play_one", observed_play_one)
            except BaseException:
                setattr(solver_class, "_run_games", original_run_games)
                setattr(solver_class, "_play_one", original_play_one)
                del _DEADLINE_OBSERVER_OWNERS[solver_class]
                raise

    def _record_error(self, phase: str, exc: BaseException) -> None:
        with self._lock:
            self._errors.append(f"{phase}:{type(exc).__name__}")

    def _record_label(self, label: str) -> None:
        with self._lock:
            self._errors.append(label)

    @property
    def errors(self) -> list[str]:
        with self._lock:
            return list(self._errors)

    def restore(self) -> bool:
        with _DEADLINE_OBSERVER_GUARD:
            if self._restored:
                return True
            if (_DEADLINE_OBSERVER_OWNERS.get(self._solver_class) is not self._owner
                    or getattr(self._solver_class, "_run_games", None)
                    is not self._run_games_wrapper
                    or getattr(self._solver_class, "_play_one", None)
                    is not self._play_one_wrapper):
                self._record_label("restore:ownership_drift")
                return False
            setattr(self._solver_class, "_run_games", self._original_run_games)
            setattr(self._solver_class, "_play_one", self._original_play_one)
            del _DEADLINE_OBSERVER_OWNERS[self._solver_class]
            self._restored = True
            return True


def install_deadline_observer(solver: object, budget: object) -> _DeadlineObserver:
    """Install a local-only observer; the caller must restore it in ``finally``."""

    return _DeadlineObserver(solver, budget)


def write_deadline_policy_report(
    destination: Path,
    *,
    budget: object,
    observer_errors: list[str],
    policy_sha256: str,
    toolkit_revision: str,
    run_outcome: str,
    phase: str,
    failure_type: str | None,
) -> None:
    """Atomically write the sidecar without mutating the certified result."""

    if (not isinstance(policy_sha256, str) or len(policy_sha256) != 64
            or any(char not in "0123456789abcdef" for char in policy_sha256)):
        raise ValueError("policy_sha256 must be a lowercase SHA-256 digest")
    payload = budget.coverage_report()
    payload["identity"] = {
        "deadline_policy_sha256": policy_sha256,
        "toolkit_revision": str(toolkit_revision),
    }
    payload["observer_errors"] = list(observer_errors)
    if run_outcome not in {"succeeded", "failed"}:
        raise ValueError("run_outcome must be succeeded or failed")
    if phase not in {"complete", "pc_main", "post_validation", "observer_restore"}:
        raise ValueError("phase is invalid")
    if run_outcome == "succeeded":
        if phase != "complete" or failure_type is not None:
            raise ValueError("successful run outcome fields are inconsistent")
    elif (phase == "complete" or not isinstance(failure_type, str)
          or not failure_type):
        raise ValueError("failed run outcome fields are inconsistent")
    payload["run_outcome"] = run_outcome
    payload["phase"] = phase
    payload["failure_type"] = failure_type
    encoded = json.dumps(
        payload, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=True,
    ) + "\n"
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, destination)


def run_with_deadline_observation(
    *,
    solver: object,
    budget: object,
    run,
    post_validate,
    report_path: Path,
    policy_sha256: str,
    toolkit_revision: str,
):
    """Run one exact ``pc_main`` call through the local observation seam."""

    if not callable(run):
        raise TypeError("run must be a zero-argument async callable")
    if not callable(post_validate):
        raise TypeError("post_validate must be callable")
    observer = install_deadline_observer(solver, budget)
    active_failure: BaseException | None = None
    restore_failure: BaseException | None = None
    phase = "pc_main"
    try:
        result = asyncio.run(run())
        phase = "post_validation"
        post_validate(result)
        phase = "complete"
        return result
    except BaseException as exc:
        active_failure = exc
        raise
    finally:
        try:
            if not observer.restore():
                raise RuntimeError("deadline observer ownership drift prevented restoration")
        except BaseException as exc:
            restore_failure = exc
            if active_failure is None:
                phase = "observer_restore"
        primary_failure = (
            active_failure if active_failure is not None else restore_failure)
        try:
            write_deadline_policy_report(
                report_path,
                budget=budget,
                observer_errors=observer.errors,
                policy_sha256=policy_sha256,
                toolkit_revision=toolkit_revision,
                run_outcome=(
                    "failed" if primary_failure is not None else "succeeded"),
                phase=phase,
                failure_type=(
                    type(primary_failure).__name__
                    if primary_failure is not None else None),
            )
        except BaseException:
            # A sidecar failure is actionable on an otherwise completed local
            # run, but it must never replace the original pc_main exception.
            if primary_failure is None:
                raise
        if active_failure is None and restore_failure is not None:
            raise restore_failure


def load_arm_provenance(
    manifest_path: Path, experimental_arm: str,
    expected_block_contract_sha256: str | None = None,
) -> dict[str, object]:
    """Load immutable IDs and expectations; CLI arguments never supply them."""
    try:
        from qwen38_result_contract import (  # type: ignore[import-not-found]
            block_expectation_from_dict, canonical_block_contract_sha256,
            canonical_contract_sha256)
    except ModuleNotFoundError:
        from offkaggle.qwen38_result_contract import (
            block_expectation_from_dict, canonical_block_contract_sha256,
            canonical_contract_sha256)
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    block = block_expectation_from_dict(payload["contract"])
    validate_request_control_block(block)
    block_digest = canonical_block_contract_sha256(block)
    identity_enabled = any(
        type(arm.config) is dict and "server_identity_v1" in arm.config
        for arm in block.arms
    )
    if expected_block_contract_sha256 is None:
        if identity_enabled:
            raise RuntimeError("parent anchor is required for server identity")
    else:
        if (type(expected_block_contract_sha256) is not str
                or len(expected_block_contract_sha256) != 64
                or expected_block_contract_sha256 == "0" * 64
                or any(char not in "0123456789abcdef"
                       for char in expected_block_contract_sha256)):
            raise RuntimeError("parent anchor is invalid")
        if block_digest != expected_block_contract_sha256:
            raise RuntimeError("block contract does not match parent anchor")
    if payload.get("schema_version") != 2:
        raise RuntimeError("manifest schema version is invalid")
    if payload.get("block_contract_schema_version") != 1:
        raise RuntimeError("block contract schema version is invalid")
    if payload.get("block_contract_sha256") != block_digest:
        raise RuntimeError("block contract digest does not match manifest payload")
    matches = [arm for arm in block.arms if arm.experimental_arm == experimental_arm]
    if len(matches) != 1:
        raise RuntimeError(
            f"manifest must contain exactly one arm {experimental_arm!r}, got {len(matches)}")
    arm = matches[0]
    return {
        "schema_version": 2,
        "block_id": arm.block_id,
        "block_contract_sha256": block_digest,
        "run_id": arm.run_id,
        "experimental_arm": arm.experimental_arm,
        "runner_arm": arm.runner_arm,
        "contract_sha256": canonical_contract_sha256(arm),
        "arm_root": str(arm.arm_root),
        "source_ids": list(arm.source_ids),
        "environment_ids": list(arm.environment_ids),
        "clone_map": [list(pair) for pair in arm.clone_map],
        "expected_model": arm.model,
        "expected_config": dict(arm.config),
        "expected_hashes": dict(arm.mandatory_hashes),
        "endpoint_fingerprint": dict(arm.endpoint_fingerprint),
    }


def isolate_solver_artifacts(solver: object, workdir: Path) -> Path:
    """Prevent same-named clone state from crossing concurrent arm processes."""
    path = (workdir / "taaf_harness_artifacts").resolve()
    setattr(solver, "job_dir", path)
    return path


def result_dir(out_root: Path | str, arm: str, ts: str) -> Path:
    """<out_root>/<timestamp>-<arm>/ — pc_main writes RESULT_FILENAME inside."""
    return Path(out_root) / f"{ts}-{arm}"


def arm_contract(arm: str) -> dict:
    """The frozen per-arm contract, resolved from the rig's own config modules
    (never re-declared here — the rig files are the source of truth)."""
    required = {"patch_closure_config", "shipped_screen_config"}
    if not required.issubset(sys.modules) and str(AB) not in sys.path:
        sys.path.insert(0, str(AB))
    from patch_closure_config import ARM_ENV, HYPOTHESIS
    from shipped_screen_config import (
        SHIPPED_ENV, SHIPPED_HYPOTHESIS, SHIPPED_READING, UNPATCHED_SENTINEL)

    if arm == "shipped":
        return {"arm_env": dict(SHIPPED_ENV), "hypothesis": SHIPPED_HYPOTHESIS,
                "reading": dict(SHIPPED_READING),
                "patch_sha256": UNPATCHED_SENTINEL}
    if arm == "base":
        return {"arm_env": dict(ARM_ENV["base"]), "hypothesis": HYPOTHESIS,
                "reading": None, "patch_sha256": None}  # None -> real hash later
    if arm == "stage1":
        return {"arm_env": dict(ARM_ENV["base"]), "hypothesis": HYPOTHESIS,
                "reading": None, "patch_sha256": None}
    raise ValueError(f"unknown arm {arm!r} (choose from {ARMS})")


# --- environment ------------------------------------------------------------


def _install_env(
    arm: str,
    base_url: str,
    token: str,
    workdir: Path,
    env_overrides: dict[str, str] | None = None,
    request_controls_v1: RequestControls | None = None,
) -> None:
    """Full process env BEFORE any harness import (tool_agent reads its
    _LOCAL_ANALYZER_* constants at import time)."""
    if request_controls_v1 is not None and type(request_controls_v1) is not RequestControls:
        raise ValueError("request_controls_v1 must be an exact RequestControls")
    expected_controls_json = (
        None if request_controls_v1 is None
        else canonical_request_controls_json(request_controls_v1)
    )
    ambient_controls_json = os.environ.get(REQUEST_CONTROLS_V1_ENV)
    if (ambient_controls_json is not None
            and ambient_controls_json != expected_controls_json):
        raise ValueError("runtime request controls drift from immutable manifest")

    # Patch bytes must be traceable to a commit: pin the builder's source ref
    # so _patches_bytes()/_source_hashes() read HEAD's blob, not working-tree
    # bytes (the 2026-08-09 uncommitted-patch20 near-miss).
    os.environ.setdefault("PC_PATCHES_REF", "HEAD")

    # The shipped config carries NO TAAF_* pins; scrub inherited ones so both
    # arms start from a clean slate (dry_run_shipped._setup's scrub).
    for key in [k for k in os.environ if k.startswith("TAAF_")]:
        del os.environ[key]

    os.environ.update(SETUP_ENV)
    os.environ.update(validated_env_overrides(env_overrides or {}))
    if expected_controls_json is not None:
        os.environ[REQUEST_CONTROLS_V1_ENV] = expected_controls_json
    environment_files = resolve_environment_files(REPO, _git_common_dir(REPO))
    os.environ.update({
        # runtime halves of the blob's setup_env:
        "LOCAL_ANALYZER_BASE_URL": base_url,
        "OPENAI_BASE_URL": base_url,
        # bearer for every analyzer call (tool_agent._headers chain):
        "LOCAL_ANALYZER_API_KEY": token,
        # duck-base cell-2 mirror for a non-submission run:
        "MPLBACKEND": "Agg",
        "TAAF_RUN_AS_SUBMISSION": "0",
        "TAAF_MINIMAL_DIAGNOSTICS": "0",
        "ONLY_RESET_LEVELS": "true",
        # local competition-sim plumbing (dry_run mirror):
        "ARC_ENVIRONMENTS_DIR": str(environment_files),
        "RECORDINGS_DIR": str(workdir / "server_recording"),
    })
    if arm in {"base", "stage1"}:
        from patch_closure_config import ARM_ENV  # AB on path via arm_contract
        os.environ.update(ARM_ENV["base"])


def _install_paths(snapshot_root: Path, *, arm: str | None = None) -> None:
    roots = verified_source_roots() if arm is None else verified_source_roots(arm=arm)
    live = tuple(path.resolve(strict=False) for path in roots.values())
    evict_live_source_modules(live)
    retained = []
    for entry in sys.path:
        if entry and _resolved_origin(entry) in live:
            continue
        retained.append(entry)
    sys.path[:] = retained
    for label in _SNAPSHOT_PATH_LABELS:
        path = snapshot_root / label
        assert path.is_dir(), f"missing verified snapshot path {path}"
        sys.path.insert(0, str(path))
    if arm == "stage1":
        assert (snapshot_root / "submission/_qwen38_stage1").is_dir(), (
            "missing verified Stage 1 snapshot path"
        )
        sys.path.insert(0, str(snapshot_root))
    importlib.invalidate_caches()
    verify_loaded_snapshot_modules(snapshot_root)


# --- preflight --------------------------------------------------------------


def _preflight(base_url: str, token: str, deadline_s: float) -> None:
    """Fail in seconds, not after a 2 h wave: wake the endpoint, check the
    served id UNauthenticated (exactly what pc_driver's probe will do), then
    prove the bearer works with one real chat completion."""
    base = base_url.rstrip("/")
    deadline = time.monotonic() + deadline_s
    last: Exception | None = None
    print(f"[wave] preflight: waking {base} (cold start can take ~10-15 min)",
          flush=True)
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=600) as r:
                ids = [m.get("id") for m in json.loads(r.read()).get("data", [])]
            if SERVED_MODEL_NAME not in ids:
                raise RuntimeError(f"endpoint serves {ids}, "
                                   f"expected {SERVED_MODEL_NAME!r}")
            break
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last = e
            print(f"[wave] endpoint not ready yet ({e!r}); retrying...", flush=True)
            time.sleep(15)
    else:
        raise TimeoutError(f"endpoint never became ready: {last!r}")
    print("[wave] /models OK (unauthenticated, as pc_driver probes it)", flush=True)

    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps({
            "model": SERVED_MODEL_NAME,
            "messages": [{"role": "user", "content": "Reply with the word: ok"}],
            "temperature": 0.0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(),
        method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        body = json.loads(r.read())
    content = body["choices"][0]["message"].get("content", "")
    print(f"[wave] authenticated completion OK: {content.strip()!r}", flush=True)


# --- arm setup (dry_run_shipped machinery, remote brain) --------------------


def install_stage1_adapter(
    *, workdir: Path, snapshot_root: Path, execution_inputs: dict[str, bytes],
    tool_agent_module: object, solver_module: object, sandbox_module: object,
) -> dict[str, object]:
    """Install the verified Stage 1 bytes and return a secret-free order proof."""
    stage1_path = snapshot_root / "submission/_qwen38_stage1/stage1_patch.py"
    stage1 = module_from_verified_bytes(
        "submission._qwen38_stage1.stage1_patch", stage1_path,
        execution_inputs["stage1_patch"],
    )
    source_sha256 = hashlib.sha256(execution_inputs["stage1_patch"]).hexdigest()
    installed = stage1.install(
        enabled=True,
        tool_agent_module=tool_agent_module,
        solver_module=solver_module,
        sandbox_module=sandbox_module,
        artifact_root=workdir / "stage1",
        source_sha256=source_sha256,
    )
    assert installed, "Stage 1 adapter did not install"
    marker = getattr(tool_agent_module, "_QWEN38_STAGE1_INSTALLATION", None)
    assert type(marker) is dict and marker.get("source_sha256") == source_sha256
    assert getattr(tool_agent_module.ToolAgent, "_qwen38_stage1_agent", False)
    proof = dict(marker)
    proof.pop("tool_schema", None)
    return proof


def _setup_arm(arm: str, workdir: Path, execution_inputs: dict[str, bytes], snapshot_root: Path) -> dict:
    bound_ab, bound_rig = snapshot_root / "ab", snapshot_root / "rig"
    verify_loaded_snapshot_modules(snapshot_root)
    module_from_verified_bytes(
        "patch_closure_config", bound_ab / "patch_closure_config.py",
        execution_inputs["patch_closure_config"])
    module_from_verified_bytes(
        "shipped_screen_config", bound_ab / "shipped_screen_config.py",
        execution_inputs["shipped_screen_config"])
    bld = module_from_verified_bytes(
        "build_patch_closure", bound_ab / "build_patch_closure.py", execution_inputs["source"])
    bld._patches_bytes = lambda: execution_inputs["duck_patches"]
    dry = module_from_verified_bytes("dry_run", bound_ab / "dry_run.py", execution_inputs["dry_run"])
    load_duck_patches_like_the_kernel = dry.load_duck_patches_like_the_kernel
    verify_loaded_snapshot_modules(snapshot_root)

    if arm == "shipped":
        # Clean-process anti-apply guard: the shipped arm must see virgin
        # classes (dry_run_shipped._setup's guard, verbatim semantics).
        assert "duck_patches" not in sys.modules, (
            "duck_patches already loaded — the shipped arm needs a fresh process")
        from inference.framework import solver as duck_solver
        verify_loaded_snapshot_modules(snapshot_root)
        cls = duck_solver._HarnessGameSession
        for name in ("should_stop", "step_env", "_execute_action", "play"):
            markers = [a for a in vars(getattr(cls, name)) if a.endswith("_patched")]
            assert not markers, f"clean-process guard: {name} carries {markers}"
        print("[wave] anti-apply guard: patch layer verifiably ABSENT", flush=True)
    else:
        verify_loaded_snapshot_modules(snapshot_root)
        dp = load_duck_patches_like_the_kernel()
        verify_loaded_snapshot_modules(snapshot_root)
        results = dp.apply_all()
        expected_skips = ("patch9 hud-sandbox:", "patch6 tool_agent_analyze:")
        bad = [line for line in results
               if "FAIL" in line or "REVIEW" in line
               or ("SKIP" in line and not line.startswith(expected_skips))]
        assert not bad, f"patch layer did not fully apply: {bad}"
        for prefix in expected_skips:
            line = next((l for l in results if l.startswith(prefix)), "")
            assert "SKIP" in line, f"expected {prefix} SKIP, got {line!r}"
        print("[wave] base arm: apply_all() OK (expected SKIPs verified)", flush=True)

    from inference.agent import python_tool_sandbox as ptx
    verify_loaded_snapshot_modules(snapshot_root)
    sbx = ptx.run_sandboxed_python(
        code="print('sandbox-alive')", timeout_seconds=20,
        initial_state={"current_frame": [[0]], "valid_actions": [], "history": []},
        action_handler=lambda actions: {"result": [], "state": {}})
    assert "sandbox-alive" in str(sbx.get("stdout", "")), f"sandbox DEAD: {sbx}"
    print("[wave] sandbox liveness: OK", flush=True)

    behav_probe = module_from_verified_bytes(
        "behav_probe", bound_rig / "behav_probe.py", execution_inputs["behav_probe"])
    verify_loaded_snapshot_modules(snapshot_root)
    assert behav_probe.install(), "behavioural probe failed to install"

    stage1_proof = None
    if arm == "stage1":
        from inference.agent import tool_agent as stage1_tool_agent
        from inference.framework import solver as stage1_solver
        stage1_proof = install_stage1_adapter(
            workdir=workdir,
            snapshot_root=snapshot_root,
            execution_inputs=execution_inputs,
            tool_agent_module=stage1_tool_agent,
            solver_module=stage1_solver,
            sandbox_module=ptx,
        )
        print("[wave] Stage 1 adapter: installed after duck/probe layers", flush=True)

    drv = module_from_verified_bytes(
        "pc_driver", bound_ab / "pc_driver.py", execution_inputs["driver"])
    verify_loaded_snapshot_modules(snapshot_root)
    bld.BASE_NB = resolve_checkout_path(
        REPO, _git_common_dir(REPO), Path("submission/_duck_base/duck-base.ipynb"))
    source_hash, patch_hash = bld._source_hashes()

    # The SCORED solver, not a reconstruction: the same pickles the GPU
    # kernels restore (concurrency 28, 7920 s box, analyzer_timeout 900,
    # max_actions_per_game None). pc_main re-pins per_game_s/concurrency from
    # the geometry argument, exactly as the kernels do.
    benchmark_pickle = resolve_checkout_path(
        REPO, _git_common_dir(REPO), Path("scratchpad/taaf_scored_ref/benchmark_initial.pkl"))
    target_pickle = resolve_checkout_path(
        REPO, _git_common_dir(REPO), Path("scratchpad/taaf_scored_ref/deploy_target.pkl"))
    verify_loaded_snapshot_modules(snapshot_root)
    bm = pickle.load(io.BytesIO(execution_inputs["harness_pickle"]))
    verify_loaded_snapshot_modules(snapshot_root)
    target = pickle.load(io.BytesIO(execution_inputs["deploy_target_pickle"]))
    verify_loaded_snapshot_modules(snapshot_root)
    artifacts_dir = isolate_solver_artifacts(bm.solver, workdir)
    target.actual_run_as_submission = False   # kernel cell 10 with
    target.is_competition_rerun = False       # TRUE_SUBMISSION=False
    print(f"[wave] scored solver restored: label={bm.solver.label} "
          f"model={bm.solver.model} analyzer_timeout={bm.solver.analyzer_timeout} "
          f"max_actions_per_game={bm.solver.max_actions_per_game} "
          f"artifacts={artifacts_dir}", flush=True)

    if arm == "shipped":
        # The notebook seam: the builder's EXACT prelude rebinds the two
        # driver helpers that would otherwise hard-assert a patch layer.
        shipped = module_from_verified_bytes(
            "build_shipped_screen", bound_ab / "build_shipped_screen.py",
            execution_inputs["build_shipped_screen"])
        SHIPPED_PRELUDE = shipped.SHIPPED_PRELUDE
        verify_loaded_snapshot_modules(snapshot_root)
        exec(compile(SHIPPED_PRELUDE, "<shipped-prelude>", "exec"), drv.__dict__)  # noqa: S102

    return {"drv": drv, "behav_probe": behav_probe, "bm": bm, "target": target,
            "source_hash": source_hash, "patch_hash": patch_hash,
            "stage1_proof": stage1_proof}


def _post_asserts(arm: str, result: dict, geometry: dict) -> None:
    assert result["error"] is None, f"{arm} arm recorded an error:\n{result['error']}"
    assert result["stage"] == "done", result["stage"]
    assert len(result["rows"]) == geometry["clones"], len(result["rows"])
    expected_sources = set(geometry.get("games") or _official_games())
    actual_sources = set(result["rows_by_source"])
    assert actual_sources == expected_sources, (
        f"rows_by_source={sorted(actual_sources)}, expected={sorted(expected_sources)}")
    pd = result["patch_diagnostics"]
    if arm == "shipped":
        proof = result["identity"]["patch_proof"]
        assert proof.get("shipped_no_patch_markers") is True, proof
        assert pd["animation"]["payload_deliveries"] == 0, pd["animation"]
        assert pd["graph"]["sessions_with_graph_state"] == 0, pd["graph"]
        assert pd["watchdog"]["stall_s_observed"] == [], pd["watchdog"]
    else:
        assert result["identity"]["patch_proof"]["watchdog_should_stop_patched"] is True
        stalls = set(pd["watchdog"]["stall_s_observed"])
        assert stalls == {900.0}, (
            f"base arm watchdog stall observed {stalls}, expected {{900.0}}")


# --- main -------------------------------------------------------------------


def _main_impl(
    argv: list[str] | None = None,
    *,
    _signer_holder: dict[str, _Stage1SignerOwner] | None = None,
) -> int | object:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--base-url", required=True,
                        help="OpenAI-compatible base URL incl. /v1, e.g. "
                             "https://<you>--arc3-vllm-serve.modal.run/v1")
    parser.add_argument("--token", default=os.environ.get("ARC3_VLLM_TOKEN", ""),
                        help="bearer token (default: $ARC3_VLLM_TOKEN)")
    parser.add_argument("--clones", type=int, default=28)
    parser.add_argument("--per-game-s", type=int, default=7920)
    parser.add_argument("--concurrency", type=int, default=28,
                        help="derate if the endpoint saturates — but a derated "
                             "wave cannot certify (geometry contract)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--contract-manifest", type=Path,
                        help="immutable screen manifest written before launch")
    parser.add_argument(
        "--expected-block-contract-sha256",
        help="parent-issued launch anchor (required for server identity)",
    )
    parser.add_argument("--experimental-arm",
                        help="experimental arm name in --contract-manifest")
    parser.add_argument("--games", default="",
                        help="comma-separated official game stems for a screening subset")
    parser.add_argument("--analyzer-temperature", type=float)
    parser.add_argument("--analyzer-seed", type=int)
    parser.add_argument("--multimodal-upscale", type=int)
    parser.add_argument("--preflight-timeout", type=float, default=3600.0)
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument(
        "--host-check", action="store_true",
        help="load the exact local harness and scored artifacts, then exit before networking")
    parser.add_argument(
        "--attestation-seed-fd", action="append", type=int,
        help="Stage1-only inherited descriptor containing one 32-byte signing seed",
    )
    args = parser.parse_args(argv)
    if args.arm != "stage1" and args.attestation_seed_fd:
        parser.error("attestation descriptor is allowed only for Stage1 protocol runs")
    if not args.token and not args.host_check:
        parser.error("--token or $ARC3_VLLM_TOKEN is required")
    if args.contract_manifest is None or not args.experimental_arm:
        parser.error("--contract-manifest and --experimental-arm are required")
    try:
        provenance = load_arm_provenance(
            args.contract_manifest, args.experimental_arm,
            args.expected_block_contract_sha256,
        )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(f"cannot load immutable arm provenance: {exc}")
    if provenance["runner_arm"] != args.arm:
        parser.error("--arm does not match immutable manifest runner_arm")
    if provenance["expected_model"] != SERVED_MODEL_NAME:
        parser.error("effective imported served model does not match immutable manifest")
    if Path(provenance["arm_root"]).resolve(strict=False) != args.out.resolve(strict=False):
        parser.error("--out does not match immutable manifest arm_root")
    try:
        request_controls_v1 = request_controls_v1_from_manifest_config(
            provenance.get("expected_config", {}))
    except (TypeError, ValueError) as exc:
        parser.error(f"invalid manifest request controls: {exc}")
    token = args.token or "host-check-placeholder"
    base_url = args.base_url.rstrip("/")
    try:
        actual_endpoint = endpoint_fingerprint(base_url)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        validate_cli_endpoint(base_url, provenance["endpoint_fingerprint"])
    except ValueError as exc:
        parser.error(str(exc))
    signer_owner: _Stage1SignerOwner | None = None
    if args.arm == "stage1":
        try:
            expected_config = provenance["expected_config"]
            if type(expected_config) is not dict:
                raise ValueError("invalid Stage1 attestation public contract")
            adoption = expected_config.get("stage1_adoption_v1")
            if (type(adoption) is not dict
                    or len(adoption) != 1
                    or any(type(key) is not str
                           or key != "attestation_public_contract"
                           for key in adoption)):
                raise ValueError("invalid Stage1 attestation public contract")
            public_contract = _validated_stage1_public_contract(
                adoption.get("attestation_public_contract"))
        except (KeyError, TypeError, ValueError):
            parser.error("invalid Stage1 attestation public contract")
        descriptors = args.attestation_seed_fd or []
        if args.host_check:
            if descriptors:
                parser.error("host-check does not accept an attestation descriptor")
        else:
            if not descriptors:
                parser.error("missing required Stage1 attestation descriptor")
            if len(descriptors) != 1:
                parser.error("duplicate attestation descriptor; exactly one is required")
            read_failed = False
            signer = None
            try:
                signer = read_one_shot_signer(descriptors[0], public_contract)
            except BaseException:
                read_failed = True
                signer = None
            if read_failed or signer is None:
                parser.error(
                    "attestation descriptor must contain exactly 32 matching seed bytes")
            signer_owner = _Stage1SignerOwner(signer)
            signer = None
            if _signer_holder is not None:
                _signer_holder["owner"] = signer_owner
    identity_paths = identity_code_paths(Path(__file__).resolve(), arm=args.arm)
    execution_inputs = verified_execution_inputs(identity_paths)
    source_graph = capture_verified_source_graph(verified_source_roots(arm=args.arm))
    bound_code_hashes = {
        name: hashlib.sha256(content).hexdigest()
        for name, content in execution_inputs.items()
    }
    bound_code_hashes["verified_source_graph"] = verified_source_graph_sha256(source_graph)

    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = result_dir(args.out, args.arm, ts)
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_root = out_dir / ".verified_source_snapshot"
    materialize_verified_source_graph(snapshot_root, source_graph)
    if args.arm == "stage1":
        adoption_source = execution_inputs.get("stage1_adoption")
        if adoption_source is not None:
            adoption_path = snapshot_root / "offkaggle/stage1_adoption.py"
            adoption_path.parent.mkdir(parents=True, exist_ok=True)
            adoption_path.write_bytes(adoption_source)
    _install_paths(snapshot_root, arm=args.arm)

    bound_ab = snapshot_root / "ab"
    module_from_verified_bytes(
        "patch_closure_config", bound_ab / "patch_closure_config.py",
        execution_inputs["patch_closure_config"])
    module_from_verified_bytes(
        "shipped_screen_config", bound_ab / "shipped_screen_config.py",
        execution_inputs["shipped_screen_config"])
    deadline_policy = module_from_verified_bytes(
        "deadline_policy", identity_paths["deadline_policy"],
        execution_inputs["deadline_policy"])
    verify_loaded_snapshot_modules(snapshot_root)
    contract = arm_contract(args.arm)
    overrides = {}
    if args.analyzer_temperature is not None:
        overrides["LOCAL_ANALYZER_TEMPERATURE"] = str(args.analyzer_temperature)
    if args.analyzer_seed is not None:
        overrides["LOCAL_ANALYZER_SEED"] = str(args.analyzer_seed)
    if args.multimodal_upscale is not None:
        overrides["MULTIMODAL_UPSCALE"] = str(args.multimodal_upscale)
    try:
        overrides = validated_env_overrides(overrides)
        focus_games = parse_focus_games(args.games) if args.games.strip() else ()
    except ValueError as exc:
        parser.error(str(exc))
    verify_loaded_snapshot_modules(snapshot_root)
    try:
        _install_env(
            args.arm, base_url, token, out_dir, overrides,
            request_controls_v1=request_controls_v1,
        )
    except ValueError as exc:
        parser.error(str(exc))
    environment_root = Path(os.environ["ARC_ENVIRONMENTS_DIR"])
    revision = toolkit_revision()
    provenance["actual_hashes"] = {
        **bound_code_hashes,
        "environment_manifest_sha256": environment_manifest_sha256(environment_root),
        "toolkit_revision_sha256": hashlib.sha256(revision.encode("utf-8")).hexdigest(),
    }
    provenance["actual_environment"] = {
        "root": str(environment_root.resolve(strict=False)),
        "manifest_sha256": provenance["actual_hashes"]["environment_manifest_sha256"],
        "toolkit_revision": revision,
        "full_game_ids": list(full_environment_ids(environment_root)),
    }
    if provenance["actual_environment"]["full_game_ids"] != provenance["environment_ids"]:
        raise RuntimeError("ordered environment IDs drifted from immutable manifest")
    if provenance["actual_hashes"] != provenance["expected_hashes"]:
        raise RuntimeError("effective code/environment digests drifted from immutable manifest")

    from patch_closure_config import GEOMETRY  # the registered contract
    geometry = {"clones": args.clones, "per_game_s": args.per_game_s,
                "concurrency": args.concurrency}
    if focus_games:
        geometry["games"] = focus_games
    if geometry != GEOMETRY:
        print(f"[wave] WARNING: geometry {geometry} != registered {GEOMETRY} — "
              "this wave is a PLUMBING CHECK; classify_shipped will refuse the "
              "pair (INVALID) at anything but the frozen geometry.", flush=True)

    if not args.skip_preflight and not args.host_check:
        _preflight(base_url, token, args.preflight_timeout)

    deadline_jobs = tuple(
        deadline_policy.DeadlineJob(job_id, source_id)
        for job_id, source_id in provenance["clone_map"]
    )
    deadline_budget = deadline_policy.DeadlineBudget(
        jobs=deadline_jobs,
        total_s=LOCAL_DEADLINE_TOTAL_S,
        setup_reserve_s=LOCAL_SETUP_RESERVE_S,
        finalization_reserve_s=LOCAL_FINALIZATION_RESERVE_S,
        request_reserve_s=LOCAL_REQUEST_RESERVE_S,
        tool_reserve_s=LOCAL_TOOL_RESERVE_S,
        cancellation_grace_s=LOCAL_CANCELLATION_GRACE_S,
    )
    setup_failed = False
    state = None
    try:
        state = _setup_arm(args.arm, out_dir, execution_inputs, snapshot_root)
    except BaseException:
        if signer_owner is None:
            raise
        setup_failed = True
        state = None
    if setup_failed or state is None:
        return _RUNNER_SETUP_FAILED
    deadline_budget.mark_setup_complete()
    imported_modules = (
        "patch_closure_config", "shipped_screen_config", "build_patch_closure",
        "dry_run", "behav_probe", "pc_driver", "inference.agent.tool_agent",
        "inference.agent.python_tool_sandbox", "inference.framework.solver",
        "taaf.benchmark", "taaf.competition_arcade", "taaf.game_api", "arc_agi",
    )
    if args.arm == "stage1":
        imported_modules += (
            "submission._qwen38_stage1.stage1_patch",
            "submission._qwen38_stage1.evidence_store",
            "submission._qwen38_stage1.typed_state",
        )
    verify_imported_snapshot_origins(snapshot_root, imported_modules)
    if args.host_check:
        print("[wave] local host check: exact harness and scored artifacts OK", flush=True)
        return 0
    patch_sha = contract["patch_sha256"] or state["patch_hash"]

    print(f"[wave] arm={args.arm} geometry={geometry} out={out_dir}", flush=True)
    t0 = time.time()
    def re_attest_identity():
        current_revision = toolkit_revision()
        return {
            **identity_code_hashes(Path(__file__).resolve(), arm=args.arm),
            "environment_manifest_sha256": environment_manifest_sha256(environment_root),
            "toolkit_revision_sha256": hashlib.sha256(
                current_revision.encode("utf-8")).hexdigest(),
        }

    def validate_completed_result(candidate_result):
        _post_asserts(args.arm, candidate_result, geometry)
        artifact = out_dir / RESULT_FILENAME
        assert artifact.is_file(), f"driver did not write {artifact}"

    execution_failed = False
    result = None
    try:
        result = run_with_deadline_observation(
            solver=state["bm"].solver,
            budget=deadline_budget,
            run=lambda: state["drv"].pc_main(
                bm=SimpleNamespace(solver=state["bm"].solver),
                target=state["target"],
                working_dir=out_dir,
                arm=args.arm,
                arm_env=contract["arm_env"],
                hypothesis=contract["hypothesis"],
                geometry=geometry,
                source_base_sha256=state["source_hash"],
                patch_sha256=patch_sha,
                reading=contract["reading"],
                behav_report=state["behav_probe"].report,
                behav_assert=state["behav_probe"].assert_observed,
                provenance=provenance,
                identity_re_attest=re_attest_identity,
                **({"sign_projection": signer_owner.sign}
                   if signer_owner is not None else {})),
            post_validate=validate_completed_result,
            report_path=out_dir / DEADLINE_REPORT_FILENAME,
            policy_sha256=bound_code_hashes["deadline_policy"],
            toolkit_revision=revision,
        )
    except BaseException:
        if signer_owner is None:
            raise
        execution_failed = True
        result = None
    if execution_failed:
        return _RUNNER_EXECUTION_FAILED

    artifact = out_dir / RESULT_FILENAME
    print(f"\n[wave] DONE arm={args.arm} in {round((time.time() - t0) / 60, 1)} min")
    print(f"[wave] artifact: {artifact}")
    print("[wave] classify the pair with:\n"
          "  .venv/bin/python submission/_ab_patch_closure/classify_shipped.py "
          "<shipped>/patch_closure_result.json <base>/patch_closure_result.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    signer_holder: dict[str, _Stage1SignerOwner] = {}
    try:
        result = _main_impl(argv, _signer_holder=signer_holder)
        if result is _RUNNER_SETUP_FAILED:
            raise RuntimeError("runner setup failed") from None
        if result is _RUNNER_EXECUTION_FAILED:
            raise RuntimeError("runner execution failed") from None
        return int(result)
    finally:
        owner = signer_holder.pop("owner", None)
        if owner is not None:
            owner.discard()


if __name__ == "__main__":
    raise SystemExit(main())
