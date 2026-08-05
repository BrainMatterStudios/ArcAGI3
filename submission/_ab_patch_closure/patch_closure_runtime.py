"""Runtime identity capture and validation for patch-closure artifacts.

This module is also inlined into generated Kaggle run cells. Keep it
self-contained and inject external boundaries so the emitted code is executable
under tests as well as in the notebook runtime.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping


RUNTIME_SNAPSHOT_SCHEMA_VERSION = 1
RUNTIME_CAPTURE_PHASES = (
    "notebook_started",
    "run_cell_started",
    "identity_observed",
    "benchmark_configured",
)
MODEL_DATASET_SOURCE = "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot"
BUNDLE_DATASET_SOURCE = "ahmedmobasher86/taaf-src-hybrid"
SERVED_MODEL_NAME = "vrfai/Qwen3.6-27B-FP8"
ANALYZER_BASE_URL = "http://127.0.0.1:1234/v1"
EXPECTED_ANALYZER = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "seed": -1,
    "context_window": 32768,
}
DECLARED_ANALYZER_ENVIRONMENT = {
    "LOCAL_ANALYZER_BASE_URL": ANALYZER_BASE_URL,
    "OPENAI_BASE_URL": ANALYZER_BASE_URL,
    "LOCAL_ANALYZER_PROVIDER": "vllm",
    "OPENAI_PROVIDER": "vllm",
    "LOCAL_ANALYZER_MODEL_ID": SERVED_MODEL_NAME,
    "INFERENCE_ANALYZER_MODEL": SERVED_MODEL_NAME,
    "LOCAL_ANALYZER_CONTEXT_WINDOW": "32768",
    "LOCAL_ANALYZER_TEMPERATURE": "0.6",
    "LOCAL_ANALYZER_TOP_P": "0.95",
    "LOCAL_ANALYZER_TOP_K": "20",
    "LOCAL_ANALYZER_SEED": None,
}
EXPECTED_ANALYZER_RESOLUTION = {
    "selector": "local",
    "provider": "vllm",
    "base_url": ANALYZER_BASE_URL,
    "model_id": SERVED_MODEL_NAME,
}
EXPECTED_BENCHMARK = {
    "solver_class": "HarnessSolver",
    "concurrency": 28,
    "per_game_runtime_attributes": {"max_runtime_s_per_game": 7920.0},
    "n_games": 28,
    "n_repeats": 1,
    "per_game_budget_s": 7920.0,
}
# Frozen from read-only checked Kaggle artifacts on 2026-08-05. Full commands,
# selected config fields, and source-vs-untracked exclusions are recorded in
# docs/superpowers/specs/2026-08-05-patch-closure-runtime-attestation-design.md.
MODEL_CONFIG_SHA256 = "6122cae6a3eb778c512277fed9feba16fc81f00e8d1f1c599fe973a1b07674f7"
MODEL_CONFIG_IDENTITY = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "quantization": {
        "method": "compressed-tensors",
        "format": "float-quantized",
    },
}
BUNDLE_MARKER_SHA256 = "52f844965b2b80de6e6ef759dfc9ffa3258f42407e0ed1788ec28ff250a7a8cb"
BUNDLE_MARKER = {
    "schema_version": 1,
    "created_at": "2026-06-12T09:57:04.082789",
    "benchmark_label": "duck-harness-kaggle",
    "notebook": "taaf_kaggle_run_share.ipynb",
}
BUNDLE_SETUP_COMMANDS_SHA256 = "650c2cfe94b972c38883861a2c648e4e32f35d7eefb6af43afaa5b844d0a6bf6"
BUNDLE_MODULE_SHA256 = {
    "inference.agent.tool_agent": "535ee88b81b262fa5aedb785466ade9f3183a6417656fb6733427242baac7c9d",
    "inference.framework.solver": "be99d87b20c325a0cfe9045ba616ceb2f12dd30ca22da5cb78fa5ede24cece0e",
    "taaf.benchmark": "d273e8056f83a3d1557d31c50c9716ed205258c8b1ba31747367a743d51c9497",
}
EXPECTED_SERVER_STATIC_FLAGS = {
    "--served-model-name": SERVED_MODEL_NAME,
    "--host": "127.0.0.1",
    "--port": "1234",
    "--tensor-parallel-size": "1",
    "--enable-auto-tool-choice": True,
    "--tool-call-parser": "qwen3_coder",
    "--generation-config": "vllm",
    "--enable-prefix-caching": True,
    "--default-chat-template-kwargs": '{"preserve_thinking": true}',
    "--reasoning-parser": "qwen3",
    "--max-model-len": "65536",
}
_ANALYZER_ENV_KEYS = tuple(DECLARED_ANALYZER_ENVIRONMENT)
_RUNTIME_ATTRIBUTE_NAMES = ("max_runtime_s_per_game", "max_runtime_s")
_runtime_proc_root = Path("/proc")


def _runtime_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _runtime_request_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _runtime_process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _runtime_string_path(value: Any) -> str:
    return str(Path(str(value)).absolute())


def _runtime_real_path(value: Any) -> str:
    return str(Path(str(value)).resolve())


def _runtime_parse_server_flags(argv: list[str]) -> dict[str, Any]:
    flags: dict[str, Any] = {}
    index = 0
    while index < len(argv):
        item = argv[index]
        if not item.startswith("--"):
            index += 1
            continue
        if index + 1 >= len(argv) or argv[index + 1].startswith("--"):
            flags[item] = True
            index += 1
        else:
            flags[item] = argv[index + 1]
            index += 2
    return flags


def _runtime_models_api(value: Any) -> dict[str, Any]:
    data = value.get("data") if isinstance(value, Mapping) else None
    cards = []
    if isinstance(data, list):
        for card in data:
            if not isinstance(card, Mapping):
                cards.append({"invalid_card": copy.deepcopy(card)})
                continue
            cards.append(
                {
                    "id": card.get("id"),
                    "object": card.get("object"),
                    "owned_by": card.get("owned_by"),
                    "root": card.get("root"),
                    "parent": card.get("parent"),
                    "max_model_len": card.get("max_model_len"),
                }
            )
    return {
        "object": value.get("object") if isinstance(value, Mapping) else None,
        "cards": cards,
    }


def _runtime_model_config_identity(value: Any) -> dict[str, Any]:
    config = value if isinstance(value, Mapping) else {}
    quantization = config.get("quantization_config")
    quantization = quantization if isinstance(quantization, Mapping) else {}
    return {
        "architectures": copy.deepcopy(config.get("architectures")),
        "model_type": config.get("model_type"),
        "quantization": {
            "method": quantization.get("quant_method"),
            "format": quantization.get("format"),
        },
    }


def new_runtime_snapshot() -> dict[str, Any]:
    """Create the earliest authenticated runtime phase."""
    return {
        "schema_version": RUNTIME_SNAPSHOT_SCHEMA_VERSION,
        "capture_phase": "run_cell_started",
    }


def capture_runtime_identity(
    snapshot: MutableMapping[str, Any],
    *,
    analyzer_module: Any,
    solver: Any,
    bundle_dir: Any,
    input_paths: Mapping[str, Any],
    loaded_modules: Mapping[str, Any],
    environ: Mapping[str, str],
    working_dir: Any,
    proc_root: Any = None,
    process_alive: Callable[[int], bool] | None = None,
    request_json: Callable[[str], Any] | None = None,
) -> MutableMapping[str, Any]:
    """Progressively capture effective analyzer, bundle, and server identity."""
    selector = str(getattr(solver, "model", ""))
    snapshot["analyzer"] = {
        "temperature": getattr(analyzer_module, "_LOCAL_ANALYZER_TEMPERATURE", None),
        "top_p": getattr(analyzer_module, "_LOCAL_ANALYZER_TOP_P", None),
        "top_k": getattr(analyzer_module, "_LOCAL_ANALYZER_TOP_K", None),
        "seed": getattr(analyzer_module, "_LOCAL_ANALYZER_SEED", None),
        "context_window": getattr(analyzer_module, "_LOCAL_ANALYZER_CONTEXT_WINDOW", None),
        "declared_environment": {key: environ.get(key) for key in _ANALYZER_ENV_KEYS},
        "resolved": {
            "selector": selector,
            "provider": None,
            "base_url": None,
            "model_id": None,
        },
    }
    resolved = analyzer_module._resolve_analyzer_model(selector)
    snapshot["analyzer"]["resolved"] = {
        "selector": selector,
        "provider": getattr(resolved, "provider", None),
        "base_url": getattr(resolved, "base_url", None),
        "model_id": getattr(resolved, "model_id", None),
    }

    (
        bundle_mount_path,
        bundle_mount_real_path,
        bundle_path,
        bundle_real_path,
    ) = _runtime_require_bundle_mapping(input_paths, bundle_dir)
    marker_path = bundle_path / "taaf-kaggle-bundle.json"
    setup_commands_path = bundle_path / "setup_commands.json"
    module_records = {}
    for name, module in loaded_modules.items():
        module_path = Path(str(getattr(module, "__file__", ""))).absolute()
        module_records[str(name)] = {
            "path": str(module_path),
            "real_path": str(module_path.resolve()),
            "sha256": _runtime_sha256(module_path),
        }
    snapshot["bundle"] = {
        "dataset_source": BUNDLE_DATASET_SOURCE,
        "dataset_mount_path": str(bundle_mount_path),
        "dataset_mount_real_path": str(bundle_mount_real_path),
        "path": str(bundle_path),
        "real_path": str(bundle_real_path),
        "marker_path": str(marker_path),
        "marker_sha256": _runtime_sha256(marker_path),
        "marker": json.loads(marker_path.read_text()),
        "setup_commands_path": str(setup_commands_path),
        "setup_commands_sha256": _runtime_sha256(setup_commands_path),
        "loaded_modules": module_records,
    }

    model_mount_path = Path(str(input_paths.get(MODEL_DATASET_SOURCE, ""))).absolute()
    model_real_path = model_mount_path.resolve()
    config_path = model_mount_path / "config.json"
    config = json.loads(config_path.read_text())
    working_path = Path(str(working_dir)).absolute()
    pid_path = working_path / "vllm-openai-server.pid"
    pid = int(pid_path.read_text().strip())
    actual_proc_root = Path(proc_root) if proc_root is not None else _runtime_proc_root
    argv = [
        part.decode("utf-8", errors="replace")
        for part in (actual_proc_root / str(pid) / "cmdline").read_bytes().split(b"\0")
        if part
    ]
    alive_check = process_alive if process_alive is not None else _runtime_process_alive
    api_request = request_json if request_json is not None else _runtime_request_json
    base_url = str(getattr(resolved, "base_url", "")).rstrip("/")
    snapshot["model"] = {
        "dataset_source": MODEL_DATASET_SOURCE,
        "mount_path": str(model_mount_path),
        "real_path": str(model_real_path),
        "config_path": str(config_path),
        "config_sha256": _runtime_sha256(config_path),
        "config_identity": _runtime_model_config_identity(config),
        "server_process": {
            "pid_file": str(pid_path),
            "alive": bool(alive_check(pid)),
            "argv": argv,
            "parsed_flags": _runtime_parse_server_flags(argv),
        },
        "models_api": _runtime_models_api(api_request(f"{base_url}/models")),
    }
    snapshot["capture_phase"] = "identity_observed"
    return snapshot


def capture_benchmark_runtime(
    snapshot: MutableMapping[str, Any],
    *,
    benchmark: Any,
    per_game_budget_s: Any,
) -> MutableMapping[str, Any]:
    """Capture the effective solver after every generated assignment."""
    solver = getattr(benchmark, "solver", None)
    runtime_attributes = {
        name: (
            float(getattr(solver, name))
            if isinstance(getattr(solver, name), (int, float))
            and not isinstance(getattr(solver, name), bool)
            else copy.deepcopy(getattr(solver, name))
        )
        for name in _RUNTIME_ATTRIBUTE_NAMES
        if hasattr(solver, name)
    }
    snapshot["benchmark"] = {
        "solver_class": type(solver).__name__,
        "concurrency": getattr(solver, "concurrency", None),
        "per_game_runtime_attributes": runtime_attributes,
        "n_games": len(getattr(benchmark, "games", []) or []),
        "n_repeats": getattr(benchmark, "n_passes", None),
        "per_game_budget_s": float(per_game_budget_s),
    }
    snapshot["capture_phase"] = "benchmark_configured"
    return snapshot


def _runtime_exact_reasons(
    observed: Any, expected: Mapping[str, Any], label: str
) -> list[str]:
    if not isinstance(observed, Mapping):
        return [f"runtime snapshot {label} mapping is required"]
    reasons = []
    for field, expected_value in expected.items():
        value = observed.get(field)
        if type(value) is not type(expected_value) or value != expected_value:
            reasons.append(f"runtime snapshot {label}.{field} does not match the frozen runtime")
    if set(observed) != set(expected):
        reasons.append(f"runtime snapshot {label} fields do not match the frozen schema")
    return reasons


def _runtime_path_matches(value: Any, *expected: Any) -> bool:
    if not isinstance(value, str) or not value or not os.path.isabs(value):
        return False
    normalized = os.path.normpath(value)
    return normalized in {os.path.normpath(str(item)) for item in expected}


def _runtime_path_beneath(value: Any, root: Any, relative: str | None = None) -> bool:
    if not isinstance(value, str) or not isinstance(root, str):
        return False
    normalized = Path(os.path.normpath(value))
    normalized_root = Path(os.path.normpath(root))
    try:
        rel = normalized.relative_to(normalized_root)
    except ValueError:
        return False
    return relative is None or str(rel) == relative


def _runtime_require_bundle_mapping(
    input_paths: Mapping[str, Any], bundle_dir: Any
) -> tuple[Path, Path, Path, Path]:
    mapped = input_paths.get(BUNDLE_DATASET_SOURCE)
    if mapped is None or not str(mapped).strip():
        raise ValueError(
            f"runtime capture requires a nonempty bundle dataset mapping for "
            f"{BUNDLE_DATASET_SOURCE}"
        )
    bundle_mount_path = Path(str(mapped))
    if not bundle_mount_path.is_absolute():
        raise ValueError(
            f"runtime capture requires an absolute nonempty bundle dataset mapping for "
            f"{BUNDLE_DATASET_SOURCE}"
        )
    bundle_path = Path(str(bundle_dir)).absolute()
    bundle_real_path = bundle_path.resolve()
    bundle_mount_real_path = bundle_mount_path.resolve()
    try:
        bundle_path.relative_to(bundle_mount_path)
        bundle_real_path.relative_to(bundle_mount_real_path)
    except ValueError as error:
        raise ValueError(
            "runtime bundle path and realpath must be contained by the bundle dataset mapping"
        ) from error
    return (
        bundle_mount_path,
        bundle_mount_real_path,
        bundle_path,
        bundle_real_path,
    )


def _runtime_analyzer_reasons(value: Any) -> list[str]:
    if not isinstance(value, Mapping):
        return ["runtime snapshot analyzer mapping is required"]
    reasons = _runtime_exact_reasons(
        {field: value.get(field) for field in EXPECTED_ANALYZER},
        EXPECTED_ANALYZER,
        "analyzer",
    )
    if value.get("declared_environment") != DECLARED_ANALYZER_ENVIRONMENT:
        reasons.append("runtime snapshot analyzer.declared_environment does not match setup")
    if value.get("resolved") != EXPECTED_ANALYZER_RESOLUTION:
        reasons.append("runtime snapshot analyzer.resolved does not match the served model")
    expected_fields = set(EXPECTED_ANALYZER) | {"declared_environment", "resolved"}
    if set(value) != expected_fields:
        reasons.append("runtime snapshot analyzer fields do not match the frozen schema")
    return reasons


def _runtime_benchmark_reasons(value: Any) -> list[str]:
    return _runtime_exact_reasons(value, EXPECTED_BENCHMARK, "benchmark")


def _runtime_model_reasons(value: Any) -> list[str]:
    if not isinstance(value, Mapping):
        return ["runtime snapshot model mapping is required"]
    reasons = []
    if value.get("dataset_source") != MODEL_DATASET_SOURCE:
        reasons.append("runtime snapshot model.dataset_source is not authoritative")
    mount_path = value.get("mount_path")
    real_path = value.get("real_path")
    if not _runtime_path_matches(mount_path, mount_path):
        reasons.append("runtime snapshot model.mount_path must be an absolute dataset path")
    if not _runtime_path_matches(real_path, real_path):
        reasons.append("runtime snapshot model.real_path must be an absolute resolved path")
    if not _runtime_path_beneath(value.get("config_path"), mount_path, "config.json"):
        reasons.append("runtime snapshot model.config_path must resolve from the model mount")
    if value.get("config_sha256") != MODEL_CONFIG_SHA256:
        reasons.append("runtime snapshot model.config_sha256 is not authoritative")
    if value.get("config_identity") != MODEL_CONFIG_IDENTITY:
        reasons.append("runtime snapshot model.config_identity is not authoritative")

    process = value.get("server_process")
    if not isinstance(process, Mapping):
        reasons.append("runtime snapshot model server process evidence is required")
    else:
        if process.get("alive") is not True:
            reasons.append("runtime snapshot model server process is not alive")
        if not _runtime_path_matches(
            process.get("pid_file"),
            process.get("pid_file"),
        ) or Path(str(process.get("pid_file"))).name != "vllm-openai-server.pid":
            reasons.append("runtime snapshot model server process pid file is invalid")
        argv = process.get("argv")
        parsed = process.get("parsed_flags")
        if not isinstance(argv, list) or not argv or any(not isinstance(item, str) for item in argv):
            reasons.append("runtime snapshot model server process argv is required")
        elif _runtime_parse_server_flags(argv) != parsed:
            reasons.append("runtime snapshot model server process parsed_flags do not match argv")
        expected_flag_names = {"--model", *EXPECTED_SERVER_STATIC_FLAGS}
        if not isinstance(parsed, Mapping) or set(parsed) != expected_flag_names:
            reasons.append("runtime snapshot model server process flag set is invalid")
        elif any(
            parsed.get(flag) != expected
            for flag, expected in EXPECTED_SERVER_STATIC_FLAGS.items()
        ):
            reasons.append("runtime snapshot model server process static flags are invalid")
        if not isinstance(parsed, Mapping) or not _runtime_path_matches(
            parsed.get("--model"), mount_path, real_path
        ):
            reasons.append("runtime snapshot model server process --model is not the resolved dataset")

    expected_card = {
        "id": SERVED_MODEL_NAME,
        "object": "model",
        "owned_by": "vllm",
        "parent": None,
        "max_model_len": 65536,
    }
    models_api = value.get("models_api")
    cards = models_api.get("cards") if isinstance(models_api, Mapping) else None
    card = cards[0] if isinstance(cards, list) and len(cards) == 1 else None
    if not isinstance(models_api, Mapping) or not isinstance(card, Mapping) or not (
        models_api.get("object") == "list"
        and {key: card.get(key) for key in expected_card} == expected_card
        and set(card) == {*expected_card, "root"}
        and _runtime_path_matches(card.get("root"), mount_path, real_path)
    ):
        reasons.append("runtime snapshot model models_api does not prove the served alias/root")
    return reasons


def _runtime_bundle_reasons(value: Any) -> list[str]:
    if not isinstance(value, Mapping):
        return ["runtime snapshot bundle mapping is required"]
    reasons = []
    if value.get("dataset_source") != BUNDLE_DATASET_SOURCE:
        reasons.append("runtime snapshot bundle.dataset_source is not authoritative")
    mount_path = value.get("dataset_mount_path")
    mount_real_path = value.get("dataset_mount_real_path")
    path = value.get("path")
    real_path = value.get("real_path")
    if not _runtime_path_matches(mount_path, mount_path):
        reasons.append(
            "runtime snapshot bundle.dataset_mount_path must be a nonempty absolute path"
        )
    if not _runtime_path_matches(mount_real_path, mount_real_path):
        reasons.append(
            "runtime snapshot bundle.dataset_mount_real_path must be a nonempty absolute path"
        )
    if not _runtime_path_beneath(path, mount_path):
        reasons.append(
            "runtime snapshot bundle.path is not contained by bundle.dataset_mount_path"
        )
    if not _runtime_path_beneath(real_path, mount_real_path):
        reasons.append(
            "runtime snapshot bundle.real_path is not contained by "
            "bundle.dataset_mount_real_path"
        )
    if not _runtime_path_beneath(value.get("marker_path"), path, "taaf-kaggle-bundle.json"):
        reasons.append("runtime snapshot bundle.marker_path is not under the bundle")
    if value.get("marker_sha256") != BUNDLE_MARKER_SHA256:
        reasons.append("runtime snapshot bundle.marker_sha256 is not authoritative")
    if value.get("marker") != BUNDLE_MARKER:
        reasons.append("runtime snapshot bundle.marker is not authoritative")
    if not _runtime_path_beneath(value.get("setup_commands_path"), path, "setup_commands.json"):
        reasons.append("runtime snapshot bundle.setup_commands_path is not under the bundle")
    if value.get("setup_commands_sha256") != BUNDLE_SETUP_COMMANDS_SHA256:
        reasons.append("runtime snapshot bundle.setup_commands_sha256 is not authoritative")
    modules = value.get("loaded_modules")
    if not isinstance(modules, Mapping) or set(modules) != set(BUNDLE_MODULE_SHA256):
        reasons.append("runtime snapshot bundle loaded_modules set is not authoritative")
    else:
        for name, expected_sha in BUNDLE_MODULE_SHA256.items():
            record = modules.get(name)
            if not isinstance(record, Mapping):
                reasons.append(f"runtime snapshot bundle loaded module {name} is missing")
                continue
            if not _runtime_path_beneath(record.get("real_path"), real_path):
                reasons.append(f"runtime snapshot bundle loaded module {name} is outside the bundle")
            if record.get("sha256") != expected_sha:
                reasons.append(f"runtime snapshot bundle loaded module {name} hash is not authoritative")
    return reasons


def runtime_snapshot_invalid_reasons(
    value: Any, *, require_complete: bool
) -> list[str]:
    """Validate every observed section, with phase-aware completion rules."""
    if not isinstance(value, Mapping):
        return ["runtime snapshot mapping is required"]
    reasons = []
    if value.get("schema_version") != RUNTIME_SNAPSHOT_SCHEMA_VERSION:
        reasons.append("runtime snapshot schema_version must be 1")
    phase = value.get("capture_phase")
    if phase not in RUNTIME_CAPTURE_PHASES:
        reasons.append("runtime snapshot capture_phase is invalid")
        return reasons
    if phase == "notebook_started":
        unavailable = {"analyzer", "bundle", "model", "benchmark"} & set(value)
        if unavailable:
            reasons.append(
                "runtime snapshot runtime evidence is unavailable at notebook_started"
            )
    if "benchmark" in value and phase != "benchmark_configured":
        reasons.append("runtime snapshot benchmark is unavailable before benchmark_configured")
    if "bundle" in value and "analyzer" not in value:
        reasons.append("runtime snapshot bundle requires earlier analyzer evidence")
    if "model" in value and not {"analyzer", "bundle"} <= set(value):
        reasons.append("runtime snapshot model requires earlier analyzer and bundle evidence")
    if phase == "run_cell_started" and "model" in value:
        reasons.append("runtime snapshot complete identity requires phase identity_observed")
    if phase in {"identity_observed", "benchmark_configured"}:
        for section in ("analyzer", "bundle", "model"):
            if section not in value:
                reasons.append(f"runtime snapshot {section} is required at {phase}")
    if phase == "benchmark_configured" and "benchmark" not in value:
        reasons.append("runtime snapshot benchmark is required at benchmark_configured")
    if require_complete and phase != "benchmark_configured":
        reasons.append("completed result requires runtime snapshot phase benchmark_configured")
    for section, validator in (
        ("analyzer", _runtime_analyzer_reasons),
        ("bundle", _runtime_bundle_reasons),
        ("model", _runtime_model_reasons),
        ("benchmark", _runtime_benchmark_reasons),
    ):
        if section in value:
            reasons.extend(validator(value[section]))
    allowed = {"schema_version", "capture_phase", "analyzer", "bundle", "model", "benchmark"}
    if not set(value) <= allowed:
        reasons.append("runtime snapshot has unsupported top-level fields")
    return reasons


def _runtime_stable_model(value: Mapping[str, Any]) -> dict[str, Any]:
    stable = {
        "dataset_source": value.get("dataset_source"),
        "config_sha256": value.get("config_sha256"),
        "config_identity": copy.deepcopy(value.get("config_identity")),
        "models_api": copy.deepcopy(value.get("models_api")),
    }
    process = value.get("server_process")
    if isinstance(process, Mapping):
        parsed = copy.deepcopy(process.get("parsed_flags"))
        if isinstance(parsed, dict) and "--model" in parsed:
            parsed["--model"] = "<MODEL_REAL_PATH>"
        argv = copy.deepcopy(process.get("argv"))
        if isinstance(argv, list):
            model_paths = {value.get("mount_path"), value.get("real_path")}
            argv = ["<MODEL_REAL_PATH>" if item in model_paths else item for item in argv]
        stable["server_process"] = {
            "alive": process.get("alive"),
            "argv": argv,
            "parsed_flags": parsed,
        }
    models_api = stable.get("models_api")
    if isinstance(models_api, dict):
        cards = models_api.get("cards")
        if isinstance(cards, list):
            for card in cards:
                if isinstance(card, dict) and card.get("root") in {
                    value.get("mount_path"),
                    value.get("real_path"),
                }:
                    card["root"] = "<MODEL_REAL_PATH>"
    return stable


def stable_runtime_identity(value: Any) -> dict[str, Any]:
    """Return only cross-arm-stable observed identity, excluding local paths."""
    if not isinstance(value, Mapping):
        return {}
    stable = {}
    if isinstance(value.get("analyzer"), Mapping):
        stable["analyzer"] = copy.deepcopy(value["analyzer"])
    if isinstance(value.get("benchmark"), Mapping):
        stable["benchmark"] = copy.deepcopy(value["benchmark"])
    if isinstance(value.get("model"), Mapping):
        stable["model"] = _runtime_stable_model(value["model"])
    bundle = value.get("bundle")
    if isinstance(bundle, Mapping):
        modules = bundle.get("loaded_modules")
        stable["bundle"] = {
            "dataset_source": bundle.get("dataset_source"),
            "marker_sha256": bundle.get("marker_sha256"),
            "marker": copy.deepcopy(bundle.get("marker")),
            "setup_commands_sha256": bundle.get("setup_commands_sha256"),
            "loaded_module_sha256": {
                name: record.get("sha256") if isinstance(record, Mapping) else None
                for name, record in modules.items()
            }
            if isinstance(modules, Mapping)
            else None,
        }
    return stable


def cross_arm_runtime_invalid_reasons(base: Any, candidate: Any) -> list[str]:
    """Compare every stable section observed by both arms."""
    base_stable = stable_runtime_identity(base)
    candidate_stable = stable_runtime_identity(candidate)
    reasons = []
    for section in base_stable.keys() & candidate_stable.keys():
        if base_stable[section] != candidate_stable[section]:
            reasons.append(f"base and candidate stable runtime {section} identities differ")
    return reasons


def synthetic_runtime_snapshot(path_token: str) -> dict[str, Any]:
    """Return a deterministic, complete, valid snapshot for the local dry run."""
    model_root = f"/kaggle/input/{path_token}-model"
    bundle_root = f"/kaggle/input/{path_token}-bundle"
    parsed_flags = {"--model": model_root, **EXPECTED_SERVER_STATIC_FLAGS}
    argv = ["/usr/bin/python3", "-m", "vllm.entrypoints.openai.api_server"]
    for flag, value in parsed_flags.items():
        argv.append(flag)
        if value is not True:
            argv.append(str(value))
    module_relative_paths = {
        "inference.agent.tool_agent": "src/ARC3-Inference/inference/agent/tool_agent.py",
        "inference.framework.solver": "src/ARC3-Inference/inference/framework/solver.py",
        "taaf.benchmark": "src/tufa-arc-agi-framework/src/taaf/benchmark.py",
    }
    return {
        "schema_version": 1,
        "capture_phase": "benchmark_configured",
        "analyzer": {
            **copy.deepcopy(EXPECTED_ANALYZER),
            "declared_environment": copy.deepcopy(DECLARED_ANALYZER_ENVIRONMENT),
            "resolved": copy.deepcopy(EXPECTED_ANALYZER_RESOLUTION),
        },
        "benchmark": copy.deepcopy(EXPECTED_BENCHMARK),
        "model": {
            "dataset_source": MODEL_DATASET_SOURCE,
            "mount_path": model_root,
            "real_path": model_root,
            "config_path": f"{model_root}/config.json",
            "config_sha256": MODEL_CONFIG_SHA256,
            "config_identity": copy.deepcopy(MODEL_CONFIG_IDENTITY),
            "server_process": {
                "pid_file": "/kaggle/working/vllm-openai-server.pid",
                "alive": True,
                "argv": argv,
                "parsed_flags": parsed_flags,
            },
            "models_api": {
                "object": "list",
                "cards": [
                    {
                        "id": SERVED_MODEL_NAME,
                        "object": "model",
                        "owned_by": "vllm",
                        "root": model_root,
                        "parent": None,
                        "max_model_len": 65536,
                    }
                ],
            },
        },
        "bundle": {
            "dataset_source": BUNDLE_DATASET_SOURCE,
            "dataset_mount_path": bundle_root,
            "dataset_mount_real_path": bundle_root,
            "path": bundle_root,
            "real_path": bundle_root,
            "marker_path": f"{bundle_root}/taaf-kaggle-bundle.json",
            "marker_sha256": BUNDLE_MARKER_SHA256,
            "marker": copy.deepcopy(BUNDLE_MARKER),
            "setup_commands_path": f"{bundle_root}/setup_commands.json",
            "setup_commands_sha256": BUNDLE_SETUP_COMMANDS_SHA256,
            "loaded_modules": {
                name: {
                    "path": f"{bundle_root}/{module_relative_paths[name]}",
                    "real_path": f"{bundle_root}/{module_relative_paths[name]}",
                    "sha256": sha256,
                }
                for name, sha256 in BUNDLE_MODULE_SHA256.items()
            },
        },
    }
