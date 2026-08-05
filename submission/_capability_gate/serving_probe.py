"""Static checkpoint identity and live OpenAI-server proofs for capability gates."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from capability_config import CANDIDATES, CONTEXT_WINDOW, CandidateSpec


FINGERPRINT_PROMPT = "Return exactly the word capability."
_WEIGHT_INDEX_SUFFIX = ".index.json"


class ProbeError(RuntimeError):
    """A required, authenticated serving observation was unavailable or invalid."""


def _read_config(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        raw = path.read_bytes()
        config = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid config.json at {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise RuntimeError(f"config.json at {path} is not an object")
    return raw, config


def _selected_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Select only fields the Task 1 evidence validator understands."""

    selected = {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "quantization_config": config.get("quantization_config"),
    }
    if "_name_or_path" in config:
        selected = {"_name_or_path": config["_name_or_path"], **selected}
    return selected


def _path_has_token(path: Path, token: str) -> bool:
    return token.casefold() in str(path).casefold()


def _config_matches_spec(config: Mapping[str, Any], path: Path, spec: CandidateSpec) -> bool:
    if not _path_has_token(path, spec.path_token):
        return False
    if config.get("model_type") != spec.model_type:
        return False
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or tuple(architectures) != spec.architectures:
        return False
    if "_name_or_path" in config and config["_name_or_path"] != spec.model_name:
        return False
    expected_quantization = dict(spec.config_quantization) if spec.config_quantization else None
    return config.get("quantization_config") == expected_quantization


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _candidate_config_paths(root: Path) -> list[Path]:
    """Find regular config files without descending through symlinked directories."""

    try:
        root_real = root.resolve(strict=True)
    except OSError:
        return []
    if not root_real.is_dir():
        return []

    found: list[Path] = []
    for directory, dirnames, filenames in os.walk(root_real, followlinks=False):
        directory_path = Path(directory)
        # Do not allow a child link to make an untrusted tree appear below a root.
        dirnames[:] = sorted(name for name in dirnames if not (directory_path / name).is_symlink())
        if "config.json" not in filenames:
            continue
        config_path = directory_path / "config.json"
        if config_path.is_symlink():
            continue
        try:
            resolved_config = config_path.resolve(strict=True)
            resolved_parent = config_path.parent.resolve(strict=True)
        except OSError:
            continue
        if _is_within(resolved_config, root_real) and _is_within(resolved_parent, root_real):
            found.append(config_path)
    return found


def resolve_model_path(spec: CandidateSpec, roots: Sequence[Path]) -> Path:
    """Resolve exactly one checkpoint matching both its raw config and path token.

    This deliberately never selects the first glob result: multiple matching trees are
    ambiguous evidence, while symlinked children outside a supplied root are ignored.
    """

    matches: set[Path] = set()
    for root in roots:
        for config_path in _candidate_config_paths(Path(root)):
            model_path = config_path.parent.resolve()
            try:
                _, config = _read_config(config_path)
            except RuntimeError:
                continue
            if _config_matches_spec(config, model_path, spec):
                matches.add(model_path)
    if not matches:
        raise RuntimeError(f"no matching model root for candidate {spec.key!r}")
    if len(matches) != 1:
        rendered = ", ".join(str(path) for path in sorted(matches))
        raise RuntimeError(f"ambiguous model roots for candidate {spec.key!r}: {rendered}")
    return next(iter(matches))


def _infer_spec(path: Path, config: Mapping[str, Any]) -> CandidateSpec:
    matches = [spec for spec in CANDIDATES.values() if _config_matches_spec(config, path, spec)]
    if len(matches) != 1:
        raise RuntimeError(f"cannot uniquely identify checkpoint at {path}")
    return matches[0]


def _weight_index(path: Path) -> Path:
    indices = sorted(
        candidate for candidate in path.glob(f"*{_WEIGHT_INDEX_SUFFIX}")
        if candidate.is_file() and not candidate.is_symlink()
    )
    if len(indices) != 1:
        raise RuntimeError(f"expected exactly one weight index under {path}, found {len(indices)}")
    index = indices[0]
    try:
        resolved = index.resolve(strict=True)
    except OSError as exc:
        raise RuntimeError(f"cannot resolve weight index {index}: {exc}") from exc
    if not _is_within(resolved, path):
        raise RuntimeError(f"weight index escapes model root: {index}")
    return index


def collect_static_identity(path: Path) -> dict[str, Any]:
    """Return the complete Task 1-compatible identity proof for one model root."""

    try:
        model_path = Path(path).resolve(strict=True)
    except OSError as exc:
        raise RuntimeError(f"cannot resolve model root {path}: {exc}") from exc
    if not model_path.is_dir():
        raise RuntimeError(f"model root is not a directory: {model_path}")
    config_path = model_path / "config.json"
    if config_path.is_symlink():
        raise RuntimeError(f"config.json must not be a symlink: {config_path}")
    raw_bytes, raw_config = _read_config(config_path)
    spec = _infer_spec(model_path, raw_config)
    index = _weight_index(model_path)
    return {
        "candidate_key": spec.key,
        "source": spec.source,
        "path_token": spec.path_token,
        "served_name": spec.served_name,
        "realpath": str(model_path),
        "config_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "weight_index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "config": _selected_config(raw_config),
        "raw_config": raw_config,
    }


def _normalize_cmdline(argv: Sequence[str] | str) -> list[str]:
    if isinstance(argv, str):
        argv = shlex.split(argv)
    if isinstance(argv, (bytes, bytearray)) or not isinstance(argv, Sequence):
        raise ProbeError("server command line is malformed")
    normalized: list[str] = []
    for token in argv:
        if not isinstance(token, str) or not token:
            raise ProbeError("server command line is malformed")
        if token.startswith("--") and "=" in token:
            flag, value = token.split("=", 1)
            if not flag or not value:
                raise ProbeError("server command line is malformed")
            normalized.extend([flag, value])
        else:
            normalized.append(token)
    if not normalized or len(normalized) > 128:
        raise ProbeError("server command line is malformed")
    return normalized


def _cmdline_flags(argv: Sequence[str]) -> dict[str, str | bool]:
    if "vllm.entrypoints.openai.api_server" not in argv:
        raise ProbeError("server command is not the vLLM OpenAI API server")
    flags: dict[str, str | bool] = {}
    index = 0
    while index < len(argv):
        token = argv[index]
        if not token.startswith("--"):
            index += 1
            continue
        if token in flags:
            raise ProbeError(f"duplicate server flag {token}")
        if index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            flags[token] = argv[index + 1]
            index += 2
        else:
            flags[token] = True
            index += 1
    return flags


def _authenticated_cmdline(
    raw_argv: Sequence[str] | str,
    spec: CandidateSpec,
    *,
    model_path: Path | None,
) -> list[str]:
    argv = _normalize_cmdline(raw_argv)
    flags = _cmdline_flags(argv)
    expected = {
        "--served-model-name": spec.served_name,
        "--host": "127.0.0.1",
        "--port": "1234",
        "--max-model-len": str(CONTEXT_WINDOW),
        "--tensor-parallel-size": "1",
    }
    if any(flags.get(flag) != value for flag, value in expected.items()):
        raise ProbeError("server command line does not match the frozen serving contract")
    model_arg = flags.get("--model")
    if not isinstance(model_arg, str) or not os.path.isabs(model_arg):
        raise ProbeError("server command line has no absolute --model path")
    normalized_model = os.path.realpath(model_arg)
    model_index = argv.index("--model") + 1
    argv[model_index] = normalized_model
    if model_path is not None and normalized_model != os.path.realpath(model_path):
        raise ProbeError("server --model path does not match resolved checkpoint")
    if spec.dynamic_fp8:
        if flags.get("--quantization") != "fp8":
            raise ProbeError("AgentWorld requires dynamic fp8 quantization")
        if flags.get("--language-model-only") is not True:
            raise ProbeError("AgentWorld requires --language-model-only")
    elif "--quantization" in flags:
        raise ProbeError("configured Qwen FP8 must not add dynamic quantization")
    elif "--language-model-only" in flags:
        raise ProbeError("Qwen multimodal checkpoint must not use --language-model-only")
    return argv


def _default_cmdline_reader(process: Any | None) -> Sequence[str] | str:
    if process is not None and hasattr(process, "pid"):
        completed = subprocess.run(
            ["ps", "-ww", "-o", "command=", "-p", str(process.pid)],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            return completed.stdout.strip()
    completed = subprocess.run(
        ["ps", "-ww", "-axo", "command="], check=False, capture_output=True, text=True
    )
    candidates = [line.strip() for line in completed.stdout.splitlines() if "vllm.entrypoints.openai.api_server" in line]
    if len(candidates) != 1:
        raise ProbeError(f"expected one vLLM server process, found {len(candidates)}")
    return candidates[0]


def _json_request(url: str, payload: Mapping[str, Any] | None, timeout_s: float) -> dict[str, Any]:
    try:
        if payload is None:
            request: str | urllib.request.Request = url
        else:
            request = urllib.request.Request(
                url,
                data=json.dumps(payload, separators=(",", ":")).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            parsed = json.loads(response.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, urllib.error.HTTPError, urllib.error.URLError) as exc:
        raise ProbeError(f"request failed for {url}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ProbeError(f"response from {url} is not a JSON object")
    return parsed


def _models_response(response: Mapping[str, Any], spec: CandidateSpec) -> dict[str, Any]:
    data = response.get("data")
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], Mapping):
        raise ProbeError("malformed /models response")
    if data[0].get("id") != spec.served_name:
        raise ProbeError(f"served model alias does not match {spec.served_name!r}")
    return dict(response)


def _fingerprint(response: Mapping[str, Any], spec: CandidateSpec) -> dict[str, Any]:
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], Mapping):
        raise ProbeError("malformed fingerprint response")
    logprobs = choices[0].get("logprobs")
    content = logprobs.get("content") if isinstance(logprobs, Mapping) else None
    if not isinstance(content, list) or not content:
        raise ProbeError("fingerprint response lacks token logprobs")
    tokens: list[str] = []
    values: list[float] = []
    for item in content:
        if not isinstance(item, Mapping) or not isinstance(item.get("token"), str):
            raise ProbeError("fingerprint response has malformed token logprobs")
        value = item.get("logprob")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ProbeError("fingerprint response has malformed token logprobs")
        tokens.append(item["token"])
        values.append(float(value))
    return {
        "model": spec.served_name,
        "temperature": 0.0,
        "prompt_sha256": hashlib.sha256(FINGERPRINT_PROMPT.encode()).hexdigest(),
        "tokens": tokens,
        "logprobs": values,
    }


def _completion_tokens(response: Mapping[str, Any]) -> int:
    usage = response.get("usage")
    value = usage.get("completion_tokens") if isinstance(usage, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= 400:
        raise ProbeError("throughput response has invalid completion_tokens")
    return value


def detect_cpu_offload(log: str) -> bool:
    """Identify affirmative CPU-offload evidence without treating ordinary CPU text as proof."""

    normalized = log.casefold()
    return (
        "cpu offload" in normalized
        or "cpu-offload" in normalized
        or "offloading" in normalized and " to cpu" in normalized
        or "--cpu-offload-gb" in normalized
    )


def _process_crashed(process: Any | None) -> bool:
    if process is None or not hasattr(process, "poll"):
        return False
    return process.poll() is not None


def probe_server(
    base_url: str,
    spec: CandidateSpec,
    *,
    process: Any | None = None,
    cmdline_reader: Callable[[], Sequence[str] | str] | None = None,
    log_reader: Callable[[], str] | None = None,
    request: Callable[[str, Mapping[str, Any] | None, float], Mapping[str, Any]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    startup_started_at: float | None = None,
    timeout_s: float = 30.0,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Produce only the complete ``serve`` evidence object for one candidate.

    The process, argv, log, request and clock boundaries are injectable so this can
    be exercised against a local fake server without a GPU or external network.
    """

    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    if _process_crashed(process):
        raise ProbeError("server crashed before probe")
    reader = cmdline_reader or (lambda: _default_cmdline_reader(process))
    server_cmdline = _authenticated_cmdline(reader(), spec, model_path=model_path)
    now = clock()
    startup_elapsed = now - (startup_started_at if startup_started_at is not None else now)
    if not math.isfinite(startup_elapsed) or startup_elapsed < 0:
        raise ProbeError("invalid server startup clock")
    requester = request or _json_request
    root = base_url.rstrip("/")
    models = _models_response(requester(root + "/models", None, timeout_s), spec)
    if _process_crashed(process):
        raise ProbeError("server crashed during /models probe")
    fingerprint_response = requester(
        root + "/chat/completions",
        {
            "model": spec.served_name,
            "messages": [{"role": "user", "content": FINGERPRINT_PROMPT}],
            "temperature": 0.0,
            "max_tokens": 16,
            "logprobs": True,
            "top_logprobs": 1,
        },
        timeout_s,
    )
    fingerprint = _fingerprint(fingerprint_response, spec)
    throughput_started = clock()
    throughput_response = requester(
        root + "/chat/completions",
        {
            "model": spec.served_name,
            "messages": [{"role": "user", "content": "Count from one to four hundred."}],
            "temperature": 0.0,
            "max_tokens": 400,
        },
        timeout_s,
    )
    elapsed = clock() - throughput_started
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ProbeError("invalid throughput clock")
    completion_tokens = _completion_tokens(throughput_response)
    if _process_crashed(process):
        raise ProbeError("server crashed during throughput probe")
    server_log = log_reader() if log_reader is not None else ""
    if not isinstance(server_log, str):
        raise ProbeError("server log is malformed")
    return {
        "models_response": models,
        "healthy": True,
        "server_crashed": False,
        "server_cmdline": server_cmdline,
        "temperature_zero_fingerprint": fingerprint,
        "serve_startup_elapsed_s": startup_elapsed,
        "throughput_probe": {
            "requested_max_tokens": 400,
            "completion_tokens": completion_tokens,
            "elapsed_s": elapsed,
            "tokens_per_second": completion_tokens / elapsed,
        },
        "cpu_offload": detect_cpu_offload(server_log),
    }
