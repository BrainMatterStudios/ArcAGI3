"""Static checkpoint identity and live OpenAI-server proofs for capability gates."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from capability_config import CANDIDATES, CONTEXT_WINDOW, VLLM_MAX_NUM_SEQS, CandidateSpec


FINGERPRINT_PROMPT = "Return exactly the word capability."
_CANONICAL_WEIGHT_INDEX_NAMES = frozenset(
    {"model.safetensors.index.json", "pytorch_model.bin.index.json"}
)
_ALLOWED_FINISH_REASONS = frozenset({"stop", "length"})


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


def _selected_config(config: Mapping[str, Any], spec: CandidateSpec) -> dict[str, Any]:
    """Select only fields the Task 1 evidence validator understands."""

    quantization = config.get("quantization_config")
    expected_quantization = dict(spec.config_quantization) if spec.config_quantization else None
    selected = {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "quantization_config": expected_quantization if expected_quantization is not None else quantization,
    }
    if "_name_or_path" in config:
        selected = {"_name_or_path": config["_name_or_path"], **selected}
    return selected


def _path_has_token(path: Path, token: str) -> bool:
    normalized_token = token.casefold()
    return any(component.casefold() == normalized_token for component in path.parts)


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
    observed_quantization = config.get("quantization_config")
    if expected_quantization is None:
        return observed_quantization is None
    return (
        isinstance(observed_quantization, Mapping)
        and all(observed_quantization.get(key) == value for key, value in expected_quantization.items())
    )


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _candidate_config_paths(root: Path) -> list[Path]:
    """Find regular config files without descending through symlinked directories."""

    if root.is_symlink():
        return []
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

    if not isinstance(spec, CandidateSpec) or isinstance(roots, (str, bytes)) or not isinstance(roots, Sequence):
        raise RuntimeError("invalid candidate roots")
    matches: set[Path] = set()
    for root in roots:
        try:
            root_path = Path(root)
        except (TypeError, ValueError):
            continue
        for config_path in _candidate_config_paths(root_path):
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
        candidate for candidate in path.iterdir()
        if candidate.name in _CANONICAL_WEIGHT_INDEX_NAMES and candidate.is_file() and not candidate.is_symlink()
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
    try:
        parsed = json.loads(index.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid weight index {index}: {exc}") from exc
    weight_map = parsed.get("weight_map") if isinstance(parsed, Mapping) else None
    if (
        not isinstance(weight_map, Mapping)
        or not weight_map
        or any(not isinstance(key, str) or not key or not isinstance(value, str) or not value for key, value in weight_map.items())
    ):
        raise RuntimeError(f"invalid weight index weight_map at {index}")
    return index


def collect_static_identity(path: Path) -> dict[str, Any]:
    """Return the complete Task 1-compatible identity proof for one model root."""

    try:
        supplied_path = Path(path)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid model root {path!r}: {exc}") from exc
    if supplied_path.is_symlink():
        raise RuntimeError(f"model root must not be a symlink: {supplied_path}")
    try:
        model_path = supplied_path.resolve(strict=True)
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
        "config": _selected_config(raw_config, spec),
        "raw_config": raw_config,
    }


def _normalize_cmdline(argv: Sequence[str] | str) -> list[str]:
    if isinstance(argv, str):
        try:
            argv = shlex.split(argv)
        except ValueError as exc:
            raise ProbeError(f"server command line is malformed: {exc}") from exc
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
) -> tuple[list[str], bool]:
    argv = _normalize_cmdline(raw_argv)
    flags = _cmdline_flags(argv)
    cpu_offload = _cpu_offload_from_argv(argv)
    expected = {
        "--served-model-name": spec.served_name,
        "--host": "127.0.0.1",
        "--port": "1234",
        "--max-model-len": str(CONTEXT_WINDOW),
        "--tensor-parallel-size": "1",
        "--max-num-seqs": str(VLLM_MAX_NUM_SEQS),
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
    return argv, cpu_offload


def _cpu_offload_from_argv(argv: Sequence[str]) -> bool:
    values: list[float] = []
    for index, token in enumerate(argv):
        if token != "--cpu-offload-gb":
            continue
        if index + 1 >= len(argv) or argv[index + 1].startswith("--"):
            raise ProbeError("malformed --cpu-offload-gb server flag")
        try:
            value = float(argv[index + 1])
        except (TypeError, ValueError) as exc:
            raise ProbeError("malformed --cpu-offload-gb server flag") from exc
        if not math.isfinite(value) or value < 0:
            raise ProbeError("malformed --cpu-offload-gb server flag")
        values.append(value)
    if len(values) > 1:
        raise ProbeError("duplicate --cpu-offload-gb server flag")
    return bool(values and values[0] > 0)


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
    if not isinstance(response, Mapping):
        raise ProbeError("malformed /models response")
    data = response.get("data")
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], Mapping):
        raise ProbeError("malformed /models response")
    if data[0].get("id") != spec.served_name:
        raise ProbeError(f"served model alias does not match {spec.served_name!r}")
    return dict(response)


def _validated_chat_choice(
    response: Mapping[str, Any],
    spec: CandidateSpec,
    *,
    label: str,
    requested_max_tokens: int,
    require_nonempty_content: bool = False,
) -> Mapping[str, Any]:
    if not isinstance(response, Mapping) or response.get("model") != spec.served_name:
        raise ProbeError(f"malformed {label} response model")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], Mapping):
        raise ProbeError(f"malformed {label} response choices")
    choice = choices[0]
    message = choice.get("message")
    if (
        choice.get("finish_reason") not in _ALLOWED_FINISH_REASONS
        or not isinstance(message, Mapping)
        or message.get("role") != "assistant"
    ):
        raise ProbeError(f"malformed {label} response choice")
    # A reasoning-parser serve (--reasoning-parser qwen3 with preserve_thinking)
    # can return content=None with the generated text in reasoning_content, even
    # though the probe requests enable_thinking=false. Accept either field, in
    # content-then-reasoning order; reject anything that is not a string.
    content = message.get("content")
    reasoning = message.get("reasoning_content")
    if content is not None and not isinstance(content, str):
        raise ProbeError(f"malformed {label} response choice")
    if reasoning is not None and not isinstance(reasoning, str):
        raise ProbeError(f"malformed {label} response choice")
    if content is None and not isinstance(reasoning, str):
        raise ProbeError(f"malformed {label} response choice")
    text = content if isinstance(content, str) and content else (reasoning or "")
    if require_nonempty_content and not text:
        raise ProbeError(f"malformed {label} response choice")
    usage = response.get("usage")
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, Mapping) else None
    if (
        isinstance(completion_tokens, bool)
        or not isinstance(completion_tokens, int)
        or not 0 < completion_tokens <= requested_max_tokens
    ):
        raise ProbeError(f"malformed {label} response usage")
    return choice


def _fingerprint(response: Mapping[str, Any], spec: CandidateSpec) -> dict[str, Any]:
    choice = _validated_chat_choice(
        response,
        spec,
        label="fingerprint",
        requested_max_tokens=16,
        require_nonempty_content=True,
    )
    logprobs = choice.get("logprobs")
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
    completion_tokens = response["usage"]["completion_tokens"]
    if len(tokens) != completion_tokens:
        raise ProbeError("fingerprint response logprobs do not match completion_tokens")
    return {
        "model": response["model"],
        "temperature": 0.0,
        "prompt_sha256": hashlib.sha256(FINGERPRINT_PROMPT.encode()).hexdigest(),
        "tokens": tokens,
        "logprobs": values,
    }


def _completion_tokens(response: Mapping[str, Any], spec: CandidateSpec) -> int:
    _validated_chat_choice(response, spec, label="throughput", requested_max_tokens=400)
    usage = response.get("usage")
    value = usage.get("completion_tokens") if isinstance(usage, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= 400:
        raise ProbeError("throughput response has invalid completion_tokens")
    return value


_NON_DEFAULT_ARGS_PATTERN = re.compile(r"non-default args: \{[^\n]*\}")
_GPU_PLACEMENT_MARKERS = ("gpu kv cache size:", "available kv cache memory:")


def _cpu_offload_evidence(log: str) -> bool | None:
    """Return True/False only for explicit positive/zero offload evidence.

    A zero-offload vLLM 0.19 serve emits NO offload vocabulary at all (verified
    against the live gate kernel's vllm-openai-server.log). Its affirmative
    zero evidence is structural: the engine's own ``non-default args: {...}``
    enumeration omitting ``cpu_offload_gb`` (so the 0 default is in force)
    together with GPU placement lines (``Available KV cache memory``/``GPU KV
    cache size``). Explicit offload evidence in any form still wins.
    """

    normalized = log.casefold()
    saw_zero, saw_positive = False, False
    for value in re.findall(r"--cpu-offload-gb(?:=|\s+)([0-9]+(?:\.[0-9]+)?)", normalized):
        if float(value) > 0:
            saw_positive = True
        else:
            saw_zero = True
    # Engine-config form, e.g. "'cpu_offload_gb': 4.0" in a non-default args dump.
    for value in re.findall(r"cpu_offload_gb['\"]?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", normalized):
        if float(value) > 0:
            saw_positive = True
        else:
            saw_zero = True
    for occurrence in re.split(r"[;\n]+", normalized):
        generic_offloading = "offloading" in occurrence and " to cpu" in occurrence
        if "cpu offload" not in occurrence and "cpu-offload" not in occurrence and not generic_offloading:
            continue
        quantities = re.findall(r"\b([0-9]+(?:\.[0-9]+)?)\s*(?:layers?|gib|gb)\b", occurrence)
        if quantities:
            for quantity in quantities:
                if float(quantity) > 0:
                    saw_positive = True
                else:
                    saw_zero = True
        if re.search(r"\b(?:disabled|none)\b", occurrence):
            saw_zero = True
        if re.search(r"\benabled\b", occurrence):
            saw_positive = True
        if generic_offloading and not quantities and not re.search(r"\b(?:disabled|none)\b", occurrence):
            saw_positive = True
    if not saw_positive and not saw_zero:
        dumps = _NON_DEFAULT_ARGS_PATTERN.findall(normalized)
        if (
            dumps
            and all("cpu_offload" not in dump for dump in dumps)
            and any(marker in normalized for marker in _GPU_PLACEMENT_MARKERS)
        ):
            saw_zero = True
    if saw_positive:
        return True
    if saw_zero:
        return False
    return None


def detect_cpu_offload(log: str) -> bool:
    """Identify affirmative CPU-offload evidence without treating disabled/zero as positive."""

    if not isinstance(log, str):
        raise ProbeError("server log is malformed")
    return _cpu_offload_evidence(log) is True


def _process_crashed(process: Any) -> bool:
    try:
        return process.poll() is not None
    except Exception as exc:
        raise ProbeError(f"cannot read server process status: {type(exc).__name__}: {exc}") from exc


def _required_evidence(
    process: Any | None,
    cmdline_reader: Callable[[], Sequence[str] | str] | None,
    log_reader: Callable[[], str] | None,
    startup_started_at: float | None,
) -> None:
    if process is None or not callable(getattr(process, "poll", None)) or not isinstance(getattr(process, "pid", None), int) or process.pid <= 0:
        raise ProbeError("authenticated process handle/status is required")
    if not callable(cmdline_reader):
        raise ProbeError("authenticated server command line reader is required")
    if not callable(log_reader):
        raise ProbeError("complete server log reader is required")
    if isinstance(startup_started_at, bool) or not isinstance(startup_started_at, (int, float)) or not math.isfinite(float(startup_started_at)):
        raise ProbeError("actual launch timestamp is required")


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

    try:
        if not isinstance(spec, CandidateSpec):
            raise ProbeError("candidate specification is malformed")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(float(timeout_s)) or timeout_s <= 0:
            raise ProbeError("probe timeout is malformed")
        _required_evidence(process, cmdline_reader, log_reader, startup_started_at)
        assert process is not None and cmdline_reader is not None and log_reader is not None and startup_started_at is not None
        if _process_crashed(process):
            raise ProbeError("server crashed before probe")
        server_cmdline, argv_cpu_offload = _authenticated_cmdline(
            cmdline_reader(), spec, model_path=model_path
        )
        requester = request or _json_request
        root = base_url.rstrip("/")
        models = _models_response(requester(root + "/models", None, float(timeout_s)), spec)
        if _process_crashed(process):
            raise ProbeError("server crashed during /models probe")
        startup_elapsed = clock() - float(startup_started_at)
        if not math.isfinite(startup_elapsed) or startup_elapsed < 0:
            raise ProbeError("invalid server startup clock")
        fingerprint_response = requester(
            root + "/chat/completions",
            {
                "model": spec.served_name,
                "messages": [{"role": "user", "content": FINGERPRINT_PROMPT}],
                "temperature": 0.0,
                "max_tokens": 16,
                "logprobs": True,
                "top_logprobs": 1,
                # Matches the bundle's proven smoke test: without this a
                # reasoning-parser serve routes all text to reasoning_content.
                "chat_template_kwargs": {"enable_thinking": False},
            },
            float(timeout_s),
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
                "chat_template_kwargs": {"enable_thinking": False},
            },
            float(timeout_s),
        )
        elapsed = clock() - throughput_started
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ProbeError("invalid throughput clock")
        completion_tokens = _completion_tokens(throughput_response, spec)
        if _process_crashed(process):
            raise ProbeError("server crashed during throughput probe")
        server_log = log_reader()
        if not isinstance(server_log, str):
            raise ProbeError("server log is malformed")
        if _process_crashed(process):
            raise ProbeError("server crashed while collecting log evidence")
        log_cpu_offload = _cpu_offload_evidence(server_log)
        cpu_offload = argv_cpu_offload or log_cpu_offload is True
        if not cpu_offload and log_cpu_offload is None:
            raise ProbeError("complete proof requires affirmative zero-offload log evidence")
        if _process_crashed(process):
            raise ProbeError("server crashed before clean probe return")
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
            "cpu_offload": cpu_offload,
        }
    except ProbeError:
        raise
    except Exception as exc:
        raise ProbeError(f"probe failed: {type(exc).__name__}: {exc}") from exc
