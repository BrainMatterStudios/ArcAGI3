"""Immutable evidence contract and decision rule for the capability gate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import median
from types import MappingProxyType
from typing import Any


GAME_BUDGET_S = 283
# The harness enforces the per-game cap only between analyzer turns and stamps
# wallclock at finish_game, so a budget-exhausted game overshoots by up to one
# remaining-time-clamped analyzer call plus one sandbox execution (30s tool
# timeout) plus engine/IO overhead. Rows record the honest wallclock; the
# budget verdict allows this bounded tail.
GAME_BUDGET_SLACK_S = 60
SERVE_TIMEOUT_S = 3_600
CONTEXT_WINDOW = 65_536
# Qwen3.6-35B-A3B on Blackwell fails KV-cache block allocation at the vLLM
# default of 1024 concurrent sequences; the frozen 35B serve contract pins 512.
VLLM_MAX_NUM_SEQS = 512
TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20
MIN_PROTOCOL_SUCCESS = 0.95
MIN_TARGET_UNLOCKS = 2
MAX_CONTROL_LEVEL_REGRESSION = 1
MAX_PROTOCOL_COUNTER = 1_000_000_000
DENSE27B_MODEL_CONFIG_SHA256 = "6122cae6a3eb778c512277fed9feba16fc81f00e8d1f1c599fe973a1b07674f7"
DENSE27B_V7_PATCH_SHA256 = "12ece97985714a3956010122f81e4faf013723d72e2eab6a5f22fc0aa5b27711"
DENSE27B_V7_CONFIG_SHA256 = "8657ef9b7584427d5071341c2c950db963fbb5bbf3d233f9629b4c83817b71ac"
DENSE27B_V7_NOTEBOOK_SHA256 = "1fc7503b310eab8dcdd79c803552e6b428b7d98cacce67c098059ed59030d3c2"
CAPABILITY_ANALYZER_RUNTIME = MappingProxyType(
    {
        "context_window": CONTEXT_WINDOW,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "pass_diversity": False,
    }
)
CAPABILITY_HARNESS_PROOF = MappingProxyType(
    {
        "v7_patch_sha256": DENSE27B_V7_PATCH_SHA256,
        "v7_config_sha256": DENSE27B_V7_CONFIG_SHA256,
        "v7_notebook_sha256": DENSE27B_V7_NOTEBOOK_SHA256,
        "benchmark_sha256": "7f619ac0831bfc4d138365681fc46de2f7107b54e2d62bbb3194b65d9aec1d67",
        "tool_agent_sha256": "d4ba3190a2375ebb4ec7626dfe865ac4bc4ee78aaef7526c6203f687c6f4f990",
        "solver_sha256": "1895656f72c4382c59a342177d533290f5f081a21b21e2964ec616cd2f7e20b2",
        "sandbox_sha256": "4d5a5555c2667d38fa357715ce041af2c606987925347bf297e18d872be5e660",
    }
)

TARGETS = ("dc22", "m0r0", "sk48", "tr87")
CONTROLS = ("ft09", "su15")
PANEL = TARGETS + CONTROLS
TERMINAL_ROW_STATES = frozenset({"won", "gave_up", "cancelled", "crashed"})
RESULT_STAGES = frozenset(
    {
        "identity_observed",
        "serve_failed",
        "serve_observed",
        "serve_verified",
        "driver_running",
        "driver_failed",
        "complete",
    }
)


@dataclass(frozen=True)
class CandidateSpec:
    key: str
    source: str
    path_token: str
    served_name: str
    quantization: str | None
    model_name: str
    model_type: str
    architectures: tuple[str, ...]
    config_quantization: Mapping[str, str] | None
    dynamic_fp8: bool


def _frozen_mapping(values: Mapping[str, str]) -> Mapping[str, str]:
    return MappingProxyType(dict(values))


CANDIDATES = MappingProxyType(
    {
        # Bound to the LIVE Track B deployment: the bundle v3 setup_commands
        # serve this snapshot under this exact --served-model-name, so the gate
        # contract must authenticate the same identity it actually runs.
        "qwen36": CandidateSpec(
            key="qwen36",
            source="cmechevalier/face-of-agi-qwen36-35b-fp8-weights",
            path_token="face-of-agi-qwen36-35b-fp8-weights",
            served_name="cmechevalier/Qwen3.6-35B-A3B-FP8",
            quantization="fp8",
            model_name="Qwen/Qwen3.6-35B-A3B-FP8",
            model_type="qwen3_5_moe",
            architectures=("Qwen3_5MoeForConditionalGeneration",),
            config_quantization=_frozen_mapping(
                {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8"}
            ),
            dynamic_fp8=False,
        ),
        # Bound to the LIVE AgentWorld deployment: the genuine Keras-hosted
        # artifact is a KerasHub preset (not vLLM-servable), so route (a)
        # re-hosts the HF bf16 snapshot as a private dataset. Fields verified
        # verbatim against the downloaded snapshot's config.json (qwen3_5_moe,
        # Qwen3_5MoeForConditionalGeneration, quantization_config absent, no
        # _name_or_path; model.safetensors.index.json present).
        "agentworld": CandidateSpec(
            key="agentworld",
            source="ahmedmobasher86/qwen-agentworld-35b-a3b-bf16",
            path_token="qwen-agentworld-35b-a3b-bf16",
            served_name="Qwen/Qwen-AgentWorld-35B-A3B",
            quantization=None,
            model_name="Qwen/Qwen-AgentWorld-35B-A3B",
            model_type="qwen3_5_moe",
            architectures=("Qwen3_5MoeForConditionalGeneration",),
            config_quantization=None,
            dynamic_fp8=True,
        ),
    }
)


BASELINE_CONTRACT = MappingProxyType(
    {
        "schema_version": 1,
        "v7": MappingProxyType(
            {
                "patch_sha256": DENSE27B_V7_PATCH_SHA256,
                "config_sha256": DENSE27B_V7_CONFIG_SHA256,
                "notebook_sha256": DENSE27B_V7_NOTEBOOK_SHA256,
            }
        ),
        "identity": MappingProxyType(
            {
                "key": "dense27b",
                "source": "driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot",
                "served_name": "vrfai/Qwen3.6-27B-FP8",
                "config_sha256": DENSE27B_MODEL_CONFIG_SHA256,
                "config": MappingProxyType(
                    {
                        "model_type": "qwen3_5",
                        "architectures": ("Qwen3_5ForConditionalGeneration",),
                        "quantization_config": MappingProxyType(
                            {"quant_method": "compressed-tensors", "format": "float-quantized"}
                        ),
                    }
                ),
                "raw_config": MappingProxyType(
                    {"model_type": "qwen3_5", "architectures": ("Qwen3_5ForConditionalGeneration",), "quantization_config": MappingProxyType({"quant_method": "compressed-tensors", "format": "float-quantized"})}
                ),
            }
        ),
    }
)


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_number(value: Any, *, positive: bool = False) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return False
    return isfinite(number) and (number > 0 if positive else number >= 0)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _is_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdefABCDEF" for char in value)


def _is_string_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and all(isinstance(item, str) for item in value)


def _invalid(candidate: Any, reason: str) -> dict[str, Any]:
    return {
        "candidate": candidate if isinstance(candidate, str) else None,
        "state": "INVALID",
        "reasons": [reason],
        "protocol_success_rate": None,
        "target_unlocks": None,
        "target_level_gains": None,
        "control_level_regression": None,
        "tokens_per_second": None,
    }


def _config_matches(config: Any) -> bool:
    if not isinstance(config, Mapping):
        return False
    panel = config.get("panel")
    return (
        isinstance(panel, Sequence)
        and not isinstance(panel, (str, bytes))
        and tuple(panel) == PANEL
        and config.get("game_budget_s") == GAME_BUDGET_S
        and config.get("serve_timeout_s") == SERVE_TIMEOUT_S
        and config.get("context_window") == CONTEXT_WINDOW
        and config.get("temperature") == TEMPERATURE
        and config.get("top_p") == TOP_P
        and config.get("top_k") == TOP_K
        and config.get("analyzer_runtime") == CAPABILITY_ANALYZER_RUNTIME
        and config.get("harness_proof") == CAPABILITY_HARNESS_PROOF
    )


def _identity_matches(identity: Any, spec: CandidateSpec) -> bool:
    if not isinstance(identity, Mapping):
        return False
    expected = {
        "candidate_key": spec.key,
        "source": spec.source,
        "path_token": spec.path_token,
        "served_name": spec.served_name,
    }
    if any(identity.get(field) != value for field, value in expected.items()):
        return False
    realpath = identity.get("realpath")
    if not isinstance(realpath, str) or not realpath.startswith("/") or not realpath.strip():
        return False
    if not _is_hash(identity.get("weight_index_sha256")) or not _is_hash(identity.get("config_sha256")):
        return False
    config = identity.get("config")
    raw_config = identity.get("raw_config")
    if not isinstance(config, Mapping) or not isinstance(raw_config, Mapping):
        return False
    expected_quantization = dict(spec.config_quantization) if spec.config_quantization else None
    architectures = config.get("architectures")
    selected_fields = ("model_type", "architectures")
    return (
        ("_name_or_path" not in config or config.get("_name_or_path") == spec.model_name)
        and config.get("model_type") == spec.model_type
        and isinstance(architectures, Sequence)
        and not isinstance(architectures, (str, bytes))
        and tuple(architectures) == spec.architectures
        and config.get("quantization_config") == expected_quantization
        and all(raw_config.get(field) == config.get(field) for field in selected_fields)
        and (
            (expected_quantization is None and raw_config.get("quantization_config") is None)
            or (isinstance(raw_config.get("quantization_config"), Mapping) and all(raw_config["quantization_config"].get(key) == value for key, value in expected_quantization.items()))
        )
    )


def _row_levels(rows: Any, *, require_runtime: bool) -> tuple[dict[str, int], list[Mapping[str, Any]]] | None:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or len(rows) != len(PANEL):
        return None
    levels: dict[str, int] = {}
    normalized: list[Mapping[str, Any]] = []
    for game, row in zip(PANEL, rows, strict=True):
        if not isinstance(row, Mapping) or row.get("source_game") != game:
            return None
        value = row.get("levels_completed")
        if not _is_integer(value):
            return None
        if require_runtime:
            environment_id = row.get("environment_id")
            if (
                row.get("game_id") != game
                or not isinstance(environment_id, str)
                or not environment_id.startswith(f"{game}-")
                or not _is_integer(row.get("generated_tokens"))
            ):
                return None
            if row.get("state") not in TERMINAL_ROW_STATES or row.get("timed_out") is not False:
                return None
            if not _is_number(row.get("wallclock_s")):
                return None
            if not isinstance(row.get("server_crashed"), bool):
                return None
        levels[game] = value
        normalized.append(row)
    return levels, normalized


def _partial_driver_rows(rows: Any) -> bool:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or len(rows) > len(PANEL):
        return False
    panel_index = {game: index for index, game in enumerate(PANEL)}
    previous_index = -1
    for row in rows:
        if not isinstance(row, Mapping):
            return False
        game = row.get("source_game")
        index = panel_index.get(game) if isinstance(game, str) else None
        if index is None or index <= previous_index:
            return False
        if not _is_integer(row.get("levels_completed")):
            return False
        environment_id = row.get("environment_id")
        if (
            row.get("game_id") != game
            or not isinstance(environment_id, str)
            or not environment_id.startswith(f"{game}-")
            or not _is_integer(row.get("generated_tokens"))
        ):
            return False
        if row.get("state") not in TERMINAL_ROW_STATES or row.get("timed_out") is not False:
            return False
        if not _is_number(row.get("wallclock_s")) or float(row["wallclock_s"]) > GAME_BUDGET_S + GAME_BUDGET_SLACK_S:
            return False
        if not isinstance(row.get("server_crashed"), bool):
            return False
        previous_index = index
    return True


def _protocol_metrics(protocol: Any) -> tuple[float, int, int] | None:
    if not isinstance(protocol, Mapping):
        return None
    turns = protocol.get("assistant_turns")
    parseable = protocol.get("parseable_tool_attempts")
    successes = protocol.get("successful_tool_executions")
    rejected = protocol.get("rejected_actions")
    timeouts = protocol.get("timeouts")
    if not all(_is_integer(value) and value <= MAX_PROTOCOL_COUNTER for value in (turns, parseable, successes, rejected, timeouts)):
        return None
    if not (successes <= parseable <= turns and successes + rejected <= parseable and timeouts <= turns):
        return None
    try:
        rate = successes / max(turns, 1)
    except OverflowError:
        return None
    return (rate if isfinite(rate) else None), turns, successes


def protocol_success_rate(result: Mapping[str, Any]) -> float:
    """Return the frozen rate or ``0.0`` for unusable protocol counters."""

    metrics = _protocol_metrics(result.get("protocol")) if isinstance(result, Mapping) else None
    return metrics[0] if metrics is not None else 0.0


def _cmdline_flags(argv: Any) -> dict[str, str | bool] | None:
    if not _is_string_sequence(argv) or len(argv) > 128 or "vllm.entrypoints.openai.api_server" not in argv:
        return None
    flags: dict[str, str | bool] = {}
    index = 0
    while index < len(argv):
        token = argv[index]
        if not token.startswith("--"):
            index += 1
            continue
        if "=" in token:
            flag, value = token.split("=", 1)
            if not value or flag in flags:
                return None
            flags[flag] = value
            index += 1
            continue
        if index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            if token in flags:
                return None
            flags[token] = argv[index + 1]
            index += 2
            continue
        if token in flags:
            return None
        flags[token] = True
        index += 1
    return flags


def _serve_argv_matches(serve: Mapping[str, Any], identity: Mapping[str, Any], spec: CandidateSpec) -> bool:
    flags = _cmdline_flags(serve.get("server_cmdline"))
    if flags is None:
        return False
    required = {
        "--model": identity["realpath"],
        "--served-model-name": spec.served_name,
        "--host": "127.0.0.1",
        "--port": "1234",
        "--max-model-len": str(CONTEXT_WINDOW),
        "--tensor-parallel-size": "1",
        "--max-num-seqs": str(VLLM_MAX_NUM_SEQS),
    }
    if any(flags.get(flag) != value for flag, value in required.items()):
        return False
    if spec.dynamic_fp8 and (flags.get("--quantization") != "fp8" or flags.get("--language-model-only") is not True):
        return False
    return True


def _stable_serve_proofs_match(serve: Mapping[str, Any], identity: Mapping[str, Any], spec: CandidateSpec) -> bool:
    models = serve.get("models_response")
    if not isinstance(models, Mapping):
        return False
    data = models.get("data")
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)) or len(data) != 1:
        return False
    return (
        isinstance(data[0], Mapping)
        and data[0].get("id") == spec.served_name
        and _serve_argv_matches(serve, identity, spec)
    )


def _serve_proofs_match(serve: Mapping[str, Any], identity: Mapping[str, Any], spec: CandidateSpec) -> bool:
    if not _stable_serve_proofs_match(serve, identity, spec):
        return False

    fingerprint = serve.get("temperature_zero_fingerprint")
    if not isinstance(fingerprint, Mapping) or fingerprint.get("model") != spec.served_name:
        return False
    if fingerprint.get("temperature") != 0.0 or not _is_hash(fingerprint.get("prompt_sha256")):
        return False
    tokens, logprobs = fingerprint.get("tokens"), fingerprint.get("logprobs")
    if not _is_string_sequence(tokens) or not tokens or not isinstance(logprobs, Sequence) or isinstance(logprobs, (str, bytes)):
        return False
    if len(tokens) != len(logprobs) or not all(_is_finite_number(value) for value in logprobs):
        return False

    probe = serve.get("throughput_probe")
    if not isinstance(probe, Mapping) or probe.get("requested_max_tokens") != 400:
        return False
    completion_tokens = probe.get("completion_tokens")
    if not _is_integer(completion_tokens) or not 0 < completion_tokens <= 400:
        return False
    elapsed, rate = probe.get("elapsed_s"), probe.get("tokens_per_second")
    if not _is_number(elapsed, positive=True) or not _is_number(rate, positive=True):
        return False
    expected_rate = completion_tokens / float(elapsed)
    if abs(float(rate) - expected_rate) > 1e-9 * max(1.0, expected_rate):
        return False
    return True


def _infra_reason(result: Mapping[str, Any], serve: Mapping[str, Any]) -> str | None | bool:
    cpu_offload, healthy, crashed = serve.get("cpu_offload"), serve.get("healthy"), serve.get("server_crashed")
    if not isinstance(cpu_offload, bool) or not isinstance(healthy, bool) or not isinstance(crashed, bool):
        return False
    top_crash = result.get("server_crashed", False)
    if not isinstance(top_crash, bool):
        return False
    if cpu_offload:
        return "cpu_offload"
    if crashed or top_crash:
        return "server_crash"
    if not healthy:
        return "unhealthy_server"
    return None


def _baseline_levels(baseline: Any) -> dict[str, int] | None:
    if not isinstance(baseline, Mapping) or baseline.get("schema_version") != BASELINE_CONTRACT["schema_version"]:
        return None
    if baseline.get("v7") != BASELINE_CONTRACT["v7"]:
        return None
    identity = baseline.get("identity")
    expected_identity = BASELINE_CONTRACT["identity"]
    if not isinstance(identity, Mapping) or any(identity.get(key) != value for key, value in expected_identity.items() if key not in {"config", "raw_config"}):
        return None
    config = identity.get("config")
    raw_config = identity.get("raw_config")
    expected_config = expected_identity["config"]
    if not isinstance(config, Mapping) or not isinstance(raw_config, Mapping) or "_name_or_path" in config:
        return None
    if config.get("model_type") != expected_config["model_type"] or tuple(config.get("architectures", ())) != expected_config["architectures"]:
        return None
    if config.get("quantization_config") != dict(expected_config["quantization_config"]):
        return None
    if raw_config.get("model_type") != config.get("model_type") or tuple(raw_config.get("architectures", ())) != tuple(config.get("architectures", ())):
        return None
    raw_quantization = raw_config.get("quantization_config")
    if not isinstance(raw_quantization, Mapping) or any(
        raw_quantization.get(key) != value
        for key, value in expected_config["quantization_config"].items()
    ):
        return None
    panel = baseline.get("panel")
    if not isinstance(panel, Sequence) or isinstance(panel, (str, bytes)) or tuple(panel) != PANEL:
        return None
    rows_data = _row_levels(baseline.get("rows"), require_runtime=False)
    if rows_data is None:
        return None
    levels, _ = rows_data
    if any(levels[target] != 0 for target in TARGETS):
        return None
    provenance = baseline.get("provenance")
    controls = provenance.get("controls") if isinstance(provenance, Mapping) else None
    targets = provenance.get("targets") if isinstance(provenance, Mapping) else None
    if not isinstance(controls, Mapping) or set(controls) != set(CONTROLS):
        return None
    if not isinstance(targets, Mapping) or set(targets) != set(TARGETS):
        return None
    def source_files_ok(value: Any) -> bool:
        exact_proof = {
            "model_config_sha256": DENSE27B_MODEL_CONFIG_SHA256,
            "v7_patch_sha256": DENSE27B_V7_PATCH_SHA256,
            "v7_config_sha256": DENSE27B_V7_CONFIG_SHA256,
            "v7_notebook_sha256": DENSE27B_V7_NOTEBOOK_SHA256,
        }
        return isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 2 and all(
            isinstance(item, Mapping)
            and isinstance(item.get("path"), str)
            and bool(item["path"].strip())
            and _is_hash(item.get("sha256"))
            and all(item.get(key) == expected for key, expected in exact_proof.items())
            for item in value
        )

    def samples_ok(proof: Any, *, expected_median: int, require_zero: bool) -> bool:
        if not isinstance(proof, Mapping) or not source_files_ok(proof.get("source_files")):
            return False
        values = proof.get("raw_values")
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            return False
        if not all(_is_integer(value) for value in values):
            return False
        return (
            len(values) >= 2
            and proof.get("n") == len(values)
            and (not require_zero or all(value == 0 for value in values))
            and proof.get("median") == median(values)
            and proof.get("median") == expected_median
        )

    for game in CONTROLS:
        if not samples_ok(controls.get(game), expected_median=levels[game], require_zero=False):
            return None
    if any(not samples_ok(targets.get(game), expected_median=0, require_zero=True) for game in TARGETS):
        return None
    return levels


def _classification(candidate: str, state: str, reasons: list[str], *, protocol_rate: float, target_unlocks: int, target_level_gains: int, control_level_regression: int, tokens_per_second: float) -> dict[str, Any]:
    return {
        "candidate": candidate,
        "state": state,
        "reasons": reasons,
        "protocol_success_rate": protocol_rate,
        "target_unlocks": target_unlocks,
        "target_level_gains": target_level_gains,
        "control_level_regression": control_level_regression,
        "tokens_per_second": tokens_per_second,
    }


def _classify_candidate(result: Any, baseline: Any) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        return _invalid(None, "malformed_result")
    candidate = result.get("candidate")
    if not isinstance(candidate, str) or candidate not in CANDIDATES:
        return _invalid(candidate, "candidate_identity")
    spec = CANDIDATES[candidate]
    identity, config, serve = result.get("identity"), result.get("config"), result.get("serve")
    if not _identity_matches(identity, spec):
        return _invalid(candidate, "candidate_identity")
    if not _config_matches(config):
        return _invalid(candidate, "frozen_config")
    if not isinstance(serve, Mapping):
        return _invalid(candidate, "serve_schema")
    stage = result.get("stage")
    if stage not in RESULT_STAGES:
        return _invalid(candidate, "stage_schema")
    driver_evidence_fields = ("rows", "protocol", "protocol_per_game")
    late_serve_fields = {"models_response", "server_cmdline", "temperature_zero_fingerprint", "throughput_probe", "serve_startup_elapsed_s"}
    if stage == "identity_observed" and (any(field in serve for field in late_serve_fields) or any(field in result for field in driver_evidence_fields)):
        return _invalid(candidate, "stage_downgrade")
    if stage == "serve_failed":
        failed_late_fields = {"models_response", "temperature_zero_fingerprint", "throughput_probe"}
        if any(field in serve for field in failed_late_fields) or any(field in result for field in driver_evidence_fields):
            return _invalid(candidate, "stage_downgrade")
        if not _serve_argv_matches(serve, identity, spec):
            return _invalid(candidate, "serve_proofs")
    if stage == "serve_observed":
        if "temperature_zero_fingerprint" in serve or "throughput_probe" in serve or any(field in result for field in driver_evidence_fields):
            return _invalid(candidate, "stage_downgrade")
        if not _stable_serve_proofs_match(serve, identity, spec):
            return _invalid(candidate, "serve_proofs")
    if stage == "serve_verified" and any(field in result for field in ("rows", "protocol", "protocol_per_game", "driver_error")):
        return _invalid(candidate, "stage_downgrade")
    if stage in {"serve_verified", "driver_running", "driver_failed", "complete"} and not _serve_proofs_match(serve, identity, spec):
        return _invalid(candidate, "serve_proofs")
    if stage != "identity_observed" and not _is_number(serve.get("serve_startup_elapsed_s")):
        return _invalid(candidate, "serve_schema")
    infra = _infra_reason(result, serve)
    if infra is False:
        return _invalid(candidate, "serve_schema")
    if infra is not None:
        return _classification(candidate, "INFRA_FAILURE", [infra], protocol_rate=0.0, target_unlocks=0, target_level_gains=0, control_level_regression=0, tokens_per_second=0.0)
    if stage == "driver_running":
        if "driver_error" in result or not _partial_driver_rows(result.get("rows")):
            return _invalid(candidate, "panel_rows")
        if _protocol_metrics(result.get("protocol")) is None:
            return _invalid(candidate, "protocol_schema")
        return _invalid(candidate, "incomplete_result")
    if stage == "driver_failed":
        driver_error = result.get("driver_error")
        if not isinstance(driver_error, str) or not driver_error.strip() or len(driver_error) > 4096:
            return _invalid(candidate, "driver_error")
        if not _partial_driver_rows(result.get("rows")):
            return _invalid(candidate, "panel_rows")
        if _protocol_metrics(result.get("protocol")) is None:
            return _invalid(candidate, "protocol_schema")
        return _classification(candidate, "INFRA_FAILURE", ["driver_failure"], protocol_rate=0.0, target_unlocks=0, target_level_gains=0, control_level_regression=0, tokens_per_second=0.0)
    if stage != "complete":
        return _invalid(candidate, "incomplete_result")
    elapsed_s = serve.get("serve_startup_elapsed_s")
    tokens_per_second = serve["throughput_probe"].get("tokens_per_second")
    if not _is_number(elapsed_s) or not _is_number(tokens_per_second, positive=True):
        return _invalid(candidate, "serve_schema")
    rows_data = _row_levels(result.get("rows"), require_runtime=True)
    if rows_data is None:
        return _invalid(candidate, "panel_rows")
    levels, rows = rows_data
    if any(row.get("server_crashed") is True for row in rows):
        return _classification(candidate, "INFRA_FAILURE", ["server_crash"], protocol_rate=0.0, target_unlocks=0, target_level_gains=0, control_level_regression=0, tokens_per_second=0.0)
    protocol = _protocol_metrics(result.get("protocol"))
    if protocol is None:
        return _invalid(candidate, "protocol_schema")
    protocol_rate, _, _ = protocol
    baseline_levels = _baseline_levels(baseline)
    if baseline_levels is None:
        return _invalid(candidate, "baseline_contract")
    target_unlocks = sum(levels[game] >= 1 for game in TARGETS)
    target_level_gains = sum(levels[game] - baseline_levels[game] for game in TARGETS)
    control_level_regression = sum(baseline_levels[game] - levels[game] for game in CONTROLS)
    reasons: list[str] = []
    if elapsed_s > SERVE_TIMEOUT_S:
        reasons.append("serve_timeout")
    if protocol_rate < MIN_PROTOCOL_SUCCESS:
        reasons.append("protocol_success")
    if target_unlocks < MIN_TARGET_UNLOCKS:
        reasons.append("target_unlocks")
    if control_level_regression > MAX_CONTROL_LEVEL_REGRESSION:
        reasons.append("control_regression")
    if any(row["wallclock_s"] > GAME_BUDGET_S + GAME_BUDGET_SLACK_S for row in rows):
        reasons.append("game_budget")
    if any(row["state"] == "cancelled" for row in rows):
        reasons.append("game_cancelled")
    if any(row["state"] == "crashed" for row in rows):
        return _classification(candidate, "INFRA_FAILURE", ["game_crash"], protocol_rate=protocol_rate, target_unlocks=target_unlocks, target_level_gains=target_level_gains, control_level_regression=control_level_regression, tokens_per_second=float(tokens_per_second))
    return _classification(candidate, "NO_GO" if reasons else "GO", reasons, protocol_rate=protocol_rate, target_unlocks=target_unlocks, target_level_gains=target_level_gains, control_level_regression=control_level_regression, tokens_per_second=float(tokens_per_second))


def classify_candidate(result: Any, baseline: Any) -> dict[str, Any]:
    """Total classifier for an authenticated capability result."""

    try:
        return _classify_candidate(result, baseline)
    except Exception:
        candidate = result.get("candidate") if isinstance(result, Mapping) else None
        return _invalid(candidate, "malformed_result")


def select_candidate(results: Any, baseline: Any) -> dict[str, Any]:
    """Select a GO result; otherwise preserve INVALID > INFRA_FAILURE > NO_GO."""

    try:
        if isinstance(results, Mapping):
            items = list(results.items())
            mapping_input = True
        elif isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
            items = [(str(index), value) for index, value in enumerate(results)]
            mapping_input = False
        else:
            return {"state": "INVALID", "selected": None, "classifications": {"input": _invalid(None, "malformed_results")}}

        embedded = [value.get("candidate") if isinstance(value, Mapping) else None for _, value in items]
        duplicates = {candidate for candidate in embedded if isinstance(candidate, str) and embedded.count(candidate) > 1}
        classifications: dict[str, dict[str, Any]] = {}
        for index, (key, value) in enumerate(items):
            candidate = value.get("candidate") if isinstance(value, Mapping) else None
            output_key = str(key) if mapping_input else (candidate if isinstance(candidate, str) and candidate not in duplicates else f"{candidate or 'input'}#{index}")
            if mapping_input and (not isinstance(key, str) or candidate != key):
                classified = _invalid(candidate, "mapping_key")
            elif candidate in duplicates:
                classified = _invalid(candidate, "duplicate_candidate")
            else:
                classified = classify_candidate(value, baseline)
            classifications[output_key] = classified

        go = [item for item in classifications.values() if item["state"] == "GO"]
        if go:
            ranked = sorted(go, key=lambda item: (-item["target_unlocks"], -item["target_level_gains"], -item["protocol_success_rate"], -item["tokens_per_second"], item["candidate"]))
            return {"state": "GO", "selected": ranked[0]["candidate"], "classifications": classifications}
        states = {item["state"] for item in classifications.values()}
        state = "INVALID" if "INVALID" in states else "INFRA_FAILURE" if "INFRA_FAILURE" in states else "NO_GO"
        return {"state": state, "selected": None, "classifications": classifications}
    except Exception:
        return {"state": "INVALID", "selected": None, "classifications": {"input": _invalid(None, "malformed_results")}}
