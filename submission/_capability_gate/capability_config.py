"""Frozen contract and local decision rule for the sparse-model capability gate.

The gate has deliberately small inputs: a candidate result and a reconstructed
dense-27B baseline.  Its output is diagnostic enough to archive with a kernel
result, while the state remains one of the four campaign states.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Any


GAME_BUDGET_S = 283
SERVE_TIMEOUT_S = 3_600
CONTEXT_WINDOW = 65_536
TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20
MIN_PROTOCOL_SUCCESS = 0.95
MIN_TARGET_UNLOCKS = 2
MAX_CONTROL_LEVEL_REGRESSION = 1

TARGETS = ("dc22", "m0r0", "sk48", "tr87")
CONTROLS = ("ft09", "su15")
PANEL = TARGETS + CONTROLS


@dataclass(frozen=True)
class CandidateSpec:
    key: str
    source: str
    path_token: str
    served_name: str
    quantization: str | None


CANDIDATES = MappingProxyType(
    {
        "qwen36": CandidateSpec(
            key="qwen36",
            source="nareshmeena07/qwen36-35b-a3b-fp8",
            path_token="qwen36-35b-a3b-fp8",
            served_name="qwen36",
            quantization="fp8",
        ),
        "agentworld": CandidateSpec(
            key="agentworld",
            source="keras/qwen-agentworld/transformers/default/1",
            path_token="qwen-agentworld",
            served_name="agentworld",
            quantization=None,
        ),
    }
)


def _is_number(value: Any, *, positive: bool = False) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isfinite(float(value)) and (value > 0 if positive else value >= 0)


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _panel_game(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    game = value.split("-", 1)[0]
    return game if game in PANEL else None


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


def _config_matches(config: Mapping[str, Any]) -> bool:
    return (
        tuple(config.get("panel", ())) == PANEL
        and config.get("game_budget_s") == GAME_BUDGET_S
        and config.get("serve_timeout_s") == SERVE_TIMEOUT_S
        and config.get("context_window") == CONTEXT_WINDOW
        and config.get("temperature") == TEMPERATURE
        and config.get("top_p") == TOP_P
        and config.get("top_k") == TOP_K
    )


def _identity_matches(identity: Mapping[str, Any], spec: CandidateSpec) -> bool:
    required = {
        "candidate_key": spec.key,
        "source": spec.source,
        "path_token": spec.path_token,
        "served_name": spec.served_name,
    }
    if any(identity.get(field) != expected for field, expected in required.items()):
        return False
    realpath = identity.get("realpath")
    weight_hash = identity.get("weight_index_sha256")
    return (
        isinstance(realpath, str)
        and bool(realpath)
        and isinstance(weight_hash, str)
        and len(weight_hash) == 64
        and all(char in "0123456789abcdefABCDEF" for char in weight_hash)
    )


def _levels_by_game(rows: Any, *, require_runtime: bool) -> tuple[dict[str, int], list[dict[str, Any]]] | None:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return None

    levels: dict[str, int] = {}
    normalized: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            return None
        game = _panel_game(row.get("source_game"))
        level = row.get("levels_completed")
        if game is None or game in levels or not _is_integer(level):
            return None
        if "state" in row and not isinstance(row["state"], str):
            return None
        if "timed_out" in row and not isinstance(row["timed_out"], bool):
            return None
        if require_runtime:
            runtime = row.get("wallclock_s")
            if not _is_number(runtime):
                return None
        levels[game] = level
        normalized.append(dict(row))

    if set(levels) != set(PANEL) or len(rows) != len(PANEL):
        return None
    return levels, normalized


def _protocol_metrics(protocol: Any) -> tuple[float, int, int] | None:
    if not isinstance(protocol, Mapping):
        return None
    turns = protocol.get("assistant_turns")
    successes = protocol.get("successful_tool_executions")
    parseable = protocol.get("parseable_tool_attempts")
    if not all(_is_integer(value) for value in (turns, successes, parseable)):
        return None
    if successes > turns or successes > parseable:
        return None
    return successes / max(turns, 1), turns, successes


def protocol_success_rate(result: Mapping[str, Any]) -> float:
    """Return the frozen success denominator, raising for malformed protocol data."""

    metrics = _protocol_metrics(result.get("protocol"))
    if metrics is None:
        raise ValueError("malformed protocol counters")
    return metrics[0]


def _crashed(result: Mapping[str, Any], serve: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> bool | None:
    flags = []
    for container in (result, serve):
        for key in ("server_crashed", "server_crash", "crashed"):
            if key in container:
                flags.append(container[key])
    for row in rows:
        if "server_crashed" in row:
            flags.append(row["server_crashed"])
        if "server_crash" in row:
            flags.append(row["server_crash"])
    if any(not isinstance(flag, bool) for flag in flags):
        return None
    return any(flags)


def _classification(
    candidate: str,
    state: str,
    reasons: list[str],
    *,
    protocol_rate: float,
    target_unlocks: int,
    target_level_gains: int,
    control_level_regression: int,
    tokens_per_second: float,
) -> dict[str, Any]:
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


def classify_candidate(result: dict, baseline: dict) -> dict:
    """Classify one result without changing any campaign threshold.

    Schema/identity failures are INVALID.  A server crash or CPU offload makes
    the measurement non-diagnostic (INFRA_FAILURE).  Only a well-formed run
    which misses a frozen behavior or resource criterion is NO_GO.
    """

    if not isinstance(result, Mapping):
        return _invalid(None, "malformed_result")
    candidate = result.get("candidate")
    if not isinstance(candidate, str) or candidate not in CANDIDATES:
        return _invalid(candidate, "candidate_identity")
    spec = CANDIDATES[candidate]

    identity = result.get("identity")
    config = result.get("config")
    if not isinstance(identity, Mapping) or not _identity_matches(identity, spec):
        return _invalid(candidate, "candidate_identity")
    if not isinstance(config, Mapping) or not _config_matches(config):
        return _invalid(candidate, "frozen_config")

    serve = result.get("serve")
    if not isinstance(serve, Mapping):
        return _invalid(candidate, "serve_schema")
    cpu_offload = serve.get("cpu_offload")
    healthy = serve.get("healthy")
    if not isinstance(cpu_offload, bool) or not isinstance(healthy, bool):
        return _invalid(candidate, "serve_schema")

    rows_data = _levels_by_game(result.get("rows"), require_runtime=True)
    if rows_data is None:
        return _invalid(candidate, "panel_rows")
    levels, rows = rows_data
    crashed = _crashed(result, serve, rows)
    if crashed is None:
        return _invalid(candidate, "serve_schema")
    if cpu_offload or crashed or not healthy:
        return _classification(
            candidate,
            "INFRA_FAILURE",
            ["cpu_offload" if cpu_offload else "server_crash"],
            protocol_rate=0.0,
            target_unlocks=0,
            target_level_gains=0,
            control_level_regression=0,
            tokens_per_second=0.0,
        )

    elapsed_s = serve.get("elapsed_s")
    tokens_per_second = serve.get("tokens_per_second")
    if not _is_number(elapsed_s) or not _is_number(tokens_per_second, positive=True):
        return _invalid(candidate, "serve_schema")
    protocol = _protocol_metrics(result.get("protocol"))
    if protocol is None:
        return _invalid(candidate, "protocol_schema")
    protocol_rate, _, _ = protocol

    baseline_data = _levels_by_game(baseline.get("rows") if isinstance(baseline, Mapping) else None, require_runtime=False)
    if baseline_data is None:
        return _invalid(candidate, "baseline_rows")
    baseline_levels, _ = baseline_data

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
    if any(float(row["wallclock_s"]) > GAME_BUDGET_S for row in rows):
        reasons.append("game_budget")
    if any(row.get("timed_out") is True or row.get("state") in {"timeout", "timed_out"} for row in rows):
        reasons.append("game_timeout")

    return _classification(
        candidate,
        "NO_GO" if reasons else "GO",
        reasons,
        protocol_rate=protocol_rate,
        target_unlocks=target_unlocks,
        target_level_gains=target_level_gains,
        control_level_regression=control_level_regression,
        tokens_per_second=float(tokens_per_second),
    )


def select_candidate(results: Mapping[str, dict] | Sequence[dict], baseline: dict) -> dict:
    """Select one GO result using the pre-registered deterministic tie-breakers."""

    if isinstance(results, Mapping):
        result_items = list(results.items())
    elif isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
        result_items = [(str(index), result) for index, result in enumerate(results)]
    else:
        result_items = []

    classifications: dict[str, dict[str, Any]] = {}
    for supplied_key, result in result_items:
        classified = classify_candidate(result, baseline)
        classification_key = classified["candidate"] or str(supplied_key)
        if classification_key in classifications:
            classification_key = f"{classification_key}:{supplied_key}"
        classifications[classification_key] = classified

    go = [classified for classified in classifications.values() if classified["state"] == "GO"]
    if not go:
        return {"state": "NO_GO", "selected": None, "classifications": classifications}

    ranked = sorted(
        go,
        key=lambda classified: (
            -classified["target_unlocks"],
            -classified["target_level_gains"],
            -classified["protocol_success_rate"],
            -classified["tokens_per_second"],
            classified["candidate"],
        ),
    )
    return {
        "state": "GO",
        "selected": ranked[0]["candidate"],
        "classifications": classifications,
    }
