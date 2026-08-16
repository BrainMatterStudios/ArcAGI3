"""Frozen, authorized game-level decisions and evidence-based transfer."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import hmac
import json
import math
from random import Random
from statistics import NormalDist, mean
from typing import Any, Mapping, Sequence


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _clean(value: float) -> float:
    result = round(float(value), 12)
    return 0.0 if result == -0.0 else result


@dataclass(frozen=True)
class DecisionSpec:
    tie_tolerance: float
    loo_threshold: float
    minimum_effect: float
    resampling_seed: int
    resamples: int
    interval_level: float
    maximum_single_game_share: float
    official_noninferiority_margin: float
    arc_noninferiority_margin: float
    reliability_noninferiority_margins: tuple[tuple[str, float], ...]
    candidate_budget: int
    familywise_alpha: float
    alpha_spending_policy: str
    replication_requirement: str
    allowed_block_orders: tuple[str, ...]

    def __post_init__(self) -> None:
        numeric = (
            self.tie_tolerance, self.loo_threshold, self.minimum_effect,
            self.interval_level, self.maximum_single_game_share,
            self.official_noninferiority_margin, self.arc_noninferiority_margin,
            self.familywise_alpha,
        )
        if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in numeric):
            raise ValueError("decision thresholds must be finite")
        if self.tie_tolerance < 0 or self.minimum_effect < 0:
            raise ValueError("tie tolerance and minimum effect must be nonnegative")
        if self.loo_threshold < 0:
            raise ValueError("LOO threshold must be nonnegative")
        if self.official_noninferiority_margin < 0 or self.arc_noninferiority_margin < 0:
            raise ValueError("panel noninferiority margins must be nonnegative")
        if not 0 < self.interval_level < 1 or not 0 < self.maximum_single_game_share <= 1:
            raise ValueError("interval level or concentration limit is invalid")
        if (
            isinstance(self.resampling_seed, bool)
            or not isinstance(self.resampling_seed, int)
            or isinstance(self.resamples, bool)
            or not isinstance(self.resamples, int)
            or self.resamples < 1
        ):
            raise ValueError("resampling requires an explicit integer seed and count")
        if not self.reliability_noninferiority_margins:
            raise ValueError("mandatory reliability metrics and margins are required")
        names = [name for name, _ in self.reliability_noninferiority_margins]
        if (
            any(not name or margin < 0 or not math.isfinite(margin)
                for name, margin in self.reliability_noninferiority_margins)
            or len(set(names)) != len(names)
        ):
            raise ValueError("mandatory reliability metrics must be unique with valid margins")
        if (
            isinstance(self.candidate_budget, bool)
            or not isinstance(self.candidate_budget, int)
            or self.candidate_budget < 1
            or not 0 < self.familywise_alpha <= 0.05
            or not self.alpha_spending_policy
        ):
            raise ValueError("candidate budget and alpha policy are invalid")
        if self.replication_requirement not in {"paired", "blocked", "either"}:
            raise ValueError("replication requirement is invalid")
        if not self.allowed_block_orders or any(
            item not in {"ABBA", "randomized"} for item in self.allowed_block_orders
        ):
            raise ValueError("allowed blocked orders must be frozen")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical_bytes(asdict(self))).hexdigest()


@dataclass(frozen=True)
class ReliabilityCount:
    events: int
    opportunities: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.events, bool) or not isinstance(self.events, int)
            or isinstance(self.opportunities, bool) or not isinstance(self.opportunities, int)
            or self.events < 0 or self.opportunities < 0 or self.events > self.opportunities
        ):
            raise ValueError("reliability counts require 0 <= events <= opportunities")


@dataclass(frozen=True)
class GamePair:
    game_id: str
    seed: int
    control_score: float
    candidate_score: float
    control_levels: float = 0.0
    candidate_levels: float = 0.0
    control_reliability: Mapping[str, ReliabilityCount] = field(default_factory=dict)
    candidate_reliability: Mapping[str, ReliabilityCount] = field(default_factory=dict)


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    game_token: str
    seed: int
    arm: str
    endpoint_id: str
    restart_id: str
    schedule_id: str
    order_position: int
    order_scheme: str
    requested_seed: int | None
    server_seed_echo: int | None
    request_payload_sha256: str
    randomization_receipt: str | None
    attestation: str


def _run_body(values: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if key != "attestation"}


def attest_run_record(*, provenance_key: bytes, **values: Any) -> RunRecord:
    if len(provenance_key) < 24:
        raise ValueError("external provenance key is required")
    body = dict(values)
    tag = hmac.new(provenance_key, _canonical_bytes(body), hashlib.sha256).hexdigest()
    return RunRecord(**body, attestation=tag)


@dataclass(frozen=True)
class VerifiedReplication:
    mode: str
    observation_sha256: str
    record_count: int
    evidence_sha256: str
    verification_tag: str


def _observation_digest(keys: set[tuple[str, int]]) -> str:
    return hashlib.sha256(_canonical_bytes(sorted(keys))).hexdigest()


def verify_replication(
    records: Sequence[RunRecord], *, provenance_key: bytes, required_mode: str
) -> VerifiedReplication:
    if len(provenance_key) < 24 or not records:
        raise ValueError("attested run provenance is required")
    if required_mode not in {"paired", "blocked", "either"}:
        raise ValueError("required replication mode is invalid")
    for record in records:
        expected = hmac.new(
            provenance_key, _canonical_bytes(_run_body(asdict(record))), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected, record.attestation):
            raise ValueError("run attestation is invalid")
        if record.arm not in {"control", "candidate"}:
            raise ValueError("run arm is invalid")
        if len(record.request_payload_sha256) != 64:
            raise ValueError("request provenance is incomplete")

    deterministic = all(record.requested_seed is not None for record in records)
    if deterministic:
        groups: dict[tuple[str, int], list[RunRecord]] = {}
        for record in records:
            if record.requested_seed != record.seed or record.server_seed_echo != record.seed:
                raise ValueError("paired seed provenance does not match")
            groups.setdefault((record.game_token, record.seed), []).append(record)
        for group in groups.values():
            if (
                len(group) != 2
                or {item.arm for item in group} != {"control", "candidate"}
                or len({item.schedule_id for item in group}) != 1
                or {item.order_position for item in group} != {0, 1}
                or any(item.order_scheme != "matched" for item in group)
            ):
                raise ValueError("paired runs require a matched schedule")
        mode = "paired"
        observations = set(groups)
    else:
        if any(record.requested_seed is not None or record.server_seed_echo is not None
               for record in records):
            raise ValueError("blocked seed provenance is inconsistent")
        if len(records) < 4 or len({record.schedule_id for record in records}) != 1:
            raise ValueError("blocked replication requires one realized four-run schedule")
        if (
            len({record.restart_id for record in records}) != len(records)
            or len({record.endpoint_id for record in records}) != len(records)
        ):
            raise ValueError("blocked runs require distinct restart and endpoint IDs")
        ordered = sorted(records, key=lambda item: item.order_position)
        if [item.order_position for item in ordered] != list(range(len(ordered))):
            raise ValueError("blocked order positions are incomplete")
        schemes = {item.order_scheme for item in ordered}
        if len(schemes) != 1:
            raise ValueError("blocked order scheme is inconsistent")
        scheme = next(iter(schemes))
        arms = [item.arm for item in ordered]
        if scheme == "ABBA":
            if len(arms) != 4 or not (
                arms[0] == arms[3] and arms[1] == arms[2] and arms[0] != arms[1]
            ):
                raise ValueError("realized ABBA order is invalid")
        elif scheme == "randomized":
            if (
                set(arms) != {"control", "candidate"}
                or arms.count("control") != arms.count("candidate")
                or any(not item.randomization_receipt for item in ordered)
            ):
                raise ValueError("realized randomized order is invalid")
        else:
            raise ValueError("blocked order must be realized ABBA or randomized")
        mode = "blocked"
        observations = {(record.game_token, record.seed) for record in records}
    if required_mode != "either" and mode != required_mode:
        raise ValueError("verified replication mode does not meet the frozen requirement")
    evidence = hashlib.sha256(_canonical_bytes([
        _run_body(asdict(record)) | {"attestation": record.attestation}
        for record in records
    ])).hexdigest()
    observation_sha = _observation_digest(observations)
    body = (mode, observation_sha, len(records), evidence)
    tag = hmac.new(provenance_key, _canonical_bytes(body), hashlib.sha256).hexdigest()
    return VerifiedReplication(mode, observation_sha, len(records), evidence, tag)


def _verify_design(
    pairs: Sequence[GamePair], design: VerifiedReplication, *, provenance_key: bytes,
    requirement: str,
) -> None:
    body = (design.mode, design.observation_sha256, design.record_count, design.evidence_sha256)
    expected = hmac.new(provenance_key, _canonical_bytes(body), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, design.verification_tag):
        raise ValueError("replication verification tag is invalid")
    if requirement != "either" and design.mode != requirement:
        raise ValueError("replication design conflicts with the frozen spec")
    observations = {(pair.game_id, pair.seed) for pair in pairs}
    if _observation_digest(observations) != design.observation_sha256:
        raise ValueError("replication observation schedule does not match evaluated games")


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _bootstrap_interval(
    deltas: Sequence[float], *, seed: int, resamples: int, level: float
) -> tuple[float, float]:
    generator = Random(seed)
    size = len(deltas)
    samples = [
        mean(deltas[generator.randrange(size)] for _ in range(size))
        for _ in range(resamples)
    ]
    tail = (1 - level) / 2
    return _clean(_quantile(samples, tail)), _clean(_quantile(samples, 1 - tail))


def _wilson(events: int, opportunities: int, level: float) -> tuple[float, float]:
    z = NormalDist().inv_cdf((1 + level) / 2)
    p = events / opportunities
    denominator = 1 + z * z / opportunities
    center = (p + z * z / (2 * opportunities)) / denominator
    radius = z * math.sqrt(
        p * (1 - p) / opportunities + z * z / (4 * opportunities * opportunities)
    ) / denominator
    return 100 * max(0, center - radius), 100 * min(1, center + radius)


def _game_aggregates(pairs: Sequence[GamePair]) -> list[dict[str, float]]:
    grouped: dict[str, list[GamePair]] = {}
    seen: set[tuple[str, int]] = set()
    for pair in pairs:
        key = (pair.game_id, pair.seed)
        if not pair.game_id or key in seen:
            raise ValueError("game/seed observations must be nonempty and unique")
        seen.add(key)
        grouped.setdefault(pair.game_id, []).append(pair)
    result = []
    for observations in grouped.values():
        control = mean(float(item.control_score) for item in observations)
        candidate = mean(float(item.candidate_score) for item in observations)
        if not all(math.isfinite(value) for value in (control, candidate)):
            raise ValueError("exact scores must be finite")
        result.append({
            "control": control,
            "candidate": candidate,
            "delta": candidate - control,
            "depth_delta": mean(
                float(item.candidate_levels) - float(item.control_levels)
                for item in observations
            ),
        })
    return result


def _reliability(
    pairs: Sequence[GamePair], spec: DecisionSpec
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, margin in spec.reliability_noninferiority_margins:
        if any(
            name not in pair.control_reliability or name not in pair.candidate_reliability
            for pair in pairs
        ):
            raise ValueError("mandatory reliability gate is missing")
        control_events = sum(pair.control_reliability[name].events for pair in pairs)
        control_opportunities = sum(
            pair.control_reliability[name].opportunities for pair in pairs
        )
        candidate_events = sum(pair.candidate_reliability[name].events for pair in pairs)
        candidate_opportunities = sum(
            pair.candidate_reliability[name].opportunities for pair in pairs
        )
        if min(control_opportunities, candidate_opportunities) <= 0:
            raise ValueError("mandatory reliability gate has no opportunities")
        control_rate = 100 * control_events / control_opportunities
        candidate_rate = 100 * candidate_events / candidate_opportunities
        control_interval = _wilson(control_events, control_opportunities, spec.interval_level)
        candidate_interval = _wilson(candidate_events, candidate_opportunities, spec.interval_level)
        delta_interval = (
            candidate_interval[0] - control_interval[1],
            candidate_interval[1] - control_interval[0],
        )
        result[name] = {
            "unit": "events_per_100_opportunities",
            "control": {
                "events": control_events,
                "opportunities": control_opportunities,
                "rate": _clean(control_rate),
                "interval": [_clean(item) for item in control_interval],
            },
            "candidate": {
                "events": candidate_events,
                "opportunities": candidate_opportunities,
                "rate": _clean(candidate_rate),
                "interval": [_clean(item) for item in candidate_interval],
            },
            "delta": _clean(candidate_rate - control_rate),
            "delta_interval": [_clean(item) for item in delta_interval],
            "noninferiority_margin": margin,
            "noninferiority_met": delta_interval[1] <= margin,
        }
    return result


def evaluate_blocked_delta(
    pairs: Sequence[GamePair],
    *,
    decision_spec: DecisionSpec,
    authorization: Any,
    authorization_backend: Any,
    access_capability: bytes,
    replication_design: VerifiedReplication,
    provenance_key: bytes,
    panel_role: str,
) -> dict[str, Any]:
    """Evaluate only under an anchored frozen spec and verified run design."""
    if not pairs:
        raise ValueError("at least one game observation is required")
    authorization_backend.verify_spec_receipt(
        authorization, spec_sha256=decision_spec.sha256, capability=access_capability
    )
    _verify_design(
        pairs, replication_design, provenance_key=provenance_key,
        requirement=decision_spec.replication_requirement,
    )
    if panel_role not in {"official_validation", "arc_interactive"}:
        raise ValueError("panel role is invalid")
    games = _game_aggregates(pairs)
    deltas = sorted(game["delta"] for game in games)
    exact_delta = mean(deltas)
    lower, upper = _bootstrap_interval(
        deltas,
        seed=decision_spec.resampling_seed,
        resamples=decision_spec.resamples,
        level=decision_spec.interval_level,
    )
    wins = sum(delta > decision_spec.tie_tolerance for delta in deltas)
    losses = sum(delta < -decision_spec.tie_tolerance for delta in deltas)
    ties = len(deltas) - wins - losses
    loo = [mean(deltas[:index] + deltas[index + 1:]) for index in range(len(deltas))]
    if len(deltas) < 2:
        loo_stable = False
    elif exact_delta > decision_spec.loo_threshold:
        loo_stable = all(value > decision_spec.loo_threshold for value in loo)
    elif exact_delta < -decision_spec.loo_threshold:
        loo_stable = all(value < -decision_spec.loo_threshold for value in loo)
    else:
        loo_stable = all(abs(value) <= decision_spec.loo_threshold for value in loo)
    positive = [delta for delta in deltas if delta > decision_spec.tie_tolerance]
    concentration = max(positive) / sum(positive) if positive else 0.0
    reliability = _reliability(pairs, decision_spec)
    reliability_ok = all(item["noninferiority_met"] for item in reliability.values())
    seed_groups: dict[int, list[float]] = {}
    for pair in pairs:
        seed_groups.setdefault(pair.seed, []).append(pair.candidate_score - pair.control_score)
    interval_positive = lower > 0.0
    effect_floor_met = exact_delta >= decision_spec.minimum_effect
    concentration_ok = concentration <= decision_spec.maximum_single_game_share
    panel_margin = (
        decision_spec.official_noninferiority_margin
        if panel_role == "official_validation"
        else decision_spec.arc_noninferiority_margin
    )
    panel_noninferiority_met = lower >= -panel_margin
    if panel_role == "official_validation":
        passed = effect_floor_met and interval_positive and loo_stable and concentration_ok
        passed = passed and reliability_ok
        verdict = "pass" if passed else "fail"
    else:
        passed = panel_noninferiority_met and reliability_ok
        verdict = "pass_noninferiority" if passed else "fail_noninferiority"
    return {
        "decision_spec_sha256": decision_spec.sha256,
        "inference_unit": "game",
        "game_count": len(games),
        "exact_score_delta": _clean(exact_delta),
        "tie_tolerance": decision_spec.tie_tolerance,
        "minimum_effect": decision_spec.minimum_effect,
        "effect_floor_met": effect_floor_met,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "blocked_seed_deltas": [
            {"seed": seed, "delta": _clean(mean(values))}
            for seed, values in sorted(seed_groups.items())
        ],
        "interval": {
            "level": decision_spec.interval_level, "lower": lower, "upper": upper,
        },
        "interval_positive": interval_positive,
        "resampling": {
            "method": "game_cluster_bootstrap",
            "seed": decision_spec.resampling_seed,
            "resamples": decision_spec.resamples,
        },
        # No LOO values: their vector algebraically reveals every game delta.
        "leave_one_game_out": {
            "evaluated_games": len(games),
            "threshold": decision_spec.loo_threshold,
            "sign_stable": loo_stable,
        },
        "maximum_single_game_share": _clean(concentration),
        "maximum_single_game_share_limit": decision_spec.maximum_single_game_share,
        "concentration_ok": concentration_ok,
        "breadth_depth": {
            "newly_progressed_games": sum(
                game["control"] <= 0 and game["candidate"] > 0 for game in games
            ),
            "games_with_positive_score_delta": wins,
            "completed_levels_delta": _clean(sum(game["depth_delta"] for game in games)),
        },
        "reliability": reliability,
        "replication": {
            "mode": replication_design.mode,
            "record_count": replication_design.record_count,
            "verified": True,
        },
        "candidate_budget_alpha": {
            "candidate_budget": decision_spec.candidate_budget,
            "familywise_alpha": decision_spec.familywise_alpha,
            "alpha_spending_policy": decision_spec.alpha_spending_policy,
        },
        "panel_role": panel_role,
        "panel_noninferiority": {
            "margin": panel_margin,
            "met": panel_noninferiority_met,
        },
        "decision": verdict,
    }


@dataclass(frozen=True)
class SubmittedVariant:
    variant_id: str
    local_control_metric: float
    local_candidate_metric: float
    live_control_score: float
    live_candidate_score: float
    coverage: int


def _fit(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float] | None:
    x_mean, y_mean = mean(xs), mean(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator <= 1e-12:
        return None
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    slope /= denominator
    return y_mean - slope * x_mean, slope


def _transfer_base(
    *, local_delta: float, local_ratio: float | None, coverage: int,
    diagnostics: Mapping[str, Any], quality: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": "insufficient_calibration",
        "local_control_delta": _clean(local_delta),
        "local_control_ratio": None if local_ratio is None else _clean(local_ratio),
        "coverage": coverage,
        **diagnostics,
        "calibration_quality": dict(quality),
        "parameter_uncertainty": None,
        "predicted_live_uplift": None,
        "leader_plus_margin_probability": None,
    }


def leaderboard_transfer_report(
    history: Sequence[SubmittedVariant],
    *,
    current_control_metric: float,
    current_candidate_metric: float,
    current_live_control_score: float,
    coverage: int,
    current_leader_score: float,
    safety_margin: float,
    resampling_seed: int,
    samples: int,
    newly_progressed_games: int,
    completed_levels_delta: float,
    maximum_single_game_share: float,
    official_panel_sign: str,
    arc_interactive_sign: str,
) -> dict[str, Any]:
    """Return transfer probability only after adequate out-of-sample calibration."""
    local_delta = current_candidate_metric - current_control_metric
    local_ratio = current_candidate_metric / current_control_metric if current_control_metric else None
    diagnostics = {
        "breadth_depth": {
            "newly_progressed_games": newly_progressed_games,
            "completed_levels_delta": _clean(completed_levels_delta),
        },
        "maximum_single_game_share": _clean(maximum_single_game_share),
        "cross_panel_signs": {
            "official_validation": official_panel_sign,
            "arc_interactive": arc_interactive_sign,
        },
    }
    initial_quality = {
        "minimum_history": 8,
        "historical_variant_count": len(history),
        "unique_variant_ids": len({item.variant_id for item in history}),
        "loo_adequate": False,
    }
    if (
        len(history) < 8
        or len({item.variant_id for item in history}) != len(history)
        or coverage != 110
        or any(item.coverage != 110 for item in history)
    ):
        return _transfer_base(
            local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
            diagnostics=diagnostics, quality=initial_quality,
        )
    xs = [item.local_candidate_metric - item.local_control_metric for item in history]
    ys = [item.live_candidate_score - item.live_control_score for item in history]
    fit = _fit(xs, ys)
    if fit is None or max(ys) - min(ys) <= 1e-9:
        return _transfer_base(
            local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
            diagnostics=diagnostics, quality=initial_quality,
        )
    intercept, slope = fit
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys, strict=True)]
    residual_sd = math.sqrt(sum(value * value for value in residuals) / (len(residuals) - 2))
    if residual_sd <= 1e-9:
        return _transfer_base(
            local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
            diagnostics=diagnostics, quality=initial_quality,
        )
    loo_errors: list[float] = []
    baseline_errors: list[float] = []
    for held_out in range(len(history)):
        train_x = xs[:held_out] + xs[held_out + 1:]
        train_y = ys[:held_out] + ys[held_out + 1:]
        loo_fit = _fit(train_x, train_y)
        if loo_fit is None:
            return _transfer_base(
                local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
                diagnostics=diagnostics, quality=initial_quality,
            )
        loo_intercept, loo_slope = loo_fit
        loo_errors.append(ys[held_out] - (loo_intercept + loo_slope * xs[held_out]))
        baseline_errors.append(ys[held_out] - mean(train_y))
    loo_rmse = math.sqrt(mean(error * error for error in loo_errors))
    baseline_rmse = math.sqrt(mean(error * error for error in baseline_errors))
    loo_adequate = loo_rmse < 0.9 * baseline_rmse
    quality = {
        **initial_quality,
        "loo_rmse": _clean(loo_rmse),
        "baseline_rmse": _clean(baseline_rmse),
        "loo_adequate": loo_adequate,
    }
    if not loo_adequate:
        return _transfer_base(
            local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
            diagnostics=diagnostics, quality=quality,
        )
    if isinstance(resampling_seed, bool) or not isinstance(resampling_seed, int) or samples < 200:
        raise ValueError("calibration requires an explicit seed and at least 200 samples")
    generator = Random(resampling_seed)
    slopes: list[float] = []
    predictions: list[float] = []
    attempts = 0
    while len(predictions) < samples and attempts < samples * 5:
        attempts += 1
        indices = [generator.randrange(len(history)) for _ in history]
        sample_x = [xs[index] for index in indices]
        sample_y = [ys[index] for index in indices]
        sample_fit = _fit(sample_x, sample_y)
        if sample_fit is None:
            continue
        sample_intercept, sample_slope = sample_fit
        sample_residuals = [
            y - (sample_intercept + sample_slope * x)
            for x, y in zip(sample_x, sample_y, strict=True)
        ]
        slopes.append(sample_slope)
        predictions.append(
            sample_intercept + sample_slope * local_delta
            + sample_residuals[generator.randrange(len(sample_residuals))]
        )
    if len(predictions) < samples:
        return _transfer_base(
            local_delta=local_delta, local_ratio=local_ratio, coverage=coverage,
            diagnostics=diagnostics, quality=quality,
        )
    threshold = current_leader_score + safety_margin
    successes = sum(current_live_control_score + value >= threshold for value in predictions)
    # Jeffreys-style smoothing prevents finite resampling from asserting 0 or 1.
    probability = (successes + 0.5) / (len(predictions) + 1)
    return {
        "status": "calibrated",
        "local_control_delta": _clean(local_delta),
        "local_control_ratio": None if local_ratio is None else _clean(local_ratio),
        "coverage": coverage,
        **diagnostics,
        "calibration_quality": quality,
        "calibration": {
            "model": "leave_one_variant_out_qualified_pairs_bootstrap",
            "slope": _clean(slope),
            "intercept": _clean(intercept),
            "residual_sd": _clean(residual_sd),
            "seed": resampling_seed,
            "samples": samples,
        },
        "parameter_uncertainty": {
            "slope_interval": [
                _clean(_quantile(slopes, 0.025)), _clean(_quantile(slopes, 0.975))
            ],
        },
        "predicted_live_uplift": {
            "median": _clean(_quantile(predictions, 0.5)),
            "lower": _clean(_quantile(predictions, 0.025)),
            "upper": _clean(_quantile(predictions, 0.975)),
        },
        "current_leader_score": current_leader_score,
        "safety_margin": safety_margin,
        "leader_plus_margin_probability": _clean(probability),
    }
