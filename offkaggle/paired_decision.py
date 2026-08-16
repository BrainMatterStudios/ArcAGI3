"""Game-level exact-score decisions for frozen control/candidate evaluations."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from random import Random
from statistics import NormalDist, mean
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ReliabilityCount:
    events: int
    opportunities: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.events, bool)
            or isinstance(self.opportunities, bool)
            or not isinstance(self.events, int)
            or not isinstance(self.opportunities, int)
            or self.events < 0
            or self.opportunities < 0
            or self.events > self.opportunities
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
class SubmittedVariant:
    variant_id: str
    local_control_metric: float
    local_candidate_metric: float
    live_control_score: float
    live_candidate_score: float
    coverage: int


def _clean(value: float) -> float:
    cleaned = round(float(value), 12)
    return 0.0 if cleaned == -0.0 else cleaned


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot take a quantile of an empty sample")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _bootstrap_interval(
    game_deltas: Sequence[float], *, seed: int, resamples: int, level: float
) -> tuple[float, float]:
    generator = Random(seed)
    size = len(game_deltas)
    draws = [
        mean(game_deltas[generator.randrange(size)] for _ in range(size))
        for _ in range(resamples)
    ]
    tail = (1.0 - level) / 2.0
    return _clean(_quantile(draws, tail)), _clean(_quantile(draws, 1.0 - tail))


def _wilson(events: int, opportunities: int, level: float = 0.95) -> tuple[float, float]:
    if opportunities == 0:
        return math.nan, math.nan
    z = NormalDist().inv_cdf((1.0 + level) / 2.0)
    proportion = events / opportunities
    denominator = 1.0 + z * z / opportunities
    center = (proportion + z * z / (2.0 * opportunities)) / denominator
    radius = z * math.sqrt(
        proportion * (1.0 - proportion) / opportunities
        + z * z / (4.0 * opportunities * opportunities)
    ) / denominator
    return 100.0 * max(0.0, center - radius), 100.0 * min(1.0, center + radius)


def _validate_pairs(pairs: Sequence[GamePair]) -> None:
    if not pairs:
        raise ValueError("at least one paired game observation is required")
    seen: set[tuple[str, int]] = set()
    for pair in pairs:
        if not pair.game_id:
            raise ValueError("game identity must be nonempty")
        key = (pair.game_id, pair.seed)
        if key in seen:
            raise ValueError("each game/seed observation must be unique")
        seen.add(key)
        numeric = (
            pair.control_score,
            pair.candidate_score,
            pair.control_levels,
            pair.candidate_levels,
        )
        if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in numeric):
            raise ValueError("scores and depths must be finite")


def _game_aggregates(pairs: Sequence[GamePair]) -> list[dict[str, float | str]]:
    grouped: dict[str, list[GamePair]] = {}
    for pair in pairs:
        grouped.setdefault(pair.game_id, []).append(pair)
    aggregates: list[dict[str, float | str]] = []
    for game_id in sorted(grouped):
        observations = grouped[game_id]
        control = mean(float(pair.control_score) for pair in observations)
        candidate = mean(float(pair.candidate_score) for pair in observations)
        depth_delta = mean(
            float(pair.candidate_levels) - float(pair.control_levels)
            for pair in observations
        )
        aggregates.append({
            "game_id": game_id,
            "control": control,
            "candidate": candidate,
            "delta": candidate - control,
            "depth_delta": depth_delta,
        })
    return aggregates


def _reliability_report(
    pairs: Sequence[GamePair], margins: Mapping[str, float]
) -> dict[str, dict[str, Any]]:
    names = sorted({
        name
        for pair in pairs
        for source in (pair.control_reliability, pair.candidate_reliability)
        for name in source
    } | set(margins))
    report: dict[str, dict[str, Any]] = {}
    for name in names:
        control_events = sum(
            pair.control_reliability.get(name, ReliabilityCount(0, 0)).events
            for pair in pairs
        )
        control_opportunities = sum(
            pair.control_reliability.get(name, ReliabilityCount(0, 0)).opportunities
            for pair in pairs
        )
        candidate_events = sum(
            pair.candidate_reliability.get(name, ReliabilityCount(0, 0)).events
            for pair in pairs
        )
        candidate_opportunities = sum(
            pair.candidate_reliability.get(name, ReliabilityCount(0, 0)).opportunities
            for pair in pairs
        )
        if control_opportunities == 0 or candidate_opportunities == 0:
            raise ValueError(f"reliability metric {name!r} has no opportunities in an arm")
        control_rate = 100.0 * control_events / control_opportunities
        candidate_rate = 100.0 * candidate_events / candidate_opportunities
        control_interval = _wilson(control_events, control_opportunities)
        candidate_interval = _wilson(candidate_events, candidate_opportunities)
        delta_interval = (
            candidate_interval[0] - control_interval[1],
            candidate_interval[1] - control_interval[0],
        )
        margin = margins.get(name)
        if margin is not None and margin < 0:
            raise ValueError("reliability noninferiority margins must be nonnegative")
        report[name] = {
            "unit": "events_per_100_opportunities",
            "control": {
                "events": control_events,
                "opportunities": control_opportunities,
                "rate": _clean(control_rate),
                "interval": [_clean(value) for value in control_interval],
            },
            "candidate": {
                "events": candidate_events,
                "opportunities": candidate_opportunities,
                "rate": _clean(candidate_rate),
                "interval": [_clean(value) for value in candidate_interval],
            },
            "delta": _clean(candidate_rate - control_rate),
            "delta_interval": [_clean(value) for value in delta_interval],
            "noninferiority_margin": margin,
            # Event rates are harms: an increase no larger than the margin is NI.
            "noninferiority_met": (
                None if margin is None else delta_interval[1] <= margin
            ),
        }
    return report


def evaluate_blocked_delta(
    pairs: Sequence[GamePair],
    *,
    tie_tolerance: float,
    minimum_effect: float,
    resampling_seed: int,
    resamples: int = 10_000,
    interval_level: float = 0.95,
    maximum_single_game_share: float = 1.0,
    panel_role: str = "official_validation",
    noninferiority_margin: float | None = None,
    reliability_noninferiority_margins: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate exact prescribed score with game clusters as inference units."""
    _validate_pairs(pairs)
    if tie_tolerance < 0 or minimum_effect < 0:
        raise ValueError("tie tolerance and minimum effect must be nonnegative")
    if isinstance(resampling_seed, bool) or not isinstance(resampling_seed, int):
        raise ValueError("resampling requires an explicit integer seed")
    if resamples < 1 or not 0.0 < interval_level < 1.0:
        raise ValueError("resampling configuration is invalid")
    if not 0.0 < maximum_single_game_share <= 1.0:
        raise ValueError("maximum_single_game_share must be in (0, 1]")
    if panel_role not in {"official_validation", "arc_interactive"}:
        raise ValueError("panel_role must be official_validation or arc_interactive")
    if panel_role == "arc_interactive" and (
        noninferiority_margin is None or noninferiority_margin < 0
    ):
        raise ValueError("ARC-Interactive requires a nonnegative noninferiority margin")

    games = _game_aggregates(pairs)
    # Canonicalize the anonymous value multiset before deterministic resampling.
    # Otherwise a finite bootstrap seed and LOO list could encode sorted game IDs.
    deltas = sorted(float(game["delta"]) for game in games)
    exact_delta = mean(deltas)
    lower, upper = _bootstrap_interval(
        deltas, seed=resampling_seed, resamples=resamples, level=interval_level
    )
    wins = sum(delta > tie_tolerance for delta in deltas)
    losses = sum(delta < -tie_tolerance for delta in deltas)
    ties = len(deltas) - wins - losses

    loo = [mean(deltas[:index] + deltas[index + 1:]) for index in range(len(deltas))]
    if len(deltas) < 2:
        loo_sign_stable = False
    elif exact_delta > tie_tolerance:
        loo_sign_stable = all(delta > tie_tolerance for delta in loo)
    elif exact_delta < -tie_tolerance:
        loo_sign_stable = all(delta < -tie_tolerance for delta in loo)
    else:
        loo_sign_stable = all(abs(delta) <= tie_tolerance for delta in loo)

    positive_contributions = [delta for delta in deltas if delta > tie_tolerance]
    if positive_contributions:
        concentration = max(positive_contributions) / sum(positive_contributions)
    else:
        concentration = 0.0

    seed_groups: dict[int, list[float]] = {}
    for pair in pairs:
        seed_groups.setdefault(pair.seed, []).append(
            float(pair.candidate_score) - float(pair.control_score)
        )
    blocked_seed_deltas = [
        {"seed": seed, "delta": _clean(mean(seed_groups[seed]))}
        for seed in sorted(seed_groups)
    ]

    reliability = _reliability_report(
        pairs, reliability_noninferiority_margins or {}
    )
    reliability_ok = all(
        item["noninferiority_met"] is not False for item in reliability.values()
    )
    effect_floor_met = exact_delta >= minimum_effect
    interval_positive = lower > tie_tolerance
    concentration_ok = concentration <= maximum_single_game_share
    if panel_role == "official_validation":
        passes = (
            effect_floor_met
            and interval_positive
            and loo_sign_stable
            and concentration_ok
            and reliability_ok
        )
        verdict = "pass" if passes else "fail"
    else:
        assert noninferiority_margin is not None
        passes = lower >= -noninferiority_margin and reliability_ok
        verdict = "pass_noninferiority" if passes else "fail_noninferiority"

    return {
        "inference_unit": "game",
        "game_count": len(games),
        "exact_score_delta": _clean(exact_delta),
        "tie_tolerance": tie_tolerance,
        "minimum_effect": minimum_effect,
        "effect_floor_met": effect_floor_met,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "blocked_seed_deltas": blocked_seed_deltas,
        "interval": {"level": interval_level, "lower": lower, "upper": upper},
        "interval_positive": interval_positive,
        "resampling": {
            "method": "game_cluster_bootstrap",
            "seed": resampling_seed,
            "resamples": resamples,
        },
        "leave_one_game_out": {
            "deltas": sorted(_clean(value) for value in loo),
            "sign_stable": loo_sign_stable,
        },
        "maximum_single_game_share": _clean(concentration),
        "maximum_single_game_share_limit": maximum_single_game_share,
        "concentration_ok": concentration_ok,
        "breadth_depth": {
            "newly_progressed_games": sum(
                float(game["control"]) <= tie_tolerance
                and float(game["candidate"]) > tie_tolerance
                for game in games
            ),
            "games_with_positive_score_delta": wins,
            "completed_levels_delta": _clean(sum(
                float(game["depth_delta"]) for game in games
            )),
        },
        "reliability": reliability,
        "panel_role": panel_role,
        "noninferiority_margin": noninferiority_margin,
        "decision": verdict,
    }


def classify_replication(
    *,
    deterministic_request_seeds: bool,
    fresh_server_restarts: bool,
    order_scheme: str,
) -> str:
    """Label request-seeded runs paired; otherwise enforce blocked replication."""
    if deterministic_request_seeds:
        return "paired"
    if not fresh_server_restarts:
        raise ValueError("blocked replication requires fresh server restarts")
    if order_scheme not in {"ABBA", "randomized"}:
        raise ValueError("blocked replication requires ABBA or randomized arm order")
    return "blocked"


def _insufficient_transfer(
    *,
    local_delta: float,
    local_ratio: float | None,
    coverage: int,
    diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": "insufficient_calibration",
        "local_control_delta": _clean(local_delta),
        "local_control_ratio": None if local_ratio is None else _clean(local_ratio),
        "coverage": coverage,
        "predicted_live_uplift": None,
        "leader_plus_margin_probability": None,
        **diagnostics,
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
    samples: int = 10_000,
    newly_progressed_games: int,
    completed_levels_delta: float,
    maximum_single_game_share: float,
    official_panel_sign: str,
    arc_interactive_sign: str,
) -> dict[str, Any]:
    """Calibrate local uplift to live uplift, or honestly decline to estimate."""
    numeric = (
        current_control_metric,
        current_candidate_metric,
        current_live_control_score,
        current_leader_score,
        safety_margin,
        completed_levels_delta,
        maximum_single_game_share,
    )
    if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in numeric):
        raise ValueError("transfer metrics must be finite")
    if safety_margin < 0 or samples < 1:
        raise ValueError("transfer sampling configuration is invalid")
    if (
        isinstance(newly_progressed_games, bool)
        or not isinstance(newly_progressed_games, int)
        or newly_progressed_games < 0
    ):
        raise ValueError("newly progressed games must be a nonnegative integer")
    if not 0.0 <= maximum_single_game_share <= 1.0:
        raise ValueError("maximum single-game share must be in [0, 1]")
    if not official_panel_sign or not arc_interactive_sign:
        raise ValueError("cross-panel signs must be nonempty")
    local_delta = current_candidate_metric - current_control_metric
    local_ratio = (
        current_candidate_metric / current_control_metric
        if current_control_metric != 0 else None
    )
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
    if len(history) < 3 or coverage != 110 or any(item.coverage != 110 for item in history):
        return _insufficient_transfer(
            local_delta=local_delta,
            local_ratio=local_ratio,
            coverage=coverage,
            diagnostics=diagnostics,
        )

    local_uplifts = [
        float(item.local_candidate_metric) - float(item.local_control_metric)
        for item in history
    ]
    live_uplifts = [
        float(item.live_candidate_score) - float(item.live_control_score)
        for item in history
    ]
    if any(not math.isfinite(value) for value in local_uplifts + live_uplifts):
        return _insufficient_transfer(
            local_delta=local_delta,
            local_ratio=local_ratio,
            coverage=coverage,
            diagnostics=diagnostics,
        )
    local_mean = mean(local_uplifts)
    denominator = sum((value - local_mean) ** 2 for value in local_uplifts)
    if denominator == 0.0:
        return _insufficient_transfer(
            local_delta=local_delta,
            local_ratio=local_ratio,
            coverage=coverage,
            diagnostics=diagnostics,
        )
    live_mean = mean(live_uplifts)
    slope = sum(
        (local - local_mean) * (live - live_mean)
        for local, live in zip(local_uplifts, live_uplifts, strict=True)
    ) / denominator
    intercept = live_mean - slope * local_mean
    fitted = [intercept + slope * value for value in local_uplifts]
    residuals = [actual - predicted for actual, predicted in zip(
        live_uplifts, fitted, strict=True
    )]
    predicted_center = intercept + slope * local_delta
    generator = Random(resampling_seed)
    predicted = [
        predicted_center + residuals[generator.randrange(len(residuals))]
        for _ in range(samples)
    ]
    lower = _quantile(predicted, 0.025)
    upper = _quantile(predicted, 0.975)
    median = _quantile(predicted, 0.5)
    threshold = current_leader_score + safety_margin
    probability = sum(
        current_live_control_score + uplift >= threshold for uplift in predicted
    ) / len(predicted)
    return {
        "status": "calibrated",
        "local_control_delta": _clean(local_delta),
        "local_control_ratio": None if local_ratio is None else _clean(local_ratio),
        "coverage": coverage,
        "historical_variant_count": len(history),
        **diagnostics,
        "calibration": {
            "model": "ordinary_least_squares_residual_resampling",
            "slope": _clean(slope),
            "intercept": _clean(intercept),
            "seed": resampling_seed,
            "samples": samples,
        },
        "predicted_live_uplift": {
            "median": _clean(median),
            "lower": _clean(lower),
            "upper": _clean(upper),
        },
        "current_leader_score": current_leader_score,
        "safety_margin": safety_margin,
        "leader_plus_margin_probability": _clean(probability),
    }
