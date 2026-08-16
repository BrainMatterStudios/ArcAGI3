from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


def _load_module():
    path = Path(__file__).with_name("paired_decision.py")
    assert path.is_file(), f"missing paired decision module: {path}"
    spec = importlib.util.spec_from_file_location("qwen38_test_paired_decision", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


decision = _load_module()
GamePair = decision.GamePair
ReliabilityCount = decision.ReliabilityCount
SubmittedVariant = decision.SubmittedVariant
classify_replication = decision.classify_replication
evaluate_blocked_delta = decision.evaluate_blocked_delta
leaderboard_transfer_report = decision.leaderboard_transfer_report


def test_exact_score_uses_games_for_wins_losses_ties_and_leave_one_out() -> None:
    pairs = (
        GamePair("literal-a", 101, 10.0, 12.0),
        GamePair("literal-b", 101, 5.0, 4.0),
        GamePair("literal-c", 101, 1.0, 1.05),
    )

    report = evaluate_blocked_delta(
        pairs,
        tie_tolerance=0.1,
        minimum_effect=0.3,
        resampling_seed=9001,
        resamples=500,
    )

    assert report["inference_unit"] == "game"
    assert report["exact_score_delta"] == pytest.approx(0.35)
    assert report["wins"] == 1
    assert report["losses"] == 1
    assert report["ties"] == 1
    assert report["minimum_effect"] == 0.3
    assert report["effect_floor_met"] is True
    assert report["blocked_seed_deltas"] == [{"seed": 101, "delta": 0.35}]
    assert report["leave_one_game_out"]["deltas"] == pytest.approx(
        [-0.475, 0.5, 1.025]
    )
    assert report["leave_one_game_out"]["sign_stable"] is False


def test_interval_seed_is_deterministic_and_positive_constant_fixture_is_exact() -> None:
    pairs = tuple(GamePair(f"literal-{index}", 7, 0.0, 2.0) for index in range(4))

    first = evaluate_blocked_delta(
        pairs,
        tie_tolerance=0.0,
        minimum_effect=1.5,
        resampling_seed=444,
        resamples=200,
    )
    second = evaluate_blocked_delta(
        pairs,
        tie_tolerance=0.0,
        minimum_effect=1.5,
        resampling_seed=444,
        resamples=200,
    )

    assert first["interval"] == {"level": 0.95, "lower": 2.0, "upper": 2.0}
    assert first["interval_positive"] is True
    assert first["resampling"] == {
        "method": "game_cluster_bootstrap",
        "seed": 444,
        "resamples": 200,
    }
    assert first == second
    with pytest.raises(ValueError, match="explicit integer"):
        evaluate_blocked_delta(
            pairs,
            tie_tolerance=0.0,
            minimum_effect=1.5,
            resampling_seed=None,
            resamples=200,
        )


def test_aggregate_report_is_invariant_to_game_identity_ordering() -> None:
    first = (
        GamePair("literal-alpha", 11, 0.0, 4.0),
        GamePair("literal-beta", 11, 0.0, -1.0),
        GamePair("literal-gamma", 11, 0.0, 2.0),
    )
    relabeled = (
        GamePair("literal-alpha", 11, 0.0, -1.0),
        GamePair("literal-beta", 11, 0.0, 2.0),
        GamePair("literal-gamma", 11, 0.0, 4.0),
    )

    first_report = evaluate_blocked_delta(
        first,
        tie_tolerance=0.0,
        minimum_effect=0.0,
        resampling_seed=42,
        resamples=101,
    )
    relabeled_report = evaluate_blocked_delta(
        relabeled,
        tie_tolerance=0.0,
        minimum_effect=0.0,
        resampling_seed=42,
        resamples=101,
    )

    assert first_report == relabeled_report


def test_concentration_and_leave_one_out_reversal_are_reported() -> None:
    concentrated = tuple(
        GamePair(f"literal-{index}", 5, 0.0, delta)
        for index, delta in enumerate((9.0, 1.0, 0.0, 0.0))
    )
    reversing = tuple(
        GamePair(f"reverse-{index}", 5, 0.0, delta)
        for index, delta in enumerate((5.0, -1.0, -1.0))
    )

    concentrated_report = evaluate_blocked_delta(
        concentrated,
        tie_tolerance=0.0,
        minimum_effect=0.0,
        resampling_seed=4,
        resamples=100,
        maximum_single_game_share=0.8,
    )
    reversing_report = evaluate_blocked_delta(
        reversing,
        tie_tolerance=0.0,
        minimum_effect=0.0,
        resampling_seed=4,
        resamples=100,
    )

    assert concentrated_report["maximum_single_game_share"] == pytest.approx(0.9)
    assert concentrated_report["concentration_ok"] is False
    assert reversing_report["exact_score_delta"] == 1.0
    assert reversing_report["leave_one_game_out"]["deltas"] == [-1.0, 2.0, 2.0]
    assert reversing_report["leave_one_game_out"]["sign_stable"] is False


def test_breadth_depth_and_reliability_are_normalized_per_100_opportunities() -> None:
    pairs = (
        GamePair(
            "literal-a", 2, 0.0, 2.0,
            control_levels=0.0,
            candidate_levels=2.0,
            control_reliability={"malformed": ReliabilityCount(4, 20)},
            candidate_reliability={"malformed": ReliabilityCount(1, 10)},
        ),
        GamePair(
            "literal-b", 2, 3.0, 3.0,
            control_levels=1.0,
            candidate_levels=2.0,
            control_reliability={"malformed": ReliabilityCount(0, 80)},
            candidate_reliability={"malformed": ReliabilityCount(0, 90)},
        ),
    )

    report = evaluate_blocked_delta(
        pairs,
        tie_tolerance=0.0,
        minimum_effect=0.0,
        resampling_seed=8,
        resamples=100,
        reliability_noninferiority_margins={"malformed": 15.0},
    )

    assert report["breadth_depth"] == {
        "newly_progressed_games": 1,
        "games_with_positive_score_delta": 1,
        "completed_levels_delta": 3.0,
    }
    malformed = report["reliability"]["malformed"]
    assert malformed["unit"] == "events_per_100_opportunities"
    assert malformed["control"]["events"] == 4
    assert malformed["control"]["opportunities"] == 100
    assert malformed["control"]["rate"] == 4.0
    assert malformed["candidate"]["events"] == 1
    assert malformed["candidate"]["opportunities"] == 100
    assert malformed["candidate"]["rate"] == 1.0
    assert malformed["delta"] == -3.0
    assert len(malformed["delta_interval"]) == 2
    assert malformed["noninferiority_margin"] == 15.0


def test_arc_interactive_is_noninferiority_not_a_positive_effect_veto() -> None:
    pairs = tuple(GamePair(f"literal-{index}", 3, 4.0, 3.8) for index in range(4))

    official = evaluate_blocked_delta(
        pairs,
        tie_tolerance=0.0,
        minimum_effect=0.1,
        resampling_seed=10,
        resamples=100,
        panel_role="official_validation",
    )
    robustness = evaluate_blocked_delta(
        pairs,
        tie_tolerance=0.0,
        minimum_effect=0.1,
        resampling_seed=10,
        resamples=100,
        panel_role="arc_interactive",
        noninferiority_margin=0.5,
    )

    assert official["decision"] == "fail"
    assert robustness["interval"]["lower"] == pytest.approx(-0.2)
    assert robustness["interval_positive"] is False
    assert robustness["decision"] == "pass_noninferiority"


def test_replication_is_paired_only_with_deterministic_request_seeds() -> None:
    assert classify_replication(
        deterministic_request_seeds=True,
        fresh_server_restarts=False,
        order_scheme="fixed",
    ) == "paired"
    assert classify_replication(
        deterministic_request_seeds=False,
        fresh_server_restarts=True,
        order_scheme="ABBA",
    ) == "blocked"
    assert classify_replication(
        deterministic_request_seeds=False,
        fresh_server_restarts=True,
        order_scheme="randomized",
    ) == "blocked"
    with pytest.raises(ValueError, match="fresh server restarts"):
        classify_replication(
            deterministic_request_seeds=False,
            fresh_server_restarts=False,
            order_scheme="ABBA",
        )
    with pytest.raises(ValueError, match="ABBA or randomized"):
        classify_replication(
            deterministic_request_seeds=False,
            fresh_server_restarts=True,
            order_scheme="fixed",
        )


def test_leaderboard_transfer_refuses_to_invent_probability_without_calibration() -> None:
    history = (
        SubmittedVariant("literal-1", 10.0, 11.0, 7.0, 7.5, 110),
        SubmittedVariant("literal-2", 10.0, 12.0, 7.0, 8.0, 110),
    )

    report = leaderboard_transfer_report(
        history,
        current_control_metric=10.0,
        current_candidate_metric=14.0,
        current_live_control_score=7.0,
        coverage=110,
        current_leader_score=8.0,
        safety_margin=0.5,
        resampling_seed=77,
        newly_progressed_games=1,
        completed_levels_delta=2.0,
        maximum_single_game_share=0.6,
        official_panel_sign="positive",
        arc_interactive_sign="noninferior",
    )

    assert report["status"] == "insufficient_calibration"
    assert report["leader_plus_margin_probability"] is None
    assert report["predicted_live_uplift"] is None


def test_leaderboard_transfer_calibrates_from_submitted_variants() -> None:
    history = tuple(
        SubmittedVariant(
            f"literal-{index}", 10.0, 10.0 + local_delta,
            7.0, 7.0 + 0.5 * local_delta, 110,
        )
        for index, local_delta in enumerate((1.0, 2.0, 3.0))
    )

    report = leaderboard_transfer_report(
        history,
        current_control_metric=10.0,
        current_candidate_metric=14.0,
        current_live_control_score=7.0,
        coverage=110,
        current_leader_score=8.0,
        safety_margin=0.5,
        resampling_seed=77,
        samples=200,
        newly_progressed_games=2,
        completed_levels_delta=3.0,
        maximum_single_game_share=0.4,
        official_panel_sign="positive",
        arc_interactive_sign="noninferior",
    )

    assert report["status"] == "calibrated"
    assert report["local_control_delta"] == 4.0
    assert report["local_control_ratio"] == 1.4
    assert report["coverage"] == 110
    assert report["breadth_depth"] == {
        "newly_progressed_games": 2,
        "completed_levels_delta": 3.0,
    }
    assert report["maximum_single_game_share"] == 0.4
    assert report["cross_panel_signs"] == {
        "official_validation": "positive",
        "arc_interactive": "noninferior",
    }
    assert report["predicted_live_uplift"] == {
        "median": 2.0,
        "lower": 2.0,
        "upper": 2.0,
    }
    assert report["leader_plus_margin_probability"] == 1.0
