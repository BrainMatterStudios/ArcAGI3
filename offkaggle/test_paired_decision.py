from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import sys

import pytest


def _load(name: str):
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location("qwen38_test_" + name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


decision = _load("paired_decision")
panels = _load("evaluation_panels")
DecisionSpec = decision.DecisionSpec
GamePair = decision.GamePair
ReliabilityCount = decision.ReliabilityCount
SubmittedVariant = decision.SubmittedVariant
attest_run_record = decision.attest_run_record
evaluate_blocked_delta = decision.evaluate_blocked_delta
leaderboard_transfer_report = decision.leaderboard_transfer_report
verify_replication = decision.verify_replication


ACCESS_CAPABILITY = b"literal-access-capability"
SIGNING_KEY = b"literal-access-signing-key-32-byte"
PROVENANCE_KEY = b"literal-run-provenance-key-32-bytes"


def _spec(**changes) -> DecisionSpec:
    values = {
        "tie_tolerance": 0.1,
        "loo_threshold": 0.0,
        "minimum_effect": 0.3,
        "resampling_seed": 9001,
        "resamples": 500,
        "interval_level": 0.95,
        "maximum_single_game_share": 0.9,
        "official_noninferiority_margin": 0.0,
        "arc_noninferiority_margin": 0.5,
        "reliability_noninferiority_margins": (("malformed", 15.0),),
        "candidate_budget": 4,
        "familywise_alpha": 0.05,
        "alpha_spending_policy": "holm",
        "replication_requirement": "paired",
        "allowed_block_orders": ("ABBA", "randomized"),
    }
    values.update(changes)
    return DecisionSpec(**values)


def _pair(
    game: str,
    seed: int,
    control: float,
    candidate: float,
    *,
    control_levels: float = 0.0,
    candidate_levels: float = 0.0,
    control_events: int = 0,
    candidate_events: int = 0,
) -> GamePair:
    return GamePair(
        game,
        seed,
        control,
        candidate,
        control_levels=control_levels,
        candidate_levels=candidate_levels,
        control_reliability={"malformed": ReliabilityCount(control_events, 100)},
        candidate_reliability={"malformed": ReliabilityCount(candidate_events, 100)},
    )


def _verified_paired(pairs: tuple[GamePair, ...]):
    records = []
    for index, pair in enumerate(pairs):
        for position, arm in enumerate(("control", "candidate")):
            records.append(attest_run_record(
                run_id=f"run-{index}-{arm}",
                game_token=pair.game_id,
                seed=pair.seed,
                arm=arm,
                endpoint_id=f"endpoint-{arm}",
                restart_id=f"restart-{index}-{arm}",
                schedule_id=f"schedule-{index}",
                order_position=position,
                order_scheme="matched",
                requested_seed=pair.seed,
                server_seed_echo=pair.seed,
                request_payload_sha256=hashlib.sha256(
                    f"{pair.game_id}-{pair.seed}-{arm}".encode()
                ).hexdigest(),
                randomization_receipt=None,
                provenance_key=PROVENANCE_KEY,
            ))
    return verify_replication(
        tuple(records), provenance_key=PROVENANCE_KEY, required_mode="paired"
    )


def _authorization(tmp_path: Path, spec: DecisionSpec):
    backend = panels.AnchoredLedgerBackend(
        tmp_path / "decision-ledger.json",
        anchor=panels.MemoryRootAnchor(),
        signing_key=SIGNING_KEY,
        capability_token=ACCESS_CAPABILITY,
        allow_unblinding=False,
    )
    receipt = backend.commit_spec(
        panel_id="opaque-literal-panel",
        spec_sha256=spec.sha256,
        expected_root=backend.current_root(),
        capability=ACCESS_CAPABILITY,
    )
    return backend, receipt


def _evaluate(tmp_path: Path, pairs: tuple[GamePair, ...], spec: DecisionSpec, **kwargs):
    backend, receipt = _authorization(tmp_path, spec)
    return evaluate_blocked_delta(
        pairs,
        decision_spec=spec,
        authorization=receipt,
        authorization_backend=backend,
        access_capability=ACCESS_CAPABILITY,
        replication_design=_verified_paired(pairs),
        provenance_key=PROVENANCE_KEY,
        panel_role=kwargs.pop("panel_role", "official_validation"),
        **kwargs,
    )


def test_decision_spec_is_frozen_complete_and_committed_once(tmp_path: Path) -> None:
    spec = _spec()
    with pytest.raises(Exception):
        spec.minimum_effect = 0.0
    backend, receipt = _authorization(tmp_path, spec)
    with pytest.raises(panels.AccessDenied, match="already committed"):
        backend.commit_spec(
            panel_id=receipt.panel_id,
            spec_sha256=spec.sha256,
            expected_root=receipt.new_root,
            capability=ACCESS_CAPABILITY,
        )


def test_missing_reliability_gate_and_threshold_regating_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mandatory reliability"):
        _spec(reliability_noninferiority_margins=())
    frozen = _spec()
    altered = _spec(minimum_effect=0.0)
    backend, receipt = _authorization(tmp_path, frozen)
    pairs = (_pair("literal-a", 1, 0.0, 1.0), _pair("literal-b", 1, 0.0, 1.0))

    with pytest.raises(panels.AccessDenied, match="frozen spec"):
        evaluate_blocked_delta(
            pairs,
            decision_spec=altered,
            authorization=receipt,
            authorization_backend=backend,
            access_capability=ACCESS_CAPABILITY,
            replication_design=_verified_paired(pairs),
            provenance_key=PROVENANCE_KEY,
            panel_role="official_validation",
        )

    missing = tuple(GamePair(pair.game_id, pair.seed, pair.control_score, pair.candidate_score)
                    for pair in pairs)
    altered_backend, altered_receipt = _authorization(tmp_path / "missing", altered)
    with pytest.raises(ValueError, match="mandatory reliability"):
        evaluate_blocked_delta(
            missing,
            decision_spec=altered,
            authorization=altered_receipt,
            authorization_backend=altered_backend,
            access_capability=ACCESS_CAPABILITY,
            replication_design=_verified_paired(missing),
            provenance_key=PROVENANCE_KEY,
            panel_role="official_validation",
        )


def test_exact_score_game_unit_ties_and_noninvertible_loo(tmp_path: Path) -> None:
    pairs = (
        _pair("literal-a", 101, 10.0, 12.0),
        _pair("literal-b", 101, 5.0, 4.0),
        _pair("literal-c", 101, 1.0, 1.05),
    )
    report = _evaluate(tmp_path, pairs, _spec())

    assert report["inference_unit"] == "game"
    assert report["exact_score_delta"] == pytest.approx(0.35)
    assert (report["wins"], report["losses"], report["ties"]) == (1, 1, 1)
    assert report["blocked_seed_deltas"] == [{"seed": 101, "delta": 0.35}]
    assert report["leave_one_game_out"] == {
        "evaluated_games": 3,
        "threshold": 0.0,
        "sign_stable": False,
    }
    visible = json.dumps(report, sort_keys=True)
    assert "literal-a" not in visible
    assert "-0.475" not in visible
    assert "1.025" not in visible
    assert not any(
        isinstance(value, list) and len(value) == len(pairs)
        for value in report["leave_one_game_out"].values()
    )


def test_tolerance_only_classifies_games_ci_and_loo_use_frozen_zero_threshold(
    tmp_path: Path,
) -> None:
    pairs = tuple(_pair(f"literal-{i}", 7, 0.0, 0.05) for i in range(4))
    report = _evaluate(
        tmp_path,
        pairs,
        _spec(tie_tolerance=0.1, loo_threshold=0.0, minimum_effect=0.01),
    )
    assert report["ties"] == 4
    assert report["interval"]["lower"] == pytest.approx(0.05)
    assert report["interval_positive"] is True
    assert report["leave_one_game_out"]["sign_stable"] is True


def test_concentration_interval_breadth_depth_and_normalized_reliability(tmp_path: Path) -> None:
    pairs = (
        _pair("literal-a", 2, 0.0, 9.0, candidate_levels=2, control_events=4,
              candidate_events=1),
        _pair("literal-b", 2, 3.0, 4.0, control_levels=1, candidate_levels=2),
        _pair("literal-c", 2, 2.0, 2.0),
    )
    report = _evaluate(
        tmp_path,
        pairs,
        _spec(maximum_single_game_share=0.8, minimum_effect=0.0),
    )
    assert report["maximum_single_game_share"] == 0.9
    assert report["concentration_ok"] is False
    assert report["breadth_depth"] == {
        "newly_progressed_games": 1,
        "games_with_positive_score_delta": 2,
        "completed_levels_delta": 3.0,
    }
    malformed = report["reliability"]["malformed"]
    assert malformed["unit"] == "events_per_100_opportunities"
    assert malformed["control"]["rate"] == pytest.approx(4 / 3)
    assert malformed["candidate"]["rate"] == pytest.approx(1 / 3)
    assert len(malformed["delta_interval"]) == 2


def test_arc_interactive_uses_frozen_noninferiority_not_positive_veto(tmp_path: Path) -> None:
    pairs = tuple(_pair(f"literal-{i}", 3, 4.0, 3.8) for i in range(4))
    spec = _spec(minimum_effect=0.1, arc_noninferiority_margin=0.5)
    official = _evaluate(tmp_path / "official", pairs, spec)
    robustness = _evaluate(
        tmp_path / "arc", pairs, spec, panel_role="arc_interactive"
    )
    assert official["decision"] == "fail"
    assert official["panel_noninferiority"] == {"margin": 0.0, "met": False}
    assert robustness["interval_positive"] is False
    assert robustness["panel_noninferiority"] == {"margin": 0.5, "met": True}
    assert robustness["decision"] == "pass_noninferiority"


def test_paired_replication_requires_attested_seed_provenance_and_matched_schedule() -> None:
    pair = _pair("literal-a", 17, 0.0, 1.0)
    good = _verified_paired((pair,))
    assert good.mode == "paired"
    forged = attest_run_record(
        run_id="forged", game_token="literal-a", seed=17, arm="control",
        endpoint_id="endpoint", restart_id="restart", schedule_id="schedule",
        order_position=0, order_scheme="matched", requested_seed=17,
        server_seed_echo=18, request_payload_sha256="a" * 64,
        randomization_receipt=None, provenance_key=PROVENANCE_KEY,
    )
    with pytest.raises(ValueError, match="seed provenance"):
        verify_replication((forged,), provenance_key=PROVENANCE_KEY, required_mode="paired")
    with pytest.raises(ValueError, match="attestation"):
        verify_replication(
            (replace(forged, server_seed_echo=17),),
            provenance_key=PROVENANCE_KEY,
            required_mode="paired",
        )


def test_blocked_replication_requires_distinct_restarts_endpoints_and_realized_order() -> None:
    def blocked_record(index: int, arm: str, endpoint: str, restart: str, scheme: str = "ABBA"):
        return attest_run_record(
            run_id=f"run-{index}", game_token=f"block-{index}", seed=index, arm=arm,
            endpoint_id=endpoint, restart_id=restart, schedule_id="block-schedule",
            order_position=index, order_scheme=scheme, requested_seed=None,
            server_seed_echo=None, request_payload_sha256=hashlib.sha256(str(index).encode()).hexdigest(),
            randomization_receipt="literal-randomization-receipt",
            provenance_key=PROVENANCE_KEY,
        )

    records = tuple(
        blocked_record(i, arm, f"endpoint-{i}", f"restart-{i}")
        for i, arm in enumerate(("control", "candidate", "candidate", "control"))
    )
    assert verify_replication(
        records, provenance_key=PROVENANCE_KEY, required_mode="blocked"
    ).mode == "blocked"
    confounded = tuple(
        blocked_record(i, arm, "same-endpoint", f"restart-{i}")
        for i, arm in enumerate(("control", "candidate", "candidate", "control"))
    )
    with pytest.raises(ValueError, match="distinct restart and endpoint"):
        verify_replication(confounded, provenance_key=PROVENANCE_KEY, required_mode="blocked")
    wrong_order = tuple(
        blocked_record(i, arm, f"endpoint-x-{i}", f"restart-x-{i}")
        for i, arm in enumerate(("control", "candidate", "control", "candidate"))
    )
    with pytest.raises(ValueError, match="realized ABBA"):
        verify_replication(wrong_order, provenance_key=PROVENANCE_KEY, required_mode="blocked")


def test_evaluation_refuses_replication_metadata_for_other_observations(tmp_path: Path) -> None:
    evaluated = (_pair("literal-a", 1, 0.0, 1.0),)
    other = (_pair("literal-b", 1, 0.0, 1.0),)
    spec = _spec()
    backend, receipt = _authorization(tmp_path, spec)
    with pytest.raises(ValueError, match="observation schedule"):
        evaluate_blocked_delta(
            evaluated,
            decision_spec=spec,
            authorization=receipt,
            authorization_backend=backend,
            access_capability=ACCESS_CAPABILITY,
            replication_design=_verified_paired(other),
            provenance_key=PROVENANCE_KEY,
            panel_role="official_validation",
        )


def _variant(index: int, x: float, y: float, *, variant_id: str | None = None):
    return SubmittedVariant(
        variant_id or f"literal-{index}", 10.0, 10.0 + x, 7.0, 7.0 + y, 110
    )


def _transfer(history, **changes):
    kwargs = dict(
        current_control_metric=10.0,
        current_candidate_metric=14.0,
        current_live_control_score=7.0,
        coverage=110,
        current_leader_score=8.0,
        safety_margin=0.5,
        resampling_seed=77,
        samples=1000,
        newly_progressed_games=2,
        completed_levels_delta=3.0,
        maximum_single_game_share=0.4,
        official_panel_sign="positive",
        arc_interactive_sign="noninferior",
    )
    kwargs.update(changes)
    return leaderboard_transfer_report(tuple(history), **kwargs)


def test_calibration_requires_eight_unique_noncollinear_variants() -> None:
    three = tuple(_variant(i, float(i), 0.5 * i) for i in range(1, 4))
    collinear = tuple(_variant(i, float(i), 0.5 * i) for i in range(1, 9))
    duplicates = tuple(
        _variant(i, float(i), 0.5 * i + (0.1 if i % 2 else -0.1), variant_id="same")
        for i in range(1, 9)
    )
    for history in (three, collinear, duplicates):
        report = _transfer(history)
        assert report["status"] == "insufficient_calibration"
        assert report["predicted_live_uplift"] is None
        assert report["leader_plus_margin_probability"] is None


def test_calibration_rejects_poor_leave_one_variant_out_transfer() -> None:
    history = tuple(
        _variant(i, float(i), y)
        for i, y in enumerate((3.0, -2.0, 2.0, -3.0, 4.0, -4.0, 3.5, -3.5), 1)
    )
    report = _transfer(history)
    assert report["status"] == "insufficient_calibration"
    assert report["calibration_quality"]["loo_adequate"] is False
    assert report["leader_plus_margin_probability"] is None


def test_calibration_reports_parameter_and_predictive_uncertainty_without_extremes() -> None:
    live = (0.4, 1.2, 1.3, 2.2, 2.4, 3.1, 3.4, 4.3)
    history = tuple(_variant(i, float(i), y) for i, y in enumerate(live, 1))
    report = _transfer(history)
    assert report["status"] == "calibrated"
    assert report["calibration_quality"]["loo_adequate"] is True
    slope_interval = report["parameter_uncertainty"]["slope_interval"]
    assert slope_interval[0] < slope_interval[1]
    uplift = report["predicted_live_uplift"]
    assert uplift["lower"] < uplift["upper"]
    assert 0.0 < report["leader_plus_margin_probability"] < 1.0
