from __future__ import annotations

import hashlib
import importlib.util
import inspect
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
evaluate_blocked_delta = decision.evaluate_blocked_delta
leaderboard_transfer_report = decision.leaderboard_transfer_report


ACCESS_CAPABILITY = b"literal-access-capability"
SIGNING_KEY = b"literal-access-signing-key-32-byte"
PROVENANCE_KEY = b"literal-run-provenance-key-32-bytes"
OBSERVATION_KEY = b"literal-observation-signing-key-32"
REPLICATION_CAPABILITY = b"literal-replication-capability"


def _spec(**changes) -> DecisionSpec:
    values = {
        "tie_tolerance": 0.1,
        "loo_threshold": 0.0,
        "minimum_effect": 0.3,
        "resampling_seed": 9001,
        "resamples": 4000,
        "interval_level": 0.99,
        "maximum_single_game_share": 0.9,
        "official_noninferiority_margin": 0.0,
        "arc_noninferiority_margin": 0.5,
        "reliability_noninferiority_margins": (("malformed", 15.0),),
        "candidate_budget": 4,
        "familywise_alpha": 0.05,
        "alpha_spending_policy": "bonferroni",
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


def _pair_payload(pair: GamePair) -> dict:
    return {
        "game_id": pair.game_id,
        "seed": pair.seed,
        "control_score": pair.control_score,
        "candidate_score": pair.candidate_score,
        "control_levels": pair.control_levels,
        "candidate_levels": pair.candidate_levels,
        "control_reliability": {
            name: {"events": value.events, "opportunities": value.opportunities}
            for name, value in pair.control_reliability.items()
        },
        "candidate_reliability": {
            name: {"events": value.events, "opportunities": value.opportunities}
            for name, value in pair.candidate_reliability.items()
        },
    }


def _paired_records(pairs: tuple[GamePair, ...], authority):
    records = []
    for index, pair in enumerate(pairs):
        for position, arm in enumerate(("control", "candidate")):
            records.append(authority.attest_run(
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
                capability=REPLICATION_CAPABILITY,
            ))
    return tuple(records)


def _authorization(tmp_path: Path, spec: DecisionSpec):
    backend = panels.AnchoredLedgerBackend(
        tmp_path / "decision-ledger.json",
        anchor=panels.SimulatedExternalRootAnchor(),
        signing_key=SIGNING_KEY,
        capability_token=ACCESS_CAPABILITY,
        allow_unblinding=False,
    )
    receipt = backend.commit_spec(
        panel_id="opaque-literal-panel",
        spec_sha256=spec.sha256,
        candidate_budget=spec.candidate_budget,
        familywise_alpha=spec.familywise_alpha,
        alpha_spending_policy=spec.alpha_spending_policy,
        expected_root=backend.current_root(),
        capability=ACCESS_CAPABILITY,
    )
    return backend, receipt


def _workflow(
    tmp_path: Path, pairs: tuple[GamePair, ...], spec: DecisionSpec, **changes
):
    panel_id = changes.pop("panel_id", "opaque-literal-panel")
    panel_role = changes.pop("panel_role", "official_validation")
    candidate_id = changes.pop("candidate_id", "candidate-a")
    control_id = changes.pop("control_id", "control-a")
    backend, committed = _authorization(tmp_path, spec)
    observation_authority = panels.ObservationAuthority(
        signing_key=OBSERVATION_KEY, capability_token=ACCESS_CAPABILITY
    )
    observation = observation_authority.seal_results(
        panel_id=panel_id,
        panel_role=panel_role,
        candidate_id=candidate_id,
        control_id=control_id,
        observation_payload=tuple(_pair_payload(pair) for pair in pairs),
        capability=ACCESS_CAPABILITY,
    )
    permit = backend.authorize_evaluation(
        panel_id=panel_id,
        panel_role=panel_role,
        candidate_id=candidate_id,
        control_id=control_id,
        attempt=1,
        requested_alpha=0.01,
        observation_reference=observation.opaque_reference,
        spec_sha256=spec.sha256,
        expected_root=committed.new_root,
        capability=ACCESS_CAPABILITY,
    )
    replication_authority = decision.ReplicationAuthority(
        signing_key=PROVENANCE_KEY,
        capability_token=REPLICATION_CAPABILITY,
    )
    records = _paired_records(pairs, replication_authority)
    replication = replication_authority.issue_receipt(
        records,
        panel_id=panel_id,
        panel_role=panel_role,
        candidate_id=candidate_id,
        control_id=control_id,
        observation_reference=observation.opaque_reference,
        required_mode=spec.replication_requirement,
        allowed_block_orders=spec.allowed_block_orders,
        capability=REPLICATION_CAPABILITY,
    )
    protected_authority = decision.ProtectedDecisionAuthority(
        ledger_backend=backend,
        observation_authority=observation_authority,
        replication_authority=replication_authority,
        ledger_capability=ACCESS_CAPABILITY,
    )
    protected_service = protected_authority.evaluator_service()
    return {
        "backend": backend,
        "permit": permit,
        "observation": observation,
        "replication": replication,
        "protected_service": protected_service,
        "panel_id": panel_id,
        "panel_role": panel_role,
        "candidate_id": candidate_id,
        "control_id": control_id,
    }


def _run(workflow, spec: DecisionSpec, **changes):
    values = dict(
        decision_spec=spec,
        evaluation_permit=workflow["permit"],
        protected_evaluation_service=workflow["protected_service"],
        observation_receipt=workflow["observation"],
        replication_receipt=workflow["replication"],
        panel_id=workflow["panel_id"],
        panel_role=workflow["panel_role"],
        candidate_id=workflow["candidate_id"],
        control_id=workflow["control_id"],
    )
    values.update(changes)
    return evaluate_blocked_delta(**values)


def _evaluate(tmp_path: Path, pairs: tuple[GamePair, ...], spec: DecisionSpec, **kwargs):
    workflow = _workflow(tmp_path, pairs, spec, **kwargs)
    return _run(workflow, spec)


def test_decision_spec_is_frozen_complete_and_committed_once(tmp_path: Path) -> None:
    spec = _spec()
    with pytest.raises(ValueError, match="alpha policy"):
        _spec(alpha_spending_policy="fixed_sequence")
    with pytest.raises(ValueError, match="resolution"):
        _spec(resamples=1999)
    with pytest.raises(ValueError, match="resolution"):
        _spec(resamples=2000, interval_level=0.999)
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
    pairs = (_pair("literal-a", 1, 0.0, 1.0), _pair("literal-b", 1, 0.0, 1.0))
    workflow = _workflow(tmp_path, pairs, frozen)
    with pytest.raises(panels.AccessDenied, match="binding"):
        _run(workflow, altered)

    missing = tuple(GamePair(pair.game_id, pair.seed, pair.control_score, pair.candidate_score)
                    for pair in pairs)
    missing_workflow = _workflow(tmp_path / "missing", missing, altered)
    with pytest.raises(ValueError, match="mandatory reliability"):
        _run(missing_workflow, altered)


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
    assert "blocked_seed_deltas" not in report
    assert report["seed_robustness"] == {
        "distinct_seed_count": 1,
        "aggregate_sign_consistent": True,
    }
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


def test_evaluator_inputs_expose_only_consume_open_and_verify_services(tmp_path: Path) -> None:
    pairs = (_pair("literal-a", 1, 0.0, 1.0), _pair("literal-b", 1, 0.0, 1.0))
    workflow = _workflow(tmp_path, pairs, _spec())
    assert set(inspect.signature(evaluate_blocked_delta).parameters).isdisjoint(
        {"pairs", "authorization_backend", "access_capability", "provenance_key"}
    )
    expected = {"protected_service": {"evaluate"}}
    for name, public in expected.items():
        surface = {item for item in dir(workflow[name]) if not item.startswith("_")}
        assert surface == public
        assert surface.isdisjoint(
            {"issue", "authorize_evaluation", "backend", "capability", "key"}
        )


def test_evaluation_is_one_use_and_bound_to_actual_sealed_scores(tmp_path: Path) -> None:
    pairs = (_pair("literal-a", 1, 0.0, 1.0), _pair("literal-b", 1, 0.0, 1.0))
    workflow = _workflow(tmp_path, pairs, _spec())
    assert _run(workflow, _spec())["exact_score_delta"] == 1.0
    with pytest.raises(panels.AccessDenied, match="used|stale"):
        _run(workflow, _spec())

    substituted = _workflow(
        tmp_path / "substituted",
        tuple(replace(pair, candidate_score=99.0) for pair in pairs),
        _spec(),
    )
    with pytest.raises(panels.AccessDenied, match="binding"):
        _run(workflow, _spec(), observation_receipt=substituted["observation"])


def test_authorized_alpha_controls_intervals_and_rejection_burns_attempt(tmp_path: Path) -> None:
    pairs = (_pair("literal-a", 1, 0.0, 1.0), _pair("literal-b", 1, 0.0, 1.0))
    mismatched = _spec(interval_level=0.95)
    workflow = _workflow(tmp_path, pairs, mismatched)
    with pytest.raises(ValueError, match="authorized alpha"):
        _run(workflow, mismatched)
    with pytest.raises(panels.AccessDenied, match="used|stale"):
        _run(workflow, mismatched)


def test_opener_failure_still_consumes_evaluation_permit(tmp_path: Path) -> None:
    pairs = (_pair("literal-a", 1, 0.0, 1.0), _pair("literal-b", 1, 0.0, 1.0))
    workflow = _workflow(tmp_path, pairs, _spec())

    corrupted = replace(workflow["observation"], authorization_tag="0" * 64)
    with pytest.raises(panels.AccessDenied, match="observation authorization"):
        _run(
            workflow,
            _spec(),
            observation_receipt=corrupted,
        )
    with pytest.raises(panels.AccessDenied, match="used|stale"):
        _run(workflow, _spec())


def test_scores_cannot_be_opened_outside_the_one_use_transaction(tmp_path: Path) -> None:
    pairs = (
        _pair("literal-secret-a", 424242, 10.0, 123.456),
        _pair("literal-secret-b", 424243, 20.0, 234.567),
    )
    workflow = _workflow(tmp_path, pairs, _spec())
    service = workflow["protected_service"]
    assert not hasattr(service, "open")
    report = _run(workflow, _spec())
    visible = json.dumps(report, sort_keys=True)
    assert "literal-secret" not in visible
    assert "424242" not in visible and "424243" not in visible
    assert "123.456" not in visible and "234.567" not in visible
    assert '"seed":' not in visible
    assert "blocked_seed_deltas" not in report
    with pytest.raises(panels.AccessDenied, match="used|stale"):
        _run(workflow, _spec())


def test_paired_replication_requires_attested_seed_provenance_and_matched_schedule() -> None:
    pair = _pair("literal-a", 17, 0.0, 1.0)
    authority = decision.ReplicationAuthority(
        signing_key=PROVENANCE_KEY, capability_token=REPLICATION_CAPABILITY
    )
    good = _paired_records((pair,), authority)
    receipt = authority.issue_receipt(
        good, panel_id="panel", panel_role="official_validation",
        candidate_id="candidate", control_id="control", observation_reference="observation",
        required_mode="paired", allowed_block_orders=("ABBA",),
        capability=REPLICATION_CAPABILITY,
    )
    assert authority.verify_receipt(
        receipt, panel_id="panel", panel_role="official_validation",
        candidate_id="candidate", control_id="control", observation_reference="observation",
        observations=((pair.game_id, pair.seed),), required_mode="paired",
        allowed_block_orders=("ABBA",),
    ) == "paired"
    bad_echo = authority.attest_run(
        run_id="forged", game_token="literal-a", seed=17, arm="control",
        endpoint_id="endpoint", restart_id="restart", schedule_id="schedule",
        order_position=0, order_scheme="matched", requested_seed=17,
        server_seed_echo=18, request_payload_sha256="a" * 64,
        randomization_receipt=None, capability=REPLICATION_CAPABILITY,
    )
    with pytest.raises(ValueError, match="seed provenance"):
        authority.issue_receipt(
            (bad_echo,), panel_id="panel", panel_role="official_validation",
            candidate_id="candidate", control_id="control", observation_reference="observation",
            required_mode="paired", allowed_block_orders=("ABBA",),
            capability=REPLICATION_CAPABILITY,
        )
    with pytest.raises(ValueError, match="attestation"):
        authority.issue_receipt(
            (replace(good[0], server_seed_echo=18), good[1]),
            panel_id="panel", panel_role="official_validation",
            candidate_id="candidate", control_id="control", observation_reference="observation",
            required_mode="paired", allowed_block_orders=("ABBA",),
            capability=REPLICATION_CAPABILITY,
        )
    with pytest.raises(ValueError, match="binding"):
        authority.verify_receipt(
            receipt, panel_id="panel", panel_role="official_validation",
            candidate_id="other", control_id="control", observation_reference="observation",
            observations=((pair.game_id, pair.seed),), required_mode="paired",
            allowed_block_orders=("ABBA",),
        )
    with pytest.raises(ValueError, match="binding"):
        authority.verify_receipt(
            receipt, panel_id="panel", panel_role="official_validation",
            candidate_id="candidate", control_id="control",
            observation_reference="observation",
            observations=((pair.game_id, pair.seed),), required_mode="either",
            allowed_block_orders=("ABBA",),
        )


def test_blocked_replication_requires_distinct_restarts_endpoints_and_realized_order() -> None:
    authority = decision.ReplicationAuthority(
        signing_key=PROVENANCE_KEY, capability_token=REPLICATION_CAPABILITY
    )

    def blocked_record(index: int, arm: str, endpoint: str, restart: str, scheme: str = "ABBA"):
        return authority.attest_run(
            run_id=f"run-{index}", game_token="block-game", seed=7, arm=arm,
            endpoint_id=endpoint, restart_id=restart, schedule_id="block-schedule",
            order_position=index, order_scheme=scheme, requested_seed=None,
            server_seed_echo=None, request_payload_sha256=hashlib.sha256(str(index).encode()).hexdigest(),
            randomization_receipt=None,
            capability=REPLICATION_CAPABILITY,
        )

    records = tuple(
        blocked_record(i, arm, f"endpoint-{i}", f"restart-{i}")
        for i, arm in enumerate(("control", "candidate", "candidate", "control"))
    )
    receipt = authority.issue_receipt(
        records, panel_id="panel", panel_role="official_validation",
        candidate_id="candidate", control_id="control", observation_reference="observation",
        required_mode="blocked", allowed_block_orders=("ABBA",),
        capability=REPLICATION_CAPABILITY,
    )
    assert authority.verify_receipt(
        receipt, panel_id="panel", panel_role="official_validation",
        candidate_id="candidate", control_id="control", observation_reference="observation",
        observations=(("block-game", 7),), required_mode="blocked",
        allowed_block_orders=("ABBA",),
    ) == "blocked"
    confounded = tuple(
        blocked_record(i, arm, "same-endpoint", f"restart-{i}")
        for i, arm in enumerate(("control", "candidate", "candidate", "control"))
    )
    with pytest.raises(ValueError, match="fresh distinct"):
        authority.issue_receipt(
            confounded, panel_id="panel", panel_role="official_validation",
            candidate_id="candidate", control_id="control", observation_reference="observation",
            required_mode="blocked", allowed_block_orders=("ABBA",),
            capability=REPLICATION_CAPABILITY,
        )
    wrong_order = tuple(
        blocked_record(i, arm, f"endpoint-x-{i}", f"restart-x-{i}")
        for i, arm in enumerate(("control", "candidate", "control", "candidate"))
    )
    with pytest.raises(ValueError, match="ABBA"):
        authority.issue_receipt(
            wrong_order, panel_id="panel", panel_role="official_validation",
            candidate_id="candidate", control_id="control", observation_reference="observation",
            required_mode="blocked", allowed_block_orders=("ABBA",),
            capability=REPLICATION_CAPABILITY,
        )
    missing_arm = tuple(
        blocked_record(i, "control", f"endpoint-y-{i}", f"restart-y-{i}")
        for i in range(4)
    )
    with pytest.raises(ValueError, match="both arms"):
        authority.issue_receipt(
            missing_arm, panel_id="panel", panel_role="official_validation",
            candidate_id="candidate", control_id="control", observation_reference="observation",
            required_mode="blocked", allowed_block_orders=("ABBA",),
            capability=REPLICATION_CAPABILITY,
        )


def test_randomized_block_order_requires_independent_attestation() -> None:
    randomization_capability = b"literal-randomization-capability"
    randomization = decision.RandomizationAuthority(
        signing_key=b"literal-randomization-signing-key",
        capability_token=randomization_capability,
    )
    authority = decision.ReplicationAuthority(
        signing_key=PROVENANCE_KEY,
        capability_token=REPLICATION_CAPABILITY,
        randomization_authority=randomization,
    )
    arms = ("candidate", "control", "candidate", "control")
    records = tuple(
        authority.attest_run(
            run_id=f"random-{index}", game_token="block-game", seed=9, arm=arm,
            endpoint_id=f"endpoint-{index}", restart_id=f"restart-{index}",
            schedule_id="random-schedule", order_position=index,
            order_scheme="randomized", requested_seed=None, server_seed_echo=None,
            request_payload_sha256=hashlib.sha256(str(index).encode()).hexdigest(),
            randomization_receipt=None, capability=REPLICATION_CAPABILITY,
        )
        for index, arm in enumerate(arms)
    )
    with pytest.raises(ValueError, match="independent randomized"):
        authority.issue_receipt(
            records, panel_id="panel", panel_role="official_validation",
            candidate_id="candidate", control_id="control", observation_reference="observation",
            required_mode="blocked", allowed_block_orders=("randomized",),
            capability=REPLICATION_CAPABILITY,
        )
    order_receipt = randomization.attest(
        schedule_id="random-schedule", realized_arms=arms,
        capability=randomization_capability,
    )
    receipt = authority.issue_receipt(
        records, panel_id="panel", panel_role="official_validation",
        candidate_id="candidate", control_id="control", observation_reference="observation",
        required_mode="blocked", allowed_block_orders=("randomized",),
        capability=REPLICATION_CAPABILITY,
        randomization_receipts={"random-schedule": order_receipt},
    )
    assert receipt.opaque_reference.startswith("replication_")
    with pytest.raises(ValueError, match="frozen block order"):
        authority.issue_receipt(
            records, panel_id="panel", panel_role="official_validation",
            candidate_id="candidate", control_id="control", observation_reference="observation",
            required_mode="blocked", allowed_block_orders=("ABBA",),
            capability=REPLICATION_CAPABILITY,
            randomization_receipts={"random-schedule": order_receipt},
        )


def test_evaluation_refuses_replication_metadata_for_other_observations(tmp_path: Path) -> None:
    evaluated = (_pair("literal-a", 1, 0.0, 1.0), _pair("literal-c", 1, 0.0, 1.0))
    other = (_pair("literal-b", 1, 0.0, 1.0), _pair("literal-c", 1, 0.0, 1.0))
    spec = _spec()
    evaluated_flow = _workflow(tmp_path / "evaluated", evaluated, spec)
    other_flow = _workflow(tmp_path / "other", other, spec)
    with pytest.raises(ValueError, match="replication receipt (binding|is unavailable)"):
        _run(evaluated_flow, spec, replication_receipt=other_flow["replication"])


def test_evaluation_requires_two_distinct_games_before_leave_one_out(tmp_path: Path) -> None:
    workflow = _workflow(tmp_path, (_pair("literal-a", 1, 0.0, 1.0),), _spec())
    with pytest.raises(ValueError, match="at least two distinct games"):
        _run(workflow, _spec())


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


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_calibration_fails_closed_and_remains_json_safe_for_nonfinite_inputs(bad: float) -> None:
    live = (0.4, 1.2, 1.3, 2.2, 2.4, 3.1, 3.4, 4.3)
    valid = tuple(_variant(i, float(i), y) for i, y in enumerate(live, 1))
    historical = (replace(valid[0], live_candidate_score=bad),) + valid[1:]
    reports = (
        _transfer(valid, current_candidate_metric=bad),
        _transfer(valid, current_leader_score=bad),
        _transfer(valid, safety_margin=bad),
        _transfer(valid, completed_levels_delta=bad),
        _transfer(valid, maximum_single_game_share=bad),
        _transfer(historical),
    )
    for report in reports:
        assert report["status"] == "insufficient_calibration"
        assert report["predicted_live_uplift"] is None
        assert report["leader_plus_margin_probability"] is None
        json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    ("changes", "historical_change"),
    [
        ({"safety_margin": -0.1}, None),
        ({"maximum_single_game_share": 1.1}, None),
        ({"newly_progressed_games": -1}, None),
        ({"coverage": -1}, None),
        ({}, {"coverage": -1}),
        ({}, {"local_control_metric": -1.0}),
    ],
)
def test_calibration_semantically_invalid_inputs_fail_closed(changes, historical_change) -> None:
    live = (0.4, 1.2, 1.3, 2.2, 2.4, 3.1, 3.4, 4.3)
    history = tuple(_variant(i, float(i), y) for i, y in enumerate(live, 1))
    if historical_change is not None:
        history = (replace(history[0], **historical_change),) + history[1:]
    report = _transfer(history, **changes)
    assert report["status"] == "insufficient_calibration"
    assert report["leader_plus_margin_probability"] is None
    json.dumps(report, allow_nan=False)
