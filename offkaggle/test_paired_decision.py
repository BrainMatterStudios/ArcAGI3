from __future__ import annotations

import hashlib
import hmac
import importlib.util
import inspect
import json
import secrets
import threading
from dataclasses import asdict, replace
from multiprocessing.connection import Client, Listener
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


def _canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _run_body(record) -> dict:
    return {key: value for key, value in asdict(record).items() if key != "attestation"}


def _attested_record(**values):
    tag = hmac.new(PROVENANCE_KEY, _canonical(values), hashlib.sha256).hexdigest()
    return decision.RunRecord(**values, attestation=tag)


def _valid_attestation(record) -> bool:
    expected = hmac.new(
        PROVENANCE_KEY, _canonical(_run_body(record)), hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, record.attestation)


def _paired_records(pairs: tuple[GamePair, ...]):
    return tuple(
        _attested_record(
            run_id=f"run-{index}-{arm}", game_token=pair.game_id, seed=pair.seed,
            arm=arm, endpoint_id=f"endpoint-{index}-{arm}",
            restart_id=f"restart-{index}-{arm}", schedule_id=f"schedule-{index}",
            order_position=position, order_scheme="matched", requested_seed=pair.seed,
            server_seed_echo=pair.seed,
            request_payload_sha256=hashlib.sha256(
                f"{pair.game_id}-{pair.seed}-{arm}".encode()
            ).hexdigest(),
            randomization_receipt=None,
        )
        for index, pair in enumerate(pairs)
        for position, arm in enumerate(("control", "candidate"))
    )


def _external_rpc(address, operation, *values):
    with Client(address) as connection:
        connection.send((operation, values))
        succeeded, result = connection.recv()
    if not succeeded:
        raise result
    return result


class _FakeServiceClient:
    __slots__ = ("service_reference",)

    def __init__(self, service_reference: str):
        self.service_reference = service_reference

    def evaluate(self, request, permit, observation, replication):
        return _external_rpc(
            self.service_reference, "evaluate", request, permit, observation, replication
        )


class _FakeValidatorClient:
    __slots__ = ("service_reference",)

    def __init__(self, service_reference: str):
        self.service_reference = service_reference

    def verify(self, request, receipt):
        return _external_rpc(self.service_reference, "verify", request, receipt)


class _FakeExternalAuthority:
    """Test-only stand-in for a remote durable CAS and secret-bearing service."""

    def __init__(self):
        self._key = secrets.token_bytes(32)
        self._lock = threading.RLock()
        self._root = hashlib.sha256(b"external-genesis" + self._key).hexdigest()
        self._events = []
        self._panels = {}
        self._registrations = set()
        self._permits = {}
        self._observations = {}
        self._replications = {}
        self._randomizations = {}
        self._completions = {}
        self._listener = Listener(("127.0.0.1", 0))
        self._reference = self._listener.address
        self._server_thread = threading.Thread(target=self._serve, daemon=True)
        self._server_thread.start()

    def _serve(self):
        while True:
            with self._listener.accept() as connection:
                try:
                    operation, values = connection.recv()
                    if operation == "evaluate":
                        result = self.evaluate(*values)
                    elif operation == "verify":
                        result = self.verify_completion(*values)
                    else:
                        raise ValueError("unknown external test operation")
                    connection.send((True, result))
                except BaseException as exc:
                    connection.send((False, exc))

    def client(self):
        return _FakeServiceClient(self._reference)

    def validator(self):
        return _FakeValidatorClient(self._reference)

    def _tag(self, body) -> str:
        return hmac.new(self._key, _canonical(body), hashlib.sha256).hexdigest()

    def _append(self, action: str, **details) -> str:
        body = {
            "sequence": len(self._events), "previous_root": self._root,
            "action": action, **details,
        }
        self._root = self._tag(body)
        self._events.append(body | {"root": self._root})
        return self._root

    def register_panel(self, role: str, identities: tuple[str, ...]):
        handle = panels.SealedManifestHandle(
            "panel_" + secrets.token_urlsafe(18), self._tag((role, identities))
        )
        self._panels[(handle.opaque_panel_id, handle.keyed_commitment, role)] = tuple(
            identities
        )
        return handle

    def preregister(
        self, handle, *, role: str, candidate_id: str, control_id: str,
        spec_payload: dict, expected_count: int | None = None,
    ):
        spec = decision.validate_protected_decision_spec(spec_payload, panel_role=role)
        panel_key = (handle.opaque_panel_id, handle.keyed_commitment, role)
        identities = self._panels.get(panel_key)
        count = len(identities or ()) if expected_count is None else expected_count
        if (
            identities is None
            or count != len(identities)
            or (role == "official_validation" and count != 18)
            or (role == "arc_interactive" and count < panels.MINIMUM_USEFUL_FOLD_SIZE)
            or not candidate_id or not control_id
        ):
            raise ValueError("protected panel registration is invalid")
        canonical_payload = spec.to_canonical_payload()
        request = decision.ProtectedEvaluationRequest(
            panel_reference=handle.opaque_panel_id,
            panel_commitment=handle.keyed_commitment,
            panel_role=role,
            expected_game_count=count,
            candidate_id=candidate_id,
            control_id=control_id,
            attempt=1,
            decision_spec_sha256=decision.canonical_spec_sha256(canonical_payload),
            authorized_alpha=spec.familywise_alpha,
        )
        reference = "permit_" + secrets.token_urlsafe(18)
        body = {
            "reference": reference, "request": asdict(request), "spec": canonical_payload,
        }
        tag = self._tag(body)
        with self._lock:
            if panel_key in self._registrations:
                raise ValueError("protected candidate budget is exhausted")
            self._registrations.add(panel_key)
            self._append("authorize_evaluation", permit_reference=reference)
            self._permits[reference] = {"body": body, "tag": tag, "state": "authorized"}
        return request, decision.EvaluationPermit(reference, tag)

    def seal_observations(self, request, pairs):
        reference = "observation_" + secrets.token_urlsafe(18)
        payload = tuple(_pair_payload(pair) for pair in pairs)
        body = {"reference": reference, "request": asdict(request), "payload": payload}
        tag = self._tag(body)
        self._observations[reference] = (body, tag)
        return decision.ObservationReceipt(reference, tag)

    def issue_randomization(self, schedule: str, arms: tuple[str, ...]):
        reference = "randomization_" + secrets.token_urlsafe(18)
        body = (reference, schedule, arms)
        tag = self._tag(body)
        self._randomizations[reference] = (body, tag)
        return decision.RandomizationReceipt(reference, tag)

    def _verify_randomization(self, receipt, schedule, arms):
        body = (receipt.opaque_reference, schedule, arms)
        stored = self._randomizations.get(receipt.opaque_reference)
        return stored == (body, self._tag(body)) and hmac.compare_digest(
            receipt.authorization_tag, self._tag(body)
        )

    def issue_replication(
        self, request, observation, records, *, randomization_receipts=None
    ):
        spec = DecisionSpec.from_canonical_payload(
            self._permits[next(
                key for key, value in self._permits.items()
                if value["body"]["request"] == asdict(request)
            )]["body"]["spec"]
        )
        mode, observations = decision._validate_replication_records(
            records,
            required_mode=spec.replication_requirement,
            allowed_block_orders=spec.allowed_block_orders,
            verify_attestation=_valid_attestation,
            randomization_receipts=randomization_receipts,
            verify_randomization=self._verify_randomization,
        )
        reference = "replication_" + secrets.token_urlsafe(18)
        body = {
            "reference": reference, "request": asdict(request),
            "observation_reference": observation.opaque_reference,
            "mode": mode, "observations": observations,
            "evidence": hashlib.sha256(_canonical([asdict(item) for item in records])).hexdigest(),
        }
        tag = self._tag(body)
        self._replications[reference] = (body, tag)
        return decision.ReplicationReceipt(reference, tag)

    def unrelated_panel_event(self):
        with self._lock:
            self._append("unrelated_panel_event", reference=secrets.token_urlsafe(8))

    def _reject(self):
        raise ValueError("protected evaluation rejected")

    def evaluate(self, request, permit, observation, replication):
        with self._lock:
            stored_permit = self._permits.get(permit.opaque_reference)
            if (
                stored_permit is None
                or stored_permit["state"] != "authorized"
                or stored_permit["body"]["request"] != asdict(request)
                or not hmac.compare_digest(stored_permit["tag"], permit.authorization_tag)
            ):
                self._reject()
            stored_permit["state"] = "consumed"
            self._append("consume_evaluation", permit_reference=permit.opaque_reference)

        stored_observation = self._observations.get(observation.opaque_reference)
        stored_replication = self._replications.get(replication.opaque_reference)
        if stored_observation is None or stored_replication is None:
            self._reject()
        observation_body, observation_tag = stored_observation
        replication_body, replication_tag = stored_replication
        if (
            observation_body["request"] != asdict(request)
            or not hmac.compare_digest(observation_tag, observation.authorization_tag)
            or replication_body["request"] != asdict(request)
            or replication_body["observation_reference"] != observation.opaque_reference
            or not hmac.compare_digest(replication_tag, replication.authorization_tag)
        ):
            self._reject()
        panel_ids = self._panels.get((
            request.panel_reference, request.panel_commitment, request.panel_role
        ))
        payload = observation_body["payload"]
        observed_ids = tuple(sorted(item["game_id"] for item in payload))
        if (
            panel_ids is None
            or len(payload) != request.expected_game_count
            or observed_ids != tuple(sorted(panel_ids))
            or (request.panel_role == "official_validation" and len(payload) != 18)
        ):
            self._reject()
        spec = DecisionSpec.from_canonical_payload(stored_permit["body"]["spec"])
        if (
            decision.canonical_spec_sha256(stored_permit["body"]["spec"])
            != request.decision_spec_sha256
            or spec.interval_level + 1e-15 < 1 - request.authorized_alpha
        ):
            self._reject()
        pairs = decision._pairs_from_payload(payload)
        if replication_body["observations"] != tuple(
            sorted((pair.game_id, pair.seed) for pair in pairs)
        ):
            self._reject()
        report = decision._evaluate_open_pairs(
            pairs, decision_spec=spec, panel_role=request.panel_role,
            replication_mode=replication_body["mode"],
        )
        report_digest = hashlib.sha256(_canonical(report)).hexdigest()
        completion = "completion_" + secrets.token_urlsafe(18)
        body = {
            "reference": completion, "permit_reference": permit.opaque_reference,
            "request": asdict(request), "report_digest": report_digest,
        }
        tag = self._tag(body)
        with self._lock:
            self._append(
                "evaluation_complete", permit_reference=permit.opaque_reference,
                report_digest=report_digest, panel_reference=request.panel_reference,
                panel_role=request.panel_role,
                expected_game_count=request.expected_game_count,
                candidate_id=request.candidate_id, control_id=request.control_id,
                attempt=request.attempt,
                spec_sha256=request.decision_spec_sha256,
            )
            stored_permit["state"] = "completed"
            self._completions[completion] = (body, tag)
        return decision.AggregateDecisionReceipt(completion, tag, report)

    def verify_completion(self, request, receipt):
        stored = self._completions.get(receipt.opaque_completion_reference)
        body = {
            "reference": receipt.opaque_completion_reference,
            "permit_reference": stored[0]["permit_reference"] if stored else "",
            "request": asdict(request),
            "report_digest": hashlib.sha256(_canonical(receipt.report)).hexdigest(),
        }
        if (
            stored != (body, self._tag(body))
            or not hmac.compare_digest(receipt.authorization_tag, self._tag(body))
        ):
            self._reject()
        return receipt.report


def _official_pairs(count=18):
    return tuple(_pair(f"protected-{index:02d}", 1000 + index, 0.0, 1.0)
                 for index in range(count))


def _workflow(pairs=None, *, role="official_validation", spec=None):
    pairs = tuple(pairs or _official_pairs())
    spec = spec or _spec(candidate_budget=1)
    authority = _FakeExternalAuthority()
    handle = authority.register_panel(role, tuple(pair.game_id for pair in pairs))
    request, permit = authority.preregister(
        handle, role=role, candidate_id="candidate-a", control_id="control-a",
        spec_payload=spec.to_canonical_payload(),
    )
    observation = authority.seal_observations(request, pairs)
    replication = authority.issue_replication(
        request, observation, _paired_records(pairs)
    )
    return {
        "authority": authority, "client": authority.client(),
        "validator": authority.validator(), "handle": handle, "request": request,
        "permit": permit, "observation": observation, "replication": replication,
        "pairs": pairs, "spec": spec,
    }


def _run(workflow, **changes):
    values = {
        "request": workflow["request"], "permit": workflow["permit"],
        "observation": workflow["observation"], "replication": workflow["replication"],
        "service": workflow["client"],
    }
    values.update(changes)
    return evaluate_blocked_delta(**values)


def _validated_report(workflow, receipt):
    return decision.validate_aggregate_decision(
        workflow["request"], receipt, validator=workflow["validator"]
    )


def _evaluate_internal(pairs, spec, *, panel_role="official_validation"):
    return decision._evaluate_open_pairs(
        pairs, decision_spec=spec, panel_role=panel_role, replication_mode="paired"
    )


def test_decision_spec_is_frozen_complete() -> None:
    spec = _spec()
    with pytest.raises(ValueError, match="alpha policy"):
        _spec(alpha_spending_policy="fixed_sequence")
    with pytest.raises(ValueError, match="resolution"):
        _spec(resamples=1999)
    with pytest.raises(ValueError, match="resolution"):
        _spec(resamples=2000, interval_level=0.999)
    with pytest.raises(Exception):
        spec.minimum_effect = 0.0


def test_missing_reliability_gate_and_threshold_regating_are_refused() -> None:
    with pytest.raises(ValueError, match="mandatory reliability"):
        _spec(reliability_noninferiority_margins=())
    pairs = (_pair("literal-a", 1, 0.0, 1.0), _pair("literal-b", 1, 0.0, 1.0))
    missing = tuple(GamePair(pair.game_id, pair.seed, pair.control_score, pair.candidate_score)
                    for pair in pairs)
    with pytest.raises(ValueError, match="mandatory reliability"):
        _evaluate_internal(missing, _spec(minimum_effect=0.0))


def test_exact_score_game_unit_ties_and_noninvertible_loo() -> None:
    pairs = (
        _pair("literal-a", 101, 10.0, 12.0),
        _pair("literal-b", 101, 5.0, 4.0),
        _pair("literal-c", 101, 1.0, 1.05),
    )
    report = _evaluate_internal(pairs, _spec())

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
) -> None:
    pairs = tuple(_pair(f"literal-{i}", 7, 0.0, 0.05) for i in range(4))
    report = _evaluate_internal(
        pairs, _spec(tie_tolerance=0.1, loo_threshold=0.0, minimum_effect=0.01)
    )
    assert report["ties"] == 4
    assert report["interval"]["lower"] == pytest.approx(0.05)
    assert report["interval_positive"] is True
    assert report["leave_one_game_out"]["sign_stable"] is True


def test_concentration_interval_breadth_depth_and_normalized_reliability() -> None:
    pairs = (
        _pair("literal-a", 2, 0.0, 9.0, candidate_levels=2, control_events=4,
              candidate_events=1),
        _pair("literal-b", 2, 3.0, 4.0, control_levels=1, candidate_levels=2),
        _pair("literal-c", 2, 2.0, 2.0),
    )
    report = _evaluate_internal(
        pairs, _spec(maximum_single_game_share=0.8, minimum_effect=0.0)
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


def test_arc_interactive_uses_frozen_noninferiority_not_positive_veto() -> None:
    pairs = tuple(_pair(f"literal-{i}", 3, 4.0, 3.8) for i in range(4))
    spec = _spec(minimum_effect=0.1, arc_noninferiority_margin=0.5)
    official = _evaluate_internal(pairs, spec)
    robustness = _evaluate_internal(pairs, spec, panel_role="arc_interactive")
    assert official["decision"] == "fail"
    assert official["panel_noninferiority"] == {"margin": 0.0, "met": False}
    assert robustness["interval_positive"] is False
    assert robustness["panel_noninferiority"] == {"margin": 0.5, "met": True}
    assert robustness["decision"] == "pass_noninferiority"


def test_evaluator_inputs_are_opaque_and_service_client_has_no_secret_reachability() -> None:
    workflow = _workflow()
    assert set(inspect.signature(evaluate_blocked_delta).parameters).isdisjoint(
        {"pairs", "decision_spec", "authorization_backend", "access_capability",
         "provenance_key", "rows", "scores"}
    )
    client = workflow["client"]
    assert {item for item in dir(client) if not item.startswith("_")} == {
        "evaluate", "service_reference"
    }
    with pytest.raises(TypeError):
        vars(client)
    assert client.evaluate.__self__ is client
    assert client.evaluate.__closure__ is None
    assert "_FAKE_SERVERS" not in client.evaluate.__func__.__globals__
    assert not any(
        isinstance(value, _FakeExternalAuthority)
        for value in client.evaluate.__func__.__globals__.values()
    )
    assert "protected-" not in repr(client.service_reference)


def test_evaluation_is_one_use_completed_and_downstream_verified() -> None:
    workflow = _workflow()
    receipt = _run(workflow)
    with pytest.raises(decision.ProtectedEvaluationUnavailable):
        decision.validate_aggregate_decision(workflow["request"], receipt)
    report = _validated_report(workflow, receipt)
    assert report["exact_score_delta"] == 1.0
    with pytest.raises(ValueError, match="rejected"):
        _run(workflow)
    tampered = replace(receipt, report=receipt.report | {"decision": "pass-tampered"})
    with pytest.raises(ValueError, match="rejected"):
        _validated_report(workflow, tampered)


def test_unrelated_panel_events_do_not_stale_an_opaque_permit() -> None:
    workflow = _workflow()
    workflow["authority"].unrelated_panel_event()
    receipt = _run(workflow)
    assert _validated_report(workflow, receipt)["exact_score_delta"] == 1.0


def test_concurrent_duplicate_consumption_has_exactly_one_winner() -> None:
    workflow = _workflow()
    barrier = threading.Barrier(3)
    receipts = []
    errors = []

    def consume() -> None:
        barrier.wait()
        try:
            receipts.append(_run(workflow))
        except ValueError as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=consume) for _ in range(2)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join()
    assert len(receipts) == 1
    assert errors == ["protected evaluation rejected"]
    assert len(workflow["authority"]._completions) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"candidate_id": "candidate-b"},
        {"control_id": "control-b"},
        {"attempt": 2},
        {"panel_role": "arc_interactive"},
        {"panel_reference": "panel_unrelated"},
        {"panel_commitment": "commitment_unrelated"},
        {"expected_game_count": 17},
        {"decision_spec_sha256": "f" * 64},
        {"authorized_alpha": 0.04},
    ],
)
def test_permit_is_bound_to_every_request_dimension(change) -> None:
    workflow = _workflow()
    with pytest.raises(ValueError, match="rejected"):
        _run(workflow, request=replace(workflow["request"], **change))


@pytest.mark.parametrize("count", [2, 17, 19])
def test_official_preregistration_requires_exactly_eighteen_sealed_identities(count) -> None:
    authority = _FakeExternalAuthority()
    identities = tuple(f"official-{index}" for index in range(count))
    handle = authority.register_panel("official_validation", identities)
    with pytest.raises(ValueError, match="panel registration"):
        authority.preregister(
            handle, role="official_validation", candidate_id="candidate",
            control_id="control",
            spec_payload=_spec(candidate_budget=1).to_canonical_payload(),
        )


def test_official_evaluation_rejects_identity_substitution_at_the_same_count() -> None:
    workflow = _workflow()
    substituted = list(workflow["pairs"])
    substituted[-1] = _pair("unrelated-game", 9999, 0.0, 1.0)
    observation = workflow["authority"].seal_observations(
        workflow["request"], tuple(substituted)
    )
    replication = workflow["authority"].issue_replication(
        workflow["request"], observation, _paired_records(tuple(substituted))
    )
    with pytest.raises(ValueError, match="rejected"):
        _run(workflow, observation=observation, replication=replication)


def test_panel_handle_and_role_cannot_be_substituted_at_preregistration() -> None:
    authority = _FakeExternalAuthority()
    official = _official_pairs()
    official_handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in official)
    )
    unrelated_handle = authority.register_panel(
        "official_validation", tuple(f"other-{index}" for index in range(18))
    )
    spec_payload = _spec(candidate_budget=1).to_canonical_payload()
    with pytest.raises(ValueError, match="panel registration"):
        authority.preregister(
            official_handle, role="arc_interactive", candidate_id="candidate",
            control_id="control", spec_payload=spec_payload,
        )
    with pytest.raises(ValueError, match="panel registration"):
        authority.preregister(
            replace(unrelated_handle, keyed_commitment=official_handle.keyed_commitment),
            role="official_validation", candidate_id="candidate", control_id="control",
            spec_payload=spec_payload,
        )


def test_arc_interactive_uses_its_exact_frozen_fold_and_count() -> None:
    pairs = tuple(_pair(f"arc-{index}", 200 + index, 0.0, 1.0) for index in range(7))
    workflow = _workflow(pairs, role="arc_interactive")
    assert workflow["request"].expected_game_count == 7
    receipt = _run(workflow)
    assert _validated_report(workflow, receipt)["panel_role"] == "arc_interactive"

    authority = _FakeExternalAuthority()
    handle = authority.register_panel("arc_interactive", tuple(pair.game_id for pair in pairs))
    with pytest.raises(ValueError, match="panel registration"):
        authority.preregister(
            handle, role="arc_interactive", candidate_id="candidate", control_id="control",
            expected_count=6,
            spec_payload=_spec(candidate_budget=1).to_canonical_payload(),
        )

    undersized = tuple(f"arc-small-{index}" for index in range(6))
    undersized_handle = authority.register_panel("arc_interactive", undersized)
    with pytest.raises(ValueError, match="panel registration"):
        authority.preregister(
            undersized_handle, role="arc_interactive", candidate_id="candidate",
            control_id="control",
            spec_payload=_spec(candidate_budget=1).to_canonical_payload(),
        )


def test_one_integrated_finalist_is_enforced_per_sealed_panel() -> None:
    authority = _FakeExternalAuthority()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    payload = _spec(candidate_budget=1).to_canonical_payload()
    authority.preregister(
        handle, role="official_validation", candidate_id="candidate-a",
        control_id="control", spec_payload=payload,
    )
    with pytest.raises(ValueError, match="candidate budget"):
        authority.preregister(
            handle, role="official_validation", candidate_id="candidate-b",
            control_id="control", spec_payload=payload,
        )


def test_external_authority_snapshots_the_canonical_spec_payload() -> None:
    authority = _FakeExternalAuthority()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    payload = _spec(candidate_budget=1).to_canonical_payload()
    original_hash = decision.canonical_spec_sha256(payload)
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate",
        control_id="control", spec_payload=payload,
    )
    payload["minimum_effect"] = 999.0
    observation = authority.seal_observations(request, pairs)
    replication = authority.issue_replication(request, observation, _paired_records(pairs))
    receipt = evaluate_blocked_delta(
        request, permit, observation, replication, service=authority.client()
    )
    assert request.decision_spec_sha256 == original_hash
    assert authority.verify_completion(request, receipt) == receipt.report


def test_completion_event_binds_report_and_all_decision_dimensions() -> None:
    workflow = _workflow()
    receipt = _run(workflow)
    event = workflow["authority"]._events[-1]
    assert event["action"] == "evaluation_complete"
    assert event["report_digest"] == hashlib.sha256(_canonical(receipt.report)).hexdigest()
    assert event["panel_reference"] == workflow["request"].panel_reference
    assert event["panel_role"] == workflow["request"].panel_role
    assert event["expected_game_count"] == workflow["request"].expected_game_count
    assert event["candidate_id"] == workflow["request"].candidate_id
    assert event["control_id"] == workflow["request"].control_id
    assert event["attempt"] == workflow["request"].attempt
    assert event["spec_sha256"] == workflow["request"].decision_spec_sha256


def test_completion_cannot_be_substituted_onto_an_unrelated_request() -> None:
    first = _workflow()
    receipt = _run(first)
    second = _workflow()
    with pytest.raises(ValueError, match="rejected"):
        decision.validate_aggregate_decision(
            second["request"], receipt, validator=first["validator"]
        )


def test_canonical_preregistration_rejects_protected_multi_candidate_budget() -> None:
    authority = _FakeExternalAuthority()
    pairs = _official_pairs()
    handle = authority.register_panel("official_validation", tuple(p.game_id for p in pairs))
    with pytest.raises(ValueError, match="candidate budget.*one"):
        authority.preregister(
            handle, role="official_validation", candidate_id="candidate",
            control_id="control", spec_payload=_spec().to_canonical_payload(),
        )


def test_open_failure_still_consumes_without_completion() -> None:
    workflow = _workflow()
    corrupted = replace(workflow["observation"], authorization_tag="0" * 64)
    with pytest.raises(ValueError, match="rejected"):
        _run(workflow, observation=corrupted)
    with pytest.raises(ValueError, match="rejected"):
        _run(workflow)
    assert not workflow["authority"]._completions


def test_compute_failure_still_consumes_without_completion(monkeypatch) -> None:
    workflow = _workflow()

    def fail_compute(*args, **kwargs):
        raise RuntimeError("synthetic computation failure")

    monkeypatch.setattr(decision, "_evaluate_open_pairs", fail_compute)
    with pytest.raises(RuntimeError, match="synthetic computation failure"):
        _run(workflow)
    assert workflow["authority"]._permits[
        workflow["permit"].opaque_reference
    ]["state"] == "consumed"
    assert workflow["authority"]._events[-1]["action"] == "consume_evaluation"
    assert not workflow["authority"]._completions
    with pytest.raises(ValueError, match="rejected"):
        _run(workflow)


def test_aggregate_receipt_exposes_no_protected_identity_score_or_seed() -> None:
    pairs = tuple(
        _pair(f"literal-secret-{index}", 424242 + index, 10.0, 123.456 + index)
        for index in range(18)
    )
    workflow = _workflow(pairs)
    service = workflow["client"]
    assert not hasattr(service, "open")
    receipt = _run(workflow)
    report = _validated_report(workflow, receipt)
    visible = json.dumps(asdict(receipt), sort_keys=True)
    assert "literal-secret" not in visible
    assert "424242" not in visible and "424243" not in visible
    assert "123.456" not in visible and "234.567" not in visible
    assert '"seed":' not in visible
    assert "blocked_seed_deltas" not in report
    assert "literal-secret" not in visible


def test_public_boundary_rejects_a_service_that_returns_raw_rows() -> None:
    workflow = _workflow()

    class MaliciousService:
        __slots__ = ()

        def evaluate(self, request, permit, observation, replication):
            return decision.AggregateDecisionReceipt(
                "completion-malicious", "tag-malicious",
                {"rows": [{"game_id": "secret", "candidate_score": 123.0}]},
            )

    with pytest.raises(ValueError, match="aggregate-only"):
        _run(workflow, service=MaliciousService())


def test_paired_replication_requires_attested_seed_provenance_and_matched_schedule() -> None:
    pair = _pair("literal-a", 17, 0.0, 1.0)
    good = _paired_records((pair,))
    assert decision._validate_replication_records(
        good, required_mode="paired", allowed_block_orders=("ABBA",),
        verify_attestation=_valid_attestation,
    )[0] == "paired"
    bad_echo = _attested_record(
        run_id="forged", game_token="literal-a", seed=17, arm="control",
        endpoint_id="endpoint", restart_id="restart", schedule_id="schedule",
        order_position=0, order_scheme="matched", requested_seed=17,
        server_seed_echo=18, request_payload_sha256="a" * 64,
        randomization_receipt=None,
    )
    with pytest.raises(ValueError, match="seed provenance"):
        decision._validate_replication_records(
            (bad_echo,), required_mode="paired", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
        )
    with pytest.raises(ValueError, match="attestation"):
        decision._validate_replication_records(
            (replace(good[0], server_seed_echo=18), good[1]),
            required_mode="paired", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
        )


def test_blocked_replication_requires_distinct_restarts_endpoints_and_realized_order() -> None:
    def blocked_record(index: int, arm: str, endpoint: str, restart: str, scheme: str = "ABBA"):
        return _attested_record(
            run_id=f"run-{index}", game_token="block-game", seed=7, arm=arm,
            endpoint_id=endpoint, restart_id=restart, schedule_id="block-schedule",
            order_position=index, order_scheme=scheme, requested_seed=None,
            server_seed_echo=None, request_payload_sha256=hashlib.sha256(str(index).encode()).hexdigest(),
            randomization_receipt=None,
        )

    records = tuple(
        blocked_record(i, arm, f"endpoint-{i}", f"restart-{i}")
        for i, arm in enumerate(("control", "candidate", "candidate", "control"))
    )
    assert decision._validate_replication_records(
        records, required_mode="blocked", allowed_block_orders=("ABBA",),
        verify_attestation=_valid_attestation,
    )[0] == "blocked"
    confounded = tuple(
        blocked_record(i, arm, "same-endpoint", f"restart-{i}")
        for i, arm in enumerate(("control", "candidate", "candidate", "control"))
    )
    with pytest.raises(ValueError, match="fresh distinct"):
        decision._validate_replication_records(
            confounded, required_mode="blocked", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
        )
    wrong_order = tuple(
        blocked_record(i, arm, f"endpoint-x-{i}", f"restart-x-{i}")
        for i, arm in enumerate(("control", "candidate", "control", "candidate"))
    )
    with pytest.raises(ValueError, match="ABBA"):
        decision._validate_replication_records(
            wrong_order, required_mode="blocked", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
        )
    missing_arm = tuple(
        blocked_record(i, "control", f"endpoint-y-{i}", f"restart-y-{i}")
        for i in range(4)
    )
    with pytest.raises(ValueError, match="both arms"):
        decision._validate_replication_records(
            missing_arm, required_mode="blocked", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
        )


def test_randomized_block_order_requires_independent_attestation() -> None:
    authority = _FakeExternalAuthority()
    arms = ("candidate", "control", "candidate", "control")
    records = tuple(
        _attested_record(
            run_id=f"random-{index}", game_token="block-game", seed=9, arm=arm,
            endpoint_id=f"endpoint-{index}", restart_id=f"restart-{index}",
            schedule_id="random-schedule", order_position=index,
            order_scheme="randomized", requested_seed=None, server_seed_echo=None,
            request_payload_sha256=hashlib.sha256(str(index).encode()).hexdigest(),
            randomization_receipt=None,
        )
        for index, arm in enumerate(arms)
    )
    with pytest.raises(ValueError, match="independent randomized"):
        decision._validate_replication_records(
            records, required_mode="blocked", allowed_block_orders=("randomized",),
            verify_attestation=_valid_attestation,
        )
    order_receipt = authority.issue_randomization("random-schedule", arms)
    assert decision._validate_replication_records(
        records, required_mode="blocked", allowed_block_orders=("randomized",),
        verify_attestation=_valid_attestation,
        randomization_receipts={"random-schedule": order_receipt},
        verify_randomization=authority._verify_randomization,
    )[0] == "blocked"
    with pytest.raises(ValueError, match="frozen block order"):
        decision._validate_replication_records(
            records, required_mode="blocked", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
            randomization_receipts={"random-schedule": order_receipt},
            verify_randomization=authority._verify_randomization,
        )


def test_evaluation_refuses_replication_receipt_for_other_request() -> None:
    first = _workflow()
    second = _workflow()
    with pytest.raises(ValueError, match="rejected"):
        _run(first, replication=second["replication"])


def test_evaluation_requires_two_distinct_games_before_leave_one_out() -> None:
    with pytest.raises(ValueError, match="at least two distinct games"):
        _evaluate_internal((_pair("literal-a", 1, 0.0, 1.0),), _spec())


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


def test_canonical_spec_payload_is_exact_and_hash_is_internally_derived() -> None:
    spec = _spec()
    payload = spec.to_canonical_payload()
    assert decision.DecisionSpec.from_canonical_payload(payload) == spec
    assert decision.canonical_spec_sha256(payload) == spec.sha256
    with pytest.raises(ValueError, match="schema"):
        decision.DecisionSpec.from_canonical_payload(payload | {"extra": 1})
    altered = dict(payload)
    altered["minimum_effect"] = 0.0
    assert decision.canonical_spec_sha256(altered) != spec.sha256
    with pytest.raises(ValueError, match="candidate budget.*one"):
        decision.validate_protected_decision_spec(
            spec.to_canonical_payload(), panel_role="official_validation"
        )


def test_production_surface_has_only_opaque_external_service_contracts() -> None:
    assert not hasattr(decision, "ProtectedDecisionAuthority")
    assert not hasattr(decision, "ReplicationAuthority")
    assert not hasattr(decision, "RandomizationAuthority")
    service = decision.DefaultDenyProtectedEvaluationService()
    validator = decision.DefaultDenyAggregateDecisionValidator()
    assert {name for name in dir(service) if not name.startswith("_")} == {"evaluate"}
    assert {name for name in dir(validator) if not name.startswith("_")} == {"verify"}
    for value in (service, validator):
        with pytest.raises(TypeError):
            vars(value)
        bound = value.evaluate if hasattr(value, "evaluate") else value.verify
        assert bound.__self__ is value
        assert not getattr(bound, "__closure__", None)

    request = decision.ProtectedEvaluationRequest(
        "panel", "commitment", "official_validation", 18, "candidate", "control",
        1, "a" * 64, 0.05,
    )
    permit = decision.EvaluationPermit("permit", "tag")
    observation = decision.ObservationReceipt("observation", "tag")
    replication = decision.ReplicationReceipt("replication", "tag")
    with pytest.raises(decision.ProtectedEvaluationUnavailable):
        evaluate_blocked_delta(request, permit, observation, replication)
    receipt = decision.AggregateDecisionReceipt(
        "completion", "tag", {"decision": "fail"}
    )
    with pytest.raises(ValueError, match="aggregate-only"):
        decision.validate_aggregate_decision(request, receipt)


def test_opaque_request_and_receipts_are_slots_only_and_contain_no_secret_fields() -> None:
    request = decision.ProtectedEvaluationRequest(
        panel_reference="panel_random",
        panel_commitment="commitment_random",
        panel_role="official_validation",
        expected_game_count=18,
        candidate_id="candidate",
        control_id="control",
        attempt=1,
        decision_spec_sha256="a" * 64,
        authorized_alpha=0.05,
    )
    values = (
        request,
        decision.EvaluationPermit("permit_random", "tag_random"),
        decision.ObservationReceipt("observation_random", "tag_random"),
        decision.ReplicationReceipt("replication_random", "tag_random"),
        decision.AggregateDecisionReceipt(
            "completion_random", "tag_random", {"decision": "fail"}
        ),
    )
    forbidden = {"rows", "scores", "backend", "capability", "key", "issuer"}
    for value in values:
        with pytest.raises(TypeError):
            vars(value)
        assert forbidden.isdisjoint({name.lstrip("_") for name in dir(value)})
    assert set(decision.AggregateDecisionReceipt.__dataclass_fields__) == {
        "opaque_completion_reference", "authorization_tag", "report",
    }


@pytest.mark.parametrize(
    ("samples", "seed"),
    [
        (True, 77),
        (200.5, 77),
        (float("nan"), 77),
        (float("inf"), 77),
        (199, 77),
        (1000, True),
        (1000, 7.5),
        (1000, float("nan")),
    ],
)
def test_calibration_config_domains_fail_closed_json_safely(samples, seed) -> None:
    live = (0.4, 1.2, 1.3, 2.2, 2.4, 3.1, 3.4, 4.3)
    history = tuple(_variant(i, float(i), y) for i, y in enumerate(live, 1))
    report = _transfer(history, samples=samples, resampling_seed=seed)
    assert report["status"] == "insufficient_calibration"
    assert report["predicted_live_uplift"] is None
    assert report["leader_plus_margin_probability"] is None
    json.dumps(report, allow_nan=False)


def test_seed_sign_consistency_uses_zero_not_tie_tolerance() -> None:
    pairs = (
        _pair("game-a", 1, 0.0, 0.05),
        _pair("game-b", 2, 0.01, 0.0),
    )
    report = decision._evaluate_open_pairs(
        pairs, decision_spec=_spec(), panel_role="official_validation",
        replication_mode="paired",
    )
    assert report["exact_score_delta"] > 0
    assert report["seed_robustness"]["aggregate_sign_consistent"] is False
