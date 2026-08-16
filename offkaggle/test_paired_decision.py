from __future__ import annotations

import hashlib
import hmac
import importlib.util
import inspect
import json
import os
import socket
import struct
import subprocess
import threading
import tempfile
import weakref
from dataclasses import asdict, replace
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


def _score_recipes(pairs) -> list[dict]:
    return [
        {
            key: value
            for key, value in _pair_payload(pair).items()
            if key not in {"game_id", "seed"}
        }
        for pair in pairs
    ]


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


_RPC_LIMIT = 262_144


def _wire(value):
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return value


def _receive_exact(connection: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise RuntimeError("external test authority closed the connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _raw_rpc(endpoint: str, message: bytes):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(5)
        connection.connect(endpoint)
        connection.sendall(struct.pack("!I", len(message)))
        if len(message) <= _RPC_LIMIT:
            connection.sendall(message)
        size = struct.unpack("!I", _receive_exact(connection, 4))[0]
        if size > 1_000_000:
            raise RuntimeError("external test authority response is oversized")
        return json.loads(_receive_exact(connection, size).decode("utf-8"))


def _external_rpc(endpoint: str, auth: str, operation: str, payload: dict):
    request = {
        "version": 1, "auth": auth, "operation": operation, "payload": payload,
    }
    response = _raw_rpc(endpoint, _canonical(request))
    if (
        type(response) is not dict
        or type(response.get("ok")) is not bool
        or response.get("ok") is True and set(response) != {"ok", "result"}
        or response.get("ok") is False and set(response) != {"ok", "error", "type"}
    ):
        raise ValueError("external test authority returned an invalid response")
    if not response.get("ok"):
        error_type = RuntimeError if response.get("type") == "RuntimeError" else ValueError
        raise error_type(response.get("error", "external test authority rejected request"))
    return response["result"]


class _FakeServiceClient:
    __slots__ = ("_endpoint", "_auth")

    def __init__(self, endpoint: str, auth: str):
        self._endpoint = endpoint
        self._auth = auth

    def evaluate(self, request, permit, observation, replication):
        result = _external_rpc(
            self._endpoint, self._auth, "evaluate",
            {
                "request": _wire(request), "permit": _wire(permit),
                "observation": _wire(observation), "replication": _wire(replication),
            },
        )
        return decision.AggregateDecisionReceipt(**result)


class _FakeValidatorClient:
    __slots__ = ("_endpoint", "_auth")

    def __init__(self, endpoint: str, auth: str):
        self._endpoint = endpoint
        self._auth = auth

    def verify(self, request, receipt):
        return _external_rpc(
            self._endpoint, self._auth, "verify",
            {"request": _wire(request), "receipt": _wire(receipt)},
        )


def _terminate_fixture(process, temporary_directory):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
    temporary_directory.cleanup()


class _ExternalAuthorityFixture:
    """Controller for a child-owned test authority; it retains no keys or rows."""

    def __init__(self):
        temporary_directory = tempfile.TemporaryDirectory(prefix="qwen38-authority-")
        endpoint = str(Path(temporary_directory.name) / "authority.sock")
        helper = Path(__file__).with_name("_protected_authority_server.py")
        process = subprocess.Popen(
            [sys.executable, str(helper), endpoint],
            cwd=Path(__file__).parent.parent,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        startup_line = process.stdout.readline()
        if not startup_line:
            assert process.stderr is not None
            error = process.stderr.read()
            _terminate_fixture(process, temporary_directory)
            raise RuntimeError(f"external test authority failed to start: {error}")
        startup = json.loads(startup_line)
        self._endpoint = startup["endpoint"]
        self._admin_auth = startup["admin_auth"]
        self.child_pid = startup["pid"]
        credentials = self._admin("credentials", {})
        self._evaluation_auth = credentials["evaluation_auth"]
        self._validator_auth = credentials["validator_auth"]
        self._randomization_plans = {}
        self._replication_plans = {}
        self._process = process
        self._finalizer = weakref.finalize(
            self, _terminate_fixture, process, temporary_directory
        )

    def _admin(self, operation: str, payload: dict):
        return _external_rpc(
            self._endpoint, self._admin_auth, operation, payload
        )

    def client(self):
        return _FakeServiceClient(self._endpoint, self._evaluation_auth)

    def validator(self):
        return _FakeValidatorClient(self._endpoint, self._validator_auth)

    def register_panel(self, role: str, identities: tuple[str, ...]):
        result = self._admin(
            "register_panel", {"role": role, "count": len(identities)}
        )
        return panels.SealedManifestHandle(
            result["opaque_panel_id"], result["keyed_commitment"]
        )

    def preregister(
        self, handle, *, role: str, candidate_id: str, control_id: str,
        spec_payload: dict, expected_count: int | None = None,
    ):
        result = self._admin(
            "preregister",
            {
                "handle": _wire(handle), "role": role, "candidate_id": candidate_id,
                "control_id": control_id, "spec_payload": spec_payload,
                "expected_count": expected_count,
            },
        )
        request_payload = result["request"]
        request_payload["reliability_metric_names"] = tuple(
            request_payload["reliability_metric_names"]
        )
        request_key = _canonical(request_payload)
        self._randomization_plans[request_key] = tuple(
            result.get("randomization_plans", ())
        )
        self._replication_plans[request_key] = result.get("replication_plan")
        return (
            decision.ProtectedEvaluationRequest(**request_payload),
            decision.EvaluationPermit(**result["permit"]),
        )

    def seal_observations(self, request, permit, pairs):
        recipes = []
        for pair in pairs:
            payload = _pair_payload(pair)
            payload.pop("game_id")
            payload.pop("seed")
            recipes.append(payload)
        result = self._admin(
            "seal_observations",
            {
                "request": _wire(request), "permit": _wire(permit),
                "recipes": recipes,
                "substitute_identity": any(pair.game_id == "unrelated-game" for pair in pairs),
            },
        )
        return decision.ObservationReceipt(**result)

    def randomization_plans(self, request):
        return self._randomization_plans.get(_canonical(_wire(request)), ())

    def replication_plan(self, request):
        return self._replication_plans.get(_canonical(_wire(request)))

    def bound_randomizations(self, request, observation):
        return self._admin(
            "bound_randomizations",
            {"request": _wire(request), "observation": _wire(observation)},
        )["randomizations"]

    def test_record_randomization_references(self, request, observation, records):
        return self._admin(
            "test_record_randomization_references",
            {
                "request": _wire(request), "observation": _wire(observation),
                "records": records,
            },
        )["references"]

    def issue_replication(
        self, request, observation, *, mode: str = "paired",
        order_scheme: str = "ABBA", randomization_receipts=(),
    ):
        opaque_records = self.issue_test_records(
            request, observation, mode=mode, order_scheme=order_scheme,
        )
        return self.issue_replication_from_records(
            request, observation, opaque_records,
            randomization_receipts=randomization_receipts,
        )

    def issue_test_records(
        self, request, observation, *, mode: str, variant: str = "valid",
        order_scheme: str = "ABBA",
    ):
        plan = self.replication_plan(request)
        if (
            plan is None or mode != plan["mode"]
            or mode == "blocked" and order_scheme != plan["order_scheme"]
        ):
            raise ValueError("protected evaluation rejected")
        return self._admin(
            "issue_test_records",
            {
                "request": _wire(request), "observation": _wire(observation),
                "variant": variant,
            },
        )["records"]

    def issue_replication_from_records(
        self, request, observation, records, *, randomization_receipts=(),
    ):
        result = self._admin(
            "issue_replication",
            {
                "request": _wire(request), "observation": _wire(observation),
                "records": records,
                "randomization_receipts": list(randomization_receipts),
            },
        )
        return decision.ReplicationReceipt(**result)

    def unrelated_panel_event(self):
        return self._admin("unrelated_event", {})

    def fail_next_randomization_plan(self, group_index: int):
        return self._admin(
            "fail_next_randomization_plan", {"group_index": group_index}
        )

    def verify_completion(self, request, receipt):
        return self.validator().verify(request, receipt)

    def set_fault(self, permit, fault: str):
        return self._admin(
            "set_fault", {"permit_reference": permit.opaque_reference, "fault": fault}
        )

    def status(self, permit):
        return self._admin(
            "status", {"permit_reference": permit.opaque_reference}
        )

    def raw_rpc(self, request: dict):
        response = _raw_rpc(self._endpoint, _canonical(request))
        return {"error": response.get("error")} if not response.get("ok") else response

    def raw_bytes(self, body: bytes):
        response = _raw_rpc(self._endpoint, body)
        return {"error": response.get("error")} if not response.get("ok") else response

    def close(self):
        if self._finalizer.alive:
            try:
                self._admin("shutdown", {})
                self._process.wait(timeout=2)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            self._finalizer()


def _official_pairs(count=18):
    return tuple(_pair(f"protected-{index:02d}", 1000 + index, 0.0, 1.0)
                 for index in range(count))


def _workflow(pairs=None, *, role="official_validation", spec=None, complete=True):
    pairs = tuple(pairs or _official_pairs())
    spec = spec or _spec(candidate_budget=1)
    authority = _ExternalAuthorityFixture()
    handle = authority.register_panel(role, tuple(pair.game_id for pair in pairs))
    request, permit = authority.preregister(
        handle, role=role, candidate_id="candidate-a", control_id="control-a",
        spec_payload=spec.to_canonical_payload(),
    )
    observation = authority.seal_observations(request, permit, pairs)
    replication = authority.issue_replication(request, observation) if complete else None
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


def test_decision_spec_rejects_duplicate_allowed_block_orders_before_preregistration() -> None:
    with pytest.raises(ValueError, match="block orders"):
        _spec(allowed_block_orders=("ABBA", "ABBA"))

    authority = _ExternalAuthorityFixture()
    handle = authority.register_panel(
        "official_validation", tuple(f"withheld-{index}" for index in range(18))
    )
    valid = _spec(candidate_budget=1).to_canonical_payload()
    duplicated = valid | {"allowed_block_orders": ["ABBA", "ABBA"]}
    with pytest.raises(ValueError):
        authority.preregister(
            handle, role="official_validation", candidate_id="candidate-invalid",
            control_id="control", spec_payload=duplicated,
        )
    request, _ = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-valid",
        control_id="control", spec_payload=valid,
    )
    assert request.candidate_id == "candidate-valid"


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
    assert {item for item in dir(client) if not item.startswith("_")} == {"evaluate"}
    with pytest.raises(TypeError):
        vars(client)
    assert client.evaluate.__self__ is client
    assert client.evaluate.__closure__ is None
    assert "_FAKE_SERVERS" not in client.evaluate.__func__.__globals__
    assert not any(
        isinstance(value, _ExternalAuthorityFixture)
        for value in client.evaluate.__func__.__globals__.values()
    )
    assert "protected-" not in repr(client)


def test_test_authority_is_a_non_pickle_subprocess_boundary() -> None:
    source = Path(__file__).read_text(encoding="utf-8")
    assert "multiprocessing" + ".connection" not in source
    workflow = _workflow()
    authority = workflow["authority"]
    assert authority.child_pid != os.getpid()
    assert all(
        getattr(thread, "_target", None) is not authority
        and getattr(getattr(thread, "_target", None), "__self__", None)
        is not authority
        for thread in threading.enumerate()
    )
    helper_source = Path(__file__).with_name("_protected_authority_server.py").read_text(
        encoding="utf-8"
    )
    assert "pickle" not in helper_source
    assert "multiprocessing" not in helper_source
    assert "_protected_authority_server" not in sys.modules
    assert {"_key", "_rows", "_state", "_server"}.isdisjoint(vars(authority))
    process_arguments = json.dumps(authority._process.args)
    assert authority._admin_auth not in process_arguments
    assert authority._evaluation_auth not in process_arguments
    assert authority._validator_auth not in process_arguments


def test_test_authority_rejects_unauthenticated_malformed_and_oversized_json() -> None:
    workflow = _workflow()
    authority = workflow["authority"]
    assert authority.raw_rpc({"version": 1, "operation": "status", "payload": {}})[
        "error"
    ] == "authentication failed"
    assert authority.raw_bytes(b"not-json")["error"] == "invalid request"
    assert authority.raw_bytes(b"{" + b"x" * 300_000)["error"] == "request too large"
    assert authority.raw_rpc({
        "version": 1, "auth": "wrong", "operation": "status", "payload": {},
    })["error"] == "authentication failed"
    assert authority.raw_rpc({
        "version": 1, "auth": authority._admin_auth, "operation": "status",
        "payload": {}, "extra": "smuggled",
    })["error"] == "invalid request"
    assert authority.raw_rpc({
        "version": 1, "auth": authority._evaluation_auth, "operation": "status",
        "payload": {"permit_reference": "none"},
    })["error"] == "operation not authorized"
    assert authority.raw_rpc({
        "version": 1, "auth": authority._admin_auth, "operation": "status",
        "payload": {"permit_reference": "none", "__reduce__": ["os.system", "false"]},
    })["error"] == "invalid status payload"


def test_evaluation_is_one_use_completed_and_downstream_verified() -> None:
    workflow = _workflow()
    receipt = _run(workflow)
    with pytest.raises(decision.ProtectedEvaluationUnavailable):
        decision.validate_aggregate_decision(workflow["request"], receipt)
    report = _validated_report(workflow, receipt)
    assert report["exact_score_delta"] == 1.0
    with pytest.raises(ValueError, match="rejected"):
        _run(workflow)
    tampered_report = json.loads(receipt.canonical_report_json)
    tampered_report["decision"] = "pass-tampered"
    tampered = replace(
        receipt,
        canonical_report_json=json.dumps(
            tampered_report, sort_keys=True, separators=(",", ":"),
            ensure_ascii=True, allow_nan=False,
        ),
    )
    with pytest.raises(ValueError, match="rejected"):
        _validated_report(workflow, tampered)


def test_aggregate_report_schema_rejects_nested_smuggling_and_malformed_fixed_fields() -> None:
    workflow = _workflow()
    receipt = _run(workflow)
    report = json.loads(receipt.canonical_report_json)
    malicious = (
        report | {"wins": True},
        report | {"interval": report["interval"] | {"lower": float("nan")}},
        report | {"seed_robustness": report["seed_robustness"] | {
            "diagnostic": [1, 2, 3],
        }},
        report | {"reliability": report["reliability"] | {
            "innocuous_metric": report["reliability"]["malformed"],
        }},
        report | {"breadth_depth": report["breadth_depth"] | {
            "note": "x" * 10_000,
        }},
        report | {"candidate_budget_alpha": report["candidate_budget_alpha"] | {
            "candidate_budget": 1.0,
        }},
        report | {"wins": report["wins"] + 1},
        report | {"interval": report["interval"] | {"upper": [1.0, 2.0]}},
        report | {"decision": "game-secret-seed-424242-score-123"},
        report | {"decision": "fail"},
        report | {"reliability": {
            "malformed": report["reliability"]["malformed"] | {
                "delta_interval": [0.0, 1.0, 2.0],
            },
        }},
    )
    for candidate in malicious:
        with pytest.raises(ValueError):
            decision._validate_aggregate_only_report(workflow["request"], candidate)
    assert workflow["request"].reliability_metric_names == ("malformed",)
    with pytest.raises(ValueError, match="reliability"):
        decision._validate_aggregate_only_report(
            replace(workflow["request"], reliability_metric_names=("other",)), report
        )


def test_aggregate_receipt_is_canonical_deeply_immutable_and_validation_is_one_use() -> None:
    workflow = _workflow()
    receipt = _run(workflow)
    assert isinstance(receipt.canonical_report_json, str)
    assert receipt.canonical_report_json == json.dumps(
        json.loads(receipt.canonical_report_json),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    report = _validated_report(workflow, receipt)
    with pytest.raises(TypeError):
        report["decision"] = "tampered"
    with pytest.raises(TypeError):
        report["interval"]["lower"] = -999
    with pytest.raises((AttributeError, TypeError)):
        report["reliability"]["malformed"]["delta_interval"].append(9)
    with pytest.raises(ValueError, match="rejected"):
        _validated_report(workflow, receipt)


def test_concurrent_duplicate_completion_verification_has_exactly_one_winner() -> None:
    workflow = _workflow()
    receipt = _run(workflow)
    barrier = threading.Barrier(3)
    reports = []
    errors = []

    def verify() -> None:
        barrier.wait()
        try:
            reports.append(_validated_report(workflow, receipt))
        except ValueError as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=verify) for _ in range(2)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join()
    assert len(reports) == 1
    assert errors == ["protected evaluation rejected"]


def test_receipt_substitution_copy_replay_and_noncanonical_json_fail_closed() -> None:
    workflow = _workflow()
    receipt = _run(workflow)
    report = json.loads(receipt.canonical_report_json)
    report["decision"] = "fail"
    substituted = replace(
        receipt,
        canonical_report_json=json.dumps(
            report, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ),
    )
    with pytest.raises(ValueError, match="rejected"):
        _validated_report(workflow, substituted)

    copied = replace(receipt)
    assert _validated_report(workflow, copied)["decision"] == "pass"
    with pytest.raises(ValueError, match="rejected"):
        _validated_report(workflow, receipt)

    with pytest.raises(ValueError, match="canonical"):
        decision.AggregateDecisionReceipt("completion", "tag", '{ "decision":"fail" }')
    with pytest.raises(ValueError, match="invalid"):
        decision.AggregateDecisionReceipt("completion", "tag", '{"value":NaN}')


def test_completion_failure_burns_attempt_without_creating_verifiable_receipt() -> None:
    workflow = _workflow()
    workflow["authority"].set_fault(workflow["permit"], "completion")
    with pytest.raises(RuntimeError, match="completion failure"):
        _run(workflow)
    status = workflow["authority"].status(workflow["permit"])
    assert status["permit_state"] == "consumed"
    assert status["completion_count"] == 0
    assert status["last_event"]["action"] == "consume_evaluation"
    with pytest.raises(ValueError, match="rejected"):
        _run(workflow)


def test_external_verification_precedes_report_schema_parsing() -> None:
    workflow = _workflow()
    receipt = decision.AggregateDecisionReceipt(
        "completion-untrusted", "tag-untrusted", '{"decision":"fail"}'
    )
    calls = []

    class AuthoritativeVerifier:
        __slots__ = ()

        def verify(self, request, supplied):
            calls.append((request, supplied))
            return supplied.canonical_report_json

    with pytest.raises(ValueError, match="aggregate"):
        decision.validate_aggregate_decision(
            workflow["request"], receipt, validator=AuthoritativeVerifier()
        )
    assert calls == [(workflow["request"], receipt)]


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
    assert workflow["authority"].status(workflow["permit"])["completion_count"] == 1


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
    authority = _ExternalAuthorityFixture()
    identities = tuple(f"official-{index}" for index in range(count))
    handle = authority.register_panel("official_validation", identities)
    with pytest.raises(ValueError, match="panel registration"):
        authority.preregister(
            handle, role="official_validation", candidate_id="candidate",
            control_id="control",
            spec_payload=_spec(candidate_budget=1).to_canonical_payload(),
        )


def test_observation_seal_rejects_identity_substitution_without_stranding_retry() -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    spec = _spec(candidate_budget=1)
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-substitution",
        control_id="control", spec_payload=spec.to_canonical_payload(),
    )
    substituted = list(pairs)
    substituted[-1] = _pair("unrelated-game", 9999, 0.0, 1.0)
    with pytest.raises(ValueError, match="rejected"):
        authority._admin(
            "seal_observations",
            {
                "request": _wire(request),
                "permit": _wire(permit),
                "recipes": _score_recipes(substituted),
                "substitute_identity": True,
            },
        )
    assert authority.status(permit)["permit_state"] == "authorized"

    valid = authority._admin(
        "seal_observations",
        {
            "request": _wire(request),
            "permit": _wire(permit),
            "recipes": _score_recipes(pairs),
            "substitute_identity": False,
        },
    )
    assert decision.ObservationReceipt(**valid).opaque_reference
    assert authority.status(permit)["permit_state"] == "observed"


def test_observation_seal_requires_exact_authenticated_permit_before_state_change() -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-permit",
        control_id="control", spec_payload=_spec(candidate_budget=1).to_canonical_payload(),
    )
    other_handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    other_request, other_permit = authority.preregister(
        other_handle, role="official_validation", candidate_id="other-candidate",
        control_id="control", spec_payload=_spec(candidate_budget=1).to_canonical_payload(),
    )
    base = {
        "request": _wire(request), "recipes": _score_recipes(pairs),
        "substitute_identity": False,
    }
    with pytest.raises(ValueError):
        authority._admin("seal_observations", base)
    for invalid_permit in (
        replace(permit, authorization_tag="0" * 64),
        other_permit,
    ):
        with pytest.raises(ValueError, match="rejected"):
            authority._admin(
                "seal_observations", base | {"permit": _wire(invalid_permit)}
            )
        assert authority.status(permit)["permit_state"] == "authorized"
        assert authority.status(other_permit)["permit_state"] == "authorized"

    sealed = authority._admin(
        "seal_observations", base | {"permit": _wire(permit)}
    )
    assert decision.ObservationReceipt(**sealed).opaque_reference
    assert authority.status(permit)["permit_state"] == "observed"


def test_panel_handle_and_role_cannot_be_substituted_at_preregistration() -> None:
    authority = _ExternalAuthorityFixture()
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

    authority = _ExternalAuthorityFixture()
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
    authority = _ExternalAuthorityFixture()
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
    authority = _ExternalAuthorityFixture()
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
    observation = authority.seal_observations(request, permit, pairs)
    replication = authority.issue_replication(request, observation)
    receipt = evaluate_blocked_delta(
        request, permit, observation, replication, service=authority.client()
    )
    assert request.decision_spec_sha256 == original_hash
    assert authority.verify_completion(request, receipt) == receipt.canonical_report_json


def test_completion_event_binds_report_and_all_decision_dimensions() -> None:
    workflow = _workflow()
    receipt = _run(workflow)
    event = workflow["authority"].status(workflow["permit"])["last_event"]
    assert event["action"] == "evaluation_complete"
    assert event["report_digest"] == hashlib.sha256(
        receipt.canonical_report_json.encode("ascii")
    ).hexdigest()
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
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel("official_validation", tuple(p.game_id for p in pairs))
    with pytest.raises(ValueError, match="candidate budget.*one"):
        authority.preregister(
            handle, role="official_validation", candidate_id="candidate",
            control_id="control", spec_payload=_spec().to_canonical_payload(),
        )


@pytest.mark.parametrize("receipt_name", ["observation", "replication"])
def test_forged_evidence_tag_rejects_without_consuming_and_valid_retry_succeeds(
    receipt_name,
) -> None:
    workflow = _workflow()
    corrupted = replace(workflow[receipt_name], authorization_tag="0" * 64)
    with pytest.raises(ValueError, match="rejected"):
        _run(workflow, **{receipt_name: corrupted})
    status = workflow["authority"].status(workflow["permit"])
    assert status["permit_state"] == "replicated"
    assert status["completion_count"] == 0

    receipt = _run(workflow)
    assert _validated_report(workflow, receipt)["decision"] == "pass"


def test_compute_failure_still_consumes_without_completion() -> None:
    workflow = _workflow()
    workflow["authority"].set_fault(workflow["permit"], "compute")
    with pytest.raises(RuntimeError, match="synthetic computation failure"):
        _run(workflow)
    status = workflow["authority"].status(workflow["permit"])
    assert status["permit_state"] == "consumed"
    assert status["last_event"]["action"] == "consume_evaluation"
    assert status["completion_count"] == 0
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
                '{"rows":[{"candidate_score":123.0,"game_id":"secret"}]}',
            )

    with pytest.raises(ValueError, match="aggregate"):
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
    arms = ("candidate", "control", "candidate", "control")
    order_receipt = decision.RandomizationReceipt("randomization-local", "tag-local")
    records = tuple(
        _attested_record(
            run_id=f"random-{index}", game_token="block-game", seed=9, arm=arm,
            endpoint_id=f"endpoint-{index}", restart_id=f"restart-{index}",
            schedule_id="random-schedule", order_position=index,
            order_scheme="randomized", requested_seed=None, server_seed_echo=None,
            request_payload_sha256=hashlib.sha256(str(index).encode()).hexdigest(),
            randomization_receipt=order_receipt.opaque_reference,
        )
        for index, arm in enumerate(arms)
    )
    with pytest.raises(ValueError, match="randomization receipts|independent randomized"):
        decision._validate_replication_records(
            records, required_mode="blocked", allowed_block_orders=("randomized",),
            verify_attestation=_valid_attestation,
        )
    assert decision._validate_replication_records(
        records, required_mode="blocked", allowed_block_orders=("randomized",),
        verify_attestation=_valid_attestation,
        randomization_receipts={"random-schedule": order_receipt},
        verify_randomization=lambda receipt, schedule, realized: (
            receipt == order_receipt and schedule == "random-schedule" and realized == arms
        ),
    )[0] == "blocked"
    with pytest.raises(ValueError, match="randomization receipt"):
        decision._validate_replication_records(
            (replace(records[0], randomization_receipt=None), *records[1:]),
            required_mode="blocked", allowed_block_orders=("randomized",),
            verify_attestation=lambda unused: True,
            randomization_receipts={"random-schedule": order_receipt},
            verify_randomization=lambda receipt, schedule, realized: True,
        )
    with pytest.raises(ValueError, match="randomization receipt"):
        decision._validate_replication_records(
            (replace(records[0], randomization_receipt="other-plan"), *records[1:]),
            required_mode="blocked", allowed_block_orders=("randomized",),
            verify_attestation=lambda unused: True,
            randomization_receipts={"random-schedule": order_receipt},
            verify_randomization=lambda receipt, schedule, realized: True,
        )
    with pytest.raises(ValueError, match="frozen block order"):
        decision._validate_replication_records(
            records, required_mode="blocked", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
            randomization_receipts={"random-schedule": order_receipt},
            verify_randomization=lambda receipt, schedule, realized: True,
        )


def test_replication_receipt_map_is_globally_exact_for_every_mode() -> None:
    paired = _paired_records((_pair("paired", 1, 0.0, 1.0),))
    extra = decision.RandomizationReceipt("unused", "unused-tag")
    paired_with_smuggled_reference = tuple(
        replace(record, randomization_receipt="smuggled") for record in paired
    )
    with pytest.raises(ValueError, match="randomization receipt"):
        decision._validate_replication_records(
            paired_with_smuggled_reference, required_mode="paired",
            allowed_block_orders=("ABBA",), verify_attestation=lambda unused: True,
        )
    with pytest.raises(ValueError, match="randomization receipts"):
        decision._validate_replication_records(
            paired, required_mode="paired", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
            randomization_receipts={"unused-schedule": extra},
            verify_randomization=lambda receipt, schedule, arms: True,
        )

    abba = tuple(
        _attested_record(
            run_id=f"abba-{index}", game_token="abba-game", seed=2, arm=arm,
            endpoint_id=f"abba-endpoint-{index}",
            restart_id=f"abba-restart-{index}", schedule_id="abba-schedule",
            order_position=index, order_scheme="ABBA", requested_seed=None,
            server_seed_echo=None, request_payload_sha256=f"{index + 1:064x}",
            randomization_receipt=None,
        )
        for index, arm in enumerate(("control", "candidate", "candidate", "control"))
    )
    abba_with_smuggled_reference = tuple(
        replace(record, randomization_receipt="smuggled") for record in abba
    )
    with pytest.raises(ValueError, match="randomization receipt"):
        decision._validate_replication_records(
            abba_with_smuggled_reference, required_mode="blocked",
            allowed_block_orders=("ABBA",), verify_attestation=lambda unused: True,
        )
    with pytest.raises(ValueError, match="randomization receipts"):
        decision._validate_replication_records(
            abba, required_mode="blocked", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
            randomization_receipts={"unused-schedule": extra},
            verify_randomization=lambda receipt, schedule, arms: True,
        )


def test_randomized_receipts_require_exact_schedules_and_globally_unique_references() -> None:
    shared = decision.RandomizationReceipt("shared-reference", "shared-tag")
    records = tuple(
        _attested_record(
            run_id=f"run-{game}-{index}", game_token=f"game-{game}", seed=game,
            arm=arm, endpoint_id=f"endpoint-{game}-{index}",
            restart_id=f"restart-{game}-{index}", schedule_id=f"schedule-{game}",
            order_position=index, order_scheme="randomized", requested_seed=None,
            server_seed_echo=None,
            request_payload_sha256=hashlib.sha256(f"{game}-{index}".encode()).hexdigest(),
            randomization_receipt=shared.opaque_reference,
        )
        for game in (1, 2)
        for index, arm in enumerate(("candidate", "control", "candidate", "control"))
    )
    with pytest.raises(ValueError, match="randomization receipts"):
        decision._validate_replication_records(
            records, required_mode="blocked", allowed_block_orders=("randomized",),
            verify_attestation=_valid_attestation,
            randomization_receipts={"schedule-1": shared, "schedule-2": shared},
            verify_randomization=lambda receipt, schedule, arms: True,
        )

    reused_schedule_records = tuple(
        replace(
            record, schedule_id="shared-schedule",
            randomization_receipt=shared.opaque_reference,
        )
        for record in records
    )
    with pytest.raises(ValueError, match="randomized schedule"):
        decision._validate_replication_records(
            reused_schedule_records, required_mode="blocked",
            allowed_block_orders=("randomized",), verify_attestation=lambda unused: True,
            randomization_receipts={"shared-schedule": shared},
            verify_randomization=lambda receipt, schedule, arms: True,
        )

    unique = {
        "schedule-1": decision.RandomizationReceipt("reference-1", "tag-1"),
        "schedule-2": decision.RandomizationReceipt("reference-2", "tag-2"),
        "extra-schedule": decision.RandomizationReceipt("reference-3", "tag-3"),
    }
    unique_records = tuple(
        replace(record, randomization_receipt=unique[record.schedule_id].opaque_reference)
        for record in records
    )
    with pytest.raises(ValueError, match="randomization receipts"):
        decision._validate_replication_records(
            unique_records, required_mode="blocked",
            allowed_block_orders=("randomized",), verify_attestation=lambda unused: True,
            randomization_receipts=unique,
            verify_randomization=lambda receipt, schedule, arms: True,
        )


def test_paired_groups_cannot_reuse_a_schedule_owner() -> None:
    records = _paired_records((
        _pair("paired-game-a", 31, 0.0, 1.0),
        _pair("paired-game-b", 32, 0.0, 1.0),
    ))
    shared_schedule = tuple(
        _attested_record(**{
            **_run_body(record),
            "schedule_id": "shared-paired-schedule",
        })
        for record in records
    )

    with pytest.raises(ValueError, match="schedule.*game/seed"):
        decision._validate_replication_records(
            shared_schedule, required_mode="paired", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
        )

    assert decision._validate_replication_records(
        records, required_mode="paired", allowed_block_orders=("ABBA",),
        verify_attestation=_valid_attestation,
    )[0] == "paired"


def test_abba_groups_cannot_reuse_a_schedule_owner() -> None:
    def group(game: str, seed: int, schedule: str, offset: int):
        return tuple(
            _attested_record(
                run_id=f"abba-{game}-{index}", game_token=game, seed=seed, arm=arm,
                endpoint_id=f"abba-endpoint-{offset + index}",
                restart_id=f"abba-restart-{offset + index}", schedule_id=schedule,
                order_position=index, order_scheme="ABBA", requested_seed=None,
                server_seed_echo=None,
                request_payload_sha256=hashlib.sha256(
                    f"{game}-{index}".encode()
                ).hexdigest(),
                randomization_receipt=None,
            )
            for index, arm in enumerate(("control", "candidate", "candidate", "control"))
        )

    shared = (
        *group("abba-game-a", 41, "shared-abba-schedule", 0),
        *group("abba-game-b", 42, "shared-abba-schedule", 4),
    )
    with pytest.raises(ValueError, match="schedule.*game/seed"):
        decision._validate_replication_records(
            shared, required_mode="blocked", allowed_block_orders=("ABBA",),
            verify_attestation=_valid_attestation,
        )

    distinct = (
        *group("abba-game-a", 41, "abba-schedule-a", 0),
        *group("abba-game-b", 42, "abba-schedule-b", 4),
    )
    assert decision._validate_replication_records(
        distinct, required_mode="blocked", allowed_block_orders=("ABBA",),
        verify_attestation=_valid_attestation,
    )[0] == "blocked"


def test_mixed_abba_and_randomized_groups_cannot_reuse_a_schedule_owner() -> None:
    receipt = decision.RandomizationReceipt("mixed-reference", "mixed-tag")

    def group(game: str, seed: int, scheme: str, offset: int):
        arms = (
            ("control", "candidate", "candidate", "control")
            if scheme == "ABBA"
            else ("candidate", "control", "candidate", "control")
        )
        return tuple(
            _attested_record(
                run_id=f"mixed-{game}-{index}", game_token=game, seed=seed, arm=arm,
                endpoint_id=f"mixed-endpoint-{offset + index}",
                restart_id=f"mixed-restart-{offset + index}",
                schedule_id="shared-mixed-schedule", order_position=index,
                order_scheme=scheme, requested_seed=None, server_seed_echo=None,
                request_payload_sha256=hashlib.sha256(
                    f"{game}-{index}".encode()
                ).hexdigest(),
                randomization_receipt=(
                    receipt.opaque_reference if scheme == "randomized" else None
                ),
            )
            for index, arm in enumerate(arms)
        )

    records = (
        *group("mixed-abba", 51, "ABBA", 0),
        *group("mixed-randomized", 52, "randomized", 4),
    )
    with pytest.raises(ValueError, match="schedule.*game/seed"):
        decision._validate_replication_records(
            records, required_mode="blocked",
            allowed_block_orders=("ABBA", "randomized"),
            verify_attestation=_valid_attestation,
            randomization_receipts={"shared-mixed-schedule": receipt},
            verify_randomization=lambda value, schedule, arms: (
                value == receipt
                and schedule == "shared-mixed-schedule"
                and arms == ("candidate", "control", "candidate", "control")
            ),
        )


@pytest.mark.parametrize(
    ("mode", "variant", "order_scheme"),
    [
        ("paired", "forged", "ABBA"),
        ("paired", "wrong_seed", "ABBA"),
        ("blocked", "confounded", "ABBA"),
        ("blocked", "wrong_order", "ABBA"),
    ],
)
def test_protected_replication_rejects_invalid_child_owned_provenance(
    mode, variant, order_scheme
) -> None:
    workflow = _workflow(spec=_spec(
        candidate_budget=1, replication_requirement=mode,
        allowed_block_orders=(order_scheme,),
    ), complete=False)
    records = workflow["authority"].issue_test_records(
        workflow["request"], workflow["observation"], mode=mode,
        variant=variant, order_scheme=order_scheme,
    )
    with pytest.raises(ValueError):
        workflow["authority"].issue_replication_from_records(
            workflow["request"], workflow["observation"], records,
        )


def test_protected_replication_rejects_empty_and_forged_record_receipts() -> None:
    workflow = _workflow(complete=False)
    with pytest.raises(ValueError):
        workflow["authority"].issue_replication_from_records(
            workflow["request"], workflow["observation"], [],
        )
    records = workflow["authority"].issue_test_records(
        workflow["request"], workflow["observation"], mode="paired",
    )
    assert records and all(
        set(record) == {"opaque_reference", "authorization_tag"}
        for record in records
    )
    assert not any(
        f'"{key}"' in json.dumps(records)
        for key in ("game_token", "seed", "run_id", "endpoint_id", "attestation")
    )
    forged = [dict(record) for record in records]
    forged[0]["authorization_tag"] = "0" * 64
    with pytest.raises(ValueError):
        workflow["authority"].issue_replication_from_records(
            workflow["request"], workflow["observation"], forged,
        )


def test_protected_replication_record_boundary_is_exact_bounded_and_observation_bound() -> None:
    workflow = _workflow(complete=False)
    records = workflow["authority"].issue_test_records(
        workflow["request"], workflow["observation"], mode="paired",
    )
    smuggled = [dict(record) for record in records]
    smuggled[0]["record"] = {"game_token": "should-never-cross-the-boundary"}
    with pytest.raises(ValueError):
        workflow["authority"].issue_replication_from_records(
            workflow["request"], workflow["observation"], smuggled,
        )
    with pytest.raises(ValueError):
        workflow["authority"].issue_replication_from_records(
            workflow["request"], workflow["observation"], records * 3,
        )

    with pytest.raises(ValueError):
        workflow["authority"].seal_observations(
            workflow["request"], workflow["permit"], workflow["pairs"],
        )


def test_protected_replication_randomization_boundary_is_exact() -> None:
    workflow = _randomized_workflow()
    records = workflow["records"]
    receipt_entry = workflow["randomizations"][0]
    with pytest.raises(ValueError):
        workflow["authority"].issue_replication_from_records(
            workflow["request"], workflow["observation"], records,
            randomization_receipts=[{
                "schedule": receipt_entry["schedule"],
                "receipt": receipt_entry["receipt"],
                "unexpected": True,
            }],
        )


def test_protected_randomized_block_rejects_missing_randomization_receipts() -> None:
    workflow = _randomized_workflow()
    with pytest.raises(ValueError):
        workflow["authority"].issue_replication_from_records(
            workflow["request"], workflow["observation"], workflow["records"],
        )


def test_protected_randomized_block_validates_complete_child_attestation_set() -> None:
    workflow = _randomized_workflow()
    replication = workflow["authority"].issue_replication_from_records(
        workflow["request"], workflow["observation"], workflow["records"],
        randomization_receipts=workflow["randomizations"],
    )
    receipt = evaluate_blocked_delta(
        workflow["request"], workflow["permit"], workflow["observation"],
        replication, service=workflow["authority"].client(),
    )
    report = decision.validate_aggregate_decision(
        workflow["request"], receipt, validator=workflow["authority"].validator(),
    )
    assert report["replication"] == {"mode": "blocked", "verified": True}


def _randomized_workflow():
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    spec = _spec(
        candidate_budget=1, replication_requirement="blocked",
        allowed_block_orders=("randomized",),
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-randomized",
        control_id="control", spec_payload=spec.to_canonical_payload(),
    )
    plans = authority.randomization_plans(request)
    assert len(plans) == len(pairs)
    observation = authority.seal_observations(request, permit, pairs)
    randomizations = authority.bound_randomizations(request, observation)
    records = authority.issue_test_records(
        request, observation, mode="blocked", order_scheme="randomized",
    )
    return {
        "authority": authority, "pairs": pairs, "request": request, "permit": permit,
        "plans": plans, "observation": observation,
        "randomizations": randomizations, "records": records,
    }


def test_randomization_is_child_chosen_and_preregistered_before_observation() -> None:
    workflow = _randomized_workflow()
    plans = workflow["plans"]
    assert all(set(plan) == {"group_index", "schedule", "arms", "opaque_reference"}
               for plan in plans)
    assert all(
        tuple(plan["arms"]).count("control") == 2
        and tuple(plan["arms"]).count("candidate") == 2
        for plan in plans
    )
    assert len({plan["schedule"] for plan in plans}) == len(plans)
    plan_bindings = {
        plan["schedule"]: plan["opaque_reference"] for plan in plans
    }
    assert {
        item["schedule"]: item["receipt"]["opaque_reference"]
        for item in workflow["randomizations"]
    } == plan_bindings
    with pytest.raises(ValueError):
        workflow["authority"]._admin(
            "issue_randomization",
            {"schedule": "caller-schedule", "arms": ["control"] * 4},
        )


def test_failed_plan_generation_does_not_consume_preregistered_finalist_slot() -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    spec = _spec(
        candidate_budget=1, replication_requirement="blocked",
        allowed_block_orders=("randomized",),
    )
    authority.fail_next_randomization_plan(5)
    with pytest.raises(RuntimeError, match="synthetic randomization plan failure"):
        authority.preregister(
            handle, role="official_validation", candidate_id="candidate-failed",
            control_id="control", spec_payload=spec.to_canonical_payload(),
        )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-retry",
        control_id="control", spec_payload=spec.to_canonical_payload(),
    )
    assert len(authority.randomization_plans(request)) == len(pairs)


def test_randomization_reference_is_in_every_attested_run_record() -> None:
    workflow = _randomized_workflow()
    references = workflow["authority"].test_record_randomization_references(
        workflow["request"], workflow["observation"], workflow["records"],
    )
    expected = {
        item["receipt"]["opaque_reference"] for item in workflow["randomizations"]
    }
    assert len(references) == len(workflow["pairs"]) * 4
    assert set(references) == expected
    assert all(reference in expected for reference in references)


@pytest.mark.parametrize(
    "variant",
    ["missing_randomization_reference", "schedule_substitution", "arm_substitution"],
)
def test_randomization_binding_rejects_missing_schedule_or_arm_substitution(variant) -> None:
    workflow = _randomized_workflow()
    records = workflow["authority"].issue_test_records(
        workflow["request"], workflow["observation"], mode="blocked",
        order_scheme="randomized", variant=variant,
    )
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        workflow["authority"].issue_replication_from_records(
            workflow["request"], workflow["observation"], records,
            randomization_receipts=workflow["randomizations"],
        )


def test_randomization_receipts_reject_cross_request_and_cross_observation() -> None:
    authority = _ExternalAuthorityFixture()

    def setup(candidate_id):
        pairs = _official_pairs()
        handle = authority.register_panel(
            "official_validation", tuple(pair.game_id for pair in pairs)
        )
        spec = _spec(
            candidate_budget=1, replication_requirement="blocked",
            allowed_block_orders=("randomized",),
        )
        request, permit = authority.preregister(
            handle, role="official_validation", candidate_id=candidate_id,
            control_id="control", spec_payload=spec.to_canonical_payload(),
        )
        observation = authority.seal_observations(request, permit, pairs)
        randomizations = authority.bound_randomizations(request, observation)
        records = authority.issue_test_records(
            request, observation, mode="blocked", order_scheme="randomized",
        )
        return {
            "authority": authority, "pairs": pairs, "request": request,
            "permit": permit,
            "observation": observation, "randomizations": randomizations,
            "records": records,
        }

    first = setup("candidate-first")
    second = setup("candidate-second")
    cross_request_receipts = [
        {"schedule": target["schedule"], "receipt": source["receipt"]}
        for source, target in zip(first["randomizations"], second["randomizations"])
    ]
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        authority.issue_replication_from_records(
            second["request"], second["observation"], second["records"],
            randomization_receipts=cross_request_receipts,
        )
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        authority.seal_observations(
            second["request"], second["permit"], second["pairs"],
        )


def test_randomization_receipts_are_atomically_consumed_once() -> None:
    workflow = _randomized_workflow()
    barrier = threading.Barrier(3)
    outcomes = []

    def mint_replication():
        barrier.wait()
        try:
            result = workflow["authority"].issue_replication_from_records(
                workflow["request"], workflow["observation"], workflow["records"],
                randomization_receipts=workflow["randomizations"],
            )
            outcomes.append(("ok", result.opaque_reference))
        except ValueError:
            outcomes.append(("rejected", None))

    threads = [threading.Thread(target=mint_replication) for _ in range(2)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=5)
    assert sorted(outcome for outcome, unused in outcomes) == ["ok", "rejected"]
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        workflow["authority"].issue_replication_from_records(
            workflow["request"], workflow["observation"], workflow["records"],
            randomization_receipts=workflow["randomizations"],
        )


def test_observation_cannot_be_sealed_for_a_guessed_unregistered_request() -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    spec = _spec(candidate_budget=1)
    guessed = decision.ProtectedEvaluationRequest(
        panel_reference=handle.opaque_panel_id,
        panel_commitment=handle.keyed_commitment,
        panel_role="official_validation",
        expected_game_count=18,
        candidate_id="guessed-candidate",
        control_id="guessed-control",
        attempt=1,
        decision_spec_sha256=spec.sha256,
        authorized_alpha=spec.familywise_alpha,
        reliability_metric_names=("malformed",),
    )
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        authority.seal_observations(
            guessed, decision.EvaluationPermit("guessed", "0" * 64), pairs
        )


def test_only_one_observation_can_be_sealed_even_if_recipes_conflict() -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-once",
        control_id="control", spec_payload=_spec(candidate_budget=1).to_canonical_payload(),
    )
    first = authority.seal_observations(request, permit, pairs)
    contradictory = tuple(
        replace(pair, control_score=10.0, candidate_score=0.0) for pair in pairs
    )
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        authority.seal_observations(request, permit, contradictory)
    records = authority.issue_test_records(request, first, mode="paired")
    authority.issue_replication_from_records(request, first, records)


def test_observation_issuance_is_atomic_and_exactly_one_concurrent_call_wins() -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-race",
        control_id="control", spec_payload=_spec(candidate_budget=1).to_canonical_payload(),
    )
    barrier = threading.Barrier(3)
    outcomes = []

    def seal(candidate_score):
        barrier.wait()
        try:
            rows = tuple(replace(pair, candidate_score=candidate_score) for pair in pairs)
            receipt = authority.seal_observations(request, permit, rows)
            outcomes.append(("ok", receipt))
        except ValueError:
            outcomes.append(("rejected", None))

    threads = [
        threading.Thread(target=seal, args=(1.0,)),
        threading.Thread(target=seal, args=(-1.0,)),
    ]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=5)
    assert sorted(outcome for outcome, unused in outcomes) == ["ok", "rejected"]


def test_failed_observation_and_replication_do_not_strand_valid_path() -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-retry",
        control_id="control", spec_payload=_spec(candidate_budget=1).to_canonical_payload(),
    )
    invalid_recipes = []
    for pair in pairs:
        recipe = _pair_payload(pair)
        recipe.pop("game_id")
        recipe.pop("seed")
        invalid_recipes.append(recipe)
    invalid_recipes[0]["candidate_score"] = "not-a-number"
    with pytest.raises(ValueError):
        authority._admin("seal_observations", {
            "request": _wire(request), "permit": _wire(permit),
            "recipes": invalid_recipes,
            "substitute_identity": False,
        })
    observation = authority.seal_observations(request, permit, pairs)
    invalid = authority.issue_test_records(
        request, observation, mode="paired", variant="wrong_seed",
    )
    with pytest.raises(ValueError):
        authority.issue_replication_from_records(request, observation, invalid)
    valid = authority.issue_test_records(request, observation, mode="paired")
    authority.issue_replication_from_records(request, observation, valid)


@pytest.mark.parametrize(
    ("requirement", "orders"),
    [
        ("paired", ("ABBA",)),
        ("blocked", ("ABBA",)),
        ("blocked", ("randomized",)),
    ],
)
def test_only_one_replication_certificate_can_be_issued(requirement, orders) -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id=f"candidate-{requirement}",
        control_id="control", spec_payload=_spec(
            candidate_budget=1, replication_requirement=requirement,
            allowed_block_orders=orders,
        ).to_canonical_payload(),
    )
    observation = authority.seal_observations(request, permit, pairs)
    mode = "paired" if requirement == "paired" else "blocked"
    scheme = orders[0]
    records = authority.issue_test_records(
        request, observation, mode=mode, order_scheme=scheme,
    )
    randomizations = (
        authority.bound_randomizations(request, observation)
        if scheme == "randomized" else ()
    )
    authority.issue_replication_from_records(
        request, observation, records, randomization_receipts=randomizations,
    )
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        authority.issue_replication_from_records(
            request, observation, records,
            randomization_receipts=randomizations,
        )


@pytest.mark.parametrize(
    ("requirement", "mode", "scheme"),
    [("paired", "paired", "ABBA"), ("blocked", "blocked", "ABBA")],
)
def test_replication_issuance_is_atomic_for_nonrandomized_plans(
    requirement, mode, scheme,
) -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id=f"race-{requirement}",
        control_id="control", spec_payload=_spec(
            candidate_budget=1, replication_requirement=requirement,
            allowed_block_orders=("ABBA",),
        ).to_canonical_payload(),
    )
    observation = authority.seal_observations(request, permit, pairs)
    records = authority.issue_test_records(
        request, observation, mode=mode, order_scheme=scheme,
    )
    barrier = threading.Barrier(3)
    outcomes = []

    def issue():
        barrier.wait()
        try:
            receipt = authority.issue_replication_from_records(
                request, observation, records,
            )
            outcomes.append(("ok", receipt.opaque_reference))
        except ValueError:
            outcomes.append(("rejected", None))

    threads = [threading.Thread(target=issue) for _ in range(2)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=5)
    assert sorted(outcome for outcome, unused in outcomes) == ["ok", "rejected"]


def test_mixed_allowed_orders_are_child_committed_before_observation() -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-mixed",
        control_id="control", spec_payload=_spec(
            candidate_budget=1, replication_requirement="blocked",
            allowed_block_orders=("ABBA", "randomized"),
        ).to_canonical_payload(),
    )
    plan = authority.replication_plan(request)
    assert plan is not None
    assert set(plan) == {"mode", "order_scheme", "groups"}
    assert plan["mode"] == "blocked"
    assert plan["order_scheme"] in {"ABBA", "randomized"}
    assert len(plan["groups"]) == len(pairs)
    observation = authority.seal_observations(request, permit, pairs)
    with pytest.raises(ValueError):
        authority._admin("issue_test_records", {
            "request": _wire(request), "observation": _wire(observation),
            "variant": "valid", "mode": "blocked", "order_scheme": "ABBA",
        })
    records = authority.issue_test_records(
        request, observation, mode="blocked", order_scheme=plan["order_scheme"],
    )
    opposite = "randomized" if plan["order_scheme"] == "ABBA" else "ABBA"
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        authority.issue_test_records(
            request, observation, mode="blocked", order_scheme=opposite,
        )
    randomizations = (
        authority.bound_randomizations(request, observation)
        if plan["order_scheme"] == "randomized" else ()
    )
    authority.issue_replication_from_records(
        request, observation, records, randomization_receipts=randomizations,
    )


def test_either_replication_mode_is_child_committed_before_observation() -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-either",
        control_id="control", spec_payload=_spec(
            candidate_budget=1, replication_requirement="either",
            allowed_block_orders=("ABBA", "randomized"),
        ).to_canonical_payload(),
    )
    plan = authority.replication_plan(request)
    assert plan["mode"] in {"paired", "blocked"}
    if plan["mode"] == "paired":
        assert plan["order_scheme"] == "matched"
    else:
        assert plan["order_scheme"] in {"ABBA", "randomized"}
    observation = authority.seal_observations(request, permit, pairs)
    opposite_mode = "blocked" if plan["mode"] == "paired" else "paired"
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        authority.issue_test_records(
            request, observation, mode=opposite_mode,
            order_scheme="ABBA",
        )
    records = authority.issue_test_records(
        request, observation, mode=plan["mode"],
        order_scheme=(
            plan["order_scheme"] if plan["mode"] == "blocked" else "ABBA"
        ),
    )
    randomizations = (
        authority.bound_randomizations(request, observation)
        if plan["order_scheme"] == "randomized" else ()
    )
    authority.issue_replication_from_records(
        request, observation, records, randomization_receipts=randomizations,
    )


def test_mixed_order_replication_cannot_issue_competing_cross_scheme_receipts() -> None:
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-cross-scheme",
        control_id="control", spec_payload=_spec(
            candidate_budget=1, replication_requirement="blocked",
            allowed_block_orders=("ABBA", "randomized"),
        ).to_canonical_payload(),
    )
    plan = authority.replication_plan(request)
    observation = authority.seal_observations(request, permit, pairs)
    records = authority.issue_test_records(
        request, observation, mode="blocked", order_scheme=plan["order_scheme"],
    )
    opposite = "randomized" if plan["order_scheme"] == "ABBA" else "ABBA"
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        authority.issue_test_records(
            request, observation, mode="blocked", order_scheme=opposite,
        )
    randomizations = (
        authority.bound_randomizations(request, observation)
        if plan["order_scheme"] == "randomized" else ()
    )
    authority.issue_replication_from_records(
        request, observation, records, randomization_receipts=randomizations,
    )


def test_protected_replication_enforces_frozen_mode_and_reports_validated_mode() -> None:
    paired = _workflow(spec=_spec(candidate_budget=1, replication_requirement="paired"))
    paired_receipt = _run(paired)
    assert _validated_report(paired, paired_receipt)["replication"]["mode"] == "paired"

    blocked_spec = _spec(
        candidate_budget=1, replication_requirement="blocked",
        allowed_block_orders=("ABBA",),
    )
    authority = _ExternalAuthorityFixture()
    pairs = _official_pairs()
    handle = authority.register_panel(
        "official_validation", tuple(pair.game_id for pair in pairs)
    )
    request, permit = authority.preregister(
        handle, role="official_validation", candidate_id="candidate-blocked",
        control_id="control", spec_payload=blocked_spec.to_canonical_payload(),
    )
    observation = authority.seal_observations(request, permit, pairs)
    blocked_records = authority.issue_test_records(
        request, observation, mode="blocked", order_scheme="ABBA",
    )
    replication = authority.issue_replication_from_records(
        request, observation, blocked_records,
    )
    receipt = evaluate_blocked_delta(
        request, permit, observation, replication, service=authority.client(),
    )
    report = decision.validate_aggregate_decision(
        request, receipt, validator=authority.validator(),
    )
    assert report["replication"]["mode"] == "blocked"

    paired_only = _workflow(
        spec=_spec(candidate_budget=1, replication_requirement="paired")
    )
    with pytest.raises(ValueError, match="protected evaluation rejected"):
        paired_only["authority"].issue_test_records(
            paired_only["request"], paired_only["observation"], mode="blocked",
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
        1, "a" * 64, 0.05, ("malformed",),
    )
    permit = decision.EvaluationPermit("permit", "tag")
    observation = decision.ObservationReceipt("observation", "tag")
    replication = decision.ReplicationReceipt("replication", "tag")
    with pytest.raises(decision.ProtectedEvaluationUnavailable):
        evaluate_blocked_delta(request, permit, observation, replication)
    receipt = decision.AggregateDecisionReceipt(
        "completion", "tag", '{"decision":"fail"}'
    )
    with pytest.raises(decision.ProtectedEvaluationUnavailable):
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
        reliability_metric_names=("malformed",),
    )
    values = (
        request,
        decision.EvaluationPermit("permit_random", "tag_random"),
        decision.ObservationReceipt("observation_random", "tag_random"),
        decision.ReplicationReceipt("replication_random", "tag_random"),
        decision.AggregateDecisionReceipt(
            "completion_random", "tag_random", '{"decision":"fail"}'
        ),
    )
    forbidden = {"rows", "scores", "backend", "capability", "key", "issuer"}
    for value in values:
        with pytest.raises(TypeError):
            vars(value)
        assert forbidden.isdisjoint({name.lstrip("_") for name in dir(value)})
    assert set(decision.AggregateDecisionReceipt.__dataclass_fields__) == {
        "completion_reference", "authorization_tag", "canonical_report_json",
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
