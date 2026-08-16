"""Test-only external authority process using authenticated bounded JSON RPC.

This helper is never imported by production.  It deliberately generates its
signing material, protected identities, seeds, score rows, and durable state in
the child process after launch.  The parent receives only a Unix-socket path
and an administrative fixture credential.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import sys
import threading
from typing import Any

import evaluation_panels as panels
import paired_decision as decision


MAX_REQUEST_BYTES = 262_144
MAX_RESPONSE_BYTES = 1_000_000
PROTOCOL_VERSION = 1


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _exact(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != keys:
        raise ValueError(f"invalid {label}")
    return value


def _read_message(connection: socket.socket) -> dict[str, Any]:
    header = _receive_exact(connection, 4)
    size = struct.unpack("!I", header)[0]
    if size > MAX_REQUEST_BYTES:
        raise OverflowError("request too large")
    body = _receive_exact(connection, size)
    try:
        parsed = json.loads(
            body.decode("utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("invalid request") from exc
    if type(parsed) is not dict:
        raise ValueError("invalid request")
    return parsed


def _receive_exact(connection: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ValueError("invalid request")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _write_message(connection: socket.socket, value: dict[str, Any]) -> None:
    body = _canonical(value)
    if len(body) > MAX_RESPONSE_BYTES:
        body = _canonical({"ok": False, "error": "response too large", "type": "ValueError"})
    connection.sendall(struct.pack("!I", len(body)) + body)


def _request(value: Any) -> decision.ProtectedEvaluationRequest:
    item = _exact(value, {
        "panel_reference", "panel_commitment", "panel_role", "expected_game_count",
        "candidate_id", "control_id", "attempt", "decision_spec_sha256",
        "authorized_alpha", "reliability_metric_names",
    }, "request")
    metrics = item["reliability_metric_names"]
    if not isinstance(metrics, list):
        raise ValueError("invalid request")
    return decision.ProtectedEvaluationRequest(
        panel_reference=item["panel_reference"],
        panel_commitment=item["panel_commitment"],
        panel_role=item["panel_role"],
        expected_game_count=item["expected_game_count"],
        candidate_id=item["candidate_id"],
        control_id=item["control_id"],
        attempt=item["attempt"],
        decision_spec_sha256=item["decision_spec_sha256"],
        authorized_alpha=item["authorized_alpha"],
        reliability_metric_names=tuple(metrics),
    )


def _opaque(value: Any, receipt_type: type, label: str):
    item = _exact(value, {"opaque_reference", "authorization_tag"}, label)
    return receipt_type(item["opaque_reference"], item["authorization_tag"])


def _aggregate_receipt(value: Any) -> decision.AggregateDecisionReceipt:
    item = _exact(
        value,
        {"completion_reference", "authorization_tag", "canonical_report_json"},
        "aggregate receipt",
    )
    return decision.AggregateDecisionReceipt(**item)


def _opaque_record(value: Any) -> dict[str, str]:
    item = _exact(value, {"opaque_reference", "authorization_tag"}, "run record receipt")
    if (
        not isinstance(item["opaque_reference"], str)
        or not item["opaque_reference"]
        or not isinstance(item["authorization_tag"], str)
        or len(item["authorization_tag"]) != 64
    ):
        raise ValueError("invalid run record receipt")
    return item


def _run_record(value: Any) -> decision.RunRecord:
    item = _exact(value, {
        "run_id", "game_token", "seed", "arm", "endpoint_id", "restart_id",
        "schedule_id", "order_position", "order_scheme", "requested_seed",
        "server_seed_echo", "request_payload_sha256", "randomization_receipt",
        "attestation",
    }, "run record")
    return decision.RunRecord(**item)


class AuthorityState:
    def __init__(self) -> None:
        self.key = secrets.token_bytes(32)
        self.root = hashlib.sha256(b"test-authority-genesis" + self.key).hexdigest()
        self.lock = threading.RLock()
        self.events: list[dict[str, Any]] = []
        self.panels: dict[tuple[str, str, str], tuple[str, ...]] = {}
        self.registrations: set[tuple[str, str, str]] = set()
        self.permits: dict[str, dict[str, Any]] = {}
        self.observations: dict[str, tuple[dict[str, Any], str]] = {}
        self.run_records: dict[str, tuple[dict[str, Any], str]] = {}
        self.replications: dict[str, tuple[dict[str, Any], str]] = {}
        self.randomizations: dict[str, tuple[dict[str, Any], str]] = {}
        self.completions: dict[str, dict[str, Any]] = {}
        self.faults: dict[str, str] = {}

    def tag(self, body: Any) -> str:
        return hmac.new(self.key, _canonical(body), hashlib.sha256).hexdigest()

    def append(self, action: str, **details: Any) -> None:
        body = {
            "sequence": len(self.events), "previous_root": self.root,
            "action": action, **details,
        }
        self.root = self.tag(body)
        self.events.append(body | {"root": self.root})

    def register_panel(self, role: str, count: int) -> dict[str, str]:
        if (
            role not in {"official_validation", "arc_interactive"}
            or isinstance(count, bool) or not isinstance(count, int)
            or count < 1 or count > 10_000
        ):
            raise ValueError("protected panel registration is invalid")
        panel_reference = "panel_" + secrets.token_urlsafe(18)
        identities = tuple("game_" + secrets.token_urlsafe(18) for _ in range(count))
        commitment = self.tag({"role": role, "identities": identities})
        self.panels[(panel_reference, commitment, role)] = identities
        return {"opaque_panel_id": panel_reference, "keyed_commitment": commitment}

    def preregister(self, payload: dict[str, Any]) -> dict[str, Any]:
        item = _exact(payload, {
            "handle", "role", "candidate_id", "control_id", "spec_payload",
            "expected_count",
        }, "preregistration payload")
        handle = _exact(item["handle"], {"opaque_panel_id", "keyed_commitment"}, "handle")
        role = item["role"]
        spec = decision.validate_protected_decision_spec(item["spec_payload"], panel_role=role)
        panel_key = (handle["opaque_panel_id"], handle["keyed_commitment"], role)
        identities = self.panels.get(panel_key)
        expected = item["expected_count"]
        count = len(identities or ()) if expected is None else expected
        if (
            identities is None or count != len(identities)
            or role == "official_validation" and count != panels.PROTECTED_OFFICIAL_GAME_COUNT
            or role == "arc_interactive" and count < panels.MINIMUM_USEFUL_FOLD_SIZE
            or not isinstance(item["candidate_id"], str) or not item["candidate_id"]
            or not isinstance(item["control_id"], str) or not item["control_id"]
        ):
            raise ValueError("protected panel registration is invalid")
        canonical_spec = spec.to_canonical_payload()
        request = decision.ProtectedEvaluationRequest(
            panel_reference=handle["opaque_panel_id"],
            panel_commitment=handle["keyed_commitment"],
            panel_role=role,
            expected_game_count=count,
            candidate_id=item["candidate_id"],
            control_id=item["control_id"],
            attempt=1,
            decision_spec_sha256=decision.canonical_spec_sha256(canonical_spec),
            authorized_alpha=spec.familywise_alpha,
            reliability_metric_names=tuple(
                name for name, _ in spec.reliability_noninferiority_margins
            ),
        )
        reference = "permit_" + secrets.token_urlsafe(18)
        body = {"reference": reference, "request": asdict(request), "spec": canonical_spec}
        tag = self.tag(body)
        with self.lock:
            if panel_key in self.registrations:
                raise ValueError("protected candidate budget is exhausted")
            self.registrations.add(panel_key)
            self.append("authorize_evaluation", permit_reference=reference)
            self.permits[reference] = {"body": body, "tag": tag, "state": "authorized"}
        return {
            "request": asdict(request),
            "permit": {"opaque_reference": reference, "authorization_tag": tag},
        }

    def seal_observations(self, payload: dict[str, Any]) -> dict[str, str]:
        item = _exact(
            payload, {"request", "recipes", "substitute_identity"}, "observation payload"
        )
        request = _request(item["request"])
        recipes = item["recipes"]
        if not isinstance(recipes, list) or len(recipes) != request.expected_game_count:
            raise ValueError("invalid score recipe")
        identities = self.panels.get((
            request.panel_reference, request.panel_commitment, request.panel_role
        ))
        if identities is None:
            raise ValueError("protected evaluation rejected")
        if not isinstance(item["substitute_identity"], bool):
            raise ValueError("invalid score recipe")
        rows: list[dict[str, Any]] = []
        for index, recipe_value in enumerate(recipes):
            recipe = _exact(recipe_value, {
                "control_score", "candidate_score", "control_levels", "candidate_levels",
                "control_reliability", "candidate_reliability",
            }, "score recipe")
            game_identity = identities[index]
            if item["substitute_identity"] and index == len(recipes) - 1:
                game_identity = "substituted_" + secrets.token_urlsafe(18)
            rows.append({
                "game_id": game_identity,
                "seed": secrets.randbits(62),
                **recipe,
            })
        reference = "observation_" + secrets.token_urlsafe(18)
        body = {"reference": reference, "request": asdict(request), "payload": rows}
        tag = self.tag(body)
        self.observations[reference] = (body, tag)
        return {"opaque_reference": reference, "authorization_tag": tag}

    def _stored_observation(
        self, request: decision.ProtectedEvaluationRequest,
        observation: decision.ObservationReceipt,
    ) -> dict[str, Any]:
        stored = self.observations.get(observation.opaque_reference)
        if stored is None:
            raise ValueError("protected evaluation rejected")
        body, tag = stored
        if (
            body["request"] != asdict(request)
            or not hmac.compare_digest(observation.authorization_tag, tag)
            or not hmac.compare_digest(tag, self.tag(body))
        ):
            raise ValueError("protected evaluation rejected")
        return body

    def _spec_for_request(
        self, request: decision.ProtectedEvaluationRequest,
    ) -> decision.DecisionSpec:
        matches = [
            stored["body"]["spec"] for stored in self.permits.values()
            if (
                stored["body"]["request"] == asdict(request)
                and stored["state"] == "authorized"
            )
        ]
        if len(matches) != 1:
            raise ValueError("protected evaluation rejected")
        spec = decision.DecisionSpec.from_canonical_payload(matches[0])
        if spec.sha256 != request.decision_spec_sha256:
            raise ValueError("protected evaluation rejected")
        return spec

    def _attest_record(self, values: dict[str, Any]) -> decision.RunRecord:
        attestation = self.tag({"run_record": values})
        return decision.RunRecord(**values, attestation=attestation)

    def _verify_record_attestation(self, record: decision.RunRecord) -> bool:
        body = decision._run_body(asdict(record))
        return hmac.compare_digest(
            record.attestation, self.tag({"run_record": body})
        )

    def issue_test_records(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Mint opaque child-owned run records for integration tests only."""
        item = _exact(payload, {
            "request", "observation", "mode", "variant", "order_scheme",
        }, "test record payload")
        request = _request(item["request"])
        observation = _opaque(
            item["observation"], decision.ObservationReceipt, "observation receipt"
        )
        observation_body = self._stored_observation(request, observation)
        self._spec_for_request(request)
        mode = item["mode"]
        variant = item["variant"]
        order_scheme = item["order_scheme"]
        if (
            mode not in {"paired", "blocked"}
            or variant not in {
                "valid", "forged", "wrong_seed", "confounded", "wrong_order",
            }
            or order_scheme not in {"ABBA", "randomized"}
        ):
            raise ValueError("invalid test record payload")
        records: list[decision.RunRecord] = []
        for game_index, row in enumerate(observation_body["payload"]):
            if mode == "paired":
                arms = ("control", "candidate")
            elif order_scheme == "randomized":
                arms = ("candidate", "control", "candidate", "control")
            elif variant == "wrong_order":
                arms = ("control", "candidate", "control", "candidate")
            else:
                arms = ("control", "candidate", "candidate", "control")
            schedule_id = f"schedule-{game_index}"
            for position, arm in enumerate(arms):
                endpoint_id = f"endpoint-{game_index}-{position}-{secrets.token_hex(8)}"
                if variant == "confounded":
                    endpoint_id = "confounded-endpoint"
                values = {
                    "run_id": f"run-{game_index}-{position}-{secrets.token_hex(8)}",
                    "game_token": row["game_id"], "seed": row["seed"], "arm": arm,
                    "endpoint_id": endpoint_id,
                    "restart_id": f"restart-{game_index}-{position}-{secrets.token_hex(8)}",
                    "schedule_id": schedule_id, "order_position": position,
                    "order_scheme": "matched" if mode == "paired" else order_scheme,
                    "requested_seed": row["seed"] if mode == "paired" else None,
                    "server_seed_echo": row["seed"] if mode == "paired" else None,
                    "request_payload_sha256": hashlib.sha256(_canonical({
                        "request": asdict(request), "game_index": game_index,
                        "position": position, "arm": arm,
                    })).hexdigest(),
                    "randomization_receipt": None,
                }
                if variant == "wrong_seed" and not records:
                    values["server_seed_echo"] = row["seed"] + 1
                record = self._attest_record(values)
                if variant == "forged" and not records:
                    forged = asdict(record)
                    forged["server_seed_echo"] = row["seed"] + 1
                    record = decision.RunRecord(**forged)
                records.append(record)
        receipts: list[dict[str, str]] = []
        for record in records:
            reference = "record_" + secrets.token_urlsafe(18)
            body = {
                "reference": reference, "request": asdict(request),
                "observation_reference": observation.opaque_reference,
                "record": asdict(record),
            }
            tag = self.tag(body)
            self.run_records[reference] = (body, tag)
            receipts.append({"opaque_reference": reference, "authorization_tag": tag})
        return {"records": receipts}

    def _resolve_records(
        self, values: Any, *, request: decision.ProtectedEvaluationRequest,
        observation: decision.ObservationReceipt,
    ) -> tuple[decision.RunRecord, ...]:
        if (
            not isinstance(values, list) or not values
            or len(values) > request.expected_game_count * 4
        ):
            raise ValueError("protected evaluation rejected")
        records: list[decision.RunRecord] = []
        seen: set[str] = set()
        for value in values:
            receipt = _opaque_record(value)
            reference = receipt["opaque_reference"]
            stored = self.run_records.get(reference)
            if reference in seen or stored is None:
                raise ValueError("protected evaluation rejected")
            seen.add(reference)
            body, tag = stored
            if (
                body["request"] != asdict(request)
                or body["observation_reference"] != observation.opaque_reference
                or not hmac.compare_digest(receipt["authorization_tag"], tag)
                or not hmac.compare_digest(tag, self.tag(body))
            ):
                raise ValueError("protected evaluation rejected")
            records.append(_run_record(body["record"]))
        return tuple(records)

    def _resolve_randomizations(
        self, values: Any, *, maximum: int,
    ) -> dict[str, decision.RandomizationReceipt]:
        if not isinstance(values, list) or len(values) > maximum:
            raise ValueError("invalid randomization receipts")
        result: dict[str, decision.RandomizationReceipt] = {}
        for value in values:
            item = _exact(value, {"schedule", "receipt"}, "randomization receipt entry")
            schedule = item["schedule"]
            if not isinstance(schedule, str) or not schedule or schedule in result:
                raise ValueError("invalid randomization receipts")
            result[schedule] = _opaque(
                item["receipt"], decision.RandomizationReceipt, "randomization receipt"
            )
        return result

    def issue_replication(self, payload: dict[str, Any]) -> dict[str, str]:
        item = _exact(payload, {
            "request", "observation", "records", "randomization_receipts",
        }, "replication payload")
        request = _request(item["request"])
        observation = _opaque(
            item["observation"], decision.ObservationReceipt, "observation receipt"
        )
        observation_body = self._stored_observation(request, observation)
        spec = self._spec_for_request(request)
        records = self._resolve_records(
            item["records"], request=request, observation=observation,
        )
        randomizations = self._resolve_randomizations(
            item["randomization_receipts"], maximum=request.expected_game_count,
        )
        expected_randomization_schedules = {
            record.schedule_id for record in records
            if record.order_scheme == "randomized"
        }
        if set(randomizations) != expected_randomization_schedules:
            raise ValueError("protected evaluation rejected")
        mode, observations = decision._validate_replication_records(
            records, required_mode=spec.replication_requirement,
            allowed_block_orders=spec.allowed_block_orders,
            verify_attestation=self._verify_record_attestation,
            randomization_receipts=randomizations,
            verify_randomization=lambda receipt, schedule, arms: self.verify_randomization({
                "receipt": asdict(receipt), "schedule": schedule, "arms": list(arms),
            }),
        )
        expected_observations = tuple(sorted(
            (row["game_id"], row["seed"]) for row in observation_body["payload"]
        ))
        if observations != expected_observations:
            raise ValueError("protected evaluation rejected")
        reference = "replication_" + secrets.token_urlsafe(18)
        body = {
            "reference": reference, "request": asdict(request),
            "observation_reference": observation.opaque_reference,
            "mode": mode, "observations": [list(item) for item in observations],
            "evidence": secrets.token_hex(32),
        }
        tag = self.tag(body)
        self.replications[reference] = (body, tag)
        return {"opaque_reference": reference, "authorization_tag": tag}

    def issue_randomization(self, payload: dict[str, Any]) -> dict[str, str]:
        item = _exact(payload, {"schedule", "arms"}, "randomization payload")
        if not isinstance(item["schedule"], str) or not isinstance(item["arms"], list):
            raise ValueError("invalid randomization payload")
        reference = "randomization_" + secrets.token_urlsafe(18)
        body = {"reference": reference, "schedule": item["schedule"], "arms": item["arms"]}
        tag = self.tag(body)
        self.randomizations[reference] = (body, tag)
        return {"opaque_reference": reference, "authorization_tag": tag}

    def verify_randomization(self, payload: dict[str, Any]) -> bool:
        item = _exact(payload, {"receipt", "schedule", "arms"}, "randomization check")
        receipt = _opaque(
            item["receipt"], decision.RandomizationReceipt, "randomization receipt"
        )
        body = {
            "reference": receipt.opaque_reference,
            "schedule": item["schedule"], "arms": item["arms"],
        }
        stored = self.randomizations.get(receipt.opaque_reference)
        return stored == (body, self.tag(body)) and hmac.compare_digest(
            receipt.authorization_tag, self.tag(body)
        )

    def evaluate(self, payload: dict[str, Any]) -> dict[str, str]:
        item = _exact(
            payload, {"request", "permit", "observation", "replication"},
            "evaluation payload",
        )
        request = _request(item["request"])
        permit = _opaque(item["permit"], decision.EvaluationPermit, "permit")
        observation = _opaque(
            item["observation"], decision.ObservationReceipt, "observation receipt"
        )
        replication = _opaque(
            item["replication"], decision.ReplicationReceipt, "replication receipt"
        )
        with self.lock:
            stored_permit = self.permits.get(permit.opaque_reference)
            if (
                stored_permit is None or stored_permit["state"] != "authorized"
                or stored_permit["body"]["request"] != asdict(request)
                or not hmac.compare_digest(stored_permit["tag"], permit.authorization_tag)
            ):
                raise ValueError("protected evaluation rejected")
            stored_permit["state"] = "consumed"
            self.append("consume_evaluation", permit_reference=permit.opaque_reference)

        fault = self.faults.get(permit.opaque_reference)
        if fault == "compute":
            raise RuntimeError("synthetic computation failure")
        stored_observation = self.observations.get(observation.opaque_reference)
        stored_replication = self.replications.get(replication.opaque_reference)
        if stored_observation is None or stored_replication is None:
            raise ValueError("protected evaluation rejected")
        observation_body, observation_tag = stored_observation
        replication_body, replication_tag = stored_replication
        if (
            observation_body["request"] != asdict(request)
            or not hmac.compare_digest(observation_tag, observation.authorization_tag)
            or replication_body["request"] != asdict(request)
            or replication_body["observation_reference"] != observation.opaque_reference
            or not hmac.compare_digest(replication_tag, replication.authorization_tag)
        ):
            raise ValueError("protected evaluation rejected")
        panel_ids = self.panels.get((
            request.panel_reference, request.panel_commitment, request.panel_role
        ))
        rows = observation_body["payload"]
        observed_ids = tuple(sorted(row["game_id"] for row in rows))
        if (
            panel_ids is None or len(rows) != request.expected_game_count
            or observed_ids != tuple(sorted(panel_ids))
            or request.panel_role == "official_validation" and len(rows) != 18
        ):
            raise ValueError("protected evaluation rejected")
        spec = decision.DecisionSpec.from_canonical_payload(stored_permit["body"]["spec"])
        if (
            decision.canonical_spec_sha256(stored_permit["body"]["spec"])
            != request.decision_spec_sha256
            or tuple(name for name, _ in spec.reliability_noninferiority_margins)
            != request.reliability_metric_names
            or spec.interval_level + 1e-15 < 1 - request.authorized_alpha
        ):
            raise ValueError("protected evaluation rejected")
        pairs = decision._pairs_from_payload(rows)
        if replication_body["observations"] != sorted(
            [pair.game_id, pair.seed] for pair in pairs
        ):
            raise ValueError("protected evaluation rejected")
        report = decision._evaluate_open_pairs(
            pairs, decision_spec=spec, panel_role=request.panel_role,
            replication_mode=replication_body["mode"],
        )
        canonical_report = decision._canonical_json(report)
        report_digest = hashlib.sha256(canonical_report.encode("ascii")).hexdigest()
        if fault == "completion":
            raise RuntimeError("synthetic completion failure")
        completion = "completion_" + secrets.token_urlsafe(18)
        body = {
            "reference": completion, "permit_reference": permit.opaque_reference,
            "request": asdict(request), "report_digest": report_digest,
        }
        tag = self.tag(body)
        with self.lock:
            self.append(
                "evaluation_complete", permit_reference=permit.opaque_reference,
                report_digest=report_digest, panel_reference=request.panel_reference,
                panel_role=request.panel_role,
                expected_game_count=request.expected_game_count,
                candidate_id=request.candidate_id, control_id=request.control_id,
                attempt=request.attempt, spec_sha256=request.decision_spec_sha256,
            )
            stored_permit["state"] = "completed"
            self.completions[completion] = {"body": body, "tag": tag, "state": "completed"}
        return {
            "completion_reference": completion,
            "authorization_tag": tag,
            "canonical_report_json": canonical_report,
        }

    def verify_completion(self, payload: dict[str, Any]) -> str:
        item = _exact(payload, {"request", "receipt"}, "verification payload")
        request = _request(item["request"])
        receipt = _aggregate_receipt(item["receipt"])
        report_digest = hashlib.sha256(
            receipt.canonical_report_json.encode("ascii")
        ).hexdigest()
        with self.lock:
            stored = self.completions.get(receipt.completion_reference)
            permit_reference = stored["body"]["permit_reference"] if stored else ""
            body = {
                "reference": receipt.completion_reference,
                "permit_reference": permit_reference,
                "request": asdict(request),
                "report_digest": report_digest,
            }
            if (
                stored is None or stored["state"] != "completed"
                or stored["body"] != body or stored["tag"] != self.tag(body)
                or not hmac.compare_digest(receipt.authorization_tag, self.tag(body))
            ):
                raise ValueError("protected evaluation rejected")
            stored["state"] = "validated"
            self.append(
                "validate_completion",
                completion_reference=receipt.completion_reference,
                report_digest=report_digest,
            )
        return receipt.canonical_report_json

    def status(self, payload: dict[str, Any]) -> dict[str, Any]:
        item = _exact(payload, {"permit_reference"}, "status payload")
        permit = self.permits.get(item["permit_reference"])
        last_event = self.events[-1] if self.events else None
        return {
            "permit_state": permit["state"] if permit else None,
            "completion_count": len(self.completions),
            "last_event": last_event,
        }


class Server:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.admin_token = secrets.token_urlsafe(32)
        self.evaluation_token = secrets.token_urlsafe(32)
        self.validator_token = secrets.token_urlsafe(32)
        self.state = AuthorityState()
        self.stopping = threading.Event()

    def authorize(self, request: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
        if set(request) != {"version", "auth", "operation", "payload"}:
            if "auth" not in request:
                raise PermissionError("authentication failed")
            raise ValueError("invalid request")
        if request["version"] != PROTOCOL_VERSION:
            raise ValueError("invalid request")
        operation = request["operation"]
        auth = request["auth"]
        if not isinstance(operation, str) or not isinstance(auth, str):
            raise ValueError("invalid request")
        if hmac.compare_digest(auth, self.admin_token):
            role = "admin"
        elif hmac.compare_digest(auth, self.evaluation_token):
            role = "evaluation"
        elif hmac.compare_digest(auth, self.validator_token):
            role = "validator"
        else:
            raise PermissionError("authentication failed")
        if type(request["payload"]) is not dict:
            raise ValueError("invalid request")
        return role, operation, request["payload"]

    def dispatch(self, request: dict[str, Any]) -> Any:
        role, operation, payload = self.authorize(request)
        if role == "evaluation":
            if operation != "evaluate":
                raise PermissionError("operation not authorized")
            with self.state.lock:
                return self.state.evaluate(payload)
        if role == "validator":
            if operation != "verify":
                raise PermissionError("operation not authorized")
            with self.state.lock:
                return self.state.verify_completion(payload)
        operations = {
            "credentials": lambda unused: _exact(unused, set(), "credentials") or {
                "evaluation_auth": self.evaluation_token,
                "validator_auth": self.validator_token,
            },
            "register_panel": lambda item: self.state.register_panel(
                _exact(item, {"role", "count"}, "register panel")["role"], item["count"]
            ),
            "preregister": self.state.preregister,
            "seal_observations": self.state.seal_observations,
            "issue_test_records": self.state.issue_test_records,
            "issue_replication": self.state.issue_replication,
            "issue_randomization": self.state.issue_randomization,
            "verify_randomization": self.state.verify_randomization,
            "unrelated_event": lambda item: (
                _exact(item, set(), "unrelated event"),
                self.state.append("unrelated_panel_event", reference=secrets.token_urlsafe(8)),
                True,
            )[-1],
            "set_fault": self._set_fault,
            "status": self.state.status,
            "shutdown": self._shutdown,
        }
        handler = operations.get(operation)
        if handler is None:
            raise ValueError("unknown operation")
        with self.state.lock:
            return handler(payload)

    def _set_fault(self, payload: dict[str, Any]) -> bool:
        item = _exact(payload, {"permit_reference", "fault"}, "fault payload")
        if item["fault"] not in {"compute", "completion"}:
            raise ValueError("invalid fault")
        self.state.faults[item["permit_reference"]] = item["fault"]
        return True

    def _shutdown(self, payload: dict[str, Any]) -> bool:
        _exact(payload, set(), "shutdown")
        self.stopping.set()
        return True

    def handle(self, connection: socket.socket) -> None:
        connection.settimeout(5)
        try:
            request = _read_message(connection)
            result = self.dispatch(request)
            response = {"ok": True, "result": result}
        except OverflowError:
            response = {"ok": False, "error": "request too large", "type": "ValueError"}
        except PermissionError as exc:
            response = {"ok": False, "error": str(exc), "type": "ValueError"}
        except RuntimeError as exc:
            response = {"ok": False, "error": str(exc), "type": "RuntimeError"}
        except BaseException as exc:
            message = str(exc)
            if message not in {
                "invalid request", "protected evaluation rejected",
                "protected panel registration is invalid",
                "protected candidate budget is exhausted",
                "synthetic computation failure", "synthetic completion failure",
            } and not message.startswith(("invalid ", "protected ")):
                message = "invalid request"
            response = {"ok": False, "error": message, "type": "ValueError"}
        try:
            _write_message(connection, response)
        except OSError:
            pass
        finally:
            connection.close()

    def serve(self) -> None:
        if self.path.exists():
            self.path.unlink()
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(self.path))
        os.chmod(self.path, 0o600)
        listener.listen(32)
        listener.settimeout(0.2)
        print(json.dumps({
            "endpoint": str(self.path), "admin_auth": self.admin_token,
            "pid": os.getpid(),
        }, separators=(",", ":")), flush=True)
        try:
            while not self.stopping.is_set():
                try:
                    connection, _ = listener.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=self.handle, args=(connection,), daemon=True).start()
        finally:
            listener.close()
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(2)
    Server(Path(sys.argv[1])).serve()


if __name__ == "__main__":
    main()
