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
        self.randomizations: dict[str, dict[str, Any]] = {}
        self.completions: dict[str, dict[str, Any]] = {}
        self.faults: dict[str, str] = {}
        self.fail_randomization_plan_at: int | None = None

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
        plan, prepared_randomizations, randomization_plans = (
            self._prepare_replication_plan(request, spec)
        )
        body = {
            "reference": reference, "request": asdict(request),
            "spec": canonical_spec, "replication_plan": plan,
        }
        tag = self.tag(body)
        with self.lock:
            if panel_key in self.registrations:
                raise ValueError("protected candidate budget is exhausted")
            self.registrations.add(panel_key)
            self.permits[reference] = {
                "body": body, "tag": tag, "state": "authorized", "plan": plan,
                "observation_reference": None, "replication_reference": None,
                "valid_record_references": None,
            }
            for randomization_reference, randomization in prepared_randomizations:
                self.randomizations[randomization_reference] = randomization
            self.append("authorize_evaluation", permit_reference=reference)
            for randomization_reference, randomization in prepared_randomizations:
                self.append(
                    "issue_randomization_plan", reference=randomization_reference,
                    request_sha256=hashlib.sha256(
                        _canonical(asdict(request))
                    ).hexdigest(),
                    group_index=randomization["plan_body"]["group_index"],
                )
        return {
            "request": asdict(request),
            "permit": {"opaque_reference": reference, "authorization_tag": tag},
            "replication_plan": {
                "mode": plan["mode"], "order_scheme": plan["order_scheme"],
                "groups": [
                    {
                        "group_index": group["group_index"],
                        "schedule": group["schedule"],
                        "arms": list(group["arms"]),
                    }
                    for group in plan["groups"]
                ],
            },
            "randomization_plans": randomization_plans,
        }

    def _prepare_replication_plan(
        self, request: decision.ProtectedEvaluationRequest, spec: decision.DecisionSpec,
    ) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
        mode = spec.replication_requirement
        if mode == "either":
            mode = ("paired", "blocked")[secrets.randbelow(2)]
        order_scheme = "matched"
        if mode == "blocked":
            order_scheme = spec.allowed_block_orders[
                secrets.randbelow(len(spec.allowed_block_orders))
            ]
        prepared: list[tuple[str, dict[str, Any]]] = []
        public: list[dict[str, Any]] = []
        groups: list[dict[str, Any]] = []
        for group_index in range(request.expected_game_count):
            if order_scheme == "randomized" and self.fail_randomization_plan_at == group_index:
                self.fail_randomization_plan_at = None
                raise RuntimeError("synthetic randomization plan failure")
            schedule = "schedule_" + secrets.token_urlsafe(18)
            if mode == "paired":
                arms = ["control", "candidate"]
            elif order_scheme == "ABBA":
                arms = ["control", "candidate", "candidate", "control"]
            else:
                arms = ["control", "control", "candidate", "candidate"]
                for upper in range(len(arms) - 1, 0, -1):
                    selected = secrets.randbelow(upper + 1)
                    arms[upper], arms[selected] = arms[selected], arms[upper]
            group = {
                "group_index": group_index, "schedule": schedule, "arms": arms,
                "order_scheme": order_scheme,
            }
            groups.append(group)
            if order_scheme != "randomized":
                continue
            reference = "randomization_" + secrets.token_urlsafe(18)
            plan_body = {
                "reference": reference, "request": asdict(request),
                "group_index": group_index, "schedule": schedule, "arms": arms,
            }
            randomization = {
                "plan_body": plan_body, "plan_tag": self.tag(plan_body),
                "state": "issued", "binding": None, "receipt_tag": None,
            }
            prepared.append((reference, randomization))
            public.append({
                "group_index": group_index, "schedule": schedule,
                "arms": list(arms), "opaque_reference": reference,
            })
            group["randomization_reference"] = reference
        plan = {
            "mode": mode, "order_scheme": order_scheme, "groups": groups,
        }
        return plan, prepared, public

    def fail_next_randomization_plan(self, payload: dict[str, Any]) -> bool:
        item = _exact(payload, {"group_index"}, "randomization plan fault")
        group_index = item["group_index"]
        if (
            isinstance(group_index, bool) or not isinstance(group_index, int)
            or group_index < 0 or group_index > 10_000
        ):
            raise ValueError("invalid randomization plan fault")
        self.fail_randomization_plan_at = group_index
        return True

    def _permit_for_request(
        self, request: decision.ProtectedEvaluationRequest, *, state: str,
    ) -> dict[str, Any]:
        matches = [
            stored for stored in self.permits.values()
            if stored["body"]["request"] == asdict(request)
        ]
        if len(matches) != 1:
            raise ValueError("protected evaluation rejected")
        stored = matches[0]
        if (
            stored["state"] != state
            or not hmac.compare_digest(stored["tag"], self.tag(stored["body"]))
            or stored["plan"] != stored["body"].get("replication_plan")
        ):
            raise ValueError("protected evaluation rejected")
        self._validate_committed_plan(request, stored["plan"])
        return stored

    def _exact_permit_for_request(
        self, request: decision.ProtectedEvaluationRequest,
        permit: decision.EvaluationPermit, *, state: str,
    ) -> dict[str, Any]:
        stored = self.permits.get(permit.opaque_reference)
        if (
            stored is None
            or stored["state"] != state
            or stored["body"]["reference"] != permit.opaque_reference
            or stored["body"]["request"] != asdict(request)
            or not hmac.compare_digest(stored["tag"], self.tag(stored["body"]))
            or not hmac.compare_digest(stored["tag"], permit.authorization_tag)
            or stored["plan"] != stored["body"].get("replication_plan")
        ):
            raise ValueError("protected evaluation rejected")
        self._validate_committed_plan(request, stored["plan"])
        return stored

    def _validate_committed_plan(
        self, request: decision.ProtectedEvaluationRequest, plan: Any,
    ) -> None:
        if type(plan) is not dict or set(plan) != {"mode", "order_scheme", "groups"}:
            raise ValueError("protected evaluation rejected")
        mode = plan["mode"]
        scheme = plan["order_scheme"]
        groups = plan["groups"]
        if (
            mode not in {"paired", "blocked"}
            or scheme not in {"matched", "ABBA", "randomized"}
            or (mode == "paired") != (scheme == "matched")
            or type(groups) is not list
            or len(groups) != request.expected_game_count
        ):
            raise ValueError("protected evaluation rejected")
        schedules: set[str] = set()
        for index, group in enumerate(groups):
            expected_keys = {"group_index", "schedule", "arms", "order_scheme"}
            if scheme == "randomized":
                expected_keys.add("randomization_reference")
            if type(group) is not dict or set(group) != expected_keys:
                raise ValueError("protected evaluation rejected")
            arms = group["arms"]
            if (
                group["group_index"] != index
                or group["order_scheme"] != scheme
                or not isinstance(group["schedule"], str) or not group["schedule"]
                or group["schedule"] in schedules
                or type(arms) is not list
            ):
                raise ValueError("protected evaluation rejected")
            schedules.add(group["schedule"])
            if mode == "paired" and arms != ["control", "candidate"]:
                raise ValueError("protected evaluation rejected")
            if mode == "blocked" and (
                len(arms) != 4 or arms.count("control") != 2
                or arms.count("candidate") != 2
                or scheme == "ABBA" and arms != [
                    "control", "candidate", "candidate", "control"
                ]
            ):
                raise ValueError("protected evaluation rejected")
            if scheme == "randomized":
                randomization = self.randomizations.get(group["randomization_reference"])
                body = randomization["plan_body"] if randomization else None
                if (
                    randomization is None or type(body) is not dict
                    or body["request"] != asdict(request)
                    or body["group_index"] != index
                    or body["schedule"] != group["schedule"]
                    or body["arms"] != arms
                    or not hmac.compare_digest(
                        randomization["plan_tag"], self.tag(body)
                    )
                ):
                    raise ValueError("protected evaluation rejected")

    def seal_observations(self, payload: dict[str, Any]) -> dict[str, str]:
        item = _exact(
            payload,
            {"request", "permit", "recipes", "substitute_identity"},
            "observation payload",
        )
        request = _request(item["request"])
        supplied_permit = _opaque(
            item["permit"], decision.EvaluationPermit, "evaluation permit"
        )
        permit = self._exact_permit_for_request(
            request, supplied_permit, state="authorized"
        )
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
        parsed_pairs = decision._pairs_from_payload(rows)
        if (
            len(rows) != request.expected_game_count
            or tuple(row["game_id"] for row in rows) != identities
        ):
            raise ValueError("protected evaluation rejected")
        expected_metrics = set(request.reliability_metric_names)
        if any(
            set(pair.control_reliability) != expected_metrics
            or set(pair.candidate_reliability) != expected_metrics
            for pair in parsed_pairs
        ):
            raise ValueError("protected evaluation rejected")
        reference = "observation_" + secrets.token_urlsafe(18)
        bindings: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        for randomization in self.randomizations.values():
            plan_body = randomization["plan_body"]
            group_index = plan_body["group_index"]
            if (
                randomization["state"] == "issued"
                and plan_body["request"] == asdict(request)
                and group_index < len(rows)
            ):
                if not hmac.compare_digest(
                    randomization["plan_tag"], self.tag(plan_body)
                ):
                    raise ValueError("protected evaluation rejected")
                binding = {
                    "reference": plan_body["reference"],
                    "plan_tag": randomization["plan_tag"],
                    "request": asdict(request),
                    "observation_reference": reference,
                    "game_token": rows[group_index]["game_id"],
                    "seed": rows[group_index]["seed"],
                    "schedule": plan_body["schedule"],
                    "arms": plan_body["arms"],
                }
                bindings.append((
                    randomization, binding,
                    self.tag({"randomization_receipt": binding}),
                ))
        expected_bindings = (
            request.expected_game_count
            if permit["plan"]["order_scheme"] == "randomized" else 0
        )
        if len(bindings) != expected_bindings:
            raise ValueError("protected evaluation rejected")
        body = {"reference": reference, "request": asdict(request), "payload": rows}
        tag = self.tag(body)
        self.observations[reference] = (body, tag)
        for randomization, binding, receipt_tag in bindings:
            randomization["binding"] = binding
            randomization["receipt_tag"] = receipt_tag
            randomization["state"] = "bound"
            self.append(
                "bind_randomization_plan", reference=binding["reference"],
                observation_reference=reference,
            )
        permit["observation_reference"] = reference
        permit["state"] = "observed"
        self.append("seal_observation", observation_reference=reference)
        return {"opaque_reference": reference, "authorization_tag": tag}

    def bound_randomizations(self, payload: dict[str, Any]) -> dict[str, Any]:
        item = _exact(payload, {"request", "observation"}, "randomization query")
        request = _request(item["request"])
        observation = _opaque(
            item["observation"], decision.ObservationReceipt, "observation receipt"
        )
        self._stored_observation(request, observation)
        matches = sorted(
            (
                value for value in self.randomizations.values()
                if value["plan_body"]["request"] == asdict(request)
            ),
            key=lambda value: value["plan_body"]["group_index"],
        )
        if len(matches) != request.expected_game_count or any(
            value["state"] != "bound"
            or value["binding"]["observation_reference"] != observation.opaque_reference
            or value["binding"]["plan_tag"] != value["plan_tag"]
            or not hmac.compare_digest(
                value["plan_tag"], self.tag(value["plan_body"])
            )
            for value in matches
        ):
            raise ValueError("protected evaluation rejected")
        return {"randomizations": [
            {
                "schedule": value["plan_body"]["schedule"],
                "receipt": {
                    "opaque_reference": value["plan_body"]["reference"],
                    "authorization_tag": value["receipt_tag"],
                },
            }
            for value in matches
        ]}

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
                and stored["state"] in {"authorized", "observed", "replicated"}
                and hmac.compare_digest(stored["tag"], self.tag(stored["body"]))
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

    def _bound_plan_for_group(
        self, *, request: decision.ProtectedEvaluationRequest,
        observation: decision.ObservationReceipt, group_index: int,
        game_token: str, seed: int,
    ) -> dict[str, Any]:
        matches = [
            value for value in self.randomizations.values()
            if (
                value["plan_body"]["request"] == asdict(request)
                and value["plan_body"]["group_index"] == group_index
            )
        ]
        if len(matches) != 1:
            raise ValueError("protected evaluation rejected")
        randomization = matches[0]
        binding = randomization["binding"]
        if (
            randomization["state"] != "bound" or type(binding) is not dict
            or not hmac.compare_digest(
                randomization["plan_tag"], self.tag(randomization["plan_body"])
            )
            or binding["plan_tag"] != randomization["plan_tag"]
            or binding["observation_reference"] != observation.opaque_reference
            or binding["game_token"] != game_token or binding["seed"] != seed
            or binding["schedule"] != randomization["plan_body"]["schedule"]
            or binding["arms"] != randomization["plan_body"]["arms"]
        ):
            raise ValueError("protected evaluation rejected")
        return randomization

    def issue_test_records(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Mint opaque child-owned run records for integration tests only."""
        item = _exact(
            payload, {"request", "observation", "variant"}, "test record payload"
        )
        request = _request(item["request"])
        permit = self._permit_for_request(request, state="observed")
        observation = _opaque(
            item["observation"], decision.ObservationReceipt, "observation receipt"
        )
        observation_body = self._stored_observation(request, observation)
        if permit["observation_reference"] != observation.opaque_reference:
            raise ValueError("protected evaluation rejected")
        self._spec_for_request(request)
        plan = permit["plan"]
        mode = plan["mode"]
        variant = item["variant"]
        order_scheme = plan["order_scheme"]
        if variant not in {
                "valid", "forged", "wrong_seed", "confounded", "wrong_order",
                "missing_randomization_reference", "schedule_substitution",
                "arm_substitution",
        }:
            raise ValueError("invalid test record payload")
        if variant == "valid" and permit["valid_record_references"] is not None:
            return {"records": list(permit["valid_record_references"])}
        records: list[decision.RunRecord] = []
        for game_index, row in enumerate(observation_body["payload"]):
            group_plan = plan["groups"][game_index]
            randomization = None
            if mode == "paired":
                arms = tuple(group_plan["arms"])
            elif order_scheme == "randomized":
                randomization = self._bound_plan_for_group(
                    request=request, observation=observation, group_index=game_index,
                    game_token=row["game_id"], seed=row["seed"],
                )
                arms = tuple(group_plan["arms"])
                if variant == "arm_substitution":
                    arms = arms[1:] + arms[:1]
            elif variant == "wrong_order":
                arms = ("control", "candidate", "control", "candidate")
            else:
                arms = tuple(group_plan["arms"])
            schedule_id = group_plan["schedule"]
            if variant == "schedule_substitution":
                schedule_id += "-substituted"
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
                    "order_scheme": order_scheme,
                    "requested_seed": row["seed"] if mode == "paired" else None,
                    "server_seed_echo": row["seed"] if mode == "paired" else None,
                    "request_payload_sha256": hashlib.sha256(_canonical({
                        "request": asdict(request), "game_index": game_index,
                        "position": position, "arm": arm,
                    })).hexdigest(),
                    "randomization_receipt": (
                        None
                        if randomization is None
                        or variant == "missing_randomization_reference"
                        else randomization["plan_body"]["reference"]
                    ),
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
        if variant == "valid":
            permit["valid_record_references"] = tuple(receipts)
        return {"records": receipts}

    def test_record_randomization_references(
        self, payload: dict[str, Any],
    ) -> dict[str, Any]:
        item = _exact(
            payload, {"request", "observation", "records"},
            "test randomization reference query",
        )
        request = _request(item["request"])
        observation = _opaque(
            item["observation"], decision.ObservationReceipt, "observation receipt"
        )
        self._stored_observation(request, observation)
        records = self._resolve_records(
            item["records"], request=request, observation=observation,
        )
        return {"references": [record.randomization_receipt for record in records]}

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
        permit = self._permit_for_request(request, state="observed")
        observation = _opaque(
            item["observation"], decision.ObservationReceipt, "observation receipt"
        )
        observation_body = self._stored_observation(request, observation)
        if permit["observation_reference"] != observation.opaque_reference:
            raise ValueError("protected evaluation rejected")
        spec = self._spec_for_request(request)
        expected_record_receipts = permit["valid_record_references"]
        if (
            expected_record_receipts is None
            or item["records"] != list(expected_record_receipts)
        ):
            raise ValueError("protected evaluation rejected")
        records = self._resolve_records(
            item["records"], request=request, observation=observation,
        )
        randomizations = self._resolve_randomizations(
            item["randomization_receipts"], maximum=request.expected_game_count,
        )
        plan = permit["plan"]
        expected_randomization_schedules = (
            {group["schedule"] for group in plan["groups"]}
            if plan["order_scheme"] == "randomized" else set()
        )
        if set(randomizations) != expected_randomization_schedules:
            raise ValueError("protected evaluation rejected")
        randomization_entries = self._validate_randomization_bindings(
            request=request, observation=observation, records=records,
            receipts=randomizations,
        )
        mode, observations = decision._validate_replication_records(
            records, required_mode=plan["mode"],
            allowed_block_orders=(
                (plan["order_scheme"],)
                if plan["mode"] == "blocked" else spec.allowed_block_orders
            ),
            verify_attestation=self._verify_record_attestation,
            randomization_receipts=randomizations,
            verify_randomization=lambda receipt, schedule, arms: (
                self._randomization_matches(receipt, schedule, arms)
            ),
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
        for randomization in randomization_entries:
            randomization["state"] = "consumed"
            randomization["replication_reference"] = reference
            self.append(
                "consume_randomization_plan",
                reference=randomization["plan_body"]["reference"],
                replication_reference=reference,
            )
        self.replications[reference] = (body, tag)
        permit["replication_reference"] = reference
        permit["state"] = "replicated"
        self.append(
            "issue_replication", replication_reference=reference,
            observation_reference=observation.opaque_reference,
        )
        return {"opaque_reference": reference, "authorization_tag": tag}

    def _randomization_matches(
        self, receipt: decision.RandomizationReceipt,
        schedule: str, arms: tuple[str, ...],
    ) -> bool:
        stored = self.randomizations.get(receipt.opaque_reference)
        if stored is None or stored["state"] != "bound":
            return False
        binding = stored["binding"]
        return (
            binding["schedule"] == schedule
            and tuple(binding["arms"]) == arms
            and binding["plan_tag"] == stored["plan_tag"]
            and hmac.compare_digest(
                stored["plan_tag"], self.tag(stored["plan_body"])
            )
            and hmac.compare_digest(receipt.authorization_tag, stored["receipt_tag"])
            and hmac.compare_digest(
                stored["receipt_tag"], self.tag({"randomization_receipt": binding})
            )
        )

    def _validate_randomization_bindings(
        self, *, request: decision.ProtectedEvaluationRequest,
        observation: decision.ObservationReceipt,
        records: tuple[decision.RunRecord, ...],
        receipts: dict[str, decision.RandomizationReceipt],
    ) -> tuple[dict[str, Any], ...]:
        grouped: dict[tuple[str, int, str], list[decision.RunRecord]] = {}
        for record in records:
            if record.order_scheme == "randomized":
                grouped.setdefault(
                    (record.game_token, record.seed, record.schedule_id), []
                ).append(record)
        resolved: list[dict[str, Any]] = []
        seen_references: set[str] = set()
        for (game_token, seed, schedule), group in grouped.items():
            receipt = receipts.get(schedule)
            if receipt is None or receipt.opaque_reference in seen_references:
                raise ValueError("protected evaluation rejected")
            seen_references.add(receipt.opaque_reference)
            stored = self.randomizations.get(receipt.opaque_reference)
            if stored is None or stored["state"] != "bound":
                raise ValueError("protected evaluation rejected")
            plan = stored["plan_body"]
            binding = stored["binding"]
            ordered = sorted(group, key=lambda record: record.order_position)
            arms = tuple(record.arm for record in ordered)
            if (
                plan["request"] != asdict(request)
                or binding["request"] != asdict(request)
                or binding["plan_tag"] != stored["plan_tag"]
                or not hmac.compare_digest(stored["plan_tag"], self.tag(plan))
                or binding["observation_reference"] != observation.opaque_reference
                or binding["game_token"] != game_token or binding["seed"] != seed
                or binding["schedule"] != schedule or tuple(binding["arms"]) != arms
                or any(
                    record.randomization_receipt != receipt.opaque_reference
                    for record in ordered
                )
                or not self._randomization_matches(receipt, schedule, arms)
            ):
                raise ValueError("protected evaluation rejected")
            resolved.append(stored)
        if len(resolved) != len(receipts):
            raise ValueError("protected evaluation rejected")
        return tuple(resolved)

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
                stored_permit is None or stored_permit["state"] != "replicated"
                or stored_permit["body"]["reference"] != permit.opaque_reference
                or stored_permit["body"]["request"] != asdict(request)
                or stored_permit["observation_reference"] != observation.opaque_reference
                or stored_permit["replication_reference"] != replication.opaque_reference
                or not hmac.compare_digest(
                    stored_permit["tag"], self.tag(stored_permit["body"])
                )
                or not hmac.compare_digest(stored_permit["tag"], permit.authorization_tag)
            ):
                raise ValueError("protected evaluation rejected")
            stored_observation = self.observations.get(observation.opaque_reference)
            stored_replication = self.replications.get(replication.opaque_reference)
            if stored_observation is None or stored_replication is None:
                raise ValueError("protected evaluation rejected")
            observation_body, observation_tag = stored_observation
            replication_body, replication_tag = stored_replication
            if (
                observation_body["reference"] != observation.opaque_reference
                or observation_body["request"] != asdict(request)
                or not hmac.compare_digest(observation_tag, self.tag(observation_body))
                or not hmac.compare_digest(
                    observation_tag, observation.authorization_tag
                )
                or replication_body["reference"] != replication.opaque_reference
                or replication_body["request"] != asdict(request)
                or replication_body["observation_reference"]
                != observation.opaque_reference
                or not hmac.compare_digest(replication_tag, self.tag(replication_body))
                or not hmac.compare_digest(
                    replication_tag, replication.authorization_tag
                )
            ):
                raise ValueError("protected evaluation rejected")
            panel_ids = self.panels.get((
                request.panel_reference, request.panel_commitment, request.panel_role
            ))
            rows = observation_body["payload"]
            observed_ids = tuple(row["game_id"] for row in rows)
            if (
                panel_ids is None or len(rows) != request.expected_game_count
                or observed_ids != panel_ids
                or request.panel_role == "official_validation" and len(rows) != 18
            ):
                raise ValueError("protected evaluation rejected")
            spec = decision.DecisionSpec.from_canonical_payload(
                stored_permit["body"]["spec"]
            )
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
            stored_permit["state"] = "consumed"
            self.append("consume_evaluation", permit_reference=permit.opaque_reference)

        fault = self.faults.get(permit.opaque_reference)
        if fault == "compute":
            raise RuntimeError("synthetic computation failure")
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
            "bound_randomizations": self.state.bound_randomizations,
            "issue_test_records": self.state.issue_test_records,
            "test_record_randomization_references": (
                self.state.test_record_randomization_references
            ),
            "fail_next_randomization_plan": self.state.fail_next_randomization_plan,
            "issue_replication": self.state.issue_replication,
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
