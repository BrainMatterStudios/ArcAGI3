from __future__ import annotations

import importlib.util
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import sys
import threading
import subprocess

import pytest


def _load_module():
    path = Path(__file__).with_name("evaluation_panels.py")
    spec = importlib.util.spec_from_file_location("qwen38_test_evaluation_panels", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


panels = _load_module()
AccessDenied = panels.AccessDenied
AnchoredLedgerBackend = panels.AnchoredLedgerBackend
MemoryRootAnchor = panels.MemoryRootAnchor
PanelAccessController = panels.PanelAccessController
PinnedEnvironment = panels.PinnedEnvironment
PrivilegedPanelStore = panels.PrivilegedPanelStore
StaleLedgerRoot = panels.StaleLedgerRoot
audit_panel_capacity = panels.audit_panel_capacity
create_split_manifest = panels.create_split_manifest


CAPABILITY = b"literal-external-capability"
SIGNING_KEY = b"literal-external-signing-key-32b"
OFFICIAL_IDS = tuple(f"official-protected-{index:02d}" for index in range(18))


def _pin(tmp_path: Path, identity: str, family: str, body: bytes) -> PinnedEnvironment:
    path = tmp_path / f"{identity}.env"
    path.write_bytes(body)
    return PinnedEnvironment.from_path(identity=identity, family=family, path=path)


def _records(tmp_path: Path, family_sizes: tuple[int, ...]) -> tuple[PinnedEnvironment, ...]:
    records = []
    for family_index, size in enumerate(family_sizes):
        for member in range(size):
            records.append(_pin(
                tmp_path,
                f"literal-{family_index}-{member}",
                f"family-{family_index}",
                f"body-{family_index}-{member}".encode(),
            ))
    return tuple(records)


def _ready_bundle(tmp_path: Path):
    records = _records(tmp_path, (2, 2))
    store = PrivilegedPanelStore(
        external_key=b"literal-sealing-key-with-enough-entropy",
        capability_token=CAPABILITY,
        allow_unblinding=True,
    )
    bundle = create_split_manifest(
        records,
        development_ids=("literal-0-0", "literal-0-1"),
        final_ids=("literal-1-0", "literal-1-1"),
        protected_official_ids=OFFICIAL_IDS,
        minimum_games_per_fold=2,
        privileged_store=store,
        capability=CAPABILITY,
    )
    return records, store, bundle


def _backend(
    tmp_path: Path, *, allow_unblinding: bool = True, durable_external: bool = False
):
    anchor = (
        panels.SimulatedExternalRootAnchor()
        if durable_external
        else MemoryRootAnchor()
    )
    backend = AnchoredLedgerBackend(
        tmp_path / "ledger.json",
        anchor=anchor,
        signing_key=SIGNING_KEY,
        capability_token=CAPABILITY,
        allow_unblinding=allow_unblinding,
    )
    return anchor, backend


def test_public_view_is_random_and_has_no_dictionary_or_tuple_oracle(tmp_path: Path) -> None:
    records = _records(tmp_path, (2, 2))
    first_store = PrivilegedPanelStore(
        external_key=b"first-literal-sealing-key-32-bytes",
        capability_token=CAPABILITY,
        allow_unblinding=True,
    )
    second_store = PrivilegedPanelStore(
        external_key=b"second-literal-sealing-key-32-byte",
        capability_token=CAPABILITY,
        allow_unblinding=True,
    )
    kwargs = dict(
        records=records,
        development_ids=("literal-0-0", "literal-0-1"),
        final_ids=("literal-1-0", "literal-1-1"),
        protected_official_ids=OFFICIAL_IDS,
        minimum_games_per_fold=2,
        capability=CAPABILITY,
    )
    first = create_split_manifest(privileged_store=first_store, **kwargs)
    second = create_split_manifest(privileged_store=second_store, **kwargs)

    first_public = first.public_view.to_dict()
    visible = json.dumps(first_public, sort_keys=True)
    assert first.public_view.opaque_panel_id != second.public_view.opaque_panel_id
    assert "sha256" not in visible
    assert "commit" not in visible
    assert all(identity not in visible for identity in OFFICIAL_IDS)
    assert all(record.identity not in visible for record in records)
    assert not hasattr(first.public_view, "final_ids")
    assert not hasattr(first.public_view, "protected_official_ids")
    assert not hasattr(first.sealed_handle, "final_ids")
    assert not hasattr(first.sealed_handle, "protected_official_ids")


def test_candidate_universe_enumeration_cannot_reproduce_public_identifier(tmp_path: Path) -> None:
    records, _, bundle = _ready_bundle(tmp_path)
    observed = bundle.public_view.opaque_panel_id
    guesses = {
        hashlib.sha256(json.dumps(
            sorted(record.identity for record in subset),
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        for subset in (
            records[:1], records[:2], records[1:3], records[2:], records
        )
    }
    assert observed not in guesses


def test_insufficient_panel_assigns_no_sealed_or_final_identity(tmp_path: Path) -> None:
    records = _records(tmp_path, tuple(1 for _ in range(13)))
    bundle = audit_panel_capacity(records, minimum_games_per_fold=7)

    assert bundle.public_view.to_dict() == {
        "opaque_panel_id": bundle.public_view.opaque_panel_id,
        "status": "insufficient_panel",
        "candidate_game_count": 13,
        "candidate_family_count": 13,
        "development_game_count": 0,
        "final_game_count": 0,
        "final_state": "unopened",
        "protected_official_validation": {
            "game_count": 18,
            "classification": "protected_official_validation",
            "identity_exposure": "withheld",
        },
    }
    assert bundle.sealed_handle is None


def test_exact_family_partition_finds_8_and_7_for_4_2_8_1(tmp_path: Path) -> None:
    records = _records(tmp_path, (4, 2, 8, 1))
    store = PrivilegedPanelStore(
        external_key=b"literal-exact-partition-key-32-byte",
        capability_token=CAPABILITY,
        allow_unblinding=True,
    )

    bundle = audit_panel_capacity(
        records,
        minimum_games_per_fold=7,
        privileged_store=store,
        protected_official_ids=OFFICIAL_IDS,
        capability=CAPABILITY,
    )

    assert bundle.public_view.status == "ready"
    assert sorted((
        bundle.public_view.development_game_count,
        bundle.public_view.final_game_count,
    )) == [7, 8]
    private = store.resolve_private(bundle.sealed_handle, capability=CAPABILITY)
    dev_families = {item.family for item in private.records if item.identity in private.development_ids}
    final_families = {item.family for item in private.records if item.identity in private.final_ids}
    assert dev_families.isdisjoint(final_families)


def test_directory_pin_covers_metadata_and_ignores_runtime_cache(tmp_path: Path) -> None:
    environment = tmp_path / "literal-environment"
    environment.mkdir()
    (environment / "game.py").write_text("VALUE = 1\n", encoding="utf-8")
    (environment / "metadata.json").write_text('{"title":"literal"}', encoding="utf-8")
    pin = PinnedEnvironment.from_path(
        identity="literal-env", family="literal-family", path=environment
    )
    (environment / "__pycache__").mkdir()
    (environment / "__pycache__" / "game.pyc").write_bytes(b"runtime-specific")
    assert pin.verify_content() is True
    (environment / "metadata.json").write_text('{"title":"changed"}', encoding="utf-8")
    assert pin.verify_content() is False


def test_missing_or_invalid_capability_cannot_seal_or_access(tmp_path: Path) -> None:
    records = _records(tmp_path, (2, 2))
    store = PrivilegedPanelStore(
        external_key=b"literal-capability-sealing-key-32b",
        capability_token=CAPABILITY,
        allow_unblinding=True,
    )
    with pytest.raises(AccessDenied):
        create_split_manifest(
            records,
            development_ids=("literal-0-0", "literal-0-1"),
            final_ids=("literal-1-0", "literal-1-1"),
            protected_official_ids=OFFICIAL_IDS,
            minimum_games_per_fold=2,
            privileged_store=store,
            capability=b"wrong",
        )
    _, backend = _backend(tmp_path)
    with pytest.raises(AccessDenied):
        backend.commit_spec(
            panel_id="opaque-literal",
            spec_sha256="a" * 64,
            expected_root=backend.current_root(),
            capability=b"wrong",
        )

    (tmp_path / "sealed").mkdir()
    _, sealed_store, sealed_bundle = _ready_bundle(tmp_path / "sealed")
    forged_handle = replace(sealed_bundle.sealed_handle, keyed_commitment="0" * 64)
    with pytest.raises(AccessDenied, match="handle"):
        sealed_store.resolve_private(forged_handle, capability=CAPABILITY)


def test_pinned_content_drift_blocks_spec_commit_without_identity_error(tmp_path: Path) -> None:
    records, store, bundle = _ready_bundle(tmp_path)
    records[0].path.write_bytes(b"drifted-after-sealing")
    _, backend = _backend(tmp_path)
    controller = PanelAccessController(store=store, backend=backend)

    with pytest.raises(AccessDenied) as caught:
        controller.commit_spec(
            bundle,
            spec_sha256="9" * 64,
            expected_root=backend.current_root(),
            capability=CAPABILITY,
        )
    assert all(record.identity not in str(caught.value) for record in records)


def test_aggregate_output_and_audit_ledger_have_no_sealed_identity(tmp_path: Path) -> None:
    records, store, bundle = _ready_bundle(tmp_path)
    _, backend = _backend(tmp_path)
    controller = PanelAccessController(store=store, backend=backend)
    committed = controller.commit_spec(
        bundle,
        spec_sha256="8" * 64,
        expected_root=backend.current_root(),
        capability=CAPABILITY,
    )
    summary, _ = controller.record_aggregate_access(
        bundle,
        spec_sha256="8" * 64,
        expected_root=committed.new_root,
        capability=CAPABILITY,
        control_mean=1.0,
        candidate_mean=2.0,
        exact_score_delta=1.0,
        game_count=2,
    )
    visible = json.dumps(summary, sort_keys=True) + backend.path.read_text(encoding="utf-8")
    assert all(record.identity not in visible for record in records)
    assert all(identity not in visible for identity in OFFICIAL_IDS)

def test_default_local_authority_refuses_unblinding(tmp_path: Path) -> None:
    _, store, bundle = _ready_bundle(tmp_path)
    _, backend = _backend(tmp_path, allow_unblinding=False)
    controller = PanelAccessController(store=store, backend=backend)
    root = backend.current_root()
    committed = controller.commit_spec(
        bundle, spec_sha256="a" * 64, expected_root=root, capability=CAPABILITY
    )
    with pytest.raises(AccessDenied, match="permanent authority"):
        controller.unblind_per_game(
            bundle,
            spec_sha256="a" * 64,
            expected_root=committed.new_root,
            capability=CAPABILITY,
        )


def test_unblinding_retires_before_resolving_and_stale_writer_fails(tmp_path: Path) -> None:
    _, store, bundle = _ready_bundle(tmp_path)
    _, backend = _backend(tmp_path)
    controller = PanelAccessController(store=store, backend=backend)
    initial = backend.current_root()
    spec_receipt = controller.commit_spec(
        bundle, spec_sha256="b" * 64, expected_root=initial, capability=CAPABILITY
    )
    identities = controller.unblind_per_game(
        bundle,
        spec_sha256="b" * 64,
        expected_root=spec_receipt.new_root,
        capability=CAPABILITY,
    )
    assert identities == ("literal-1-0", "literal-1-1")
    assert backend.panel_state(bundle.public_view.opaque_panel_id) == "retired"
    with pytest.raises(StaleLedgerRoot):
        controller.record_aggregate_access(
            bundle,
            spec_sha256="b" * 64,
            expected_root=spec_receipt.new_root,
            capability=CAPABILITY,
            control_mean=1.0,
            candidate_mean=2.0,
            exact_score_delta=1.0,
            game_count=2,
        )


def test_concurrent_aggregate_and_unblind_use_one_atomic_cas(tmp_path: Path) -> None:
    _, store, bundle = _ready_bundle(tmp_path)
    _, backend = _backend(tmp_path)
    controller = PanelAccessController(store=store, backend=backend)
    receipt = controller.commit_spec(
        bundle,
        spec_sha256="c" * 64,
        expected_root=backend.current_root(),
        capability=CAPABILITY,
    )
    barrier = threading.Barrier(3)
    outcomes: list[str] = []

    def aggregate() -> None:
        barrier.wait()
        try:
            controller.record_aggregate_access(
                bundle,
                spec_sha256="c" * 64,
                expected_root=receipt.new_root,
                capability=CAPABILITY,
                control_mean=1.0,
                candidate_mean=2.0,
                exact_score_delta=1.0,
                game_count=2,
            )
            outcomes.append("aggregate")
        except StaleLedgerRoot:
            outcomes.append("stale")

    def unblind() -> None:
        barrier.wait()
        try:
            controller.unblind_per_game(
                bundle,
                spec_sha256="c" * 64,
                expected_root=receipt.new_root,
                capability=CAPABILITY,
            )
            outcomes.append("unblind")
        except StaleLedgerRoot:
            outcomes.append("stale")

    threads = [threading.Thread(target=aggregate), threading.Thread(target=unblind)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) in (["aggregate", "stale"], ["stale", "unblind"])


def test_valid_whole_chain_replacement_is_rejected_by_external_anchor(tmp_path: Path) -> None:
    anchor, backend = _backend(tmp_path)
    original = backend.commit_spec(
        panel_id="opaque-original",
        spec_sha256="d" * 64,
        expected_root=backend.current_root(),
        capability=CAPABILITY,
    )

    alternate_path = tmp_path / "alternate.json"
    alternate = AnchoredLedgerBackend(
        alternate_path,
        anchor=MemoryRootAnchor(),
        signing_key=SIGNING_KEY,
        capability_token=CAPABILITY,
        allow_unblinding=True,
    )
    alternate.commit_spec(
        panel_id="opaque-alternate",
        spec_sha256="e" * 64,
        expected_root=alternate.current_root(),
        capability=CAPABILITY,
    )
    backend.path.write_bytes(alternate_path.read_bytes())

    with pytest.raises(AccessDenied, match="external anchor"):
        backend.commit_spec(
            panel_id="opaque-next",
            spec_sha256="f" * 64,
            expected_root=original.new_root,
            capability=CAPABILITY,
        )
    assert anchor.read() == original.new_root


def test_protected_evaluation_permit_is_bound_budgeted_and_one_use(tmp_path: Path) -> None:
    _, backend = _backend(tmp_path, durable_external=True)
    observation_authority = panels.ObservationAuthority(
        signing_key=b"literal-observation-authority-key",
        capability_token=CAPABILITY,
    )
    root = backend.current_root()
    committed = backend.commit_spec(
        panel_id="panel_random_literal",
        spec_sha256="1" * 64,
        candidate_budget=2,
        familywise_alpha=0.04,
        alpha_spending_policy="bonferroni",
        expected_root=root,
        capability=CAPABILITY,
    )
    observation = observation_authority.seal_results(
        panel_id="panel_random_literal",
        panel_role="official_validation",
        candidate_id="candidate-a",
        control_id="control-a",
        observation_payload=(
            {"game_id": "game-token-a", "seed": 11, "control_score": 0.0,
             "candidate_score": 1.0},
            {"game_id": "game-token-b", "seed": 11, "control_score": 0.0,
             "candidate_score": 1.0},
        ),
        capability=CAPABILITY,
    )
    permit = backend.authorize_evaluation(
        panel_id="panel_random_literal",
        panel_role="official_validation",
        candidate_id="candidate-a",
        control_id="control-a",
        attempt=1,
        requested_alpha=0.02,
        observation_reference=observation.opaque_reference,
        spec_sha256="1" * 64,
        expected_root=committed.new_root,
        capability=CAPABILITY,
    )
    consumed = backend.consume_evaluation(
        permit,
        panel_id="panel_random_literal",
        panel_role="official_validation",
        candidate_id="candidate-a",
        control_id="control-a",
        observation_reference=observation.opaque_reference,
        spec_sha256="1" * 64,
        capability=CAPABILITY,
    )
    assert consumed.action == "consume_evaluation"
    with pytest.raises(AccessDenied, match="used|stale"):
        backend.consume_evaluation(
            permit,
            panel_id="panel_random_literal",
            panel_role="official_validation",
            candidate_id="candidate-a",
            control_id="control-a",
            observation_reference=observation.opaque_reference,
            spec_sha256="1" * 64,
            capability=CAPABILITY,
        )


def test_candidate_budget_alpha_regating_and_observation_substitution_fail(tmp_path: Path) -> None:
    _, backend = _backend(tmp_path, durable_external=True)
    committed = backend.commit_spec(
        panel_id="panel_random_budget",
        spec_sha256="2" * 64,
        candidate_budget=1,
        familywise_alpha=0.05,
        alpha_spending_policy="bonferroni",
        expected_root=backend.current_root(),
        capability=CAPABILITY,
    )
    with pytest.raises(AccessDenied, match="alpha"):
        backend.authorize_evaluation(
            panel_id="panel_random_budget", panel_role="official_validation",
            candidate_id="candidate-a", control_id="control-a", attempt=1,
            requested_alpha=0.051, observation_reference="observation_random_a",
            spec_sha256="2" * 64, expected_root=committed.new_root,
            capability=CAPABILITY,
        )
    permit = backend.authorize_evaluation(
        panel_id="panel_random_budget", panel_role="official_validation",
        candidate_id="candidate-a", control_id="control-a", attempt=1,
        requested_alpha=0.05, observation_reference="observation_random_a",
        spec_sha256="2" * 64, expected_root=committed.new_root,
        capability=CAPABILITY,
    )
    with pytest.raises(AccessDenied, match="binding"):
        backend.consume_evaluation(
            permit,
            panel_id="panel_random_budget", panel_role="official_validation",
            candidate_id="candidate-a", control_id="control-a",
            observation_reference="observation_substituted",
            spec_sha256="2" * 64,
            capability=CAPABILITY,
        )
    with pytest.raises(AccessDenied, match="budget"):
        backend.authorize_evaluation(
            panel_id="panel_random_budget", panel_role="official_validation",
            candidate_id="candidate-b", control_id="control-a", attempt=2,
            requested_alpha=0.05, observation_reference="observation_random_b",
            spec_sha256="2" * 64, expected_root=permit.new_root,
            capability=CAPABILITY,
        )
    with pytest.raises(AccessDenied, match="spec"):
        backend.authorize_evaluation(
            panel_id="panel_random_budget", panel_role="official_validation",
            candidate_id="candidate-b", control_id="control-a", attempt=2,
            requested_alpha=0.05, observation_reference="observation_random_b",
            spec_sha256="3" * 64, expected_root=permit.new_root,
            capability=CAPABILITY,
        )


def test_attempts_are_sequential_consumed_and_candidate_ids_cannot_be_regated(
    tmp_path: Path,
) -> None:
    _, backend = _backend(tmp_path, durable_external=True)
    committed = backend.commit_spec(
        panel_id="panel-sequential", spec_sha256="4" * 64,
        candidate_budget=2, familywise_alpha=0.04,
        alpha_spending_policy="bonferroni", expected_root=backend.current_root(),
        capability=CAPABILITY,
    )
    first = backend.authorize_evaluation(
        panel_id="panel-sequential", panel_role="official_validation",
        candidate_id="candidate-a", control_id="control", attempt=1,
        requested_alpha=0.02, observation_reference="observation-a",
        spec_sha256="4" * 64, expected_root=committed.new_root,
        capability=CAPABILITY,
    )
    with pytest.raises(AccessDenied, match="consumed"):
        backend.authorize_evaluation(
            panel_id="panel-sequential", panel_role="official_validation",
            candidate_id="candidate-b", control_id="control", attempt=2,
            requested_alpha=0.02, observation_reference="observation-b",
            spec_sha256="4" * 64, expected_root=first.new_root,
            capability=CAPABILITY,
        )
    consumed = backend.consume_evaluation(
        first, panel_id="panel-sequential", panel_role="official_validation",
        candidate_id="candidate-a", control_id="control",
        observation_reference="observation-a", spec_sha256="4" * 64,
        capability=CAPABILITY,
    )
    with pytest.raises(AccessDenied, match="candidate.*already"):
        backend.authorize_evaluation(
            panel_id="panel-sequential", panel_role="official_validation",
            candidate_id="candidate-a", control_id="control", attempt=2,
            requested_alpha=0.02, observation_reference="observation-c",
            spec_sha256="4" * 64, expected_root=consumed.new_root,
            capability=CAPABILITY,
        )
    second = backend.authorize_evaluation(
        panel_id="panel-sequential", panel_role="official_validation",
        candidate_id="candidate-b", control_id="control", attempt=2,
        requested_alpha=0.02, observation_reference="observation-b",
        spec_sha256="4" * 64, expected_root=consumed.new_root,
        capability=CAPABILITY,
    )
    assert second.attempt == 2


@pytest.mark.parametrize("unsupported_policy", ["holm", "fixed_sequence"])
def test_non_bonferroni_labels_are_rejected_without_ordered_stop_rules(
    tmp_path: Path, unsupported_policy: str,
) -> None:
    _, backend = _backend(tmp_path)
    with pytest.raises(AccessDenied, match="alpha-spending"):
        backend.commit_spec(
            panel_id="panel-no-holm", spec_sha256="5" * 64,
            candidate_budget=2, familywise_alpha=0.05,
            alpha_spending_policy=unsupported_policy, expected_root=backend.current_root(),
            capability=CAPABILITY,
        )


def test_process_local_anchor_cannot_authorize_protected_evaluation(tmp_path: Path) -> None:
    _, backend = _backend(tmp_path)
    committed = backend.commit_spec(
        panel_id="panel-ephemeral", spec_sha256="6" * 64,
        candidate_budget=1, familywise_alpha=0.05,
        alpha_spending_policy="bonferroni", expected_root=backend.current_root(),
        capability=CAPABILITY,
    )
    with pytest.raises(AccessDenied, match="durable external"):
        backend.authorize_evaluation(
            panel_id="panel-ephemeral", panel_role="official_validation",
            candidate_id="candidate", control_id="control", attempt=1,
            requested_alpha=0.05, observation_reference="observation",
            spec_sha256="6" * 64, expected_root=committed.new_root,
            capability=CAPABILITY,
        )


def test_large_family_partition_finishes_without_exponential_enumeration() -> None:
    module_path = str(Path(__file__).with_name("evaluation_panels.py"))
    script = f'''
import importlib.util, pathlib, sys
p = pathlib.Path({module_path!r})
s = importlib.util.spec_from_file_location("partition_perf", p)
m = importlib.util.module_from_spec(s); sys.modules[s.name] = m; s.loader.exec_module(m)
records = tuple(m.PinnedEnvironment(f"g{{i}}", f"f{{i}}", pathlib.Path("."), "0" * 64) for i in range(40))
result = m._exact_family_partition(records, 20)
print(len(result[0]), len(result[1]))
'''
    completed = subprocess.run(
        [sys.executable, "-c", script],
        text=True,
        capture_output=True,
        timeout=1.0,
        check=True,
    )
    assert completed.stdout.strip() == "20 20"
