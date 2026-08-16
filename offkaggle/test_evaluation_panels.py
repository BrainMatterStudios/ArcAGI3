from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


def _load_module():
    path = Path(__file__).with_name("evaluation_panels.py")
    assert path.is_file(), f"missing evaluation panels module: {path}"
    spec = importlib.util.spec_from_file_location("qwen38_test_evaluation_panels", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


panels = _load_module()
AccessLedger = panels.AccessLedger
PanelAccessError = panels.PanelAccessError
PinnedEnvironment = panels.PinnedEnvironment
audit_panel_capacity = panels.audit_panel_capacity
create_split_manifest = panels.create_split_manifest


OFFICIAL_IDS = tuple(f"official-protected-{index:02d}" for index in range(18))


def _pin(tmp_path: Path, identity: str, family: str, body: bytes) -> PinnedEnvironment:
    path = tmp_path / f"{identity}.env"
    path.write_bytes(body)
    return PinnedEnvironment.from_file(identity=identity, family=family, path=path)


def test_family_cannot_cross_development_and_final_folds(tmp_path: Path) -> None:
    records = (
        _pin(tmp_path, "literal-dev-a", "literal-family-a", b"one"),
        _pin(tmp_path, "literal-final-a", "literal-family-a", b"two"),
    )

    with pytest.raises(ValueError, match="family leakage"):
        create_split_manifest(
            records,
            development_ids=("literal-dev-a",),
            final_ids=("literal-final-a",),
            minimum_games_per_fold=1,
            protected_official_ids=OFFICIAL_IDS,
        )


def test_manifest_pins_content_and_detects_later_drift(tmp_path: Path) -> None:
    records = tuple(
        _pin(tmp_path, f"literal-{index}", f"family-{index}", f"body-{index}".encode())
        for index in range(4)
    )
    manifest = create_split_manifest(
        records,
        development_ids=("literal-0", "literal-1"),
        final_ids=("literal-2", "literal-3"),
        minimum_games_per_fold=2,
        protected_official_ids=OFFICIAL_IDS,
    )
    first_digest = manifest.manifest_sha256

    assert manifest.verify_content() == ()
    assert create_split_manifest(
        records,
        development_ids=("literal-0", "literal-1"),
        final_ids=("literal-2", "literal-3"),
        minimum_games_per_fold=2,
        protected_official_ids=OFFICIAL_IDS,
    ).manifest_sha256 == first_digest

    records[0].path.write_bytes(b"changed")
    assert manifest.verify_content() == ("content_hash_mismatch",)


def test_thirteen_games_fail_closed_without_assigning_final_fold(tmp_path: Path) -> None:
    records = tuple(
        _pin(tmp_path, f"literal-{index:02d}", f"family-{index:02d}", b"x")
        for index in range(13)
    )

    manifest = audit_panel_capacity(
        records,
        minimum_games_per_fold=7,
        protected_official_ids=OFFICIAL_IDS,
    )

    assert manifest.status == "insufficient_panel"
    assert manifest.final_state == "unopened"
    assert manifest.development_count == 0
    assert manifest.final_count == 0
    assert manifest.ordinary_summary() == {
        "status": "insufficient_panel",
        "manifest_sha256": manifest.manifest_sha256,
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


def test_aggregate_access_reveals_no_identity_and_unblinding_retires_fold(
    tmp_path: Path,
) -> None:
    records = tuple(
        _pin(tmp_path, f"literal-{index}", f"family-{index}", f"v{index}".encode())
        for index in range(4)
    )
    manifest = create_split_manifest(
        records,
        development_ids=("literal-0", "literal-1"),
        final_ids=("literal-2", "literal-3"),
        minimum_games_per_fold=2,
        protected_official_ids=OFFICIAL_IDS,
    )
    ledger_path = tmp_path / "ledger.json"
    ledger_path.write_text('{"schema_version":1,"events":[]}', encoding="utf-8")
    ledger = AccessLedger(ledger_path)

    summary = ledger.record_aggregate_access(
        manifest,
        control_mean=10.0,
        candidate_mean=12.5,
        exact_score_delta=2.5,
        game_count=2,
    )
    visible = json.dumps(summary, sort_keys=True) + ledger_path.read_text(encoding="utf-8")
    assert "literal-2" not in visible
    assert "literal-3" not in visible
    assert summary == {
        "access": "aggregate_only",
        "panel": "final",
        "game_count": 2,
        "control_mean": 10.0,
        "candidate_mean": 12.5,
        "exact_score_delta": 2.5,
        "final_state": "unopened",
    }

    assert ledger.unblind_per_game(manifest) == ("literal-2", "literal-3")
    assert ledger.state_for(manifest) == "retired"
    retired_ledger = ledger_path.read_text(encoding="utf-8")
    assert "literal-2" not in retired_ledger
    assert "literal-3" not in retired_ledger
    with pytest.raises(PanelAccessError, match="retired"):
        ledger.unblind_per_game(manifest)
    with pytest.raises(PanelAccessError, match="retired"):
        ledger.record_aggregate_access(
            manifest,
            control_mean=1.0,
            candidate_mean=1.0,
            exact_score_delta=0.0,
            game_count=2,
        )


def test_ledger_rejects_tampering_without_echoing_panel_identities(tmp_path: Path) -> None:
    records = tuple(
        _pin(tmp_path, f"literal-{index}", f"family-{index}", b"same")
        for index in range(4)
    )
    manifest = create_split_manifest(
        records,
        development_ids=("literal-0", "literal-1"),
        final_ids=("literal-2", "literal-3"),
        minimum_games_per_fold=2,
        protected_official_ids=OFFICIAL_IDS,
    )
    ledger_path = tmp_path / "ledger.json"
    ledger_path.write_text('{"schema_version":1,"events":[]}', encoding="utf-8")
    ledger = AccessLedger(ledger_path)
    ledger.record_aggregate_access(
        manifest,
        control_mean=1.0,
        candidate_mean=2.0,
        exact_score_delta=1.0,
        game_count=2,
    )
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    payload["events"][0]["event_sha256"] = hashlib.sha256(b"tampered").hexdigest()
    ledger_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(PanelAccessError) as caught:
        ledger.state_for(manifest)
    assert "literal-2" not in str(caught.value)
    assert "literal-3" not in str(caught.value)


def test_environment_directory_hash_covers_metadata_but_ignores_runtime_cache(
    tmp_path: Path,
) -> None:
    environment = tmp_path / "literal-environment"
    environment.mkdir()
    (environment / "game.py").write_text("VALUE = 1\n", encoding="utf-8")
    (environment / "metadata.json").write_text('{"title":"literal"}', encoding="utf-8")
    pin = PinnedEnvironment.from_path(
        identity="literal-env", family="literal-family", path=environment
    )

    cache = environment / "__pycache__"
    cache.mkdir()
    (cache / "game.pyc").write_bytes(b"runtime-specific")
    assert pin.verify_content() is True

    (environment / "metadata.json").write_text('{"title":"changed"}', encoding="utf-8")
    assert pin.verify_content() is False


def test_official_validation_is_pinned_but_withheld_from_ordinary_summary(
    tmp_path: Path,
) -> None:
    records = tuple(
        _pin(tmp_path, f"literal-{index}", f"family-{index}", b"pin")
        for index in range(4)
    )
    manifest = create_split_manifest(
        records,
        development_ids=("literal-0", "literal-1"),
        final_ids=("literal-2", "literal-3"),
        minimum_games_per_fold=2,
        protected_official_ids=OFFICIAL_IDS,
    )

    visible = json.dumps(manifest.ordinary_summary(), sort_keys=True)
    assert manifest.protected_official_sha256 == hashlib.sha256(
        json.dumps(list(OFFICIAL_IDS), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert all(identity not in visible for identity in OFFICIAL_IDS)

    with pytest.raises(ValueError, match="exactly 18"):
        create_split_manifest(
            records,
            development_ids=("literal-0", "literal-1"),
            final_ids=("literal-2", "literal-3"),
            minimum_games_per_fold=2,
            protected_official_ids=OFFICIAL_IDS[:-1],
        )
