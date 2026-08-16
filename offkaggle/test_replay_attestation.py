from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import ast
import hashlib
import json
from pathlib import Path
from typing import Mapping

import pytest

from offkaggle.replay_attestation import (
    ACTION_HISTORY_DOMAIN,
    ReplayFacts,
    ReplayOutcome,
    attest_replay,
    bound_file,
    canonical_action_history,
    canonical_action_sha256,
    compare_replay,
    replay_attestation_sha256,
    replay_facts_from_dict,
    replay_facts_to_dict,
    revalidate_replay_sidecar,
    run_fresh_replay,
    scorecard_outcome,
    select_benchmark_game_run,
    validate_replay_set,
)


HEX_A = "a" * 64
HEX_B = "b" * 64
NOW = datetime(2026, 8, 17, 12, 0, tzinfo=timezone.utc)


def _facts(**changes: object) -> ReplayFacts:
    projection = {
        "schema_version": 1,
        "nonce": "nonce-1",
        "timestamp_utc": "2026-08-17T12:00:00Z",
        "source_id": "ar25-0c556536",
        "clone_id": "k000",
        "simulator_clone_id": "k000",
        "environment_seed": 38101,
        "environment_score": 7.0833,
        "play_count": 1,
        "selected_play": {
            "score": 7.0833, "levels_completed": 2, "actions": 105,
            "resets": 0, "actions_per_level": [64, 32, 9, 0, 0, 0, 0, 0],
            "baseline_actions": [1, 1, 1, 1, 1, 1, 1, 1],
            "state": "GAME_OVER",
        },
    }
    projection["projection_sha256"] = hashlib.sha256(
        b"arcagi3-finalist-scorecard-projection-v1\0" + json.dumps(
            projection, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    facts = ReplayFacts(
        schema_version=1,
        block_id="block-1",
        run_id="run-1",
        experimental_arm="control",
        clone_id="k000",
        source_id="ar25-0c556536",
        result_sha256=HEX_A,
        benchmark_sha256=HEX_B,
        action_history_sha256="c" * 64,
        source_environment_sha256="d" * 64,
        environment_manifest_sha256="e" * 64,
        toolkit_revision="f12822c4d550121c35a275008d964afbbed47d2f",
        toolkit_scorecard_sha256="f" * 64,
        arcengine_version="0.1.0",
        arcengine_code_sha256="1" * 64,
        replay_code_sha256="2" * 64,
        attestor_code_sha256="3" * 64,
        environment_seed=38101,
        levels_completed=2,
        levels_total=8,
        actions_per_level=(64, 32, 9, 0, 0, 0, 0, 0),
        action_count=105,
        fresh_score=7.0833,
        scorecard_provenance=projection,
        result_completed_utc="2026-08-17T11:58:00Z",
        replayed_utc="2026-08-17T12:00:00Z",
    )
    return replace(facts, **changes)


def test_canonical_actions_are_mapping_order_stable_and_action_order_sensitive() -> None:
    first = {"history": [
        {"action": {"data": {"y": 4, "x": 3}, "id": "ACTION6"}},
        {"action": {"id": "ACTION2", "data": {}}},
    ]}
    reordered_mapping = {"history": [
        {"action": {"id": "ACTION6", "data": {"x": 3, "y": 4}}},
        {"action": {"data": {}, "id": "ACTION2"}},
    ]}
    reversed_actions = {"history": list(reversed(first["history"]))}

    assert canonical_action_history(first) == (
        {"index": 1, "action_id": "ACTION6", "data": {"x": 3, "y": 4}},
        {"index": 2, "action_id": "ACTION2", "data": {}},
    )
    assert canonical_action_sha256(first) == canonical_action_sha256(reordered_mapping)
    assert canonical_action_sha256(first) != canonical_action_sha256(reversed_actions)
    expected_bytes = ACTION_HISTORY_DOMAIN + json.dumps(
        list(canonical_action_history(first)), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ).encode("ascii")
    assert canonical_action_sha256(first) == hashlib.sha256(expected_bytes).hexdigest()


@pytest.mark.parametrize("bad", [
    {},
    {"history": "bad"},
    {"history": [{"action": {"id": "ACTION9", "data": {}}}]},
    {"history": [{"action": {"id": "ACTION1", "data": {"x": 1}}}]},
    {"history": [{"action": {"id": "ACTION6", "data": {"x": True, "y": 2}}}]},
    {"history": [{"action": {"id": "ACTION6", "data": {"x": 64, "y": 2}}}]},
    {"history": [{"action": {"id": "ACTION6", "data": {"x": 1, "y": 2, "z": 3}}}]},
    {"history": [{"action": {"id": "ACTION2", "data": {}, "extra": 1}}]},
])
def test_canonical_actions_reject_malformed_or_non_engine_history(bad: object) -> None:
    with pytest.raises(ValueError):
        canonical_action_history(bad)


def test_replay_digest_excludes_only_its_own_field_and_round_trips() -> None:
    facts = _facts()
    payload = replay_facts_to_dict(facts, include_attestation=True)
    assert payload["attestation_sha256"] == replay_attestation_sha256(facts)
    assert replay_facts_from_dict(payload) == facts
    payload["attestation_sha256"] = "0" * 64
    assert replay_facts_from_dict(payload, verify_digest=False) == facts
    with pytest.raises(ValueError, match="attestation_sha256"):
        replay_facts_from_dict(payload)


def test_compare_replay_aggregates_identity_hash_score_depth_apl_count_and_time() -> None:
    expected = _facts()
    actual = replace(
        expected,
        clone_id="k999",
        result_sha256="9" * 64,
        fresh_score=7.08334,
        levels_completed=3,
        actions_per_level=(64,) * 8,
        action_count=512,
        replayed_utc="2026-08-17T11:57:00Z",
    )
    violations = compare_replay(expected, actual, now_utc=NOW)
    assert violations == [
        "clone_id mismatch: expected 'k000', got 'k999'",
        f"result_sha256 mismatch: expected '{HEX_A}', got '{'9' * 64}'",
        "levels_completed mismatch: expected 2, got 3",
        "actions_per_level mismatch: expected [64, 32, 9, 0, 0, 0, 0, 0], got [64, 64, 64, 64, 64, 64, 64, 64]",
        "action_count mismatch: expected 105, got 512",
        "scorecard_provenance timestamp differs from replayed_utc",
        "scorecard_provenance clone_id differs from replay facts",
        "scorecard_provenance selected_play levels differ",
        "scorecard_provenance selected_play actions differ",
        "scorecard_provenance selected_play APL differs",
        "replayed_utc precedes result_completed_utc",
    ]
    # Four-decimal normalization is intentional, not binary-float equality.
    assert not any("fresh_score" in item for item in violations)


@pytest.mark.parametrize("field,value", [
    ("result_sha256", "A" * 64),
    ("environment_seed", True),
    ("levels_completed", -1),
    ("levels_total", True),
    ("actions_per_level", (1,)),
    ("action_count", True),
    ("fresh_score", float("nan")),
    ("fresh_score", 100.0001),
    ("replayed_utc", "2026-08-17T12:00:00"),
])
def test_compare_replay_rejects_malformed_facts(field: str, value: object) -> None:
    violations = compare_replay(_facts(), replace(_facts(), **{field: value}), now_utc=NOW)
    assert any(field in item for item in violations), violations


def test_compare_replay_rejects_material_future_timestamp() -> None:
    future = (NOW + timedelta(minutes=6)).isoformat().replace("+00:00", "Z")
    assert "replayed_utc is materially future-dated" in compare_replay(
        _facts(), replace(_facts(), replayed_utc=future), now_utc=NOW,
    )


def test_compare_replay_rejects_self_consistent_but_malformed_scorecard_projection() -> None:
    bad = dict(_facts().scorecard_provenance)
    bad["api_key"] = "SECRET"
    bad_without_digest = {k: v for k, v in bad.items() if k != "projection_sha256"}
    bad["projection_sha256"] = hashlib.sha256(
        b"arcagi3-finalist-scorecard-projection-v1\0" + json.dumps(
            bad_without_digest, sort_keys=True, separators=(",", ":"),
            ensure_ascii=True, allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    violations = compare_replay(_facts(), replace(_facts(), scorecard_provenance=bad), now_utc=NOW)
    assert any("scorecard_provenance schema" in item for item in violations)


def test_compare_replay_requires_scorecard_and_attestation_timestamp_agreement() -> None:
    bad = dict(_facts().scorecard_provenance)
    bad["timestamp_utc"] = "2026-08-17T11:59:00Z"
    without_digest = {k: v for k, v in bad.items() if k != "projection_sha256"}
    bad["projection_sha256"] = hashlib.sha256(
        b"arcagi3-finalist-scorecard-projection-v1\0" + json.dumps(
            without_digest, sort_keys=True, separators=(",", ":"),
            ensure_ascii=True, allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    violations = compare_replay(_facts(), replace(_facts(), scorecard_provenance=bad), now_utc=NOW)
    assert "scorecard_provenance timestamp differs from replayed_utc" in violations


def test_validate_replay_set_requires_exact_clone_set_without_duplicates_or_extras() -> None:
    expected = (_facts(), replace(_facts(), clone_id="k001", source_id="vc33-12345678"))
    observed = (
        _facts(),
        replace(_facts(), clone_id="k000"),
        replace(_facts(), clone_id="k999", source_id="extra-12345678"),
    )
    assert validate_replay_set(expected, observed, now_utc=NOW) == [
        "duplicate replay identity: control/k000/ar25-0c556536",
        "missing replay identity: control/k001/vc33-12345678",
        "extra replay identity: control/k999/extra-12345678",
    ]


def test_validate_replay_set_reports_nested_fact_mismatches_in_stable_order() -> None:
    expected = (_facts(),)
    observed = (replace(_facts(), benchmark_sha256="0" * 64, fresh_score=8.0),)
    assert validate_replay_set(expected, observed, now_utc=NOW) == [
        f"control/k000/ar25-0c556536: benchmark_sha256 mismatch: expected '{HEX_B}', got '{'0' * 64}'",
        "control/k000/ar25-0c556536: fresh_score mismatch at four decimals: expected 7.0833, got 8.0000",
        "control/k000/ar25-0c556536: scorecard_provenance environment_score differs from replay facts",
        "control/k000/ar25-0c556536: scorecard_provenance selected_play score differs",
    ]


def test_bound_file_hashes_exact_bytes_and_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "result.json"
    target.write_bytes(b'{"not":"re-encoded"}\n')
    bound = bound_file(target)
    assert bound.content == b'{"not":"re-encoded"}\n'
    assert bound.sha256 == hashlib.sha256(bound.content).hexdigest()
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        bound_file(link)


def test_select_benchmark_game_run_requires_exactly_one_decodable_clone() -> None:
    run = {"game_id": "k000", "history": []}
    assert select_benchmark_game_run(
        json.dumps({"game_runs": [run]}).encode(), "k000",
    ) == run
    for payload in (
        b"not-json",
        json.dumps({"game_runs": []}).encode(),
        json.dumps({"game_runs": [run, run]}).encode(),
        json.dumps({"game_runs": "bad"}).encode(),
    ):
        with pytest.raises(ValueError):
            select_benchmark_game_run(payload, "k000")


class _FakeEnvironment:
    def __init__(self, calls: list[object], *, fail: bool = False) -> None:
        self.calls = calls
        self.fail = fail

    def step(self, action: object, data: dict[str, int]) -> object:
        self.calls.append((action, data))
        if self.fail:
            raise RuntimeError("step failed")
        return object()


class _FakeClient:
    def __init__(self, calls: list[object], outcome: ReplayOutcome, *, fail: bool = False) -> None:
        self.calls = calls
        self.outcome = outcome
        self.fail = fail

    def create_scorecard(self, **kwargs: object) -> str:
        self.calls.append(("create_scorecard", kwargs))
        return "card-1"

    def make(self, game_id: str, **kwargs: object) -> _FakeEnvironment:
        self.calls.append(("make", game_id, kwargs))
        return _FakeEnvironment(self.calls, fail=self.fail)

    def close_scorecard(self, scorecard_id: str) -> ReplayOutcome:
        self.calls.append(("close_scorecard", scorecard_id))
        return self.outcome


class _FakeServer:
    def __init__(self, calls: list[object], source_id: str) -> None:
        self.calls = calls
        self.source_id = source_id
        self.exposed_game_ids = ["k000"]
        self.api_key = "must-not-appear"
        self.base_url = "http://127.0.0.1:1"
        self._arcade = type("Arcade", (), {"available_environments": [
            type("Info", (), {
                "game_id": "k000",
                "private_tags": [f"taaf_source_game:{source_id}"],
            })(),
        ]})()

    def start(self) -> "_FakeServer":
        self.calls.append("start")
        return self

    def stop(self) -> None:
        self.calls.append("stop")


def _outcome() -> ReplayOutcome:
    return ReplayOutcome(
        levels_completed=2,
        levels_total=8,
        actions_per_level=(2, 0, 0, 0, 0, 0, 0, 0),
        action_count=2,
        score=7.0833,
        scorecard_provenance={"projection_sha256": "4" * 64},
    )


def test_fresh_replay_uses_make_seed_without_reset_and_stops_server() -> None:
    calls: list[object] = []
    source = "ar25-0c556536"
    result = run_fresh_replay(
        {"game_id": "k000", "history": [
            {"action": {"id": "ACTION2", "data": {}}},
            {"action": {"id": "ACTION6", "data": {"x": 3, "y": 4}}},
        ]},
        clone_id="k000",
        source_id=source,
        environment_seed=38101,
        environments_dir=Path("/verified/environments"),
        server_factory=lambda **kwargs: _FakeServer(calls, source),
        client_factory=lambda **kwargs: _FakeClient(calls, _outcome()),
        action_resolver=lambda name: f"enum:{name}",
        outcome_reader=lambda closed, **kwargs: closed,
    )
    assert result == _outcome()
    assert calls == [
        "start",
        ("create_scorecard", {"opaque": {"replay": "finalist-attestation-v1"}}),
        ("make", "k000", {"seed": 38101, "scorecard_id": "card-1"}),
        ("enum:ACTION2", {}),
        ("enum:ACTION6", {"x": 3, "y": 4}),
        ("close_scorecard", "card-1"),
        "stop",
    ]


def test_fresh_replay_stops_server_on_action_exception() -> None:
    calls: list[object] = []
    source = "ar25-0c556536"
    with pytest.raises(RuntimeError, match="step failed"):
        run_fresh_replay(
            {"game_id": "k000", "history": [
                {"action": {"id": "ACTION2", "data": {}}},
            ]}, clone_id="k000", source_id=source, environment_seed=1,
            environments_dir=Path("/verified/environments"),
            server_factory=lambda **kwargs: _FakeServer(calls, source),
            client_factory=lambda **kwargs: _FakeClient(calls, _outcome(), fail=True),
            action_resolver=lambda name: name,
            outcome_reader=lambda closed, **kwargs: closed,
        )
    assert calls[-1] == "stop"


def test_fresh_replay_rejects_substituted_private_source_tag_and_stops() -> None:
    calls: list[object] = []
    with pytest.raises(ValueError, match="private source tag"):
        run_fresh_replay(
            {"game_id": "k000", "history": []}, clone_id="k000",
            source_id="ar25-0c556536", environment_seed=1,
            environments_dir=Path("/verified/environments"),
            server_factory=lambda **kwargs: _FakeServer(calls, "vc33-deadbeef"),
            client_factory=lambda **kwargs: _FakeClient(calls, _outcome()),
            action_resolver=lambda name: name,
            outcome_reader=lambda closed, **kwargs: closed,
        )
    assert calls == ["start", "stop"]


def test_scorecard_outcome_is_compact_redacted_and_derived_from_closed_card() -> None:
    closed = {
        "score": 7.0833,
        "api_key": "SECRET-MUST-NOT-SURVIVE",
        "card_id": "secret-ish-card-id",
        "environments": [{
            "id": "k000",
            "level_count": 8,
            "runs": [{
                "id": None, "guid": "secret-guid", "score": 7.0833,
                "levels_completed": 2, "actions": 105, "resets": 0,
                "state": "GAME_OVER", "level_actions": [64, 32, 9, 0, 0, 0, 0, 0],
                "level_baseline_actions": [41, 22, 14, 10, 8, 7, 6, 5],
                "frame": "huge-private-data",
            }],
        }],
    }
    outcome = scorecard_outcome(
        closed, clone_id="k000", source_id="ar25-0c556536", environment_seed=38101,
        replayed_utc="2026-08-17T12:00:00Z", nonce="nonce-1",
    )
    assert outcome.levels_completed == 2
    assert outcome.levels_total == 8
    assert outcome.actions_per_level == (64, 32, 9, 0, 0, 0, 0, 0)
    assert outcome.action_count == 105
    assert outcome.score == 7.0833
    projection = outcome.scorecard_provenance
    assert projection == {
        "schema_version": 1,
        "nonce": "nonce-1",
        "timestamp_utc": "2026-08-17T12:00:00Z",
        "source_id": "ar25-0c556536",
        "clone_id": "k000",
        "simulator_clone_id": "k000",
        "environment_seed": 38101,
        "environment_score": 7.0833,
        "play_count": 1,
        "selected_play": {
            "score": 7.0833, "levels_completed": 2, "actions": 105,
            "resets": 0, "actions_per_level": [64, 32, 9, 0, 0, 0, 0, 0],
            "baseline_actions": [41, 22, 14, 10, 8, 7, 6, 5],
            "state": "GAME_OVER",
        },
        "projection_sha256": projection["projection_sha256"],
    }
    serialized = json.dumps(projection)
    assert "SECRET" not in serialized
    assert "guid" not in serialized
    assert "frame" not in serialized
    without_digest = {k: v for k, v in projection.items() if k != "projection_sha256"}
    assert projection["projection_sha256"] == hashlib.sha256(
        b"arcagi3-finalist-scorecard-projection-v1\0" + json.dumps(
            without_digest, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()


@pytest.mark.parametrize("mutation", [
    {"environments": []},
    {"environments": [{"id": "k000", "level_count": 8, "runs": []}]},
    {"environments": [{"id": "k999", "level_count": 8, "runs": [{}]}]},
])
def test_scorecard_outcome_rejects_incomplete_or_substituted_card(mutation: dict) -> None:
    with pytest.raises(ValueError):
        scorecard_outcome(
            {"score": 1.0, **mutation}, clone_id="k000",
            source_id="ar25-0c556536", environment_seed=1,
            replayed_utc="2026-08-17T12:00:00Z", nonce="n",
        )


def test_attest_replay_hashes_authoritative_files_before_decode_and_ignores_driver_scorer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    result_path = tmp_path / "patch_closure_result.json"
    result_payload = {
        "block_id": "block-1", "run_id": "run-1", "experimental_arm": "control",
        "ended_utc": "2026-08-17T11:58:00Z",
        "rows": [{
            "clone_id": "k000", "source_id": "ar25-0c556536", "score": 12.5,
            "levels_completed": 1, "levels_total": 2,
            "actions_per_level": [1, 0], "actions_total": 1, "action_count": 1,
        }],
    }
    result_path.write_text(json.dumps(result_payload), encoding="utf-8")
    benchmark_path = tmp_path / "benchmark.json"
    game_run = {
        "game_id": "k000", "history": [
            {"action": {"id": "ACTION2", "data": {}}},
        ], "levels_completed": 1, "number_of_levels": 2,
        "actions_per_level": [1, 0], "final_score": 12.5,
    }
    benchmark_path.write_text(json.dumps({"game_runs": [game_run]}), encoding="utf-8")
    environments = tmp_path / "environments"
    source_file = environments / "ar25/0c556536/ar25.py"
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(b"class AR25: pass\n")
    (source_file.parent / "metadata.json").write_text("{}", encoding="utf-8")
    toolkit_scorecard = tmp_path / "scorecard.py"
    toolkit_scorecard.write_bytes(b"scorecard bytes\n")
    replay_code = tmp_path / "subject.py"
    replay_code.write_bytes(b"subject replay bytes\n")
    arcengine_root = tmp_path / "arcengine"
    arcengine_root.mkdir()
    (arcengine_root / "__init__.py").write_bytes(b"__version__='test'\n")

    class PoisonDriver:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"driver scorer was accessed: {name}")

    monkeypatch.setitem(__import__("sys").modules, "pc_driver", PoisonDriver())
    observed: dict[str, object] = {}

    def fake_replay(run: Mapping[str, object], **kwargs: object) -> ReplayOutcome:
        observed["run"] = run
        observed.update(kwargs)
        return scorecard_outcome(
            {"score": 12.5, "environments": [{
                "id": "k000", "level_count": 2, "runs": [{
                    "id": None, "score": 12.5, "levels_completed": 1,
                    "actions": 1, "resets": 0, "state": "NOT_FINISHED",
                    "level_actions": [1, 0], "level_baseline_actions": [2, 3],
                }],
            }]}, clone_id="k000", declared_clone_id="k000",
            source_id="ar25-0c556536", environment_seed=38101,
            replayed_utc="2026-08-17T12:00:00Z", nonce="test-nonce",
        )

    facts = attest_replay(
        result_path=result_path, benchmark_path=benchmark_path,
        block_id="block-1", run_id="run-1", experimental_arm="control",
        clone_id="k000", source_id="ar25-0c556536", environment_seed=38101,
        environments_dir=environments,
        environment_manifest_sha256="e" * 64,
        toolkit_revision="toolkit-rev", toolkit_scorecard_path=toolkit_scorecard,
        replay_code_path=replay_code, arcengine_version="test",
        arcengine_root=arcengine_root, replayed_utc="2026-08-17T12:00:00Z",
        replay_runner=fake_replay, now_utc=NOW,
    )
    assert facts.result_sha256 == hashlib.sha256(result_path.read_bytes()).hexdigest()
    assert facts.benchmark_sha256 == hashlib.sha256(benchmark_path.read_bytes()).hexdigest()
    assert facts.action_history_sha256 == canonical_action_sha256(game_run)
    assert facts.source_environment_sha256 == hashlib.sha256(source_file.read_bytes()).hexdigest()
    assert facts.toolkit_scorecard_sha256 == hashlib.sha256(toolkit_scorecard.read_bytes()).hexdigest()
    assert facts.replay_code_sha256 == hashlib.sha256(replay_code.read_bytes()).hexdigest()
    assert facts.levels_completed == 1
    assert facts.fresh_score == 12.5
    assert observed["run"] == game_run


def test_attest_replay_requires_full_source_id_and_exact_result_identity(tmp_path: Path) -> None:
    result = tmp_path / "result.json"
    result.write_text(json.dumps({
        "block_id": "wrong", "run_id": "run-1", "experimental_arm": "control",
        "ended_utc": "2026-08-17T11:58:00Z",
        "rows": [{"clone_id": "k000", "source_game": "ar25"}],
    }), encoding="utf-8")
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps({
        "game_runs": [{"game_id": "k000", "history": []}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="full source_id"):
        attest_replay(
            result_path=result, benchmark_path=benchmark, block_id="block-1",
            run_id="run-1", experimental_arm="control", clone_id="k000",
            source_id="ar25", environment_seed=1,
            environments_dir=tmp_path, environment_manifest_sha256="e" * 64,
            toolkit_revision="r", toolkit_scorecard_path=result,
            replay_code_path=result, arcengine_version="x", arcengine_root=tmp_path,
            replayed_utc="2026-08-17T12:00:00Z",
            now_utc=NOW,
        )


def test_sidecar_revalidation_detects_result_or_benchmark_mutation(tmp_path: Path) -> None:
    arm_root = tmp_path / "arm"
    result_root = arm_root / "run"
    result_root.mkdir(parents=True)
    result_path = result_root / "patch_closure_result.json"
    result = {
        "block_id": "block-1", "run_id": "run-1", "experimental_arm": "control",
        "ended_utc": "2026-08-17T11:58:00Z",
        "rows": [{
            "clone_id": "k000", "source_id": "ar25-0c556536", "score": 7.0833,
            "levels_completed": 2, "levels_total": 8,
            "actions_per_level": [64, 32, 9, 0, 0, 0, 0, 0],
            "actions_total": 105, "action_count": 105,
        }],
    }
    result_path.write_text(json.dumps(result), encoding="utf-8")
    benchmark_path = result_root / "taaf_harness_artifacts/benchmark.json"
    benchmark_path.parent.mkdir()
    game_run = {
        "game_id": "k000",
        "history": [{"action": {"id": "ACTION2", "data": {}}}] * 105,
        "levels_completed": 2, "number_of_levels": 8,
        "actions_per_level": [64, 32, 9, 0, 0, 0, 0, 0], "final_score": 7.0833,
    }
    benchmark_path.write_text(json.dumps({"game_runs": [game_run]}), encoding="utf-8")
    environments = tmp_path / "environments"
    source_path = environments / "ar25/0c556536/ar25.py"
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b"source\n")
    (source_path.parent / "metadata.json").write_text("{}", encoding="utf-8")
    toolkit_path = tmp_path / "scorecard.py"
    toolkit_path.write_bytes(b"toolkit\n")
    replay_code = tmp_path / "replay.py"
    replay_code.write_bytes(b"replay\n")
    arcengine_root = tmp_path / "arcengine"
    arcengine_root.mkdir()
    (arcengine_root / "engine.py").write_bytes(b"engine\n")
    facts = replace(
        _facts(),
        result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
        benchmark_sha256=hashlib.sha256(benchmark_path.read_bytes()).hexdigest(),
        action_history_sha256=canonical_action_sha256(game_run),
        source_environment_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
        toolkit_revision="rev-1",
        toolkit_scorecard_sha256=hashlib.sha256(toolkit_path.read_bytes()).hexdigest(),
        replay_code_sha256=hashlib.sha256(replay_code.read_bytes()).hexdigest(),
        arcengine_version="test",
        arcengine_code_sha256=__import__(
            "offkaggle.replay_attestation", fromlist=["code_tree_sha256"]
        ).code_tree_sha256(arcengine_root),
        attestor_code_sha256=hashlib.sha256(
            Path(__import__("offkaggle.replay_attestation", fromlist=["x"]).__file__).read_bytes()
        ).hexdigest(),
    )
    replay_path = result_root / "replay_attestation.json"
    replay_path.write_text(json.dumps({
        "schema_version": 1, "facts": [replay_facts_to_dict(facts)],
    }), encoding="utf-8")
    kwargs = dict(
        replay_path=replay_path, result_path=result_path, benchmark_path=benchmark_path,
        arm_root=arm_root, block_id="block-1", run_id="run-1",
            experimental_arm="control", clone_map=(("k000", "ar25-0c556536"),),
            environments_dir=environments, environment_seed=38101,
            environment_manifest_sha256="e" * 64,
        toolkit_revision="rev-1", toolkit_scorecard_path=toolkit_path,
        replay_code_path=replay_code, arcengine_version="test",
        arcengine_root=arcengine_root, now_utc=NOW,
        replay_runner=lambda *args, **kwargs: ReplayOutcome(
            levels_completed=2, levels_total=8,
            actions_per_level=(64, 32, 9, 0, 0, 0, 0, 0),
            action_count=105, score=7.0833,
            scorecard_provenance=_facts().scorecard_provenance,
        ),
    )
    assert revalidate_replay_sidecar(**kwargs) == []

    result_path.write_text(json.dumps({**result, "mutated": True}), encoding="utf-8")
    violations = revalidate_replay_sidecar(**kwargs)
    assert any("result_sha256 mismatch" in item for item in violations)
    result_path.write_text(json.dumps(result), encoding="utf-8")
    benchmark_path.write_text(json.dumps({
        "game_runs": [{"game_id": "k000", "history": [
            {"action": {"id": "ACTION3", "data": {}}},
        ]}],
    }), encoding="utf-8")
    violations = revalidate_replay_sidecar(**kwargs)
    assert any("benchmark_sha256 mismatch" in item for item in violations)
    assert any("action_history_sha256 mismatch" in item for item in violations)


def test_replay_adapter_has_no_driver_or_true_score_import_boundary() -> None:
    module_path = Path(__import__(
        "offkaggle.replay_attestation", fromlist=["x"]
    ).__file__)
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported = set()
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
    assert not any("pc_driver" in name for name in imported)
    assert "true_score" not in imported
    assert "pc_env_score" not in calls


def _strict_replay_fixture(tmp_path: Path) -> dict[str, object]:
    result_root = tmp_path / "arm/run"
    result_root.mkdir(parents=True)
    result_path = result_root / "patch_closure_result.json"
    row = {
        "clone_id": "k000", "source_id": "ar25-0c556536", "score": 12.5,
        "levels_completed": 1, "levels_total": 2,
        "actions_per_level": [1, 0], "actions_total": 1, "action_count": 1,
    }
    result_path.write_text(json.dumps({
        "block_id": "block-1", "run_id": "run-1", "experimental_arm": "control",
        "ended_utc": "2026-08-17T11:58:00Z", "rows": [row],
    }), encoding="utf-8")
    benchmark_path = result_root / "taaf_harness_artifacts/benchmark.json"
    benchmark_path.parent.mkdir()
    game_run = {
        "game_id": "k000", "history": [{"action": {"id": "ACTION2", "data": {}}}],
        "levels_completed": 1, "number_of_levels": 2,
        "actions_per_level": [1, 0], "final_score": 12.5,
    }
    benchmark_path.write_text(json.dumps({"game_runs": [game_run]}), encoding="utf-8")
    environments = tmp_path / "environments"
    source = environments / "ar25/0c556536/ar25.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source\n")
    (source.parent / "metadata.json").write_text(json.dumps({
        "game_id": "ar25-0c556536", "baseline_actions": [2, 3],
    }), encoding="utf-8")
    toolkit = tmp_path / "scorecard.py"
    toolkit.write_bytes(b"toolkit\n")
    replay_code = tmp_path / "replay.py"
    replay_code.write_bytes(b"replay\n")
    engine = tmp_path / "arcengine"
    engine.mkdir()
    (engine / "engine.py").write_bytes(b"engine\n")
    return {
        "result_path": result_path, "benchmark_path": benchmark_path,
        "row": row, "game_run": game_run, "environments_dir": environments,
        "source_path": source, "toolkit_scorecard_path": toolkit,
        "replay_code_path": replay_code, "arcengine_root": engine,
    }


def _strict_outcome(*, score: float = 12.5) -> ReplayOutcome:
    return scorecard_outcome(
        {"score": score, "environments": [{
            "id": "k000", "level_count": 2, "runs": [{
                "id": None, "score": score, "levels_completed": 1,
                "actions": 1, "resets": 0, "state": "NOT_FINISHED",
                "level_actions": [1, 0], "level_baseline_actions": [2, 3],
            }],
        }]}, clone_id="k000", declared_clone_id="k000",
        source_id="ar25-0c556536", environment_seed=38101,
        replayed_utc="2026-08-17T12:00:00Z", nonce="strict-nonce",
    )


def _strict_attest_kwargs(fixture: Mapping[str, object]) -> dict[str, object]:
    return {
        "result_path": fixture["result_path"],
        "benchmark_path": fixture["benchmark_path"],
        "block_id": "block-1", "run_id": "run-1", "experimental_arm": "control",
        "clone_id": "k000", "source_id": "ar25-0c556536", "environment_seed": 38101,
        "environments_dir": fixture["environments_dir"],
        "environment_manifest_sha256": "e" * 64,
        "toolkit_revision": "rev-1",
        "toolkit_scorecard_path": fixture["toolkit_scorecard_path"],
        "replay_code_path": fixture["replay_code_path"],
        "arcengine_version": "test", "arcengine_root": fixture["arcengine_root"],
        "replayed_utc": "2026-08-17T12:00:00Z", "now_utc": NOW,
    }


@pytest.mark.parametrize("target,field,value,match", [
    ("result", "score", 99.0, "stored result score"),
    ("result", "levels_completed", 0, "stored result levels_completed"),
    ("result", "levels_total", 3, "stored result levels_total"),
    ("result", "actions_per_level", [0, 1], "stored result actions_per_level"),
    ("result", "action_count", 2, "stored result action_count"),
    ("benchmark", "final_score", 99.0, "benchmark final_score"),
    ("benchmark", "levels_completed", 0, "benchmark levels_completed"),
    ("benchmark", "number_of_levels", 3, "benchmark number_of_levels"),
    ("benchmark", "actions_per_level", [0, 1], "benchmark actions_per_level"),
])
def test_attest_replay_rejects_fresh_result_or_benchmark_metric_mismatch(
    tmp_path: Path, target: str, field: str, value: object, match: str,
) -> None:
    fixture = _strict_replay_fixture(tmp_path)
    path = fixture["result_path"] if target == "result" else fixture["benchmark_path"]
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if target == "result":
        payload["rows"][0][field] = value
    else:
        payload["game_runs"][0][field] = value
    Path(path).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        attest_replay(
            **_strict_attest_kwargs(fixture),
            replay_runner=lambda *args, **kwargs: _strict_outcome(),
        )


def test_attest_replay_rejects_benchmark_history_count_mismatch(tmp_path: Path) -> None:
    fixture = _strict_replay_fixture(tmp_path)
    payload = json.loads(Path(fixture["benchmark_path"]).read_text(encoding="utf-8"))
    payload["game_runs"][0]["actions_per_level"] = [2, 0]
    with pytest.raises(ValueError, match="benchmark actions_per_level"):
        Path(fixture["benchmark_path"]).write_text(json.dumps(payload), encoding="utf-8")
        attest_replay(
            **_strict_attest_kwargs(fixture),
            replay_runner=lambda *args, **kwargs: _strict_outcome(),
        )


def test_attest_replay_rejects_post_replay_bound_file_drift(tmp_path: Path) -> None:
    fixture = _strict_replay_fixture(tmp_path)

    def mutate_during_replay(*args: object, **kwargs: object) -> ReplayOutcome:
        Path(fixture["result_path"]).write_text("{}", encoding="utf-8")
        Path(fixture["source_path"]).write_bytes(b"mutated\n")
        return _strict_outcome()

    with pytest.raises(ValueError, match="changed during fresh replay"):
        attest_replay(**_strict_attest_kwargs(fixture), replay_runner=mutate_during_replay)


def test_attest_replay_executes_from_the_exact_captured_environment_snapshot(
    tmp_path: Path,
) -> None:
    fixture = _strict_replay_fixture(tmp_path)
    original_root = Path(fixture["environments_dir"])

    def inspect_snapshot(*args: object, **kwargs: object) -> ReplayOutcome:
        snapshot = Path(kwargs["environments_dir"])
        assert snapshot != original_root
        assert (snapshot / "ar25/0c556536/ar25.py").read_bytes() == b"source\n"
        assert json.loads(
            (snapshot / "ar25/0c556536/metadata.json").read_text(encoding="utf-8")
        )["game_id"] == "ar25-0c556536"
        return _strict_outcome()

    facts = attest_replay(
        **_strict_attest_kwargs(fixture), replay_runner=inspect_snapshot,
    )
    assert facts.fresh_score == 12.5


def test_scorecard_outcome_rejects_extra_environment_even_if_expected_is_exact() -> None:
    closed = {
        "score": 0.0,
        "environments": [
            {"id": "k000", "level_count": 1, "runs": [{
                "id": None, "score": 0.0, "levels_completed": 0, "actions": 0,
                "resets": 0, "state": "NOT_FINISHED", "level_actions": [0],
                "level_baseline_actions": [1],
            }]},
            {"id": "k999", "level_count": 1, "runs": []},
        ],
    }
    with pytest.raises(ValueError, match="exactly one environment"):
        scorecard_outcome(
            closed, clone_id="k000", source_id="ar25-0c556536",
            environment_seed=1, replayed_utc="2026-08-17T12:00:00Z", nonce="n",
        )


def test_validate_replay_set_malformed_identity_is_stable_not_a_crash() -> None:
    malformed = replace(_facts(), experimental_arm=["not", "hashable"])  # type: ignore[arg-type]
    first = validate_replay_set((_facts(),), (malformed,), now_utc=NOW)
    second = validate_replay_set((_facts(),), (malformed,), now_utc=NOW)
    assert first == second
    assert any("experimental_arm" in item for item in first)


def test_revalidate_sidecar_reruns_and_rejects_self_consistent_forged_score(
    tmp_path: Path,
) -> None:
    fixture = _strict_replay_fixture(tmp_path)
    genuine = attest_replay(
        **_strict_attest_kwargs(fixture),
        replay_runner=lambda *args, **kwargs: _strict_outcome(),
    )
    forged_outcome = _strict_outcome(score=99.0)
    forged = replace(
        genuine, fresh_score=99.0,
        scorecard_provenance=forged_outcome.scorecard_provenance,
    )
    replay_path = Path(fixture["result_path"]).parent / "replay_attestation.json"
    replay_path.write_text(json.dumps({
        "schema_version": 1, "facts": [replay_facts_to_dict(forged)],
    }), encoding="utf-8")
    violations = revalidate_replay_sidecar(
        replay_path=replay_path, result_path=fixture["result_path"],
        benchmark_path=fixture["benchmark_path"], arm_root=tmp_path / "arm",
        block_id="block-1", run_id="run-1", experimental_arm="control",
        clone_map=(("k000", "ar25-0c556536"),),
        environments_dir=fixture["environments_dir"], environment_seed=38101,
        environment_manifest_sha256="e" * 64, toolkit_revision="rev-1",
        toolkit_scorecard_path=fixture["toolkit_scorecard_path"],
        replay_code_path=fixture["replay_code_path"], arcengine_version="test",
        arcengine_root=fixture["arcengine_root"], now_utc=NOW,
        replay_runner=lambda *args, **kwargs: _strict_outcome(),
    )
    assert any("fresh_score mismatch" in item for item in violations)


def test_fresh_replay_rejects_outcome_count_that_differs_from_canonical_history() -> None:
    calls: list[object] = []
    source = "ar25-0c556536"
    with pytest.raises(ValueError, match="canonical action count"):
        run_fresh_replay(
            {"game_id": "k000", "history": [
                {"action": {"id": "ACTION2", "data": {}}},
            ]}, clone_id="k000", source_id=source, environment_seed=1,
            environments_dir=Path("/verified/environments"),
            server_factory=lambda **kwargs: _FakeServer(calls, source),
            client_factory=lambda **kwargs: _FakeClient(calls, _outcome()),
            action_resolver=lambda name: name,
            outcome_reader=lambda closed, **kwargs: replace(
                _outcome(), action_count=99,
            ),
        )
    assert calls[-1] == "stop"


def test_revalidate_sidecar_rejects_drift_created_by_fresh_rerun(tmp_path: Path) -> None:
    fixture = _strict_replay_fixture(tmp_path)
    genuine = attest_replay(
        **_strict_attest_kwargs(fixture),
        replay_runner=lambda *args, **kwargs: _strict_outcome(),
    )
    replay_path = Path(fixture["result_path"]).parent / "replay_attestation.json"
    replay_path.write_text(json.dumps({
        "schema_version": 1, "facts": [replay_facts_to_dict(genuine)],
    }), encoding="utf-8")

    def mutate(*args: object, **kwargs: object) -> ReplayOutcome:
        Path(fixture["toolkit_scorecard_path"]).write_bytes(b"mutated toolkit\n")
        return _strict_outcome()

    violations = revalidate_replay_sidecar(
        replay_path=replay_path, result_path=fixture["result_path"],
        benchmark_path=fixture["benchmark_path"], arm_root=tmp_path / "arm",
        block_id="block-1", run_id="run-1", experimental_arm="control",
        clone_map=(("k000", "ar25-0c556536"),),
        environments_dir=fixture["environments_dir"], environment_seed=38101,
        environment_manifest_sha256="e" * 64, toolkit_revision="rev-1",
        toolkit_scorecard_path=fixture["toolkit_scorecard_path"],
        replay_code_path=fixture["replay_code_path"], arcengine_version="test",
        arcengine_root=fixture["arcengine_root"], now_utc=NOW,
        replay_runner=mutate,
    )
    assert any("toolkit scorecard" in item and "changed during fresh replay" in item
               for item in violations)
