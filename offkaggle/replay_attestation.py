"""Read-only, cryptographically bound finalist replay attestations.

This module deliberately does not depend on the candidate driver or its score
helper.  Result bytes and the authoritative benchmark bytes are bound before
either is decoded; fresh scores come only from a closed toolkit scorecard.

The SHA-256 values here provide byte integrity and change detection, not signer
authenticity.  The trust anchor is the independent fresh replay through the
runtime-resolved competition scorecard and engine code.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import secrets
import stat
import tempfile
from typing import Any, Callable, Iterable, Mapping


REPLAY_SCHEMA_VERSION = 1
ACTION_HISTORY_DOMAIN = b"arcagi3-finalist-action-history-v1\0"
ATTESTATION_DOMAIN = b"arcagi3-finalist-replay-attestation-v1\0"
SUPPORTED_ACTION_IDS = frozenset(
    {"RESET"} | {f"ACTION{index}" for index in range(1, 8)}
)
MAX_FUTURE_SKEW = timedelta(minutes=5)
MAX_CONTRACT_INTEGER = (1 << 63) - 1
SCORECARD_PROJECTION_DOMAIN = b"arcagi3-finalist-scorecard-projection-v1\0"
CODE_TREE_DOMAIN = b"arcagi3-code-tree-v1\0"


@dataclass(frozen=True)
class ReplayFacts:
    schema_version: int
    block_id: str
    run_id: str
    experimental_arm: str
    clone_id: str
    source_id: str
    result_sha256: str
    benchmark_sha256: str
    action_history_sha256: str
    source_environment_sha256: str
    environment_manifest_sha256: str
    toolkit_revision: str
    toolkit_scorecard_sha256: str
    arcengine_version: str
    arcengine_code_sha256: str
    replay_code_sha256: str
    attestor_code_sha256: str
    environment_seed: int
    levels_completed: int
    levels_total: int
    actions_per_level: tuple[int, ...]
    action_count: int
    fresh_score: float
    scorecard_provenance: Mapping[str, Any]
    result_completed_utc: str
    replayed_utc: str


@dataclass(frozen=True)
class BoundFile:
    path: Path
    content: bytes
    sha256: str


@dataclass(frozen=True)
class ReplayOutcome:
    levels_completed: int
    levels_total: int
    actions_per_level: tuple[int, ...]
    action_count: int
    score: float
    scorecard_provenance: Mapping[str, Any]


@dataclass(frozen=True)
class ReplayValidation:
    violations: tuple[str, ...]
    result_payload: Mapping[str, Any] | None
    result_sha256: str | None
    sidecar_sha256: str | None


_IDENTITY_FIELDS = ("experimental_arm", "clone_id", "source_id")
_COMPARE_FIELDS = tuple(field.name for field in fields(ReplayFacts))
_DIGEST_FIELDS = (
    "result_sha256", "benchmark_sha256", "action_history_sha256",
    "source_environment_sha256", "environment_manifest_sha256",
    "toolkit_scorecard_sha256", "arcengine_code_sha256", "replay_code_sha256",
    "attestor_code_sha256",
)
_TEXT_IDENTITY_FIELDS = (
    "block_id", "run_id", "experimental_arm", "clone_id", "source_id",
    "toolkit_revision", "arcengine_version",
)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _runtime_action_ids() -> frozenset[str]:
    """Fail closed if the loaded engine action enum drifts from this adapter."""
    arcengine = importlib.import_module("arcengine")
    game_action = getattr(arcengine, "GameAction", None)
    members = getattr(game_action, "__members__", None)
    if not isinstance(members, Mapping) or any(
        not isinstance(name, str) for name in members
    ):
        raise ValueError("runtime GameAction enum members are invalid")
    names = frozenset(members)
    if names != SUPPORTED_ACTION_IDS:
        raise ValueError(
            "runtime GameAction enum does not match supported replay actions")
    return names


def canonical_action_history(game_run: Any) -> tuple[dict[str, Any], ...]:
    """Validate and project one benchmark GameRun's ordered engine actions."""
    runtime_action_ids = _runtime_action_ids()
    if not isinstance(game_run, Mapping) or not isinstance(game_run.get("history"), list):
        raise ValueError("game run must contain a history list")
    out: list[dict[str, Any]] = []
    for index, event in enumerate(game_run["history"], 1):
        if not isinstance(event, Mapping):
            raise ValueError(f"history[{index - 1}] is not an object")
        action = event.get("action")
        if not isinstance(action, Mapping) or set(action) != {"id", "data"}:
            raise ValueError(f"history[{index - 1}].action schema is not exact")
        action_id = action.get("id")
        data = action.get("data")
        if not isinstance(action_id, str) or action_id not in runtime_action_ids:
            raise ValueError(f"history[{index - 1}].action.id is invalid")
        if not isinstance(data, Mapping):
            raise ValueError(f"history[{index - 1}].action.data is not an object")
        if action_id == "ACTION6":
            if set(data) != {"x", "y"} or any(
                not isinstance(data.get(axis), int)
                or isinstance(data.get(axis), bool)
                or not 0 <= data[axis] <= 63
                for axis in ("x", "y")
            ):
                raise ValueError(f"history[{index - 1}].ACTION6 data is invalid")
            projected_data = {"x": data["x"], "y": data["y"]}
        else:
            if data:
                raise ValueError(f"history[{index - 1}].{action_id} data must be empty")
            projected_data = {}
        out.append({"index": index, "action_id": action_id, "data": projected_data})
    return tuple(out)


def canonical_action_sha256(game_run: Any) -> str:
    encoded = _canonical_json(list(canonical_action_history(game_run)))
    return hashlib.sha256(ACTION_HISTORY_DOMAIN + encoded).hexdigest()


def bound_file(path: Path) -> BoundFile:
    """Read a regular non-symlink file once and bind its exact bytes."""
    path = Path(path)
    current = path
    while current != current.parent:
        try:
            info = current.lstat()
        except FileNotFoundError:
            raise
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f"bound path has a symlink component: {current}")
        current = current.parent
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError(f"bound path is not a regular file with link count one: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"bound path cannot be opened safely: {path}") from exc
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or (
            before.st_dev, before.st_ino
        ) != (opened.st_dev, opened.st_ino):
            raise ValueError(f"bound path changed before read: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        stable = (
            opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns,
            opened.st_ctime_ns,
            opened.st_nlink,
        ) == (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
            after.st_ctime_ns,
            after.st_nlink,
        )
        if not stable:
            raise ValueError(f"bound path changed during read: {path}")
        content = b"".join(chunks)
        if len(content) != after.st_size:
            raise ValueError(f"bound path size changed during read: {path}")
    finally:
        os.close(descriptor)
    current = path.lstat()
    final_identity = (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
        after.st_ctime_ns, after.st_nlink,
    )
    current_identity = (
        current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns,
        current.st_ctime_ns, current.st_nlink,
    )
    if (final_identity != current_identity or not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1):
        raise ValueError(f"bound path changed after read: {path}")
    return BoundFile(path=path, content=content, sha256=hashlib.sha256(content).hexdigest())


def select_benchmark_game_run(benchmark_bytes: bytes, clone_id: str) -> Mapping[str, Any]:
    """Decode authoritative benchmark bytes and select exactly one clone run."""
    try:
        payload = json.loads(benchmark_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("benchmark is not decodable JSON") from exc
    if not isinstance(payload, Mapping) or not isinstance(payload.get("game_runs"), list):
        raise ValueError("benchmark game_runs must be a list")
    matches = [
        item for item in payload["game_runs"]
        if isinstance(item, Mapping) and item.get("game_id") == clone_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"benchmark must contain exactly one game run for {clone_id!r}; "
            f"found {len(matches)}")
    canonical_action_history(matches[0])
    return matches[0]


def _default_replay_dependencies() -> tuple[Callable[..., Any], Callable[..., Any], Callable[[str], Any]]:
    # Imported only at the simulator boundary.  Candidate driver modules never
    # enter this dependency graph.
    import sys
    repo = Path(__file__).resolve().parents[1]
    taaf_source = repo / "scratchpad/taaf_scored_ref/src/tufa-arc-agi-framework/src"
    if str(taaf_source) not in sys.path:
        sys.path.insert(0, str(taaf_source))
    from taaf.competition_arcade import CompetitionArcadeServer
    import arc_agi
    from arcengine import GameAction

    def client_factory(**kwargs: Any) -> Any:
        return arc_agi.Arcade(operation_mode=arc_agi.OperationMode.COMPETITION, **kwargs)

    return CompetitionArcadeServer, client_factory, lambda name: GameAction[name]


def _imported_module_path(module_name: str) -> Path:
    """Resolve one imported Python module to its exact regular source file."""
    module = importlib.import_module(module_name)
    spec = importlib.util.find_spec(module_name)
    module_spec = getattr(module, "__spec__", None)
    origins = (
        getattr(module, "__file__", None),
        getattr(spec, "origin", None),
        getattr(module_spec, "origin", None),
    )
    if any(not isinstance(item, str) for item in origins):
        raise ValueError(f"runtime module {module_name!r} has no regular source origin")
    paths = tuple(Path(item).absolute() for item in origins)
    if len(set(paths)) != 1 or paths[0].suffix != ".py":
        raise ValueError(f"runtime module {module_name!r} source identity is ambiguous")
    bound_file(paths[0])
    return paths[0]


def _runtime_code_paths() -> tuple[Path, Path]:
    """Derive scorecard and engine paths from the modules the replay imports."""
    _default_replay_dependencies()
    scorecard_path = _imported_module_path("arc_agi.scorecard")
    engine_init = _imported_module_path("arcengine")
    engine_module = importlib.import_module("arcengine")
    package_paths = tuple(
        Path(item).absolute()
        for item in getattr(engine_module, "__path__", ())
    )
    if len(package_paths) != 1 or engine_init.parent != package_paths[0]:
        raise ValueError("runtime arcengine package identity is ambiguous")
    return scorecard_path, package_paths[0]


def _private_source_tag(server: Any, clone_id: str) -> str | None:
    arcade = getattr(server, "_arcade", None)
    matches = [
        item for item in getattr(arcade, "available_environments", ())
        if getattr(item, "game_id", None) == clone_id
    ]
    if len(matches) != 1:
        return None
    tags = getattr(matches[0], "private_tags", None) or ()
    source_tags = [tag for tag in tags if isinstance(tag, str) and tag.startswith("taaf_source_game:")]
    return source_tags[0] if len(source_tags) == 1 else None


def run_fresh_replay(
    game_run: Mapping[str, Any], *, clone_id: str, source_id: str,
    environment_seed: int, environments_dir: Path,
    replayed_utc: str | None = None,
    server_factory: Callable[..., Any] | None = None,
    client_factory: Callable[..., Any] | None = None,
    action_resolver: Callable[[str], Any] | None = None,
    outcome_reader: Callable[..., ReplayOutcome] | None = None,
) -> ReplayOutcome:
    """Replay one canonical action sequence through a fresh competition server."""
    canonical = canonical_action_history(game_run)
    if game_run.get("game_id") != clone_id:
        raise ValueError("benchmark game_id does not match declared clone_id")
    if not isinstance(source_id, str) or "-" not in source_id:
        raise ValueError("new replay evidence requires a full source_id")
    if not _valid_int(environment_seed):
        raise ValueError("environment_seed must be a nonnegative integer")
    if server_factory is None or client_factory is None or action_resolver is None:
        defaults = _default_replay_dependencies()
        server_factory = server_factory or defaults[0]
        client_factory = client_factory or defaults[1]
        action_resolver = action_resolver or defaults[2]
    if outcome_reader is None:
        outcome_reader = scorecard_outcome

    replay_clone_id = "k000"
    server = server_factory(
        game_ids=[source_id], total_runs=1, clone_prefix=replay_clone_id[0],
        environments_dir=str(environments_dir),
    )
    started = False
    try:
        server = server.start()
        started = True
        if list(server.exposed_game_ids) != [replay_clone_id]:
            raise ValueError("fresh server did not expose the exact declared clone")
        if _private_source_tag(server, replay_clone_id) != f"taaf_source_game:{source_id}":
            raise ValueError("fresh server private source tag does not match source_id")
        client = client_factory(arc_api_key=server.api_key, arc_base_url=server.base_url)
        card_id = client.create_scorecard(opaque={"replay": "finalist-attestation-v1"})
        environment = client.make(
            replay_clone_id, seed=environment_seed, scorecard_id=card_id,
        )
        if environment is None:
            raise RuntimeError("fresh environment make failed")
        # make() initializes the first play.  A reset here would mutate score and
        # action accounting, so replay executes engine actions directly.
        for item in canonical:
            response = environment.step(
                action_resolver(item["action_id"]), dict(item["data"]),
            )
            if response is None:
                raise RuntimeError(f"fresh replay action {item['index']} failed")
        closed = client.close_scorecard(card_id)
        if closed is None:
            raise RuntimeError("fresh replay scorecard did not close")
        outcome = outcome_reader(
            closed, clone_id=replay_clone_id, declared_clone_id=clone_id,
            source_id=source_id,
            environment_seed=environment_seed,
            replayed_utc=replayed_utc,
        )
        if not isinstance(outcome, ReplayOutcome):
            raise TypeError("fresh replay outcome reader returned an invalid type")
        if outcome.action_count != len(canonical):
            raise ValueError("fresh scorecard action count differs from canonical action count")
        if len(outcome.actions_per_level) != outcome.levels_total:
            raise ValueError("fresh scorecard APL length differs from levels_total")
        if sum(outcome.actions_per_level) != outcome.action_count:
            raise ValueError("fresh scorecard APL sum differs from canonical action count")
        return outcome
    finally:
        # stop is safe even if start raised after partially allocating resources.
        if started or server is not None:
            server.stop()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    raise ValueError("closed scorecard is not serializable")


def _state_label(value: Any) -> str:
    if isinstance(value, str):
        return value
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    raw = getattr(value, "value", None)
    if isinstance(raw, str):
        return raw
    raise ValueError("closed scorecard state is invalid")


def _deterministic_scorecard_projection(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Project only replay-derived fields; nonce/time are chronology metadata."""
    keys = (
        "schema_version", "benchmark_score_visibility", "source_id", "clone_id",
        "simulator_clone_id", "environment_seed", "environment_score",
        "play_count", "selected_play",
    )
    return {key: provenance.get(key) for key in keys}


def _scorecard_projection_sha256(provenance: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        SCORECARD_PROJECTION_DOMAIN
        + _canonical_json(_deterministic_scorecard_projection(provenance))
    ).hexdigest()


def scorecard_outcome(
    closed: Any, *, clone_id: str, source_id: str, environment_seed: int,
    declared_clone_id: str | None = None,
    replayed_utc: str | None = None, nonce: str | None = None,
) -> ReplayOutcome:
    """Derive the replay outcome from a closed scorecard's redacted projection."""
    payload = _plain(closed)
    environments = payload.get("environments")
    if not isinstance(environments, list) or len(environments) != 1:
        raise ValueError("closed scorecard must contain exactly one environment")
    matches = [item for item in environments
               if isinstance(item, Mapping) and item.get("id") == clone_id]
    if len(matches) != 1:
        raise ValueError("closed scorecard must contain the exact replay clone")
    environment = matches[0]
    runs = environment.get("runs")
    if not isinstance(runs, list) or len(runs) != 1 or not isinstance(runs[0], Mapping):
        raise ValueError("closed scorecard must contain exactly one replay play")
    play = runs[0]
    if play.get("id") not in {None, clone_id}:
        raise ValueError("closed scorecard selected play has substituted clone id")
    levels_completed = play.get("levels_completed")
    actions = play.get("actions")
    resets = play.get("resets")
    score = play.get("score")
    levels_total = environment.get("level_count")
    apl = play.get("level_actions")
    baselines = play.get("level_baseline_actions")
    for label, value in (
        ("levels_completed", levels_completed), ("actions", actions),
        ("resets", resets), ("level_count", levels_total),
    ):
        if not _valid_int(value):
            raise ValueError(f"closed scorecard {label} is invalid")
    if levels_completed > levels_total:
        raise ValueError("closed scorecard levels_completed exceeds level_count")
    if not isinstance(apl, list) or any(not _valid_int(item) for item in apl):
        raise ValueError("closed scorecard level_actions is invalid")
    if len(apl) != levels_total or sum(apl) != actions:
        raise ValueError("closed scorecard action accounting is inconsistent")
    if (not isinstance(baselines, list) or len(baselines) != levels_total
            or any(type(item) is not int or abs(item) > MAX_CONTRACT_INTEGER
                   for item in baselines)):
        raise ValueError("closed scorecard baselines are invalid")
    normalized = _normalized_score(score)
    aggregate = _normalized_score(payload.get("score"))
    if normalized is None or aggregate is None or normalized != aggregate:
        raise ValueError("closed scorecard selected and aggregate scores are invalid or differ")
    timestamp = replayed_utc or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    if _parse_utc(timestamp) is None:
        raise ValueError("scorecard projection replayed_utc is invalid")
    projection: dict[str, Any] = {
        "schema_version": 1,
        "nonce": nonce or secrets.token_hex(16),
        "timestamp_utc": timestamp,
        "benchmark_score_visibility": "hidden",
        "source_id": source_id,
        "clone_id": declared_clone_id or clone_id,
        "simulator_clone_id": clone_id,
        "environment_seed": environment_seed,
        "environment_score": float(normalized),
        "play_count": len(runs),
        "selected_play": {
            "score": float(normalized),
            "levels_completed": levels_completed,
            "actions": actions,
            "resets": resets,
            "actions_per_level": list(apl),
            "baseline_actions": list(baselines),
            "state": _state_label(play.get("state")),
        },
    }
    projection["projection_sha256"] = _scorecard_projection_sha256(projection)
    return ReplayOutcome(
        levels_completed=levels_completed,
        levels_total=levels_total,
        actions_per_level=tuple(apl),
        action_count=actions,
        score=float(normalized),
        scorecard_provenance=projection,
    )


def code_tree_sha256(root: Path) -> str:
    """Bind relative paths and exact bytes for an installed Python code tree."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"code tree is not a regular directory: {root}")
    rows: list[list[str]] = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(directory)
        for name in list(dirnames):
            child = base / name
            if child.is_symlink():
                raise ValueError(f"code tree contains symlink directory: {child}")
            if name == "__pycache__":
                dirnames.remove(name)
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            item = bound_file(base / name)
            rows.append([
                (base / name).relative_to(root).as_posix(), item.sha256,
            ])
    if not rows:
        raise ValueError(f"code tree has no Python source files: {root}")
    return hashlib.sha256(CODE_TREE_DOMAIN + _canonical_json(sorted(rows))).hexdigest()


def authoritative_replay_dependency_paths(
    *, benchmark_paths: Mapping[str, Path],
    clone_maps: Mapping[str, Iterable[tuple[str, str]]],
    environments_dir: Path,
    replay_code_path: Path,
) -> dict[str, Path]:
    """Return each live replay authority exactly once under a deterministic role."""
    if not benchmark_paths or set(benchmark_paths) != set(clone_maps):
        raise ValueError("replay dependency arm sets are empty or unequal")
    scorecard_path, arcengine_root = _runtime_code_paths()
    paths: dict[str, Path] = {
        f"benchmark:{arm}": Path(path)
        for arm, path in sorted(benchmark_paths.items())
    }
    source_ids = sorted({source for mapping in clone_maps.values() for _, source in mapping})
    if not source_ids:
        raise ValueError("replay dependencies require source environments")
    for source_id in source_ids:
        source = _source_environment_path(environments_dir, source_id)
        paths[f"environment:{source_id}:source"] = source
        paths[f"environment:{source_id}:metadata"] = source.parent / "metadata.json"
    paths["toolkit_scorecard"] = scorecard_path
    paths["replay_code"] = Path(replay_code_path)
    paths["replay_attestor"] = Path(__file__)
    for directory, dirnames, filenames in os.walk(arcengine_root, followlinks=False):
        base = Path(directory)
        for name in list(dirnames):
            child = base / name
            if child.is_symlink():
                raise ValueError(f"arcengine tree contains symlink directory: {child}")
            if name == "__pycache__":
                dirnames.remove(name)
        for name in sorted(filenames):
            if name.endswith(".py"):
                relative = (base / name).relative_to(arcengine_root).as_posix()
                paths[f"arcengine:{relative}"] = base / name
    if not any(role.startswith("arcengine:") for role in paths):
        raise ValueError("arcengine dependency tree is empty")
    resolved: set[Path] = set()
    inodes: set[tuple[int, int]] = set()
    for role, path in paths.items():
        item = bound_file(path)
        canonical = item.path.resolve(strict=True)
        stat_result = item.path.stat()
        inode = (stat_result.st_dev, stat_result.st_ino)
        if canonical in resolved or inode in inodes:
            raise ValueError(f"replay dependency is repeated: {role}")
        resolved.add(canonical)
        inodes.add(inode)
    return dict(sorted(paths.items()))


def _decode_object(content: bytes, label: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not decodable JSON") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _source_environment_path(environments_dir: Path, source_id: str) -> Path:
    if not isinstance(source_id, str) or "-" not in source_id:
        raise ValueError("new replay evidence requires a full source_id")
    base, version = source_id.split("-", 1)
    if len(base) != 4 or not base.isalnum() or not version or not version.isalnum():
        raise ValueError("new replay evidence requires a valid full source_id")
    return Path(environments_dir) / base / version / f"{base}.py"


def _exact_int(value: Any) -> bool:
    return type(value) is int and 0 <= value <= MAX_CONTRACT_INTEGER


def _benchmark_actions_per_level(game_run: Mapping[str, Any]) -> list[int]:
    apl = game_run.get("actions_per_level")
    if (
        not isinstance(apl, list)
        or any(not _exact_int(item) for item in apl)
    ):
        raise ValueError(
            "benchmark actions_per_level must be a literal list of bounded "
            "nonnegative built-in integers")
    return apl


def _require_outcome_parity(
    outcome: ReplayOutcome, row: Mapping[str, Any], game_run: Mapping[str, Any],
) -> None:
    """Match score to the result row and structure to both authorities.

    Competition benchmark ``final_score`` is intentionally zero/redacted when
    baselines are hidden, so it is not a score authority.
    """
    benchmark_apl = _benchmark_actions_per_level(game_run)
    comparisons = (
        ("stored result score", _normalized_score(row.get("score")),
         _normalized_score(outcome.score)),
        ("stored result levels_completed", row.get("levels_completed"),
         outcome.levels_completed),
        ("stored result levels_total", row.get("levels_total"), outcome.levels_total),
        ("stored result actions_per_level", row.get("actions_per_level"),
         list(outcome.actions_per_level)),
        ("stored result action_count", row.get("action_count"), outcome.action_count),
        ("benchmark levels_completed", game_run.get("levels_completed"),
         outcome.levels_completed),
        ("benchmark number_of_levels", game_run.get("number_of_levels"),
         outcome.levels_total),
        ("benchmark actions_per_level", benchmark_apl,
         list(outcome.actions_per_level)),
    )
    for label, observed, expected in comparisons:
        if observed != expected:
            raise ValueError(f"{label} does not match fresh scorecard")
    if row.get("actions_total") != outcome.action_count:
        raise ValueError("stored result actions_total does not match fresh scorecard")
    canonical_count = len(canonical_action_history(game_run))
    if canonical_count != outcome.action_count:
        raise ValueError("benchmark history action count does not match fresh scorecard")
    if sum(benchmark_apl) != canonical_count:
        raise ValueError("benchmark actions_per_level does not match history action count")
    for label, value in (
        ("stored result levels_completed", row.get("levels_completed")),
        ("stored result levels_total", row.get("levels_total")),
        ("stored result action_count", row.get("action_count")),
        ("stored result actions_total", row.get("actions_total")),
        ("benchmark levels_completed", game_run.get("levels_completed")),
        ("benchmark number_of_levels", game_run.get("number_of_levels")),
    ):
        if not _exact_int(value):
            raise ValueError(f"{label} is not a nonnegative integer")


def _post_replay_drift(
    *, files: Mapping[str, BoundFile], arcengine_root: Path,
    initial_arcengine_sha256: str,
) -> list[str]:
    changed: list[str] = []
    for label, before in files.items():
        try:
            after = bound_file(before.path)
        except (OSError, ValueError):
            changed.append(label)
            continue
        if after.sha256 != before.sha256:
            changed.append(label)
    try:
        if code_tree_sha256(arcengine_root) != initial_arcengine_sha256:
            changed.append("arcengine")
    except (OSError, ValueError):
        changed.append("arcengine")
    return changed


@contextmanager
def _captured_environment(
    source_id: str, source_file: BoundFile, metadata_file: BoundFile,
) -> Iterable[Path]:
    """Materialize only the exact captured source environment for execution."""
    base, version = source_id.split("-", 1)
    with tempfile.TemporaryDirectory(prefix="arcagi3-replay-environment-") as raw_root:
        root = Path(raw_root)
        target = root / base / version
        target.mkdir(parents=True)
        (target / f"{base}.py").write_bytes(source_file.content)
        (target / "metadata.json").write_bytes(metadata_file.content)
        yield root


def attest_replay(
    *, result_path: Path, benchmark_path: Path, block_id: str, run_id: str,
    experimental_arm: str, clone_id: str, source_id: str, environment_seed: int,
    environments_dir: Path, environment_manifest_sha256: str,
    toolkit_revision: str, replay_code_path: Path,
    arcengine_version: str, replayed_utc: str | None = None,
    replay_runner: Callable[..., ReplayOutcome] = run_fresh_replay,
    now_utc: datetime | None = None,
) -> ReplayFacts:
    """Build one attestation from bound artifacts and a fresh simulator replay."""
    source_path = _source_environment_path(environments_dir, source_id)
    runtime_scorecard_path, runtime_arcengine_root = _runtime_code_paths()
    # Bind every authoritative byte source before decoding any mutable JSON.
    result_file = bound_file(result_path)
    benchmark_file = bound_file(benchmark_path)
    source_file = bound_file(source_path)
    metadata_file = bound_file(source_path.parent / "metadata.json")
    scorecard_file = bound_file(runtime_scorecard_path)
    replay_file = bound_file(replay_code_path)
    attestor_file = bound_file(Path(__file__))
    initial_arcengine_digest = code_tree_sha256(runtime_arcengine_root)
    result = _decode_object(result_file.content, "result")
    game_run = select_benchmark_game_run(benchmark_file.content, clone_id)
    for name, expected in (
        ("block_id", block_id), ("run_id", run_id),
        ("experimental_arm", experimental_arm),
    ):
        if result.get(name) != expected:
            raise ValueError(f"result {name} does not match replay identity")
    rows = result.get("rows")
    if not isinstance(rows, list):
        raise ValueError("result rows must be a list")
    matching_rows = [
        row for row in rows if isinstance(row, Mapping)
        and row.get("clone_id") == clone_id
    ]
    if len(matching_rows) != 1 or matching_rows[0].get("source_id") != source_id:
        raise ValueError("result row does not match exact clone/full-source identity")
    result_completed_utc = result.get("ended_utc")
    if _parse_utc(result_completed_utc) is None:
        raise ValueError("result ended_utc is not a valid UTC completion timestamp")
    timestamp = replayed_utc or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    if _parse_utc(timestamp) is None:
        raise ValueError("replayed_utc is not a valid UTC timestamp")
    with _captured_environment(source_id, source_file, metadata_file) as replay_environment:
        outcome = replay_runner(
            game_run, clone_id=clone_id, source_id=source_id,
            environment_seed=environment_seed, environments_dir=replay_environment,
            replayed_utc=timestamp,
        )
    _require_outcome_parity(outcome, matching_rows[0], game_run)
    drift = _post_replay_drift(
        files={
            "result": result_file, "benchmark": benchmark_file,
            "source environment": source_file, "source metadata": metadata_file,
            "toolkit scorecard": scorecard_file, "replay code": replay_file,
            "attestor code": attestor_file,
        },
        arcengine_root=runtime_arcengine_root,
        initial_arcengine_sha256=initial_arcengine_digest,
    )
    if drift:
        raise ValueError(
            "bound inputs changed during fresh replay: " + ", ".join(drift))
    facts = ReplayFacts(
        schema_version=REPLAY_SCHEMA_VERSION,
        block_id=block_id, run_id=run_id, experimental_arm=experimental_arm,
        clone_id=clone_id, source_id=source_id,
        result_sha256=result_file.sha256,
        benchmark_sha256=benchmark_file.sha256,
        action_history_sha256=canonical_action_sha256(game_run),
        source_environment_sha256=source_file.sha256,
        environment_manifest_sha256=environment_manifest_sha256,
        toolkit_revision=toolkit_revision,
        toolkit_scorecard_sha256=scorecard_file.sha256,
        arcengine_version=arcengine_version,
        arcengine_code_sha256=initial_arcengine_digest,
        replay_code_sha256=replay_file.sha256,
        attestor_code_sha256=attestor_file.sha256,
        environment_seed=environment_seed,
        levels_completed=outcome.levels_completed,
        levels_total=outcome.levels_total,
        actions_per_level=outcome.actions_per_level,
        action_count=outcome.action_count,
        fresh_score=outcome.score,
        scorecard_provenance=dict(outcome.scorecard_provenance),
        result_completed_utc=result_completed_utc,
        replayed_utc=timestamp,
    )
    violations = _fact_violations(
        facts, now_utc=(now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc),
    )
    if violations:
        raise ValueError("invalid fresh replay facts: " + "; ".join(violations))
    return facts


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
    except ValueError:
        return False
    return True


def revalidate_replay_sidecar(
    *, replay_path: Path, result_path: Path, benchmark_path: Path, arm_root: Path,
    block_id: str, run_id: str, experimental_arm: str,
    clone_map: Iterable[tuple[str, str]], environments_dir: Path,
    environment_seed: int,
    environment_manifest_sha256: str, toolkit_revision: str,
    replay_code_path: Path, arcengine_version: str,
    now_utc: datetime | None = None,
    replay_runner: Callable[..., ReplayOutcome] = run_fresh_replay,
) -> list[str]:
    return list(revalidate_replay_sidecar_bound(
        replay_path=replay_path, result_path=result_path,
        benchmark_path=benchmark_path, arm_root=arm_root,
        block_id=block_id, run_id=run_id, experimental_arm=experimental_arm,
        clone_map=clone_map, environments_dir=environments_dir,
        environment_seed=environment_seed,
        environment_manifest_sha256=environment_manifest_sha256,
        toolkit_revision=toolkit_revision,
        replay_code_path=replay_code_path, arcengine_version=arcengine_version,
        now_utc=now_utc,
        replay_runner=replay_runner,
    ).violations)


def revalidate_replay_sidecar_bound(
    *, replay_path: Path, result_path: Path, benchmark_path: Path, arm_root: Path,
    block_id: str, run_id: str, experimental_arm: str,
    clone_map: Iterable[tuple[str, str]], environments_dir: Path,
    environment_seed: int,
    environment_manifest_sha256: str, toolkit_revision: str,
    replay_code_path: Path, arcengine_version: str,
    now_utc: datetime | None = None,
    replay_runner: Callable[..., ReplayOutcome] = run_fresh_replay,
) -> ReplayValidation:
    """Rerun every claimed replay and return its same-read bound result snapshot."""
    violations: list[str] = []
    if not _under(Path(replay_path), Path(arm_root)):
        return ReplayValidation(("replay sidecar escapes declared arm root",), None, None, None)
    if not _under(Path(result_path), Path(arm_root)):
        return ReplayValidation(("replay result escapes declared arm root",), None, None, None)
    try:
        runtime_scorecard_path, runtime_arcengine_root = _runtime_code_paths()
        sidecar_file = bound_file(replay_path)
        result_file = bound_file(result_path)
        benchmark_file = bound_file(benchmark_path)
        toolkit_file = bound_file(runtime_scorecard_path)
        replay_file = bound_file(replay_code_path)
        attestor_file = bound_file(Path(__file__))
        arcengine_digest = code_tree_sha256(runtime_arcengine_root)
        sidecar = _decode_object(sidecar_file.content, "replay sidecar")
        result = _decode_object(result_file.content, "result")
    except (OSError, ValueError) as exc:
        return ReplayValidation(
            (f"replay binding read failed: {type(exc).__name__}: {exc}",),
            None, None, None,
        )
    if set(sidecar) != {"schema_version", "facts"} or sidecar.get("schema_version") != 1:
        return ReplayValidation(("replay sidecar schema is not exact",), None, None,
                                sidecar_file.sha256)
    raw_facts = sidecar.get("facts")
    if not isinstance(raw_facts, list):
        return ReplayValidation(("replay sidecar facts must be a list",), None, None,
                                sidecar_file.sha256)
    observed: list[ReplayFacts] = []
    for index, raw in enumerate(raw_facts):
        try:
            observed.append(replay_facts_from_dict(raw))
        except (TypeError, ValueError) as exc:
            violations.append(f"facts[{index}] invalid: {exc}")
    expected_identities = [
        (experimental_arm, clone_id, source_id) for clone_id, source_id in clone_map
    ]
    observed_identities = [_identity(item) for item in observed]
    expected_counts = Counter(expected_identities)
    observed_counts = Counter(observed_identities)
    for identity in sorted(key for key, count in expected_counts.items() if count > 1):
        violations.append(f"duplicate expected replay identity: {_identity_label(identity)}")
    for identity in sorted(key for key, count in observed_counts.items() if count > 1):
        violations.append(f"duplicate replay identity: {_identity_label(identity)}")
    for identity in sorted(set(expected_counts) - set(observed_counts)):
        violations.append(f"missing replay identity: {_identity_label(identity)}")
    for identity in sorted(set(observed_counts) - set(expected_counts)):
        violations.append(f"extra replay identity: {_identity_label(identity)}")
    rows = result.get("rows")
    if not isinstance(rows, list):
        violations.append("result rows must be a list")
        rows = []
    result_completed = result.get("ended_utc")
    if _parse_utc(result_completed) is None:
        violations.append("result ended_utc is not a valid UTC timestamp")
    if result.get("block_id") != block_id:
        violations.append("result block_id does not match replay contract")
    if result.get("run_id") != run_id:
        violations.append("result run_id does not match replay contract")
    if result.get("experimental_arm") != experimental_arm:
        violations.append("result experimental_arm does not match replay contract")
    by_identity = {_identity(item): item for item in observed}
    validation_now = now_utc or datetime.now(timezone.utc)
    for identity in sorted(set(expected_counts) & set(observed_counts)):
        if expected_counts[identity] != 1 or observed_counts[identity] != 1:
            continue
        _, clone_id, source_id = identity
        facts = by_identity[identity]
        matching_rows = [
            row for row in rows if isinstance(row, Mapping)
            and row.get("clone_id") == clone_id and row.get("source_id") == source_id
        ]
        prefix = _identity_label(identity)
        if len(matching_rows) != 1:
            violations.append(f"{prefix}: result has no unique exact row")
        try:
            run = select_benchmark_game_run(benchmark_file.content, clone_id)
            source_file = bound_file(_source_environment_path(environments_dir, source_id))
            metadata_file = bound_file(source_file.path.parent / "metadata.json")
        except (OSError, ValueError) as exc:
            violations.append(f"{prefix}: authoritative replay input invalid: {exc}")
            continue
        for label, expected_digest, observed_digest in (
            ("result_sha256", result_file.sha256, facts.result_sha256),
            ("benchmark_sha256", benchmark_file.sha256, facts.benchmark_sha256),
            ("action_history_sha256", canonical_action_sha256(run),
             facts.action_history_sha256),
            ("source_environment_sha256", source_file.sha256,
             facts.source_environment_sha256),
        ):
            if observed_digest != expected_digest:
                violations.append(
                    f"{prefix}: {label} mismatch: expected {expected_digest!r}, "
                    f"got {observed_digest!r}")
        try:
            with _captured_environment(
                source_id, source_file, metadata_file,
            ) as replay_environment:
                fresh = replay_runner(
                    run, clone_id=clone_id, source_id=source_id,
                    environment_seed=environment_seed,
                    environments_dir=replay_environment,
                    replayed_utc=facts.replayed_utc,
                )
            if len(matching_rows) == 1:
                _require_outcome_parity(fresh, matching_rows[0], run)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            violations.append(f"{prefix}: fresh replay failed: {exc}")
            continue
        expected = replace(
            facts,
            schema_version=REPLAY_SCHEMA_VERSION,
            block_id=block_id,
            run_id=run_id,
            experimental_arm=experimental_arm,
            clone_id=clone_id,
            source_id=source_id,
            environment_seed=environment_seed,
            result_sha256=result_file.sha256,
            benchmark_sha256=benchmark_file.sha256,
            action_history_sha256=canonical_action_sha256(run),
            source_environment_sha256=source_file.sha256,
            environment_manifest_sha256=environment_manifest_sha256,
            toolkit_revision=toolkit_revision,
            toolkit_scorecard_sha256=toolkit_file.sha256,
            arcengine_version=arcengine_version,
            arcengine_code_sha256=arcengine_digest,
            replay_code_sha256=replay_file.sha256,
            attestor_code_sha256=attestor_file.sha256,
            levels_completed=fresh.levels_completed,
            levels_total=fresh.levels_total,
            actions_per_level=fresh.actions_per_level,
            action_count=fresh.action_count,
            fresh_score=fresh.score,
            scorecard_provenance=fresh.scorecard_provenance,
            result_completed_utc=result_completed,
        )
        violations.extend(
            f"{prefix}: {item}" for item in compare_replay(
                expected, facts, now_utc=validation_now,
            )
        )
        drift = _post_replay_drift(
            files={
                "replay sidecar": sidecar_file,
                "result": result_file, "benchmark": benchmark_file,
                "source environment": source_file, "source metadata": metadata_file,
                "toolkit scorecard": toolkit_file, "replay code": replay_file,
                "attestor code": attestor_file,
            }, arcengine_root=runtime_arcengine_root,
            initial_arcengine_sha256=arcengine_digest,
        )
        if drift:
            violations.append(
                f"{prefix}: bound inputs changed during fresh replay: "
                + ", ".join(drift))
    return ReplayValidation(
        tuple(violations), result if not violations else None,
        result_file.sha256, sidecar_file.sha256,
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def replay_facts_to_dict(
    facts: ReplayFacts, *, include_attestation: bool = True,
) -> dict[str, Any]:
    payload = _jsonable(asdict(facts))
    if include_attestation:
        payload["attestation_sha256"] = replay_attestation_sha256(facts)
    return payload


def replay_attestation_sha256(facts: ReplayFacts) -> str:
    return hashlib.sha256(
        ATTESTATION_DOMAIN + _canonical_json(replay_facts_to_dict(
            facts, include_attestation=False,
        ))
    ).hexdigest()


def replay_facts_from_dict(
    payload: Mapping[str, Any], *, verify_digest: bool = True,
) -> ReplayFacts:
    if not isinstance(payload, Mapping):
        raise ValueError("replay facts must be an object")
    expected_keys = set(_COMPARE_FIELDS) | {"attestation_sha256"}
    if set(payload) != expected_keys:
        raise ValueError("replay facts schema is not exact")
    kwargs = {name: payload[name] for name in _COMPARE_FIELDS}
    apl = kwargs["actions_per_level"]
    if isinstance(apl, list):
        kwargs["actions_per_level"] = tuple(apl)
    facts = ReplayFacts(**kwargs)
    if verify_digest and payload["attestation_sha256"] != replay_attestation_sha256(facts):
        raise ValueError("attestation_sha256 does not match replay facts")
    return facts


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        return None
    return parsed.astimezone(timezone.utc)


def _valid_digest(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _valid_int(value: Any) -> bool:
    return type(value) is int and 0 <= value <= MAX_CONTRACT_INTEGER


def _normalized_score(value: Any) -> Decimal | None:
    if type(value) not in (int, float):
        return None
    try:
        if not 0 <= value <= 100:
            return None
        if type(value) is float and not math.isfinite(value):
            return None
    except (ArithmeticError, TypeError, ValueError):
        return None
    try:
        return Decimal(str(value)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError):
        return None


def _fact_violations(facts: ReplayFacts, *, now_utc: datetime) -> list[str]:
    violations: list[str] = []
    if facts.schema_version != REPLAY_SCHEMA_VERSION:
        violations.append(f"schema_version must equal {REPLAY_SCHEMA_VERSION}")
    for name in _TEXT_IDENTITY_FIELDS:
        value = getattr(facts, name)
        if not isinstance(value, str) or not value:
            violations.append(f"{name} must be a nonempty string")
    for name in _DIGEST_FIELDS:
        if not _valid_digest(getattr(facts, name)):
            violations.append(f"{name} must be a lowercase SHA-256 digest")
    for name in ("environment_seed", "levels_completed", "levels_total", "action_count"):
        if not _valid_int(getattr(facts, name)):
            violations.append(f"{name} must be a nonnegative integer")
    apl = facts.actions_per_level
    if not isinstance(apl, tuple) or any(not _valid_int(item) for item in apl):
        violations.append("actions_per_level must be a tuple of nonnegative integers")
    else:
        if _valid_int(facts.levels_total) and len(apl) != facts.levels_total:
            violations.append("actions_per_level length must equal levels_total")
        if _valid_int(facts.action_count) and sum(apl) != facts.action_count:
            violations.append("actions_per_level sum must equal action_count")
    if _valid_int(facts.levels_completed) and _valid_int(facts.levels_total):
        if facts.levels_completed > facts.levels_total:
            violations.append("levels_completed must not exceed levels_total")
    if _normalized_score(facts.fresh_score) is None:
        violations.append("fresh_score must be finite and in [0, 100]")
    if not isinstance(facts.scorecard_provenance, Mapping):
        violations.append("scorecard_provenance must be an object")
    else:
        violations.extend(_provenance_violations(facts))
    completed = _parse_utc(facts.result_completed_utc)
    replayed = _parse_utc(facts.replayed_utc)
    if completed is None:
        violations.append("result_completed_utc must be a valid UTC timestamp")
    if replayed is None:
        violations.append("replayed_utc must be a valid UTC timestamp")
    if completed is not None and replayed is not None and replayed < completed:
        violations.append("replayed_utc precedes result_completed_utc")
    if replayed is not None and replayed > now_utc + MAX_FUTURE_SKEW:
        violations.append("replayed_utc is materially future-dated")
    return violations


def _provenance_violations(facts: ReplayFacts) -> list[str]:
    provenance = facts.scorecard_provenance
    expected_keys = {
        "schema_version", "nonce", "timestamp_utc", "source_id", "clone_id",
        "simulator_clone_id", "environment_seed", "environment_score",
        "benchmark_score_visibility", "play_count", "selected_play",
        "projection_sha256",
    }
    if set(provenance) != expected_keys:
        return ["scorecard_provenance schema is not exact"]
    violations: list[str] = []
    if provenance.get("schema_version") != 1:
        violations.append("scorecard_provenance schema_version is invalid")
    if not isinstance(provenance.get("nonce"), str) or not provenance["nonce"]:
        violations.append("scorecard_provenance nonce is invalid")
    if _parse_utc(provenance.get("timestamp_utc")) is None:
        violations.append("scorecard_provenance timestamp_utc is invalid")
    elif provenance.get("timestamp_utc") != facts.replayed_utc:
        violations.append("scorecard_provenance timestamp differs from replayed_utc")
    if provenance.get("benchmark_score_visibility") != "hidden":
        violations.append("scorecard_provenance benchmark score visibility is invalid")
    for name in ("source_id", "clone_id"):
        if provenance.get(name) != getattr(facts, name):
            violations.append(f"scorecard_provenance {name} differs from replay facts")
    if provenance.get("simulator_clone_id") != "k000":
        violations.append("scorecard_provenance simulator_clone_id is invalid")
    if provenance.get("environment_seed") != facts.environment_seed:
        violations.append("scorecard_provenance environment_seed differs from replay facts")
    if _normalized_score(provenance.get("environment_score")) != _normalized_score(facts.fresh_score):
        violations.append("scorecard_provenance environment_score differs from replay facts")
    if provenance.get("play_count") != 1:
        violations.append("scorecard_provenance play_count must equal one")
    play = provenance.get("selected_play")
    play_keys = {
        "score", "levels_completed", "actions", "resets", "actions_per_level",
        "baseline_actions", "state",
    }
    if not isinstance(play, Mapping) or set(play) != play_keys:
        violations.append("scorecard_provenance selected_play schema is not exact")
    else:
        if _normalized_score(play.get("score")) != _normalized_score(facts.fresh_score):
            violations.append("scorecard_provenance selected_play score differs")
        if play.get("levels_completed") != facts.levels_completed:
            violations.append("scorecard_provenance selected_play levels differ")
        if play.get("actions") != facts.action_count:
            violations.append("scorecard_provenance selected_play actions differ")
        if play.get("actions_per_level") != list(facts.actions_per_level):
            violations.append("scorecard_provenance selected_play APL differs")
        if not _valid_int(play.get("resets")):
            violations.append("scorecard_provenance selected_play resets is invalid")
        baselines = play.get("baseline_actions")
        if (not isinstance(baselines, list) or len(baselines) != facts.levels_total
                or any(type(item) is not int or abs(item) > MAX_CONTRACT_INTEGER
                       for item in baselines)):
            violations.append("scorecard_provenance selected_play baselines are invalid")
        if not isinstance(play.get("state"), str) or not play["state"]:
            violations.append("scorecard_provenance selected_play state is invalid")
    digest = provenance.get("projection_sha256")
    try:
        expected_digest = _scorecard_projection_sha256(provenance)
    except (ArithmeticError, TypeError, ValueError):
        violations.append("scorecard_provenance projection is not canonical JSON")
    else:
        if digest != expected_digest:
            violations.append("scorecard_provenance projection_sha256 is invalid")
    return violations


def compare_replay(
    expected: ReplayFacts, observed: ReplayFacts, *,
    now_utc: datetime | None = None,
) -> list[str]:
    """Return all malformed/mismatching observed facts in stable contract order."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now_utc must be timezone-aware")
    fact_violations = _fact_violations(observed, now_utc=now.astimezone(timezone.utc))
    invalid_fields = {item.split(" ", 1)[0] for item in fact_violations}
    violations: list[str] = []
    for name in _COMPARE_FIELDS:
        if name == "replayed_utc":
            continue
        expected_value = getattr(expected, name)
        observed_value = getattr(observed, name)
        if name == "scorecard_provenance":
            if isinstance(expected_value, Mapping) and isinstance(observed_value, Mapping):
                left = _deterministic_scorecard_projection(expected_value)
                right = _deterministic_scorecard_projection(observed_value)
                if left != right:
                    violations.append(
                        "scorecard_provenance deterministic projection mismatch")
        elif name == "fresh_score":
            left = _normalized_score(expected_value)
            right = _normalized_score(observed_value)
            if left is not None and right is not None and left != right:
                violations.append(
                    "fresh_score mismatch at four decimals: "
                    f"expected {left:.4f}, got {right:.4f}")
        elif name not in invalid_fields and observed_value != expected_value:
            left = list(expected_value) if name == "actions_per_level" else expected_value
            right = list(observed_value) if name == "actions_per_level" else observed_value
            violations.append(f"{name} mismatch: expected {left!r}, got {right!r}")
    violations.extend(fact_violations)
    return violations


def _identity(facts: ReplayFacts) -> tuple[str, str, str]:
    values: list[str] = []
    for name in _IDENTITY_FIELDS:
        value = getattr(facts, name)
        values.append(value if isinstance(value, str) else f"<invalid-{name}:{type(value).__name__}>")
    return tuple(values)  # type: ignore[return-value]


def _identity_label(identity: tuple[str, str, str]) -> str:
    return "/".join(identity)


def validate_replay_set(
    expected: Iterable[ReplayFacts], observed: Iterable[ReplayFacts], *,
    now_utc: datetime | None = None,
) -> list[str]:
    """Require an exact replay identity set and compare every unique match."""
    expected_list = list(expected)
    observed_list = list(observed)
    expected_counts = Counter(_identity(item) for item in expected_list)
    observed_counts = Counter(_identity(item) for item in observed_list)
    violations: list[str] = []
    for identity in sorted(key for key, count in expected_counts.items() if count > 1):
        violations.append(f"duplicate expected replay identity: {_identity_label(identity)}")
    for identity in sorted(key for key, count in observed_counts.items() if count > 1):
        violations.append(f"duplicate replay identity: {_identity_label(identity)}")
    for identity in sorted(set(expected_counts) - set(observed_counts)):
        violations.append(f"missing replay identity: {_identity_label(identity)}")
    for identity in sorted(set(observed_counts) - set(expected_counts)):
        violations.append(f"extra replay identity: {_identity_label(identity)}")
    expected_by_id = {_identity(item): item for item in expected_list}
    observed_by_id = {_identity(item): item for item in observed_list}
    for identity in sorted(set(expected_by_id) & set(observed_by_id)):
        if expected_counts[identity] != 1 or observed_counts[identity] != 1:
            continue
        prefix = _identity_label(identity)
        violations.extend(
            f"{prefix}: {item}" for item in compare_replay(
                expected_by_id[identity], observed_by_id[identity], now_utc=now_utc,
            )
        )
    return violations
