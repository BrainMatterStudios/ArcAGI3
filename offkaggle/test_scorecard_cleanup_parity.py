from __future__ import annotations

import importlib
import inspect
import subprocess
import sys
import threading
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO = Path(__file__).resolve().parents[1]


def _toolkit_checkout() -> Path:
    raw = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "--git-common-dir"], text=True,
    ).strip()
    common = Path(raw)
    if not common.is_absolute():
        common = (REPO / common).resolve()
    return common.parent / "reference/arc-agi-toolkit"


TOOLKIT = _toolkit_checkout()
PINNED_TOOLKIT_REVISION = "f12822c4d550121c35a275008d964afbbed47d2f"


def _load_real_toolkit_with_import_only_flask_shim(
    monkeypatch: pytest.MonkeyPatch,
):
    """Import real toolkit code; shim only the unavailable Flask dependency."""

    revision = subprocess.check_output(
        ["git", "-C", str(TOOLKIT), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != PINNED_TOOLKIT_REVISION:
        raise RuntimeError("toolkit revision is not the pinned cleanup-parity tree")
    for args in (("diff", "--quiet", "--"), ("diff", "--cached", "--quiet", "--")):
        if subprocess.run(
            ["git", "-C", str(TOOLKIT), *args], check=False,
        ).returncode != 0:
            raise RuntimeError("toolkit tracked bytes differ from pinned HEAD")

    flask = types.ModuleType("flask")

    class Flask:  # pragma: no cover - import-only annotation/runtime placeholder
        pass

    class Response:  # pragma: no cover - import-only annotation placeholder
        pass

    flask.Flask = Flask
    flask.Response = Response
    flask.jsonify = lambda value: value
    flask.request = SimpleNamespace(headers={}, get_json=lambda: {})
    monkeypatch.setitem(sys.modules, "flask", flask)
    monkeypatch.syspath_prepend(str(TOOLKIT))
    for name in tuple(sys.modules):
        if name == "arc_agi" or name.startswith("arc_agi."):
            monkeypatch.delitem(sys.modules, name)

    arc_agi = importlib.import_module("arc_agi")
    api_module = importlib.import_module("arc_agi.api")
    return arc_agi, api_module


@pytest.fixture
def real_toolkit(monkeypatch: pytest.MonkeyPatch):
    loaded = _load_real_toolkit_with_import_only_flask_shim(monkeypatch)
    yield loaded
    # Remove imports made by this test before monkeypatch restores any modules
    # that existed before the fixture started.
    for name in tuple(sys.modules):
        if name == "arc_agi" or name.startswith("arc_agi."):
            sys.modules.pop(name, None)


def test_real_gateway_cleanup_loop_closes_backdated_scorecard_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    real_toolkit,
) -> None:
    revision = subprocess.check_output(
        ["git", "-C", str(TOOLKIT), "rev-parse", "HEAD"], text=True,
    ).strip()
    assert revision == PINNED_TOOLKIT_REVISION

    arc_agi, api_module = real_toolkit
    assert Path(api_module.__file__).resolve().is_relative_to(TOOLKIT.resolve())
    loop_source = inspect.getsource(api_module.RestAPI.scorecard_cleanup_loop)
    for real_call in (
        "get_stale_cards()",
        "should_auto_close_scorecard(cid)",
        "close_scorecard(",
        "cleanup_environment(guid)",
    ):
        assert real_call in loop_source

    environments = tmp_path / "empty-environments"
    environments.mkdir()
    arcade = arc_agi.Arcade(
        arc_api_key="local-parity-key",
        operation_mode=arc_agi.OperationMode.OFFLINE,
        environments_dir=str(environments),
        recordings_dir=str(tmp_path / "recordings"),
    )
    closed: list[object] = []
    callback_done = threading.Event()

    def on_close(scorecard: object) -> None:
        closed.append(scorecard)
        callback_done.set()

    arcade._on_scorecard_close = on_close
    api = arc_agi.RestAPI(arcade=arcade, on_scorecard_close=on_close)
    manager = arcade.scorecard_manager
    card_id = manager.new_scorecard(
        source_url="local-parity",
        tags=["agent"],
        api_key="local-parity-key",
        opaque={"test": "cleanup-parity"},
    )
    guid = "local-parity-guid"
    game_id = "local-parity-game"
    scorecard = manager.scorecards[card_id]
    scorecard.new_play(game_id, guid)
    manager.add_game(card_id, guid)
    api._environmentCache[guid] = object()
    scorecard.last_update = (
        datetime.now(timezone.utc) - manager.idle_for - timedelta(seconds=1)
    )
    assert scorecard.last_update.tzinfo is not None

    class EndLoop(BaseException):
        pass

    class LoopTime:
        calls = 0

        @classmethod
        def sleep(cls, seconds: float) -> None:
            assert seconds == 60
            cls.calls += 1
            if cls.calls == 2:
                raise EndLoop

    monkeypatch.setattr(api_module, "time", LoopTime)
    with pytest.raises(EndLoop):
        api.scorecard_cleanup_loop()

    assert card_id not in manager.scorecards
    assert guid not in manager.guids
    assert guid not in api._environmentCache
    assert callback_done.wait(timeout=2.0)
    assert len(closed) == 1
    assert closed[0].card_id == card_id
    assert LoopTime.calls == 2


def test_cleanup_parity_refuses_dirty_tracked_toolkit_before_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_run = subprocess.run

    def dirty_index(command, **kwargs):
        if command[-4:] == ["diff", "--cached", "--quiet", "--"]:
            return SimpleNamespace(returncode=1)
        return real_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", dirty_index)
    with pytest.raises(RuntimeError, match="tracked bytes"):
        _load_real_toolkit_with_import_only_flask_shim(monkeypatch)
