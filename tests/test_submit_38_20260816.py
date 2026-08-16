from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.submit_gated import check_builder_honesty


REPO = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO / "scripts/submit_38_20260816.py"
NOTEBOOK = REPO / "submission/_duck_38/duck-38.ipynb"


def load_runner():
    spec = importlib.util.spec_from_file_location("submit_38_20260816", RUNNER_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_api(runner, notebook: dict, *, svid: str | None = None):
    def get(url: str):
        if "/pull?" in url:
            return {
                "metadata": {"currentVersionNumber": runner.EXPECTED_VERSION},
                "blob": {"source": json.dumps(notebook)},
            }
        if "/output?" in url:
            bound = svid if svid is not None else runner.EXPECTED_SCRIPT_VERSION_ID
            return {"files": [{"url": f"https://storage.example/kf/{bound}/submission.parquet"}]}
        raise AssertionError(f"unexpected URL: {url}")
    return get


def test_runner_description_is_q38_specific_not_inherited_p3_copy() -> None:
    runner = load_runner()

    assert "served-brain" in runner.__doc__
    assert "minimize actions" not in runner.__doc__
    assert "duck-p3" not in runner.__doc__


def test_runner_identity_constants_match_the_built_notebook() -> None:
    runner = load_runner()
    notebook = json.loads(NOTEBOOK.read_text())

    assert runner.EXPECTED_VERSION == 2
    assert runner.EXPECTED_SCRIPT_VERSION_ID == "342687393"
    assert runner.canonical_code_hash(notebook) == runner.EXPECTED_HASH
    source = runner.code_source(notebook)
    assert all(marker in source for marker in runner.REQUIRED_MARKERS)
    assert not any(marker in source for marker in runner.FORBIDDEN_MARKERS)
    assert check_builder_honesty(runner.MESSAGE, NOTEBOOK) == []


def test_runner_message_records_the_rtx_repair() -> None:
    runner = load_runner()

    assert "duck-38-v2-417c1eed" in runner.MESSAGE
    assert "scriptVersionId 342687393" in runner.MESSAGE
    assert "RTX Pro 6000" in runner.MESSAGE
    assert "P100" in runner.MESSAGE
    assert "342585879" not in runner.MESSAGE


def test_reattest_accepts_exact_remote_bytes_and_svid(monkeypatch) -> None:
    runner = load_runner()
    notebook = json.loads(NOTEBOOK.read_text())
    monkeypatch.setattr(runner, "LOCAL_NOTEBOOK", NOTEBOOK)
    monkeypatch.setattr(runner, "api_json", fake_api(runner, notebook))
    monkeypatch.setattr(runner, "kernel_status_positive", lambda: "KernelWorkerStatus.COMPLETE")

    runner.reattest()


def test_reattest_rejects_remote_hash_mismatch(monkeypatch) -> None:
    runner = load_runner()
    notebook = json.loads(NOTEBOOK.read_text())
    first_code = next(cell for cell in notebook["cells"] if cell.get("cell_type") == "code")
    first_code["source"] = ["# mutated remote bytes\n"]
    monkeypatch.setattr(runner, "api_json", fake_api(runner, notebook))
    monkeypatch.setattr(runner, "kernel_status_positive", lambda: "KernelWorkerStatus.COMPLETE")

    with pytest.raises(SystemExit, match="code hash"):
        runner.reattest()


def test_reattest_rejects_wrong_script_version_id(monkeypatch) -> None:
    runner = load_runner()
    notebook = json.loads(NOTEBOOK.read_text())
    monkeypatch.setattr(runner, "api_json", fake_api(runner, notebook, svid="999"))

    with pytest.raises(SystemExit, match="kf ids"):
        runner.reattest()


def test_reattest_rejects_noncomplete_kernel(monkeypatch) -> None:
    runner = load_runner()
    notebook = json.loads(NOTEBOOK.read_text())
    monkeypatch.setattr(runner, "api_json", fake_api(runner, notebook))
    monkeypatch.setattr(runner, "kernel_status_positive", lambda: "KernelWorkerStatus.ERROR")

    with pytest.raises(SystemExit, match="not COMPLETE"):
        runner.reattest()


def test_slot_guard_uses_utc_day_boundary(monkeypatch) -> None:
    runner = load_runner()
    rows = [
        {"ref": 1, "date": "2026-08-15T23:59:59Z"},
        {"ref": 2, "date": "2026-08-16T00:00:01Z"},
    ]
    monkeypatch.setattr(runner, "api_json", lambda _url: rows)
    day_start = datetime(2026, 8, 16, tzinfo=timezone.utc)

    assert runner.slot_already_used(day_start) is True
