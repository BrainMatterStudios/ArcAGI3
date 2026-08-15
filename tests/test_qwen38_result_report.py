from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.qwen38_result_report import build_comparison, paired_outcomes, summarize


REPO = Path(__file__).resolve().parents[1]
PRIMARY_REPO = REPO.parent.parent if REPO.parent.name == ".worktrees" else REPO
Q38_RESULT = REPO / "scratchpad/qwen38/wave1_shipped_result.json"
Q36_RESULT = (
    PRIMARY_REPO
    / "offkaggle/results/20260811-110120-shipped/patch_closure_result.json"
)


@pytest.mark.skipif(not Q36_RESULT.is_file(), reason="raw Qwen3.6 control is external")
def test_real_q38_report_uses_leaderboard_aggregation() -> None:
    report = build_comparison(Q38_RESULT, Q36_RESULT)

    assert report["q38"]["row_mean_28"] == pytest.approx(2.5291, abs=5e-4)
    assert report["q36"]["row_mean_28"] == pytest.approx(1.4872, abs=5e-4)
    assert report["q38"]["per_game_max_mean_25"] == pytest.approx(2.7215, abs=5e-4)
    assert report["q36"]["per_game_max_mean_25"] == pytest.approx(1.6638, abs=5e-4)
    assert report["leaderboard_aligned_delta"] == pytest.approx(1.0577, abs=5e-4)
    assert report["paired_outcomes"] == {"wins": 11, "ties": 8, "losses": 6}
    assert report["q38"]["levels_completed"] == 21
    assert report["q36"]["levels_completed"] == 17


def test_paired_outcomes_compare_per_game_max_not_rows() -> None:
    candidate = {"rows": [
        {"source_game": "aa", "score": 1.0},
        {"source_game": "aa", "score": 4.0},
        {"source_game": "bb", "score": 2.0},
        {"source_game": "cc", "score": 3.0},
    ]}
    control = {"rows": [
        {"source_game": "aa", "score": 3.0},
        {"source_game": "bb", "score": 2.0},
        {"source_game": "cc", "score": 5.0},
    ]}

    assert paired_outcomes(candidate, control) == {"wins": 1, "ties": 1, "losses": 1}


def test_summary_warns_when_preregistration_names_another_experiment() -> None:
    result = json.loads(Q38_RESULT.read_text())

    summary = summarize(result)

    assert summary["row_count"] == 28
    assert summary["source_game_count"] == 25
    assert "different experiment" in summary["preregistration_warning"]
    assert "shipped arm" in summary["preregistration_warning"]


@pytest.mark.skipif(not Q36_RESULT.is_file(), reason="raw Qwen3.6 control is external")
def test_cli_emits_the_comparison_as_json() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/qwen38_result_report.py"),
            str(Q38_RESULT),
            str(Q36_RESULT),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO,
    )

    assert proc.stdout.startswith("{")
    assert json.loads(proc.stdout)["paired_outcomes"]["wins"] == 11
