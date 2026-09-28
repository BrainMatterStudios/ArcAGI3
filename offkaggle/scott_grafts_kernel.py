#!/usr/bin/env python3
"""scott_grafts_kernel.py — compose our grafts on Scott Le Grand's agentfix stack (2026-09-28).

Base: the attested byte copy submission/_absorb_arc3-absorb-scott/push (his notebook; code cell 4 = agentfix +
anim + ARM P, applied before any ToolAgent exists). We insert ONE cell right after it that installs, in memory:
  G1 graft_deaths (TP7, 2026-08-31, never wave-read): counts actions per life on the live session and, after
     the first GAME_OVER on a level, appends a DEATH PROTOCOL block (deaths so far, estimated per-life budget,
     actions spent this life) — the internal agent's #3 "action-budget awareness" (deaths are budget deaths;
     the prompt tells the model to ignore the HUD bar that IS the budget).
  G2 game-over text: "The game is over." -> one sentence saying the level restarted from its initial board,
     the run continues on the same level, and lives are limited by an action budget/timer (the internal
     agent's #1: refusal loops after an unexplained "game is over" cost 212 min in 4 games).
Both wrap ToolAgent._build_user_prompt AFTER his replacement, append-only, fail-open. Nothing else changes.
Usage: python3 offkaggle/scott_grafts_kernel.py  -> submission/_absorb_arc3-absorb-scott/push_grafts (NOT pushed)
"""
from __future__ import annotations

import base64
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "submission/_absorb_arc3-absorb-scott/push"
OUT = REPO / "submission/_absorb_arc3-absorb-scott/push_grafts"
SLUG = "arc3-scott-grafts"
DEATHS = REPO / "submission/_throughput_v1/graft_deaths.py"

CELL = r'''
# ---- our grafts on top of agentfix (fn: scott_grafts_kernel.py) — in-memory, append-only, fail-open
import base64 as _b64, os as _os, sys as _sys
from pathlib import Path as _P
_GDIR = _P("/kaggle/working/grafts"); _GDIR.mkdir(parents=True, exist_ok=True)
(_GDIR / "graft_deaths.py").write_bytes(_b64.b64decode("__DEATHS_B64__"))
_sys.path.insert(0, str(_GDIR)); _os.environ["TP7_ENABLE"] = "1"
import graft_deaths as _gd
_status_deaths = _gd.install()
import inference.agent.tool_agent as _ta2
_stock_prompt_g2 = _ta2.ToolAgent._build_user_prompt
_GAME_OVER_TEXT = ("GAME OVER on this level: the level was RESET to its initial board and the run CONTINUES on the SAME level "
                   "(earlier levels stay cleared). A game over here usually means this life's action budget or timer ran out, "
                   "or a hazard was hit. Keep playing: re-read the board, use what you learned, and act.")
def _build_user_prompt_g2(self, action_num, **kwargs):
    text = _stock_prompt_g2(self, action_num, **kwargs)
    try:
        if "The game is over." in text:
            text = text.replace("The game is over.", _GAME_OVER_TEXT)
    except Exception:
        pass
    return text
_ta2.ToolAgent._build_user_prompt = _build_user_prompt_g2
_status_g2 = "gameover: OK"
print(f"GRAFTS: {_status_deaths} | {_status_g2} | prompt builder = {_ta2.ToolAgent._build_user_prompt.__name__}", flush=True)
assert _status_deaths == "deaths: OK", _status_deaths
'''


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT)
    nb_path = next(OUT.glob("*.ipynb"))
    nb = json.loads(nb_path.read_text())
    code_idx = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    agentfix_i = code_idx[4]
    assert "AGENTFIX" in "".join(nb["cells"][agentfix_i]["source"])[:400], "agentfix cell not where expected"
    cell_src = CELL.replace("__DEATHS_B64__", base64.b64encode(DEATHS.read_bytes()).decode())
    cell = {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": cell_src.splitlines(keepends=True)}
    nb["cells"].insert(agentfix_i + 1, cell)
    new_path = OUT / f"{SLUG}.ipynb"
    nb_path.unlink(); new_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    meta = json.loads((OUT / "kernel-metadata.json").read_text())
    meta.update({"id": f"ahmedmobasher86/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb"})
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    base = json.loads((SRC.parent / "ATTEST.json").read_text())
    attest = {"base_kernel": "scottlegrand/taaf-flashnext-sheetu12b-0922", "base_code_cell_sha256": base.get("code_cell_sha256"),
              "inserted_after_code_cell": 4, "inserted_cell_sha256": hashlib.sha256(cell_src.encode()).hexdigest(),
              "graft_deaths_sha256": hashlib.sha256(DEATHS.read_bytes()).hexdigest(), "grafts": ["G1 deaths (TP7_ENABLE=1)", "G2 game-over text"],
              "everything_else": "byte-identical to the attested copy"}
    (OUT.parent / "GRAFTS_ATTEST.json").write_text(json.dumps(attest, indent=1) + "\n")
    print(json.dumps(attest, indent=1)); print("staged", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
