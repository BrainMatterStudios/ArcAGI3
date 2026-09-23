#!/usr/bin/env python3
"""read_kaggle_run.py — per-game levels + cost from a pulled commit-run output (benchmark.json [+ prom metrics]).

Usage: python3 offkaggle/read_kaggle_run.py <dir> [<dir> ...] [--games cn04,ka59,...]
Prints one row per game (levels_completed / number_of_levels, actions, generated tokens, wallclock) and a
total; with several dirs, a side-by-side table of levels per game (short game id = first 4 chars)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def read_run(d: Path) -> dict:
    b = json.loads((d / "benchmark.json").read_text())
    games = {}
    for g in b["game_runs"]:
        gid = g["game_id"][:4]
        games[gid] = {"levels": int(g.get("levels_completed") or 0), "n_levels": int(g.get("number_of_levels") or 0),
                      "actions": sum(g.get("actions_per_level") or []), "tokens": sum(int(h.get("generated_tokens") or 0) for h in g.get("history", [])),
                      "wall_s": float(g.get("final_wallclock_seconds") or 0), "state": g.get("state")}
    requests = None
    for name in ("vllm-metrics-final.prom", "metrics_after.prom"):
        p = d / name
        if p.is_file():
            m = re.findall(r'^vllm:request_success_total\{[^}]*\}\s+([\d.e+]+)', p.read_text(), re.M)
            if m:
                requests = sum(float(x) for x in m)
    return {"dir": str(d), "label": b.get("label"), "start": b.get("start_time"), "games": games,
            "levels": sum(v["levels"] for v in games.values()), "tokens": sum(v["tokens"] for v in games.values()), "requests": requests}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+", type=Path); ap.add_argument("--games", default=None)
    a = ap.parse_args(argv)
    runs = [read_run(d) for d in a.dirs]
    only = set(a.games.split(",")) if a.games else None
    gids = sorted({g for r in runs for g in r["games"]} & (only or {g for r in runs for g in r["games"]}))
    head = "game  " + "  ".join(f"{Path(r['dir']).name[-22:]:>22}" for r in runs)
    print(head)
    for gid in gids:
        print(f"{gid:5} " + "  ".join(f"{(r['games'].get(gid) or {}).get('levels', '-')!s:>22}" for r in runs))
    print("TOTAL " + "  ".join(f"{sum(r['games'][g]['levels'] for g in gids if g in r['games']):>22}" for r in runs))
    for r in runs:
        n = len(r["games"]); req = r["requests"]
        print(f"{Path(r['dir']).name}: games {n} levels {r['levels']} tokens/game {r['tokens'] / max(1, n):.0f} requests/game {req / n if req else float('nan'):.1f} label {r['label']} start {r['start']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
