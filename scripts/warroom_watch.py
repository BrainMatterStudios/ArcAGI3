#!/usr/bin/env python3
"""warroom_watch.py — Oct-1 absorption watch (review 2026-09-20 D3): poll the top teams' member accounts for
NEW or UPDATED public kernels / datasets / models and log them. Public Kaggle API only.

  python3 scripts/warroom_watch.py --once            # one diff against scratchpad/release_watch/warroom_state.json
  python3 scripts/warroom_watch.py --loop 600        # every 10 min; each new/changed row -> stdout + warroom.log
Accounts: scratchpad/release_watch/watch_accounts.json (teams + members, built 2026-09-26 from the 09-20 export).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS = ROOT / "scratchpad/release_watch/watch_accounts.json"
STATE = ROOT / "scratchpad/release_watch/warroom_state.json"
LOG = ROOT / "scratchpad/release_watch/warroom.log"


def _csv(args: list[str]) -> list[dict]:
    time.sleep(1.5)                      # ~100 calls per poll; the API 429s on bursts
    try:
        out = subprocess.run(["kaggle", *args, "-v"], capture_output=True, text=True, timeout=120).stdout
    except Exception as exc:  # noqa: BLE001
        print(f"[warroom] {' '.join(args)}: {exc!r}", file=sys.stderr); return []
    lines = [l for l in out.splitlines() if l.strip() and not l.startswith("Next Page Token")]
    if not lines or "," not in lines[0]:
        return []
    try:
        return list(csv.DictReader(io.StringIO("\n".join(lines))))
    except Exception:  # noqa: BLE001
        return []


def snapshot(users: list[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for u in users:
        for r in _csv(["kernels", "list", "--user", u, "--page-size", "50"]):
            ref = r.get("ref") or r.get("id"); rows[f"kernel:{ref}"] = {"kind": "kernel", "user": u, "ref": ref, "title": r.get("title"), "lastRun": r.get("lastRunTime") or r.get("lastRun"), "votes": r.get("totalVotes") or r.get("votes")}
        for r in _csv(["datasets", "list", "--user", u, "--page-size", "50"]):
            ref = r.get("ref"); rows[f"dataset:{ref}"] = {"kind": "dataset", "user": u, "ref": ref, "title": r.get("title"), "lastUpdated": r.get("lastUpdated"), "size": r.get("size")}
        for r in _csv(["models", "list", "--owner", u, "--page-size", "50"]):
            ref = r.get("ref") or r.get("id"); rows[f"model:{ref}"] = {"kind": "model", "user": u, "ref": ref, "title": r.get("title")}
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--once", action="store_true"); g.add_argument("--loop", type=int, metavar="SECONDS")
    ap.add_argument("--teams", type=int, default=10, help="watch the first N teams of the accounts file")
    a = ap.parse_args()
    acc = json.loads(ACCOUNTS.read_text())
    users = [m for t in acc["teams"][: a.teams] for m in t["members"]] + [x for x in acc.get("extra_users", [])]
    state = json.loads(STATE.read_text()) if STATE.is_file() else {}
    first = not state
    while True:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        snap = snapshot(users)
        events = []
        for k, v in snap.items():
            old = state.get(k)
            if old is None:
                events.append(("NEW" if not first else "BASE", k, v))
            elif old != v:
                events.append(("CHANGED", k, v))
        with LOG.open("a") as f:
            f.write(f"=== {now} accounts {len(users)} rows {len(snap)} events {sum(1 for e in events if e[0] != 'BASE')}\n")
            for kind, k, v in events:
                if kind != "BASE":
                    line = f"{now} {kind} {k} {json.dumps(v, ensure_ascii=False)}"; f.write(line + "\n"); print(line, flush=True)
        state = snap; STATE.write_text(json.dumps(state, indent=0)); first = False
        if a.once:
            print(f"[warroom] {now}: {len(users)} accounts, {len(snap)} artifacts tracked, {sum(1 for e in events if e[0] != 'BASE')} events", flush=True)
            return 0
        time.sleep(a.loop)


if __name__ == "__main__":
    raise SystemExit(main())
