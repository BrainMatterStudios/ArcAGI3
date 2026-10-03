#!/usr/bin/env python3
"""franzen_variant_kernel.py — read/compose variants of the attested Franzen M2 copy (2026-10-03).

Base: submission/_absorb_arc3-absorb-franzen/push (byte copy, code-cell sha in ATTEST.json). Variants change
ONLY the non-submission branch of the customization cell (and, for --model-dir, the MODEL_DIR constant), so
the scored path of the copy is never touched by a read kernel.
  --pub25            play all 25 public games with the scored regime's stream-time per game:
                     demo_excluded_games = [] and max_runtime_s_per_game = 532*60 * concurrency // 110
                     (his own commented formula) -> ~121 min of play with 10 active streams.
  --model-dir PATH   point MODEL_DIR at an assembled checkpoint (LoRA-merged attention shards overlay);
                     an assemble cell is inserted before the launcher (see --overlay-kernel).
Usage: python3 offkaggle/franzen_variant_kernel.py --slug arc3-franzen-pub25 --pub25
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "submission/_absorb_arc3-absorb-franzen/push"

DEMO_OLD = "demo_excluded_games = [] if TRUE_SUBMISSION else ['bp35', 'cd82', 'cn04', 'dc22', 'g50t', 'ka59', 'lf52', 'ls20', 'm0r0', 's5i5', 'sk48', 'sp80', 'su15', 'tn36', 'wa30']"
DEMO_NEW = "demo_excluded_games = []   # pub25 read: all 25 public games (franzen_variant_kernel.py)"
RT_OLD = "        bm.solver.max_runtime_s_per_game = 25*60 #532*60 * bm.solver.concurrency // 110"
RT_NEW = "        bm.solver.max_runtime_s_per_game = 532*60 * bm.solver.concurrency // 110   # pub25 read: the scored regime's stream-time per game"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--pub25", action="store_true")
    a = ap.parse_args(argv)
    out = REPO / f"submission/_absorb_arc3-absorb-franzen/push_{a.slug}"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SRC, out)
    nb_path = next(out.glob("*.ipynb")); nb = json.loads(nb_path.read_text()); changes = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if a.pub25 and DEMO_OLD in s:
            assert RT_OLD in s, "runtime line not found"
            s = s.replace(DEMO_OLD, DEMO_NEW).replace(RT_OLD, RT_NEW); changes += ["demo_excluded_games", "max_runtime_s_per_game"]
            c["source"] = s.splitlines(keepends=True)
    assert not a.pub25 or len(changes) == 2, changes
    new_path = out / f"{a.slug}.ipynb"; nb_path.unlink(); new_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    meta = json.loads((out / "kernel-metadata.json").read_text())
    meta.update({"id": f"ahmedmobasher86/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "is_private": True})
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    attest = {"base": "dfranzen/arc-agi-3-milestone-2-solution", "base_code_cell_sha256": json.loads((SRC.parent / "ATTEST.json").read_text()).get("code_cell_sha256"),
              "changes": changes, "file_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(), "purpose": "public-25 read, not for submission"}
    (out.parent / f"VARIANT_{a.slug}.json").write_text(json.dumps(attest, indent=1) + "\n")
    print(json.dumps(attest, indent=1)); print("staged", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
