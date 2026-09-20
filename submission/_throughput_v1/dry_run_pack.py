#!/usr/bin/env python3
"""GPU-free end-to-end dry run of the mechanical harness pack (graft_pack) on the REAL engine
(arcengine over environment_files, three public games) with the mock brain from dry_run.py.

The mock brain's tool code defines `pack_helper` on its first call in a game and calls it on
every later call, printing PACK_HELPER_REUSED True/False -- so the transcripts prove the
interpreter persisted across calls on the real solver/session path. The yield is set to a
fraction of a second so turn_time_budget re-entries happen and are counted. RESET is left to the
gate (min turns 3) and the mock never chooses it (it only cycles UP/DOWN/LEFT/RIGHT/SPACE).

Run:  .venv/bin/python submission/_throughput_v1/dry_run_pack.py
"""
from __future__ import annotations

import asyncio
import http.server
import json
import os
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TOOLKIT = REPO / "reference/arc-agi-toolkit"
JUNE_STOCK = REPO / "scratchpad/bundles/june_stock/src/ARC3-Inference"
TAAF_PINNED = REPO / "scratchpad/taaf_scored_ref/src/tufa-arc-agi-framework/src"
PACK_ENV = {"PACK_ENABLE": "1", "PACK_RESET_MIN_TURNS": "3"}
MOCK_TOOL_CODE = (
    "try:\n"
    "    pack_helper\n"
    "    reused = True\n"
    "except Exception:\n"
    "    def pack_helper(n):\n"
    "        return n + 1\n"
    "    reused = False\n"
    "print('PACK_HELPER_REUSED', reused, pack_helper(len(history)))\n"
    "prefs = [v for v in valid_actions if str(v).upper() in ('UP', 'DOWN', 'LEFT', 'RIGHT', 'SPACE')]\n"
    "step = len(history)\n"
    "if prefs:\n"
    "    action(prefs[step % len(prefs)])\n"
    "elif 'MOUSE' in [str(v).upper() for v in valid_actions]:\n"
    "    action({'action': 'MOUSE', 'row': (step * 7) % 64, 'col': (step * 11) % 64})\n"
    "else:\n"
    "    action(valid_actions[0])\n"
)


def main() -> int:
    sys.path.insert(0, str(HERE))
    import dry_run  # noqa: PLC0415

    for p in (TOOLKIT, JUNE_STOCK, TAAF_PINNED):
        assert p.is_dir(), f"missing {p}"
    sys.path.insert(0, str(TOOLKIT))
    sys.path.insert(0, str(JUNE_STOCK))
    sys.path.insert(0, str(TAAF_PINNED))

    workroot = REPO / "scratchpad" / "tp_dry_run" / ("pack-" + time.strftime("%H%M%S"))
    workroot.mkdir(parents=True, exist_ok=True)
    dry_run.MOCK_TOOL_CODE = MOCK_TOOL_CODE

    class PackMockBrain(dry_run.MockBrain):
        """Every third tool-bearing request answers with an inspection-only call after a pause longer
        than the 0.4 s turn budget, so the stock yield fires and the pack's cheap re-entry is exercised."""
        inspect_posts = 0

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if body.get("tools") and dry_run.MockBrain.tool_posts % 3 == 1:
                dry_run.MockBrain.tool_posts += 1
                PackMockBrain.inspect_posts += 1
                time.sleep(0.6)
                message = {"role": "assistant", "content": "World model: mock inspection turn.",
                           "tool_calls": [{"id": "call_i", "type": "function",
                                           "function": {"name": "python",
                                                        "arguments": json.dumps({"code": "print('inspect', len(history), current_frame.level)"})}}]}
                self._send({"id": "cmpl-mock", "object": "chat.completion", "model": "mock-27b",
                            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
                            "usage": {"prompt_tokens": 1200, "completion_tokens": 30, "total_tokens": 1230}})
                return
            self.rfile = __import__("io").BytesIO(json.dumps(body).encode())
            self.headers.replace_header("Content-Length", str(len(json.dumps(body).encode())))
            return super().do_POST()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), PackMockBrain)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    print(f"[pack-dry] mock brain at {base_url}")

    os.environ.update({
        "LOCAL_ANALYZER_BASE_URL": base_url, "OPENAI_BASE_URL": base_url,
        "LOCAL_ANALYZER_MODEL_ID": "mock-27b", "LOCAL_ANALYZER_PROVIDER": "vllm",
        "ONLY_RESET_LEVELS": "true", "TAAF_RUN_AS_SUBMISSION": "0",
        "ARC_ENVIRONMENTS_DIR": str(REPO / "environment_files"),
        "RECORDINGS_DIR": str(workroot / "server_recording"),
        "LOCAL_ANALYZER_YIELD_SECONDS": "0.4", "LOCAL_ANALYZER_TOOL_STEPS": "8",
        "MULTIMODAL_CONTEXT": "current_grid", "MULTIMODAL_UPSCALE": "4",
        **PACK_ENV,
    })

    import arc_agi  # noqa: PLC0415
    import graft_pack as gp  # noqa: PLC0415
    from inference.agent import tool_agent as agent_mod  # noqa: PLC0415
    from inference.framework import solver as solver_mod  # noqa: PLC0415
    from taaf.benchmark import Benchmark  # noqa: PLC0415
    from taaf.game_api import ArcadeSpec, GameAPI  # noqa: PLC0415

    assert Path(agent_mod.__file__).resolve().is_relative_to(JUNE_STOCK.resolve()), agent_mod.__file__
    print("[pack-dry]", gp.install())
    assert gp._STATE["installed"]

    counters = {"prompts": 0, "prompts_with_static": 0, "prompts_reentry": 0, "requests": 0, "requests_with_image_in_history": 0,
                "max_images_per_request": 0, "sandboxes_open_after_play": 0}
    inner_prompt = agent_mod.ToolAgent._build_user_prompt

    def prompt(self, *a, **k):
        text = inner_prompt(self, *a, **k)
        counters["prompts"] += 1
        counters["prompts_with_static"] += any(line in text for line in gp.STATIC_USER_LINES)
        counters["prompts_reentry"] += text.startswith("Continuing analysis step")
        return text

    agent_mod.ToolAgent._build_user_prompt = prompt
    inner_chat = agent_mod.ToolAgent._chat_completion

    def chat(self, messages, **kw):
        counters["requests"] += 1
        n_img = sum(1 for m in messages if m.get("role") == "user" and isinstance(m.get("content"), list)
                    and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"]))
        counters["max_images_per_request"] = max(counters["max_images_per_request"], n_img)
        counters["requests_with_image_in_history"] += n_img > 1
        return inner_chat(self, messages, **kw)

    agent_mod.ToolAgent._chat_completion = chat
    inner_play = solver_mod._HarnessGameSession.play

    def play(self):
        try:
            return inner_play(self)
        finally:
            sb = getattr(self.analyzer, "_pack_sandbox", None)
            counters["sandboxes_open_after_play"] += bool(sb is not None and sb.alive())

    solver_mod._HarnessGameSession.play = play

    spec = ArcadeSpec(operation_mode=arc_agi.OperationMode.OFFLINE, environments_dir=str(REPO / "environment_files"))
    solver = solver_mod.HarnessSolver(label="pack-dry", model="mock-27b", analyzer_timeout=30,
                                      max_actions_per_game=60, max_runtime_s_per_game=240.0, concurrency=3)
    games = [GameAPI(env_name=g, arcade_spec=spec) for g in dry_run._game_names()]
    bm = Benchmark(label="pack-dry", games=games, solver=solver, job_dir=workroot)
    t0 = time.monotonic()
    asyncio.run(bm.run(minimal_diagnostics=True))
    wall = time.monotonic() - t0

    rows = []
    for run in bm.game_runs:
        apl = list(run.actions_per_level or [])
        rows.append({"game": run.game_id, "state": run.state, "levels": run.levels_completed,
                     "actions": sum(apl) if apl else len(run.history), "history_len": len(run.history),
                     "resets_in_history": sum(1 for r in run.history if r.action.id.name == "RESET"), "note": run.solver_note})
    print("[pack-dry] runs:", json.dumps(rows, indent=1))
    st = gp.status()
    print("[pack-dry] pack status:", json.dumps({k: v for k, v in st.items() if k not in ("flags",)}, indent=1))
    transcripts = sorted((workroot / "transcripts").glob("*.txt"))
    reused_true = reused_false = reentry_markers = offered = sections = 0
    for path in transcripts:
        text = path.read_text(encoding="utf-8", errors="replace")
        reused_true += text.count("PACK_HELPER_REUSED True")
        reused_false += text.count("PACK_HELPER_REUSED False")
        reentry_markers += text.count("[PACK-REENTRY]")
        offered += text.count("[PACK-RESET] offered")
        sections += text.count("[HARNESS PACK]\n")
    print("[pack-dry] counters:", counters, f"transcripts={len(transcripts)} reused_true={reused_true} reused_false={reused_false} "
          f"reentry_markers={reentry_markers} reset_offered={offered} sections={sections} tool_posts={dry_run.MockBrain.tool_posts} wall={wall:.0f}s")

    checks = {
        "3 games played": len(rows) == 3 and all(r["actions"] > 0 for r in rows),
        "no crash": all(r["state"] != "crashed" for r in rows) and all("error" not in str(r["note"]) for r in rows),
        "interpreter persisted (helper reused in every game, defined once per game)": reused_true >= 3 and reused_false == 3,
        "one sandbox spawn per game, no timeouts": st["persist_spawns"] == 3 and st["persist_timeouts"] == 0,
        "deltas sent after the first call": st["persist_delta_bytes"] > 0 and st["persist_full_bytes"] > 0,
        "sandboxes closed after play": counters["sandboxes_open_after_play"] == 0,
        "static instructions never in a user prompt": counters["prompts_with_static"] == 0 and st["dedupe_chars_saved"] > 0,
        "at most one image per request": counters["max_images_per_request"] <= 1 and counters["requests_with_image_in_history"] == 0 and st["images_stripped"] > 0,
        "re-entries happened and were cheap": st["reentries"] >= 1 and counters["prompts_reentry"] == st["reentries"] and reentry_markers == st["reentries"],
        "reset offered at least once (min turns 3)": st["reset_offered_turns"] >= 1 and offered == st["reset_offered_turns"],
        "no graft skips, no infra errors": not st["skips"] and st["persist_infra_errors"] == 0,
    }
    ok = True
    for name, passed in checks.items():
        print(("OK  " if passed else "FAIL"), name)
        ok = ok and passed
    print("[pack-dry]", "PASS" if ok else "FAIL", "artifacts under", workroot)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
