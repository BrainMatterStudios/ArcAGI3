"""Offline validation for the mechanical harness pack (PACK).

Run:  .venv/bin/python submission/_throughput_v1/test_graft_pack.py
      GRAFT_TEST_BUNDLE=scratchpad/bundles/june_stock/src/ARC3-Inference \
          .venv/bin/python submission/_throughput_v1/test_graft_pack.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
_BUNDLE = Path(os.environ.get("GRAFT_TEST_BUNDLE", str(_REPO / "scratchpad/bundles/june_stock/src/ARC3-Inference")))
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_BUNDLE))
os.environ.setdefault("LOCAL_ANALYZER_BASE_URL", "http://127.0.0.1:9/v1")
os.environ.setdefault("LOCAL_ANALYZER_MODEL_ID", "mock")
os.environ.setdefault("MULTIMODAL_CONTEXT", "current_grid")
os.environ.setdefault("MULTIMODAL_UPSCALE", "4")

import graft_pack as gp  # noqa: E402

_FLAGS = ("PACK_ENABLE", "PACK_PERSIST", "PACK_KEEP_NOTES", "PACK_REENTRY", "PACK_IMAGE_NEWEST", "PACK_DEDUPE",
          "PACK_RESET", "PACK_RESET_MIN_TURNS", "PACK_RESET_MAX_PER_LEVEL", "PACK_CALIBRATE")
_GRID = tuple(tuple((r * 7 + c) % 5 for c in range(8)) for r in range(8))


def _clear() -> None:
    for name in _FLAGS:
        os.environ.pop(name, None)


def _frame_payload(runtime_mod, step: int, level: int = 1, grid=_GRID) -> dict:
    f = runtime_mod.Frame(grid=grid, step=step, level=level)
    return {"ascii": f.ascii, "step": step, "level": level, "shape": [8, 8], "grid": [list(r) for r in grid]}


def _state(runtime_mod, n_hist: int, valid=("UP", "DOWN")) -> dict:
    hist = [{"action": "" if i == 0 else "UP", "frame": _frame_payload(runtime_mod, i)} for i in range(n_hist)]
    return {"current_frame": _frame_payload(runtime_mod, max(0, n_hist - 1)), "history": hist,
            "valid_actions": list(valid), "last_action_result": {}}


class PackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _clear()
        from inference.agent import tool_agent as agent_mod  # noqa: PLC0415
        from inference.agent import runtime_state as runtime_mod  # noqa: PLC0415
        from inference.agent import python_tool_sandbox as sandbox_mod  # noqa: PLC0415
        cls.agent_mod, cls.runtime_mod, cls.sandbox_mod = agent_mod, runtime_mod, sandbox_mod
        cls.stock = {"prompt": agent_mod.ToolAgent._build_user_prompt, "run": agent_mod.run_sandboxed_python}
        cls.install_status = gp.install()

    def setUp(self):
        _clear()

    def _agent(self):
        return self.agent_mod.ToolAgent(model="local", timeout=5)

    # 1 -------------------------------------------------------------------------
    def test_install_ok_and_stock_retained(self):
        self.assertEqual(self.install_status, "pack: OK")
        self.assertEqual(gp.install(), "pack: SKIP (already applied)")
        cls = self.agent_mod.ToolAgent
        for name in gp._SEAMS:
            self.assertIs(getattr(cls, name)._pack_stock, gp._STOCK[name], name)
        self.assertIs(self.agent_mod.run_sandboxed_python._pack_stock, self.stock["run"])

    # 2 -------------------------------------------------------------------------
    def test_persistent_sandbox_keeps_definitions_and_applies_deltas(self):
        sb = gp.PersistentSandbox(gp.build_persistent_bootstrap(self.sandbox_mod._SANDBOX_BOOTSTRAP),
                                  self.sandbox_mod.ARC_COLOR_CHARS)
        try:
            r1 = sb.run(code="def helper(x):\n    return x * 2\nCACHE = {'seen': len(history)}\nprint(len(history), current_frame.step, valid_actions)",
                        timeout_seconds=10, initial_state=_state(self.runtime_mod, 3), action_handler=lambda a: {})
            self.assertEqual(r1.get("error"), "", r1)
            self.assertEqual(r1["stdout"].strip(), "3 2 ['UP', 'DOWN']")
            # second call: only the delta is sent; helper + CACHE survive; history grew by 2
            r2 = sb.run(code="print(helper(21), CACHE['seen'], len(history), current_frame.step, previous_frame.step, last_transition.action)",
                        timeout_seconds=10, initial_state=_state(self.runtime_mod, 5, valid=("LEFT",)), action_handler=lambda a: {})
            self.assertEqual(r2.get("error"), "", r2)
            self.assertEqual(r2["stdout"].strip(), "42 3 5 4 3 UP")
            self.assertEqual(sb.spawns, 1)
            self.assertGreater(gp._STATE["persist_delta_bytes"], 0)
        finally:
            sb.close()

    def test_persistent_sandbox_action_roundtrip_and_segmentation_reuse(self):
        sb = gp.PersistentSandbox(gp.build_persistent_bootstrap(self.sandbox_mod._SANDBOX_BOOTSTRAP),
                                  self.sandbox_mod.ARC_COLOR_CHARS)
        calls = []

        def handler(actions):
            calls.append(actions)
            st = _state(self.runtime_mod, 4 + len(calls))
            st["last_action_result"] = {"executed": True, "board_changed": True, "action_num": 4 + len(calls)}
            return {"action_result": st["last_action_result"], "state": st}

        try:
            r = sb.run(code="seg_before = current_frame.segmentation\nres = action(['UP'])\nprint(res['action_num'], len(history), last_action_result['board_changed'], len(current_frame.segmentation['nodes']) > 0)\nres2 = action([{'action':'MOUSE','row':1,'col':2}])\nprint(res2['action_num'], len(history))",
                       timeout_seconds=10, initial_state=_state(self.runtime_mod, 4), action_handler=handler)
            self.assertEqual(r.get("error"), "", r)
            self.assertEqual(r["stdout"].strip().splitlines(), ["5 5 True True", "6 6"])
            self.assertEqual(len(r["action_results"]), 2)
            self.assertEqual(calls[1], [{"action": "MOUSE", "row": 1, "col": 2}])
        finally:
            sb.close()

    def test_persistent_sandbox_timeout_restarts_with_note(self):
        sb = gp.PersistentSandbox(gp.build_persistent_bootstrap(self.sandbox_mod._SANDBOX_BOOTSTRAP),
                                  self.sandbox_mod.ARC_COLOR_CHARS)
        try:
            r0 = sb.run(code="def helper():\n    return 7", timeout_seconds=10,
                        initial_state=_state(self.runtime_mod, 2), action_handler=lambda a: {})
            self.assertEqual(r0.get("error"), "")
            r1 = sb.run(code="while True:\n    pass", timeout_seconds=1,
                        initial_state=_state(self.runtime_mod, 2), action_handler=lambda a: {})
            self.assertIn("timed out", r1["error"])
            self.assertIn("restarted", r1["error"])
            self.assertFalse(sb.alive())
            r2 = sb.run(code="print(len(history)); helper()", timeout_seconds=10,
                        initial_state=_state(self.runtime_mod, 6), action_handler=lambda a: {})
            self.assertIn("NameError", r2["error"])          # definitions gone after the restart
            self.assertIn("restarted", r2["error"])
            self.assertEqual(r2["stdout"].strip(), "6")       # full state re-sent after respawn
            self.assertEqual(sb.spawns, 2)
        finally:
            sb.close()

    def test_run_sandboxed_python_routes_through_agent_sandbox_only_inside_tool(self):
        os.environ["PACK_ENABLE"] = "1"
        agent = self._agent()
        # outside _run_python_tool there is no thread-local agent -> stock path
        self.assertIsNone(getattr(gp._TLS, "agent", None))
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "tool_runtime_state.json"
            self.runtime_mod.write_runtime_state(state_path, current_frame=self.runtime_mod.Frame(grid=_GRID, step=0, level=1),
                                                 history=[self.runtime_mod.HistoryEntry(action="", frame=self.runtime_mod.Frame(grid=_GRID, step=0, level=1))])
            agent._current_valid_actions = ["UP"]
            out1 = agent._run_python_tool(state_path, {"code": "def h():\n    return 5\nprint('one')"})
            out2 = agent._run_python_tool(state_path, {"code": "print(h())"})
            self.assertIn('"stdout": "one\\n"', out1.content)
            self.assertIn('"stdout": "5\\n"', out2.content)
            self.assertIsNotNone(getattr(agent, "_pack_sandbox", None))
            agent._pack_sandbox.close()
        os.environ["PACK_ENABLE"] = "0"
        agent2 = self._agent()
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "tool_runtime_state.json"
            self.runtime_mod.write_runtime_state(state_path, current_frame=self.runtime_mod.Frame(grid=_GRID, step=0, level=1), history=[])
            agent2._run_python_tool(state_path, {"code": "def h():\n    return 5"})
            out = agent2._run_python_tool(state_path, {"code": "print(h())"})
            self.assertIn("NameError", out.content)            # stock ephemeral sandbox
            self.assertIsNone(getattr(agent2, "_pack_sandbox", None))

    # 3 -------------------------------------------------------------------------
    def test_keep_notes_on_game_over_only(self):
        agent = self._agent()
        agent._summarized_knowledge["world_model"] = "the goal is green"
        agent._last_step_summary = {"game_over": True, "level_transition": False, "run_complete": False}
        agent._update_summarized_knowledge_from_step_summary()
        self.assertEqual(agent._summarized_knowledge["world_model"], "the goal is green")
        agent._last_step_summary = {"game_over": False, "level_transition": True, "run_complete": False}
        agent._update_summarized_knowledge_from_step_summary()
        self.assertEqual(agent._summarized_knowledge["world_model"], "")
        os.environ["PACK_KEEP_NOTES"] = "0"
        agent._summarized_knowledge["world_model"] = "x"
        agent._last_step_summary = {"game_over": True, "level_transition": False, "run_complete": False}
        agent._update_summarized_knowledge_from_step_summary()
        self.assertEqual(agent._summarized_knowledge["world_model"], "")

    # 4 -------------------------------------------------------------------------
    def test_dedupe_and_persist_wording(self):
        agent = self._agent()
        self.assertIn(gp.PERSIST_SYSTEM_NEW[0], agent._system_prompt)
        self.assertNotIn(gp.PERSIST_SYSTEM_OLD[0], agent._system_prompt)
        self.assertIn(gp.STATIC_HEADER.strip(), agent._system_prompt)
        for line in gp.STATIC_USER_LINES:
            self.assertEqual(agent._system_prompt.count(line), 1, line[:40])
        frame = self.runtime_mod.Frame(grid=_GRID, step=3, level=1)
        agent._summarized_knowledge["world_model"] = "carried"
        text = agent._build_user_prompt(3, valid_actions=["ACTION1", "ACTION6"], current_frame=frame, history_entries=[])
        for line in gp.STATIC_USER_LINES:
            self.assertNotIn(line, text)
        self.assertIn("BEFORE EXECUTING NEW ACTIONS YOU MUST ALWAYS GIVE THE REVISED VERSION OF THE WORLD MODEL", text)
        self.assertIn("Helpful optional prefixes are `World model:`", text)
        self.assertIn("Current state: step 4, level 1.", text)
        self.assertIn("World model: carried", text)
        self.assertIn("If you use MOUSE", text)
        stock_text = self.stock["prompt"](agent, 3, valid_actions=["ACTION1", "ACTION6"], current_frame=frame, history_entries=[])
        self.assertLess(len(text), len(stock_text) - 1400)   # v2 keeps the two world-model cue lines per turn
        tools = agent._tools(Path("/tmp/x/tool_runtime_state.json"))
        self.assertIn("PERSISTS", tools[0]["function"]["description"])
        self.assertIn("persist across tool calls", tools[0]["function"]["parameters"]["properties"]["code"]["description"])
        os.environ["PACK_ENABLE"] = "0"
        agent_off = self._agent()
        self.assertNotIn(gp.STATIC_HEADER.strip(), agent_off._system_prompt)
        off_text = agent_off._build_user_prompt(3, valid_actions=["ACTION1"], current_frame=frame, history_entries=[])
        self.assertEqual(off_text, self.stock["prompt"](agent_off, 3, valid_actions=["ACTION1"], current_frame=frame, history_entries=[]))

    # 5 -------------------------------------------------------------------------
    def test_images_only_on_newest_turn(self):
        agent = self._agent()
        frame = self.runtime_mod.Frame(grid=_GRID, step=0, level=1)
        newest = agent._build_user_message("hello", frame)
        self.assertIsInstance(newest["content"], list)         # newest turn keeps its image
        msgs = [{"role": "system", "content": agent._system_prompt},
                agent._build_user_message("turn one", frame),
                {"role": "assistant", "content": "ok", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "{}"},
                agent._build_user_message("turn two", frame),
                {"role": "assistant", "content": "done"}]
        before = gp._STATE["images_stripped"]
        hist = agent._persistent_history_messages(msgs, tools=agent._tools(Path("/tmp/x/s.json")))
        users = [m for m in hist if m["role"] == "user"]
        self.assertEqual(len(users), 2)
        for m in users:
            self.assertIsInstance(m["content"], str)
            self.assertNotIn("Current grid image", m["content"])
        self.assertEqual(users[0]["content"], "turn one")
        self.assertEqual(gp._STATE["images_stripped"], before + 2)

    # 6 -------------------------------------------------------------------------
    def test_reentry_prompt_and_no_image(self):
        agent = self._agent()
        st = gp._pstate(agent)
        st.reentry, st.last_analysis_step = True, 7
        frame = self.runtime_mod.Frame(grid=_GRID, step=12, level=2)
        text = agent._build_user_prompt(12, valid_actions=["ACTION1", "ACTION2"], current_frame=frame, history_entries=[])
        self.assertTrue(text.startswith("Continuing analysis step 7"))
        self.assertIn("level 2", text)
        self.assertIn("UP, DOWN", text)
        msg = agent._build_user_message(text, frame)
        self.assertIsInstance(msg["content"], str)
        st.reentry = False
        msg2 = agent._build_user_message("x", frame)
        self.assertIsInstance(msg2["content"], list)

    def test_analyze_detects_reentry_after_yield(self):
        agent = self._agent()
        seen = []

        def fake_stock(self_, state_path, action_num, valid_actions=None, step_env=None, **kw):
            seen.append((gp._pstate(self_).reentry, list(valid_actions or [])))
            self_._history_messages = [{"role": "user", "content": "x"}]
            return self.agent_mod.AnalyzerTurnResult(step_executed=False, yielded_control=True)

        saved = gp._STOCK["analyze"]
        gp._STOCK["analyze"] = fake_stock
        try:
            with tempfile.TemporaryDirectory() as tmp:
                sp = Path(tmp) / "s.json"
                agent.analyze(sp, 5, valid_actions=["ACTION1"], analysis_step=3)
                agent.analyze(sp, 5, valid_actions=["ACTION1"], analysis_step=3)      # same step, same action -> re-entry
                agent.analyze(sp, 6, valid_actions=["ACTION1"], analysis_step=4)      # new step -> fresh
        finally:
            gp._STOCK["analyze"] = saved
        self.assertEqual([s[0] for s in seen], [False, True, False])

    # 7 -------------------------------------------------------------------------
    def _fake_session(self, arcengine, *, levels_completed=0, actions=5, available=(0, 1, 2), state=None,
                      last_engine_action=None, run_state="playing"):
        cs = types.SimpleNamespace(levels_completed=levels_completed, available_actions=list(available),
                                   raw=types.SimpleNamespace(state=state if state is not None else arcengine.GameState.NOT_FINISHED))
        game = types.SimpleNamespace(current_state=cs, game_run=types.SimpleNamespace(state=run_state, game_id="tu93-test"))
        sess = types.SimpleNamespace(game=game, action_count=actions, last_engine_action=last_engine_action)
        sess.step_env = types.MethodType(lambda self_, args: {}, sess)
        return sess

    def test_reset_gate(self):
        import arcengine  # noqa: PLC0415
        os.environ["PACK_RESET_MIN_TURNS"] = "3"
        agent = self._agent()
        st = gp._pstate(agent)
        sess = self._fake_session(arcengine, actions=5)
        gp._track_level(st, agent, sess)          # turn 1
        self.assertFalse(gp._reset_eligible(st, sess, arcengine))
        gp._track_level(st, agent, sess)          # 2
        gp._track_level(st, agent, sess)          # 3 turns, but 0 actions since level start -> not yet
        self.assertFalse(gp._reset_eligible(st, sess, arcengine))
        sess.action_count = 7                     # >= 1 action on the level -> eligible by turns
        self.assertTrue(gp._reset_eligible(st, sess, arcengine))
        # zero actions since the level started -> not eligible (the live guard would swallow it)
        sess0 = self._fake_session(arcengine, levels_completed=1, actions=5)
        st2 = gp.PackState()
        for _ in range(4):
            gp._track_level(st2, agent, sess0)
        self.assertFalse(gp._reset_eligible(st2, sess0, arcengine))
        sess0.action_count = 6
        self.assertTrue(gp._reset_eligible(st2, sess0, arcengine))
        # a death makes it eligible at once (after >= 1 action on the new life)
        agent._last_step_summary = {"game_over": True}
        st3 = gp.PackState()
        sess3 = self._fake_session(arcengine, actions=9)
        gp._track_level(st3, agent, sess3)
        self.assertEqual(st3.deaths_on_level, 1)
        self.assertFalse(gp._reset_eligible(st3, sess3, arcengine))   # 0 actions since the auto-reset
        sess3.action_count = 10
        self.assertTrue(gp._reset_eligible(st3, sess3, arcengine))
        agent._last_step_summary = None
        # engine says GAME_OVER / RESET unavailable / last action RESET -> never
        self.assertFalse(gp._reset_eligible(st, self._fake_session(arcengine, actions=9, state=arcengine.GameState.GAME_OVER), arcengine))
        self.assertFalse(gp._reset_eligible(st, self._fake_session(arcengine, actions=9, available=(1, 2)), arcengine))
        self.assertFalse(gp._reset_eligible(st, self._fake_session(arcengine, actions=9, last_engine_action="RESET"), arcengine))

    def test_analyze_offers_reset_and_prompt_carries_note(self):
        import arcengine  # noqa: PLC0415
        os.environ["PACK_RESET_MIN_TURNS"] = "2"
        agent = self._agent()
        sess = self._fake_session(arcengine, actions=5)
        seen = []

        def fake_stock(self_, state_path, action_num, valid_actions=None, step_env=None, **kw):
            seen.append(list(valid_actions or []))
            frame = self.runtime_mod.Frame(grid=_GRID, step=5, level=1)
            seen.append(self_._build_user_prompt(action_num, valid_actions=valid_actions, current_frame=frame, history_entries=[]))
            return self.agent_mod.AnalyzerTurnResult(step_executed=True)

        saved = gp._STOCK["analyze"]
        gp._STOCK["analyze"] = fake_stock
        try:
            with tempfile.TemporaryDirectory() as tmp:
                sp = Path(tmp) / "s.json"
                agent.analyze(sp, 5, valid_actions=["ACTION1"], step_env=sess.step_env, analysis_step=1, transcript_path=Path(tmp) / "t.txt")
                sess.action_count = 8                  # the first turn acted
                agent.analyze(sp, 8, valid_actions=["ACTION1"], step_env=sess.step_env, analysis_step=2, transcript_path=Path(tmp) / "t.txt")
                marker = (Path(tmp) / "t.txt").read_text()
        finally:
            gp._STOCK["analyze"] = saved
        self.assertEqual(seen[0], ["ACTION1"])
        self.assertNotIn("RESET is available", seen[1])
        self.assertEqual(seen[2], ["ACTION1", "RESET"])
        self.assertIn("RESET is available on this turn", seen[3])
        self.assertIn("Valid actions right now: UP, RESET.", seen[3])
        self.assertIn("[PACK-RESET] offered", marker)
        os.environ["PACK_RESET"] = "0"
        seen.clear()
        gp._STOCK["analyze"] = fake_stock
        try:
            with tempfile.TemporaryDirectory() as tmp:
                agent.analyze(Path(tmp) / "s.json", 5, valid_actions=["ACTION1"], step_env=sess.step_env, analysis_step=3)
        finally:
            gp._STOCK["analyze"] = saved
        self.assertEqual(seen[0], ["ACTION1"])

    def test_reset_cap_per_level(self):
        import arcengine  # noqa: PLC0415
        os.environ["PACK_RESET_MIN_TURNS"] = "1"
        os.environ["PACK_RESET_MAX_PER_LEVEL"] = "2"
        agent = self._agent()
        st = gp._pstate(agent)
        sess = self._fake_session(arcengine, actions=5)
        gp._track_level(st, agent, sess)
        sess.action_count = 6
        self.assertTrue(gp._reset_eligible(st, sess, arcengine))
        agent._compact_action_result({"executed": True, "action_display": "RESET", "action_num": 7, "level": 1})
        agent._compact_action_result({"executed": True, "action_display": "RESET", "action_num": 9, "level": 1})
        self.assertEqual(st.resets_on_level, 2)
        sess.action_count = 10
        self.assertFalse(gp._reset_eligible(st, sess, arcengine))     # cap reached -> no longer offered
        # the session-side refusal: a RESET past the cap never reaches the engine
        from inference.framework import solver as solver_mod  # noqa: PLC0415
        fake = types.SimpleNamespace(analyzer=agent, _error_payload=lambda msg: {"executed": False, "error": msg})
        out = solver_mod._HarnessGameSession.step_env(fake, {"actions": [{"action": "RESET"}]})
        self.assertFalse(out["executed"]) ; self.assertIn("RESET refused", out["error"])
        # a new level clears the count
        sess2 = self._fake_session(arcengine, levels_completed=1, actions=12)
        gp._track_level(st, agent, sess2)
        self.assertEqual(st.resets_on_level, 0)

    def test_compact_action_result_counts_reset(self):
        agent = self._agent()
        before = gp._STATE["resets_taken"]
        agent._compact_action_result({"executed": True, "action_display": "RESET", "action_num": 12, "level": 2})
        agent._compact_action_result({"executed": True, "action_display": "UP", "action_num": 13, "level": 2})
        self.assertEqual(gp._STATE["resets_taken"], before + 1)

    # 8 -------------------------------------------------------------------------
    def test_calibration_records_ratio_and_applies_only_when_flagged(self):
        agent = self._agent()
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u" * 3000}]
        est = agent._estimate_request_input_tokens(msgs, tools=None)
        saved = gp._STOCK["_chat_completion"]
        gp._STOCK["_chat_completion"] = lambda self_, m, **kw: self.agent_mod._ChatCompletionResult(message={}, finish_reason="stop", usage={"prompt_tokens": int(est * 0.8)})
        try:
            agent._chat_completion(msgs, tools=None)
        finally:
            gp._STOCK["_chat_completion"] = saved
        self.assertAlmostEqual(gp._pstate(agent).calib_ratio, 0.8, places=2)
        self.assertEqual(agent._estimate_request_input_tokens(msgs, tools=None), est)       # not applied by default
        os.environ["PACK_CALIBRATE"] = "1"
        self.assertEqual(agent._estimate_request_input_tokens(msgs, tools=None), int(est * 0.8 * gp.CALIB_SAFETY))

    def test_status_shape(self):
        s = gp.status()
        for k in ("installed", "persist_execs", "reentries", "images_stripped", "dedupe_chars_saved", "reset_offered_turns", "flags"):
            self.assertIn(k, s)
        self.assertTrue(s["installed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
