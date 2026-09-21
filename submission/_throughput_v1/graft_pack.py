"""Mechanical harness pack (PACK, 2026-09-20).

Built from the hand code read `docs/research-2026-09-20/CODE-READ-2026-09-20-harness-redesign.md`
(the flown keith bundle is byte-identical to june_stock in every inference/ file). Every seam here is
MECHANICAL -- nothing tells the model what to think; each one removes a way the loop wastes what the
model already produced. Measured on the 09-09 rig run (890 turns, 1,434 requests):

  * 908 of 1,448 `def`s re-define a name already defined in the same game, because every `python`
    call is a fresh subprocess that is handed the entire game history over a pipe.
  * 525 of 890 user prompts carry NO world model; the stock blanks it on game_over as well as on
    level change, although a death restarts the SAME level.
  * 167 of 875 turns (19 %) are cut by the 60 s yield and re-entered with a full prompt + image.
  * ~2,650 of the ~2,800 chars of every user prompt are the same instructions, re-sent ~8x per
    request; every historical user turn also carries a PNG.
  * RESET is filtered out of the model's actions (solver._engine_action_names) although humans
    reset 1-17 times per game on the wall games and the auto-reset already proves a mid-level
    RESET is a level reset live (arcagi3-reset-lever-refuted-competition-guard: the competition
    guard swallows a RESET only when ZERO actions were taken on the level).

Seams (all on the stock ToolAgent / _HarnessGameSession; the bundle bytes are untouched):
  P1 PERSIST   run_sandboxed_python rebound to a per-game persistent interpreter (same bootstrap
               classes, a loop instead of a single run; state sent as DELTAS after the first call;
               respawn on timeout with a note). Prompt/tool text told that definitions persist.
  P2 KEEP      _update_summarized_knowledge_from_step_summary: no blank on game_over (level
               transition and run_complete still blank, as stock).
  P3 REENTRY   analyze re-entered after a turn_time_budget yield gets a 2-line continuation
               prompt and no image instead of the full prompt + image.
  P4 IMAGE     _persistent_history_messages: image parts stripped from persisted user turns, so
               only the newest user message carries a PNG.
  P5 DEDUPE    the static instruction lines of _build_user_prompt move into the system prompt
               once; the per-turn user prompt keeps only the state, the world model and the
               turn-specific lines.
  P6 RESET     'RESET' offered in valid_actions (with a 3-line note) once the level has seen a
               death or >= PACK_RESET_MIN_TURNS analyzer turns, and >= 1 action was taken on the
               level since the last reset (the live guard swallows a zero-action RESET).
  P7 CALIB     telemetry only by default: the estimator's chars/3 vs the server's prompt_tokens
               ratio (EMA) is recorded; PACK_CALIBRATE=1 applies it to the trimmer.

Flags (read at call time; PACK_ENABLE=0 turns every seam into a pass-through):
  PACK_ENABLE=1 PACK_PERSIST=1 PACK_KEEP_NOTES=1 PACK_REENTRY=1 PACK_IMAGE_NEWEST=1 PACK_DEDUPE=1
  PACK_RESET=1 PACK_RESET_MIN_TURNS=8 PACK_RESET_MAX_PER_LEVEL=3 PACK_CALIBRATE=0

Conventions: module-level _STATE/_STOCK, install() rebinds methods only, fail-open try/except
around graft logic (the stock call itself is never wrapped in try/except), no threads of its own
beyond the sandbox reader, no file writes outside the transcript. install() -> "pack: OK" / "pack: SKIP (...)".
"""
from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable

_STATE: dict[str, Any] = {
    "installed": False,
    "persist_execs": 0,
    "persist_spawns": 0,
    "persist_timeouts": 0,
    "persist_code_errors": 0,
    "persist_infra_errors": 0,
    "persist_delta_bytes": 0,
    "persist_full_bytes": 0,
    "notes_kept_on_game_over": 0,
    "reentries": 0,
    "images_stripped": 0,
    "dedupe_chars_saved": 0,
    "reset_offered_turns": 0,
    "resets_taken": 0,
    "resets_refused": 0,
    "calib_samples": 0,
    "calib_ratio_last": None,
    "skips": {},
}
_STOCK: dict[str, Any] = {}
_LOCK = threading.Lock()
_OFF = {"0", "false", "no", "off"}
_TLS = threading.local()

TRANSCRIPT_LABEL = "HARNESS PACK"
DEFAULT_RESET_MIN_TURNS = 8
DEFAULT_RESET_MAX_PER_LEVEL = 3
CALIB_EMA = 0.3
CALIB_FLOOR = 0.6
CALIB_CEIL = 1.5
CALIB_SAFETY = 1.05


# ----------------------------------------------------------------- flags ---
def _env(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def _on(name: str, default: str = "1") -> bool:
    return _env(name, default).lower() not in _OFF


def enabled() -> bool:
    return _on("PACK_ENABLE")


def persist_on() -> bool:
    return enabled() and _on("PACK_PERSIST")


def keep_notes_on() -> bool:
    return enabled() and _on("PACK_KEEP_NOTES")


def reentry_on() -> bool:
    return enabled() and _on("PACK_REENTRY")


def image_newest_on() -> bool:
    return enabled() and _on("PACK_IMAGE_NEWEST")


def dedupe_on() -> bool:
    return enabled() and _on("PACK_DEDUPE")


def reset_on() -> bool:
    return enabled() and _on("PACK_RESET")


def reset_min_turns() -> int:
    try:
        return max(1, int(_env("PACK_RESET_MIN_TURNS", str(DEFAULT_RESET_MIN_TURNS))))
    except ValueError:
        return DEFAULT_RESET_MIN_TURNS


def reset_max_per_level() -> int:
    try:
        return max(0, int(_env("PACK_RESET_MAX_PER_LEVEL", str(DEFAULT_RESET_MAX_PER_LEVEL))))
    except ValueError:
        return DEFAULT_RESET_MAX_PER_LEVEL


def calibrate_on() -> bool:
    return enabled() and _on("PACK_CALIBRATE", "0")


def status() -> dict[str, Any]:
    with _LOCK:
        out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in _STATE.items()}
    out["enabled"] = enabled()
    out["flags"] = {"persist": persist_on(), "keep_notes": keep_notes_on(), "reentry": reentry_on(),
                    "image_newest": image_newest_on(), "dedupe": dedupe_on(), "reset": reset_on(),
                    "reset_min_turns": reset_min_turns(), "reset_max_per_level": reset_max_per_level(), "calibrate": calibrate_on()}
    return out


def _bump(key: str, n: int = 1) -> None:
    with _LOCK:
        _STATE[key] = int(_STATE.get(key) or 0) + n


def _skip(reason: str) -> None:
    with _LOCK:
        _STATE["skips"][reason] = _STATE["skips"].get(reason, 0) + 1


# ------------------------------------------------------ P1: persistent sandbox ---
_PERSISTENT_MAIN = r'''
def _set_limits_persistent():
    if resource is None:
        return
    for limit, value in (
        (getattr(resource, "RLIMIT_FSIZE", None), 1_000_000),
        (getattr(resource, "RLIMIT_NOFILE", None), 32),
    ):
        if limit is None:
            continue
        try:
            resource.setrlimit(limit, (value, value))
        except (OSError, ValueError):
            pass


def main():
    initial = _recv()
    global COLOR_CHARS
    COLOR_CHARS = str(initial.get("color_chars") or "")
    sandbox_cwd = str(initial.get("sandbox_cwd", "")).strip()
    if sandbox_cwd:
        os.chdir(sandbox_cwd)
    _set_limits_persistent()

    runtime_globals = {
        "__builtins__": {name: getattr(builtins, name) for name in SAFE_BUILTINS},
        "result": None,
    }
    runtime_globals["__builtins__"]["__import__"] = _safe_import
    known = []          # HistoryEntryView list, extended by deltas

    def _apply_state(payload):
        if not isinstance(payload, dict):
            return
        if "history" in payload:
            known[:] = _history_from_payload(payload.get("history"))
        elif "history_append" in payload:
            known.extend(_history_from_payload(payload.get("history_append")))
        cf_payload = payload.get("current_frame")
        current_frame = None
        if known and isinstance(cf_payload, dict) and known[-1].frame is not None \
                and int(cf_payload.get("step", -1)) == known[-1].frame.step \
                and str(cf_payload.get("ascii", "")) == known[-1].frame.ascii:
            current_frame = known[-1].frame        # same object -> segmentation cache survives
        else:
            current_frame = _frame_from_payload(cf_payload)
        last_action_result = payload.get("last_action_result")
        action_result = dict(last_action_result) if isinstance(last_action_result, dict) else {}
        transitions = _transitions_from_history(known, action_result)
        last_transition = transitions[-1] if transitions else None
        runtime_globals["current_frame"] = current_frame
        runtime_globals["latest_frame"] = current_frame
        runtime_globals["history"] = list(known)
        runtime_globals["transitions"] = transitions
        runtime_globals["last_transition"] = last_transition
        runtime_globals["previous_frame"] = last_transition.before_frame if last_transition is not None else None
        runtime_globals["last_action_frame"] = last_transition.after_frame if last_transition is not None else None
        runtime_globals["last_action"] = last_transition.action if last_transition is not None else None
        if "valid_actions" in payload:
            runtime_globals["valid_actions"] = [str(item) for item in payload.get("valid_actions", [])]
        runtime_globals["last_action_result"] = action_result

    def _bind_action(lst):
        def _action(actions):
            normalized_actions = _normalize_actions(actions)
            _send({"type": "action", "actions": normalized_actions})
            reply = _recv()
            if reply.get("type") == "action_error":
                raise RuntimeError(str(reply.get("error", "action failed")))
            if reply.get("type") != "action_result":
                raise RuntimeError("Invalid action response from sandbox host.")
            action_result = reply.get("action_result") or {}
            lst.append(action_result)
            _apply_state(reply.get("state") or {})
            return action_result
        return _action

    while True:
        try:
            msg = _recv()
        except EOFError:
            return
        if not isinstance(msg, dict) or msg.get("type") != "exec":
            _send({"type": "error", "error": "Sandbox received an unknown message type.", "stdout": "",
                   "action_results": []})
            continue
        _apply_state(msg.get("state") or {})
        runtime_globals["result"] = None
        call_action_results = []
        runtime_globals["action"] = _bind_action(call_action_results)
        stdout = io.StringIO()
        try:
            compiled = compile(str(msg.get("code", "")), "<python_tool>", "exec")
            with contextlib.redirect_stdout(stdout):
                exec(compiled, runtime_globals, runtime_globals)
            _send({"type": "final", "stdout": stdout.getvalue(),
                   "result": _json_safe(runtime_globals.get("result")),
                   "action_results": _json_safe(call_action_results)})
        except Exception as exc:
            _send({"type": "error", "error": _sanitize_exception(exc), "stdout": stdout.getvalue(),
                   "action_results": _json_safe(call_action_results)})


if __name__ == "__main__":
    main()
'''


def build_persistent_bootstrap(stock_bootstrap: str) -> str:
    """The stock bootstrap's classes/helpers + a persistent main loop."""
    marker = "\ndef main():"
    if stock_bootstrap.count(marker) != 1:
        raise RuntimeError("stock sandbox bootstrap layout changed (expected exactly one main())")
    head = stock_bootstrap.split(marker, 1)[0]
    return head + "\n" + _PERSISTENT_MAIN


class PersistentSandbox:
    """One interpreter per game. run() has the stock run_sandboxed_python contract."""

    def __init__(self, bootstrap: str, color_chars: str) -> None:
        self._bootstrap = bootstrap
        self._color_chars = color_chars
        self._proc: subprocess.Popen[str] | None = None
        self._queue: queue.Queue[str | None] | None = None
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._known_len = 0
        self._need_full = True
        self._lock = threading.Lock()
        self.spawns = 0
        self.timeouts = 0

    # -- process lifecycle ---------------------------------------------------
    def _env(self) -> dict[str, str]:
        return {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
                "HOME": "/tmp", "TMPDIR": "/tmp", "PATH": os.environ.get("PATH", "")}

    def _spawn(self) -> None:
        self.close()
        self._tmp = tempfile.TemporaryDirectory(prefix="rgb_python_pack_")
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", self._bootstrap],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", cwd=self._tmp.name, env=self._env(), start_new_session=True,
        )
        q: queue.Queue[str | None] = queue.Queue()
        proc = self._proc

        def _reader() -> None:
            try:
                for raw in proc.stdout:  # type: ignore[union-attr]
                    q.put(raw)
            finally:
                q.put(None)

        threading.Thread(target=_reader, daemon=True).start()
        self._queue = q
        self._send({"color_chars": self._color_chars, "sandbox_cwd": self._tmp.name})
        self._known_len = 0
        self._need_full = True
        self.spawns += 1
        _bump("persist_spawns")

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=1.0)
            except (subprocess.TimeoutExpired, OSError):
                pass
            for h in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if h is not None:
                        h.close()
                except OSError:
                    pass
        if self._tmp is not None:
            try:
                self._tmp.cleanup()
            except Exception:  # noqa: BLE001
                pass
            self._tmp = None
        self._queue = None

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    # -- state deltas ------------------------------------------------------------
    def _delta(self, state: dict[str, Any]) -> dict[str, Any]:
        hist = state.get("history") or []
        out = {k: v for k, v in state.items() if k != "history"}
        if self._need_full or len(hist) < self._known_len:
            out["history"] = hist
            self._need_full = False
            _bump("persist_full_bytes", len(json.dumps(out)))
        else:
            out["history_append"] = hist[self._known_len:]
            _bump("persist_delta_bytes", len(json.dumps(out)))
        self._known_len = len(hist)
        return out

    # -- run one snippet ------------------------------------------------------------
    def run(self, *, code: str, timeout_seconds: int, initial_state: dict[str, Any],
            action_handler: Callable[[list[dict[str, Any]]], dict[str, Any]]) -> dict[str, Any]:
        with self._lock:
            return self._run_locked(code=code, timeout_seconds=timeout_seconds,
                                    initial_state=initial_state, action_handler=action_handler)

    def _run_locked(self, *, code, timeout_seconds, initial_state, action_handler) -> dict[str, Any]:
        restarted = False
        if not self.alive():
            restarted = self.spawns > 0
            try:
                self._spawn()
            except OSError:
                return {"error": "Sandbox process could not start.", "stdout": "", "action_results": []}
        assert self._queue is not None
        host_action_results: list[dict[str, Any]] = []
        note = (" (the interpreter was restarted; definitions from earlier calls were lost)"
                if restarted else "")
        try:
            self._send({"type": "exec", "code": code, "state": self._delta(initial_state),
                        "timeout_seconds": int(timeout_seconds)})
        except (OSError, ValueError):
            self.close()
            return {"error": "Sandbox process exited unexpectedly.", "stdout": "", "action_results": []}
        deadline = time.monotonic() + max(1, int(timeout_seconds))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                self.timeouts += 1
                _bump("persist_timeouts")
                return {"error": f"Tool timed out after {timeout_seconds}s; the persistent interpreter was "
                                 "restarted, so definitions from earlier calls are gone and must be re-defined.",
                        "stdout": "", "action_results": list(host_action_results)}
            try:
                line = self._queue.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                self.close()
                return {"error": "Sandbox process exited unexpectedly.", "stdout": "",
                        "action_results": list(host_action_results)}
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self.close()
                return {"error": "Sandbox process returned an invalid response.", "stdout": "",
                        "action_results": list(host_action_results)}
            msg_type = str(message.get("type", "")).strip()
            if msg_type == "action":
                try:
                    payload = action_handler(list(message.get("actions") or []))
                except Exception:  # noqa: BLE001
                    try:
                        self._send({"type": "action_error", "error": "action failed in sandbox host."})
                    except (OSError, ValueError):
                        self.close()
                        return {"error": "Sandbox process exited unexpectedly.", "stdout": "",
                                "action_results": list(host_action_results)}
                    continue
                raw = payload.get("action_result") or {}
                if isinstance(raw, dict):
                    host_action_results.append(dict(raw))
                try:
                    self._send({"type": "action_result", "action_result": raw,
                                "state": self._delta(payload.get("state") or {})})
                except (OSError, ValueError):
                    self.close()
                    return {"error": "Sandbox process exited unexpectedly.", "stdout": "",
                            "action_results": list(host_action_results)}
                continue
            if msg_type in {"final", "error"}:
                out = {"stdout": str(message.get("stdout", "") or ""), "result": message.get("result"),
                       "error": str(message.get("error", "") or ""),
                       "action_results": list(message.get("action_results") or host_action_results)}
                if note and not out["error"]:
                    out["stdout"] = (out["stdout"] + ("\n" if out["stdout"] else "")
                                     + "[sandbox note]" + note.strip())
                elif note:
                    out["error"] = out["error"] + note
                return out
            self.close()
            return {"error": "Sandbox process returned an unknown message type.", "stdout": "",
                    "action_results": list(host_action_results)}


def _sandbox_for(agent: Any, sandbox_mod: Any) -> PersistentSandbox:
    sb = getattr(agent, "_pack_sandbox", None)
    if sb is None:
        sb = PersistentSandbox(build_persistent_bootstrap(sandbox_mod._SANDBOX_BOOTSTRAP),
                               sandbox_mod.ARC_COLOR_CHARS)
        agent._pack_sandbox = sb
        weakref.finalize(agent, sb.close)
    return sb


# ------------------------------------------------------------ P5 texts ---
# Exact static lines of the stock _build_user_prompt (june_stock tool_agent.py:1244-1278).
STATIC_USER_LINES = (
    "Only tool: `python`. It receives `current_frame`, `previous_frame`, `history`, `transitions`, `last_transition`, `valid_actions`, `last_action_result`, and `action(actions)`.",
    "Only letter-coded board views and lightweight metadata are exposed; raw numeric color IDs are not available.",
    "Keep tool output compact: use `current_frame.segmentation` as the primary view, and `current_frame.ascii` only for a small specific region; never print full boards.",
    "For the most recent change, compare `previous_frame` to `current_frame`, or `last_transition.before_frame` to `last_transition.after_frame`; `history[-1].frame` is the current frame, not the previous one.",
    "Use Python to inspect the evidence, refine that world model from the newest history, and search or score candidate actions or short sequences against the current goal as you currently understand it.",
    "Maintain a compact working world model of what the current level seems to contain, what actions appear to do, what the goal seems to be, what is still uncertain, and what plan currently looks best.",
    "You may call `action(actions)` more than once in one Python snippet if your search or control loop needs it, but stop immediately if a result reports `game_over`, `run_complete`, `level_completed`, or `done`.",
    "When ready, call `action(actions)` from inside the `python` tool with the best valid action or ordered batch selected by your code. If your code has found a reliable short sequence, prefer batching it in one call.",
    "You may call `action(actions)` more than once in one Python snippet if your search or control loop needs it.",
)
# v2 (2026-09-21): the two world-model CUE lines stay in the per-turn prompt on purpose — v1 moved them into the
# system prompt and the labelled world-model block the harness harvests dropped from 41 % to 22 % of turns.

STATIC_HEADER = "\n\nStanding per-turn instructions (they apply to every turn; the per-turn message carries only the state and your carried world model):\n"

PERSIST_SYSTEM_OLD = (
    "- Every `python` tool call starts fresh. Re-import modules or re-define any custom utility logic you need.\n",
    "- The `python` tool code is not saved between calls, so rewrite any custom utility logic you still need.\n",
)
PERSIST_SYSTEM_NEW = (
    "- The Python interpreter PERSISTS for the whole game: variables, functions and imports you define stay available in every later call (it restarts only if a call times out). Build reusable helpers once (parsers, object trackers, planners) and keep your working model of the level as Python objects you update incrementally.\n",
    "- Definitions persist between `python` calls within this game; do not rewrite helpers you already defined.\n",
)
PERSIST_TOOL_DESCRIPTION_OLD = "Run one ephemeral Python snippet against preloaded ASCII game state."
PERSIST_TOOL_DESCRIPTION_NEW = ("Run a Python snippet against the live game state in an interpreter that PERSISTS for "
                                "the whole game (your variables, functions and imports remain available in later calls).")
PERSIST_PARAM_OLD = "Python code to run. The snippet is ephemeral and is not saved across tool calls."
PERSIST_PARAM_NEW = "Python code to run. Definitions persist across tool calls for the rest of this game."

REENTRY_PROMPT = (
    "Continuing analysis step {step} after the turn time budget expired mid-investigation. Nothing has "
    "changed in the environment since your previous message (step {env_step}, level {level}; valid actions: "
    "{valid}). Your reasoning and tool results so far are above; pick up where you left off and act on the "
    "plan when it is ready (call `action(actions)` from the `python` tool)."
)

RESET_NOTE = (
    "RESET is available on this turn: it restarts THIS level from its initial board (earlier levels stay "
    "cleared; the actions already spent on this level keep counting against its score, and RESET itself "
    "costs 1). Use it only when this life cannot complete the level -- the step budget is nearly spent or "
    "the state is unrecoverable -- and only once you have banked a complete plan to execute as ONE "
    "`action([...])` batch right after the restart."
)


# -------------------------------------------------------- per-agent state ---
class PackState:
    def __init__(self) -> None:
        self.last_analysis_step: int | None = None
        self.last_action_num: int | None = None
        self.last_yielded = False
        self.reentry = False
        self.level_idx: int | None = None
        self.turns_on_level = 0
        self.deaths_on_level = 0
        self.actions_at_level_start = 0
        self.actions_at_last_reset = 0
        self.reset_offered = False
        self.resets_on_level = 0
        self.calib_ratio: float | None = None


def _pstate(agent: Any) -> PackState:
    st = getattr(agent, "_pack", None)
    if st is None:
        st = PackState()
        agent._pack = st
    return st


def _session_of(step_env: Any) -> Any:
    return getattr(step_env, "__self__", None)


def _transcript_path(state_path: Any, kwargs: dict[str, Any]) -> Path | None:
    p = kwargs.get("transcript_path")
    if p is not None:
        return Path(p)
    try:
        sp = Path(state_path)
        return sp.parent / f"{sp.stem}_analyzer.txt"
    except Exception:  # noqa: BLE001
        return None


def _marker(agent_mod: Any, path: Path | None, line: str) -> None:
    if path is None:
        return
    try:
        agent_mod._append_transcript_section(path, TRANSCRIPT_LABEL, line)
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------- P6 gate ---
def _reset_eligible(st: PackState, sess: Any, arcengine: Any) -> bool:
    """RESET may be offered when: RESET is an engine-available action, the game is playing and not
    GAME_OVER/WIN, the last engine action was not already a RESET, at least one action was taken on
    this level since the last reset (the live guard swallows a zero-action RESET), and the level
    has seen a death or >= min turns."""
    try:
        game = sess.game
        run = game.game_run
        if run is None or getattr(run, "state", "") != "playing":
            return False
        raw_state = game.current_state.raw.state
        if raw_state in (arcengine.GameState.GAME_OVER, arcengine.GameState.WIN):
            return False
        if 0 not in [int(a) for a in game.current_state.available_actions]:      # RESET id
            return False
        if getattr(sess, "last_engine_action", None) == "RESET":
            return False
        actions_now = int(getattr(sess, "action_count", 0) or 0)
        if actions_now - st.actions_at_last_reset < 1:
            return False
        if st.resets_on_level >= reset_max_per_level():
            return False
        return st.deaths_on_level >= 1 or st.turns_on_level >= reset_min_turns()
    except Exception:  # noqa: BLE001
        return False


def _track_level(st: PackState, agent: Any, sess: Any) -> None:
    """Per-level counters from the live session (called at the top of every analyze())."""
    try:
        idx = int(sess.game.current_state.levels_completed)
        actions_now = int(getattr(sess, "action_count", 0) or 0)
        if st.level_idx != idx:
            st.level_idx = idx
            st.turns_on_level = 0
            st.deaths_on_level = 0
            st.actions_at_level_start = actions_now
            st.actions_at_last_reset = actions_now
            st.resets_on_level = 0
        st.turns_on_level += 1
        summary = getattr(agent, "_last_step_summary", None) or {}
        if summary.get("game_over") and not getattr(st, "_counted_summary", None) is summary:
            st.deaths_on_level += 1
            st._counted_summary = summary
            st.actions_at_last_reset = actions_now    # the auto-reset lands before this turn
        if getattr(sess, "last_engine_action", None) == "RESET":
            st.actions_at_last_reset = actions_now
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------- install ---
_SEAMS = ("__init__", "analyze", "_build_user_prompt", "_build_user_message", "_tools",
          "_persistent_history_messages", "_update_summarized_knowledge_from_step_summary",
          "_chat_completion", "_estimate_request_input_tokens", "_run_python_tool",
          "_compact_action_result")


def install() -> str:
    if _STATE["installed"]:
        return "pack: SKIP (already applied)"
    try:
        from inference.agent import tool_agent as agent_mod
        from inference.agent import python_tool_sandbox as sandbox_mod
    except Exception as exc:  # noqa: BLE001
        return f"pack: SKIP (import failed: {exc!r})"
    cls = getattr(agent_mod, "ToolAgent", None)
    if cls is None:
        return "pack: SKIP (missing ToolAgent)"
    for name in _SEAMS:
        if getattr(cls, name, None) is None:
            return f"pack: SKIP (ToolAgent.{name} missing)"
    if getattr(agent_mod, "run_sandboxed_python", None) is None:
        return "pack: SKIP (run_sandboxed_python not bound in tool_agent)"
    if getattr(agent_mod, "_append_transcript_section", None) is None:
        return "pack: SKIP (_append_transcript_section missing)"
    if getattr(sandbox_mod, "_SANDBOX_BOOTSTRAP", None) is None:
        return "pack: SKIP (sandbox bootstrap missing)"
    try:
        build_persistent_bootstrap(sandbox_mod._SANDBOX_BOOTSTRAP)
    except RuntimeError as exc:
        return f"pack: SKIP ({exc})"
    for old in PERSIST_SYSTEM_OLD:
        if old not in agent_mod._build_system_prompt(tool_output_tokens=1024):
            return "pack: SKIP (system prompt text changed; persist wording would not apply)"
    try:
        from inference.framework import solver as solver_mod
        sess_cls = getattr(solver_mod, "_HarnessGameSession", None)
    except Exception:  # noqa: BLE001
        sess_cls = None

    for name in _SEAMS:
        _STOCK[name] = getattr(cls, name)
    _STOCK["run_sandboxed_python"] = agent_mod.run_sandboxed_python

    # -- P1 + P5: system prompt text ------------------------------------------------
    def __init__(self, *args, **kwargs):
        _STOCK["__init__"](self, *args, **kwargs)
        try:
            prompt = str(getattr(self, "_system_prompt", "") or "")
            if persist_on():
                for old, new in zip(PERSIST_SYSTEM_OLD, PERSIST_SYSTEM_NEW):
                    prompt = prompt.replace(old, new)
            if dedupe_on():
                prompt = prompt + STATIC_HEADER + "\n".join(STATIC_USER_LINES)
            self._system_prompt = prompt
        except Exception:  # noqa: BLE001
            pass

    # -- P1: tool description + persistent runner --------------------------------------
    def _tools(self, state_path):
        tools = _STOCK["_tools"](self, state_path)
        if not persist_on():
            return tools
        try:
            for tool in tools:
                fn = tool.get("function", {})
                if fn.get("name") != "python":
                    continue
                fn["description"] = str(fn.get("description", "")).replace(
                    PERSIST_TOOL_DESCRIPTION_OLD, PERSIST_TOOL_DESCRIPTION_NEW)
                code = fn.get("parameters", {}).get("properties", {}).get("code", {})
                if isinstance(code, dict):
                    code["description"] = str(code.get("description", "")).replace(PERSIST_PARAM_OLD, PERSIST_PARAM_NEW)
        except Exception:  # noqa: BLE001
            pass
        return tools

    def _run_python_tool(self, state_path, arguments):
        _TLS.agent = self
        try:
            return _STOCK["_run_python_tool"](self, state_path, arguments)
        finally:
            _TLS.agent = None

    def run_sandboxed_python(*args, **kwargs):
        agent = getattr(_TLS, "agent", None)
        if not persist_on() or agent is None or args:
            return _STOCK["run_sandboxed_python"](*args, **kwargs)
        try:
            sb = _sandbox_for(agent, sandbox_mod)
        except Exception as exc:  # noqa: BLE001
            _skip(f"sandbox_for:{type(exc).__name__}")
            return _STOCK["run_sandboxed_python"](*args, **kwargs)
        _bump("persist_execs")
        result = sb.run(code=kwargs["code"], timeout_seconds=kwargs["timeout_seconds"],
                        initial_state=kwargs["initial_state"], action_handler=kwargs["action_handler"])
        err = str(result.get("error") or "")
        if err:
            _bump("persist_code_errors" if err.startswith("Traceback") else "persist_infra_errors")
        return result

    # -- P2: keep notes on game_over -------------------------------------------------------
    def _update_summarized_knowledge_from_step_summary(self):
        if keep_notes_on():
            try:
                summary = self._last_step_summary or {}
                if summary.get("game_over") and not summary.get("level_transition") and not summary.get("run_complete"):
                    _bump("notes_kept_on_game_over")
                    return None
            except Exception:  # noqa: BLE001
                pass
        return _STOCK["_update_summarized_knowledge_from_step_summary"](self)

    # -- P3 + P5 + P6: user prompt -------------------------------------------------------------
    def _build_user_prompt(self, action_num, *args, **kwargs):
        st = _pstate(self)
        if reentry_on() and st.reentry:
            try:
                cf = kwargs.get("current_frame")
                valid = agent_mod._format_valid_action_line(kwargs.get("valid_actions"))
                return REENTRY_PROMPT.format(step=st.last_analysis_step, env_step=(cf.step if cf is not None else action_num),
                                             level=(cf.level if cf is not None else "?"), valid=valid)
            except Exception:  # noqa: BLE001
                pass
        text = _STOCK["_build_user_prompt"](self, action_num, *args, **kwargs)
        try:
            if dedupe_on():
                before = len(text)
                static = set(STATIC_USER_LINES)
                text = "\n".join(line for line in text.split("\n") if line not in static)
                _bump("dedupe_chars_saved", before - len(text))
            if reset_on() and st.reset_offered:
                text = text + "\n" + RESET_NOTE
        except Exception:  # noqa: BLE001
            pass
        return text

    def _build_user_message(self, user_prompt, current_frame):
        st = _pstate(self)
        if reentry_on() and st.reentry:
            return {"role": "user", "content": user_prompt}
        return _STOCK["_build_user_message"](self, user_prompt, current_frame)

    # -- P4: images only on the newest turn ---------------------------------------------------
    def _persistent_history_messages(self, messages, *, tools=None):
        history = _STOCK["_persistent_history_messages"](self, messages, tools=tools)
        if not image_newest_on():
            return history
        try:
            out = []
            for m in history:
                if m.get("role") == "user" and isinstance(m.get("content"), list):
                    texts = [str(p.get("text", "")) for p in m["content"] if isinstance(p, dict) and p.get("type") == "text"]
                    had_image = any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
                    text = "\n".join(t for t in texts if t)
                    text = text.replace("\n\nCurrent grid image:", "")
                    m = {**m, "content": text}
                    if had_image:
                        _bump("images_stripped")
                out.append(m)
            return out
        except Exception:  # noqa: BLE001
            return history

    # -- P7: estimator calibration (telemetry; applied only with PACK_CALIBRATE=1) -----------
    def _chat_completion(self, messages, **kwargs):
        est = None
        try:
            est = _STOCK["_estimate_request_input_tokens"](self, messages, tools=kwargs.get("tools"))
        except Exception:  # noqa: BLE001
            est = None
        result = _STOCK["_chat_completion"](self, messages, **kwargs)
        try:
            usage = getattr(result, "usage", None) or {}
            actual = int(usage.get("prompt_tokens") or 0)
            if est and actual > 0:
                ratio = actual / float(est)
                st = _pstate(self)
                st.calib_ratio = ratio if st.calib_ratio is None else (1 - CALIB_EMA) * st.calib_ratio + CALIB_EMA * ratio
                with _LOCK:
                    _STATE["calib_samples"] = int(_STATE["calib_samples"]) + 1
                    _STATE["calib_ratio_last"] = round(st.calib_ratio, 4)
        except Exception:  # noqa: BLE001
            pass
        return result

    def _estimate_request_input_tokens(self, messages, *, tools=None):
        est = _STOCK["_estimate_request_input_tokens"](self, messages, tools=tools)
        if not calibrate_on():
            return est
        try:
            ratio = _pstate(self).calib_ratio
            if ratio is None:
                return est
            ratio = min(CALIB_CEIL, max(CALIB_FLOOR, ratio))
            return int(est * ratio * CALIB_SAFETY)
        except Exception:  # noqa: BLE001
            return est

    # -- P6: reset taken (telemetry) -------------------------------------------------------------
    def _compact_action_result(self, payload):
        compact = _STOCK["_compact_action_result"](self, payload)
        try:
            if reset_on() and compact.get("executed") and str(compact.get("action_display") or "").upper() == "RESET":
                _bump("resets_taken")
                st = _pstate(self)
                st.resets_on_level += 1
                st.actions_at_last_reset = int(payload.get("action_num") or 0)
                _marker(agent_mod, getattr(self, "_pack_transcript", None),
                        f"[PACK-RESET] taken level={compact.get('level')} action={compact.get('action_num')} "
                        f"deaths_on_level={st.deaths_on_level} turns_on_level={st.turns_on_level}")
        except Exception:  # noqa: BLE001
            pass
        return compact

    # -- P3 + P6: analyze ---------------------------------------------------------------------
    def analyze(self, state_path, action_num, valid_actions=None, step_env=None, **kwargs):
        st = _pstate(self)
        st.reentry = False
        st.reset_offered = False
        if enabled():
            try:
                self._pack_transcript = _transcript_path(state_path, kwargs)
                step = kwargs.get("analysis_step")
                sess = _session_of(step_env)
                if reentry_on() and step is not None and st.last_yielded and step == st.last_analysis_step \
                        and int(action_num) == int(st.last_action_num if st.last_action_num is not None else -1) \
                        and self._history_messages:
                    st.reentry = True
                    _bump("reentries")
                    _marker(agent_mod, self._pack_transcript, f"[PACK-REENTRY] analysis_step={step} action={action_num}")
                if sess is not None:
                    _track_level(st, self, sess)
                    if reset_on():
                        import arcengine  # noqa: PLC0415
                        if _reset_eligible(st, sess, arcengine):
                            names = list(valid_actions or [])
                            if "RESET" not in [str(n).upper() for n in names]:
                                names.append("RESET")
                            valid_actions = names
                            st.reset_offered = True
                            _bump("reset_offered_turns")
                            _marker(agent_mod, self._pack_transcript,
                                    f"[PACK-RESET] offered level_idx={st.level_idx} turns_on_level={st.turns_on_level} "
                                    f"deaths_on_level={st.deaths_on_level} action={action_num}")
            except Exception as exc:  # noqa: BLE001
                _skip(f"analyze_pre:{type(exc).__name__}")
        result = _STOCK["analyze"](self, state_path, action_num, valid_actions=valid_actions, step_env=step_env, **kwargs)
        try:
            st.last_analysis_step = kwargs.get("analysis_step")
            st.last_action_num = int(action_num)
            st.last_yielded = bool(result is not None and getattr(result, "yielded_control", False)
                                   and not getattr(result, "step_executed", False))
            st.reentry = False
        except Exception:  # noqa: BLE001
            pass
        return result

    for fn in (__init__, _tools, _run_python_tool, _update_summarized_knowledge_from_step_summary,
               _build_user_prompt, _build_user_message, _persistent_history_messages, _chat_completion,
               _estimate_request_input_tokens, _compact_action_result, analyze):
        fn._pack_stock = _STOCK[fn.__name__]
        setattr(cls, fn.__name__, fn)
    run_sandboxed_python._pack_stock = _STOCK["run_sandboxed_python"]
    agent_mod.run_sandboxed_python = run_sandboxed_python

    # -- RESET cap: refuse a model RESET past PACK_RESET_MAX_PER_LEVEL (fail-open) -----------
    if sess_cls is not None and getattr(sess_cls, "step_env", None) is not None:
        _STOCK["step_env"] = sess_cls.step_env

        def step_env(self, arguments):
            try:
                if reset_on():
                    agent = getattr(self, "analyzer", None)
                    st = _pstate(agent) if agent is not None else None
                    raw = arguments.get("actions") if isinstance(arguments, dict) else None
                    names = []
                    if isinstance(raw, list):
                        names = [str((a or {}).get("action", "")).upper() for a in raw if isinstance(a, dict)]
                    elif isinstance(arguments, dict) and arguments.get("action"):
                        names = [str(arguments.get("action")).upper()]
                    if st is not None and "RESET" in names and st.resets_on_level >= reset_max_per_level():
                        _bump("resets_refused")
                        return self._error_payload(
                            f"RESET refused: this level's RESET budget ({reset_max_per_level()}) is used up; "
                            "continue from the current board.")
            except Exception:  # noqa: BLE001
                pass
            return _STOCK["step_env"](self, arguments)

        step_env._pack_stock = _STOCK["step_env"]
        sess_cls.step_env = step_env

    # -- close the interpreter when the game ends (fail-open) --------------------------------
    if sess_cls is not None and getattr(sess_cls, "play", None) is not None:
        _STOCK["play"] = sess_cls.play

        def play(self):
            try:
                return _STOCK["play"](self)
            finally:
                try:
                    sb = getattr(getattr(self, "analyzer", None), "_pack_sandbox", None)
                    if sb is not None:
                        sb.close()
                except Exception:  # noqa: BLE001
                    pass

        play._pack_stock = _STOCK["play"]
        sess_cls.play = play

    _STATE["installed"] = True
    return "pack: OK"
