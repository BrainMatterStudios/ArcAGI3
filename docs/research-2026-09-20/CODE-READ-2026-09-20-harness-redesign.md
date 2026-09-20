# Code read 2026-09-20 — how the flown harness actually works, and where to redesign

Read by hand (not delegated): `scratchpad/bundles/june_stock/src/ARC3-Inference/inference/agent/
{tool_agent.py, prompts.py, python_tool_sandbox.py, runtime_state.py, vision_context.py,
action_names.py}`, `utils/segmentation.py`, `framework/solver.py`, the flown notebook cells, keith's
`serving_setup.py` env block, and the 08-07 `anim` bundle diff. **Verified first: keith's flown
agent bundle (`keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1`, pulled today) is byte-identical to
`june_stock` in every `inference/` file** — the live harness is the June duck harness; only the
serving changed. Evidence for behaviour: the 25-game rig run `offkaggle/results/20260909-193735-
regime-keith/` (890 turns, 1,434 requests, transcripts read for tu93, tn36, sb26).

## 1. The loop, in one page (line numbers = june_stock tool_agent.py unless noted)

1. **Per game** the solver builds one `ToolAgent` and loops `analyze()` until the clock or WIN
   (`solver.py:_HarnessGameSession.play`, ~L277-325). On `GAME_OVER` it fires an engine RESET itself
   (`_execute_auto_reset`) — level-preserving because the notebook sets `ONLY_RESET_LEVELS=true`.
   **RESET is filtered out of the model's valid actions** (`solver.py:_engine_action_names`), so the
   model can never restart a level on purpose.
2. **Per turn** `analyze()` (L1620+) rebuilds a ~2,800-char user prompt (`_build_user_prompt`,
   L1186-1281) — the same ~2,650 chars of instructions every turn plus 2-6 lines of state — and
   attaches a PNG of the board (`_build_user_message`; `vision_context.py`; `MULTIMODAL_UPSCALE=4`
   → 256 px → ~64 vision tokens, i.e. one token per 8x8 cells).
3. The model gets ONE tool, `python` (L1283-1305), runs in a **fresh subprocess per call**
   (`python_tool_sandbox.py:run_sandboxed_python`) that receives the ENTIRE game history — every
   frame as a 64x64 int grid plus ASCII (`_serialized_runtime_state`, L1470-1494) — over a pipe,
   with a 30 s limit and a 1,024-token output cap. Whitelisted stdlib only; no numpy. The prompt
   tells the model "code is not saved between calls" (`prompts.py` PYTHON_ADDENDUM / COMPACT_TOOL_
   SESSION_ADDENDUM) — and it is not.
4. `action([...])` inside the code round-trips to the host (`_handle_action` → `solver.step_env`),
   executes a batch until a terminal event, and refreshes the sandbox globals. **The turn ends as
   soon as any action has executed** (L1990-2002); a fresh prompt + image follows.
5. **Memory** = (a) the trimmed chat history (`_trim_messages_for_context`, L1633-1660: drop the
   oldest block until `len(json)/3` fits 31,744; cap 30 assistant turns) and (b) a "world model":
   a regex over optional `World model:` / `Goal model:` / ... lines in assistant prose
   (`_extract_scientist_note`, L285-320) that is **blanked on level change AND on game_over**
   (`_update_summarized_knowledge_from_step_summary`, L1138-1151).
6. **Yield**: a turn is cut after 60 s (`LOCAL_ANALYZER_YIELD_SECONDS=60` in keith's env, matches
   the notebook); the solver re-enters with the same analysis step and a full new prompt.
7. Serving keeps `preserve_thinking: true`, so every prior turn's reasoning is re-sent verbatim.

## 2. What the model actually does (measured on the 09-09 rig run)

| fact | value |
|---|---|
| requests per game / turns per game | 57 / 35.6 |
| prompt tokens per request: mean / median / p90 / max | 20,445 / 21,738 / 25,542 / 30,166 |
| first request of a game (system + user + image) | ~4,050 tokens → history is ~80 % of a typical prompt |
| **window fill at the median request** | **68 %** of the 31,744 budget: the chars/3 estimator over-counts text and (mildly) images, so ~9k tokens sit unused on the median call. The 09-09 "98.6 % fill" figure was the max, not the norm |
| user prompts with NO world model carried | **525 of 890 (59 %)**; 9 games carry one in ≤3 of 30-50 turns |
| turns whose FIRST tool call only inspects (no action) | 376 of 875 (43 %) |
| `def` statements in tool code / re-definitions of a name already defined in the same game | 1,448 / **908** |
| actions per executed call: median / mean / p90 / max; share exactly 1 / share ≥5 | 4 / 5.8 / 13 / 63; 28 % / 41 % |
| turns cut by the 60 s yield | 167 of 875 (19 %) |
| game-overs (auto-RESET) | 48 in 25 games: tu93 13 (lv 3-4), sp80 11 (lv 1), tn36 8 (lv 1), lp85 4 |
| sandbox tracebacks / tool timeouts / truncated outputs / context overflows | 53 / 4 / 0 / 0 |
| PNG attached per turn | 1,130 base64 chars at 256 px (~64 vision tokens); 512 px would be ~256 tokens, 1,024 px ~1,024 |

Human replays on the same games (`scratchpad/human_replays/index_by_game.json`, 10 sessions per
game): humans who finish need 175-1,600 actions (median ~450) and reset 1-17 times on the hard
games (tu93 17.5, su15 15.5, wa30 13.5, bp35 11.5, g50t 10.5). We spend 154 actions and never choose
a reset.

## 3. What the transcripts show (three games, read in full)

**tu93 (4/9 levels, 13 deaths).** Turn 1: the model segments the board, builds the 11x11 cell grid,
writes a BFS — correct instinct, wrong passability set, so it probes. Level 2 (turn 5): it derives
the jump rule from level-1 transitions, plans 8 moves, dies on move 4 to a hazard it could not see:
**the frame after the killing move is the reset board**; the death itself is invisible (the anim
bundle's "animation awareness" was built for exactly this). Turn 6 after the death: the carried
world model is EMPTY (blanked on game_over); the model recovers only because its own reasoning is
still in the trimmed history, and re-defines `objs()` again. Level 4 (turns 16-21): it works out a
patrolling enemy with period 8, writes a time-dependent BFS over (cell, k mod 8, red-collected),
finds a bug in its own flag, fixes it, executes 17 moves with per-step verification and clears the
level — but the turn that found the plan was cut by the 60 s yield first, costing a full re-entry.
Five deaths on level 3 and seven on level 4 were spent learning the patrol phase life by life.

**tn36 (0/7, 8 deaths, timer game).** 7,300-char reasoning turns enumerating hypotheses about
what a five-T toggle panel "wants" (Gray-code walks, checkerboard parity, arch/cup alignment). It
tests one pattern per life, the timer runs out, the level resets, and it starts again with the same
prose. The goal is never discovered. The only channel that could show the goal is the image, and
the image is 64 tokens.

**sb26 (1/8, stuck on level 2).** A sort-into-slots puzzle; the model has a partial rule from level
1, tries an analogy, runs the timer down, dies. 311 actions on level 2, 0 clears.

Pattern across all three: **the brain is not the weak part when it has a correct model; the loop
gives it no place to keep one, hides the moment it fails, and makes it pay a full prompt + image to
look at anything.**

## 4. Redesign candidates, ranked by evidence (not by ambition)

### A. Fixes — bugs and waste, low risk, composable with any duck-descended release
1. **Stop blanking the world model on `game_over`** (L1142-1151). A death restarts the SAME level;
   every fact is still true. Keep the blank on level change (A1 measured carry-across-levels flat).
2. **Keep the sandbox alive per game** (persistent namespace): one subprocess per game session,
   `action()` as today, state deltas instead of the whole history JSON each call, and delete the two
   "code is not saved" prompt lines. Removes 908 re-definitions and the hand-retyped board grids,
   and lets a level's model (`nb()`, `orow()`, `objs()`) accumulate instead of being rewritten.
3. **Calibrate the trimmer** with the previous response's `usage.prompt_tokens` instead of chars/3:
   +9k tokens of real history at the median, or the same history at a smaller KV footprint —
   choose per serving profile.
4. **Yield re-entry as a 1-line "continue"** rather than a full prompt + image (L1750-1758);
   or raise the yield to 180 s with the 900 s analyzer timeout as the ceiling.
5. **Context diet**: static instruction block into the system prompt (one copy, not ~8); image only
   on the newest user turn; verbatim reasoning kept for the last 2 turns, older turns replaced by a
   harness digest. Measured elasticity says the throughput gain converts at ~0.2, so this is worth
   ≈ +0.5 LB on our base — its real value is composition.

### B. Redesigns — change what the loop gives the model
6. **Death replay + per-level fact ledger (harness-written).** On every action the host already
   knows `before`, `after`, `board_changed`, and (with the anim bundle) the intermediate frames. Keep
   a per-level table: action → object moved/appeared/vanished, no-op, death. On game_over, show the
   last 3 transitions INCLUDING the death frame. tu93 spent 12 lives learning one patrol; tn36 spent
   8 timers re-testing patterns it had already tested. This is the "verified transition facts"
   memory the forum and PRO-LONG describe, written by the harness so it cannot be skipped (the
   model-written variant measured 42 % uptake).
7. **Deliberate RESET.** Expose RESET when the level has a visible timer/steps bar and the model
   has spent >60 % of it without progress (the wipe/reset graft already exists: `graft_retry`,
   built 09-12, never wave-tested). Humans reset 10-17 times on the walls; scoring counts the extra
   actions but an uncleared level scores zero anyway.
8. **A real image.** 256 px → 64 vision tokens is a thumbnail; goal discovery (tn36, sb26) is a
   visual task. Test 768-1,024 px (≈ 600-1,000 tokens) on the newest turn only, images dropped from
   history (so the KV cost is one image, not eight). The 09-02 note that UPSCALE=8 did not change
   token count means the processor capped it — check the served model's `preprocessor_config`
   (`max_pixels`) and vLLM's `--mm-processor-kwargs`; a preflight that counts tokens settles it in
   one commit run. This is the one lever that targets *comprehension* rather than throughput, and
   it is unmeasured.
9. **Turn structure**: do not end the turn on the first executed action; let the same request
   loop continue to K action batches or a level event, appending only tool results (no new prompt
   + image). Halves prompt volume per action and keeps the plan in the model's working context.

### C. Replacements — different loop, only with a stronger brain or a release
10. Executable world models / verifier workspaces: measured dead on this brain (A2, oracle probe,
    cross-level transfer). Re-open only if the absorbed release ships a fine-tuned model.
11. Multi-role pipelines, per-game routing, strategy libraries: refuted publicly and privately.

## 5. What the field's harnesses have that ours does not (from the code, not the papers)
Persistent workspace (Strands, agno, Tycho, PRO-LONG): ours re-spawns per call. Searchable log of
verified facts: ours has a regex on prose, empty 59 % of the time. Visible failure: ours hides the
death frame. Deliberate retries: ours forbids RESET. Compaction: ours truncates. Each of these is
a harness property, independent of the model, and each composes with a duck-descended release.

## 6. Honest sizing and the test
* Throughput-side items (3, 4, 5, 9) convert at the measured elasticity ~0.2: together ≈ +0.5-0.8 LB
  on a 3.2 base.
* Comprehension-side items (1, 2, 6, 7, 8) are unmeasured on this brain. The transcripts say the
  losses they target are large (55 % of actions inside lives that died; 12 of 13 tu93 deaths on
  two levels; 59 % of turns with no carried model), but no wave has read them. Honest prior for
  the stack: P(≥ +5 levels on a 25-game two-wave read) ≈ 0.3.
* Read: two waves per arm in Kaggle geometry (5 GiB KV, conc 28, MTP 3), paired per game against
  38.5 / sd 3.5; mechanism gates first (prompt tokens, calls/game, world-model presence ≥ 90 %,
  deaths per cleared level, image tokens as served). Ladder: A (fixes 1-4) → A+6+7 → A+6+7+8.
