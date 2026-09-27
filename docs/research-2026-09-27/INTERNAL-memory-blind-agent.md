# Memory-blind diagnosis of the duck harness (2026-09-27)

Evidence only: harness code in `scratchpad/bundles/june_stock/src/ARC3-Inference/inference/{agent,framework}`, three 25-game runs under `offkaggle/results/` (rig 09-09 = 34 levels; Kaggle 09-23 step50 = 31; Kaggle 09-26 step199 = 29), `scratchpad/human_replays/`, `scratchpad/turn_corpus/turns.jsonl` (36,422 Flash-Next turns). Parsers `parse_runs.py`/`metrics2.py` in the session scratchpad. "Step" = a turn that ends when an action executes; "attempt" = one `analyze()` call (a step is re-attempted after each 60 s yield). Citations are (run, analysis_step).

## 1. Where the levels are lost

### 1.1 Per-game table

`lv` = levels rig/k0923/k0926; `stall` = level the run ended on; `deaths` = auto-resets; `stall act/base` = actions on the stalled level vs `base_actions_per_level`; `after%` = share of wall-clock after the last level gain; `best` = best levels this brain ever completed in ~26 corpus runs; `hum` = median of 10 human sessions (levels / actions / resets).

| game | N | lv | stall | deaths | stall act/base | after% | best | hum |
|---|---|---|---|---|---|---|---|---|
| ar25 | 8 | 2/1/2 | 3/2/3 | 0/2/1 | 22/75, 179/50, 207/75 | 20/99/70 | 4 | 8/860/2 |
| bp35 | 9 | 0/1/0 | 1/2/1 | 1/8/2 | 46/21, 101/48, 134/21 | 100/62/100 | 1 | 8/649/12 |
| cd82 | 6 | 2/1/2 | 3/2/3 | 0/3/1 | 27/41, 101/8, 1/41 | 44/24/4 | 2 | 6/194/2 |
| cn04 | 6 | 1/1/0 | 2/2/1 | 0/0/0 | 18/54, 10/54, 56/29 | 58/77/100 | 2 | 6/668/3 |
| dc22 | 6 | 2/1/0 | 3/2/1 | 0/0/1 | 40/67, 69/102, 115/59 | 35/50/100 | 2 | 5/666/2 |
| ft09 | 6 | 4/4/1 | 5/5/2 | 0/0/4 | 0/65, 53/65, 103/12 | 2/56/71 | 5 | 2/120/2 |
| g50t | 7 | 0/0/1 | 1/1/2 | 1/1/1 | 208/78, 214/78, 9/175 | 100/100/7 | 1 | 3/569/10 |
| ka59 | 7 | 1/1/1 | 2/2/2 | 1/1/0 | 243/109, 128/109, 97/109 | 70/46/77 | 3 | 3/288/1 |
| lf52 | 10 | 1/1/1 | 2/2/2 | 0/0/0 | 108/81, 206/81, 15/81 | 80/80/25 | 2 | 9/1232/2 |
| lp85 | 8 | 1/3/2 | 2/4/3 | 4/0/1 | 265/38, 30/16, 317/31 | 95/37/65 | 5 | 8/411/4 |
| ls20 | 7 | 1/0/1 | 2/1/2 | 0/1/2 | 61/123, 222/22, 182/123 | 74/100/79 | 1 | 7/785/4 |
| m0r0 | 6 | 1/1/1 | 2/2/2 | 0/0/1 | 42/111, 120/111, 72/111 | 38/64/28 | 2 | 6/1048/6 |
| r11l | 6 | 1/1/1 | 2/2/2 | 0/1/3 | 12/33, 61/33, 51/33 | 72/81/84 | 3 | 6/238/2 |
| re86 | 8 | 3/4/2 | 4/5/3 | 0/0/0 | 17/108, 24/189, 42/86 | 13/17/69 | 5 | 7/1142/3 |
| s5i5 | 8 | 1/1/2 | 2/2/3 | 0/2/0 | 82/89, 183/89, 79/106 | 79/83/33 | 2 | 6/616/8 |
| sb26 | 8 | 1/1/2 | 2/2/3 | 1/1/0 | 296/28, 160/28, 31/18 | 95/95/51 | 4 | 8/220/0 |
| sc25 | 6 | 0/1/1 | 1/2/2 | 2/2/3 | 143/36, 81/6, 33/6 | 100/85/19 | 3 | 6/336/6 |
| sk48 | 8 | 1/0/0 | 2/1/1 | 0/0/0 | 104/177, 122/61, 157/61 | 73/100/100 | 1 | 8/924/4 |
| sp80 | 6 | 0/0/0 | 1/1/1 | 8/17/9 | 248/39, 441/39, 247/39 | 100/100/100 | 1 | 3/308/5 |
| su15 | 9 | 2/1/2 | 3/2/3 | 1/1/2 | 22/26, 39/42, 34/26 | 15/92/24 | 3 | 4/332/16 |
| tn36 | 7 | 0/0/0 | 1/1/1 | 5/4/2 | 338/32, 297/32, 139/32 | 100/100/100 | 2 | 7/380/3 |
| tr87 | 6 | 1/1/0 | 2/2/1 | 2/1/2 | 320/58, 67/58, 326/54 | 81/66/100 | 4 | 6/318/1 |
| tu93 | 9 | 4/2/3 | 5/3/4 | 8/12/7 | 0/123, 93/34, 46/42 | 6/71/34 | 4 | 9/440/18 |
| vc33 | 7 | 3/3/3 | 4/4/4 | 0/2/1 | 27/61, 71/61, 51/61 | 72/28/41 | 4 | 7/430/2 |
| wa30 | 9 | 1/1/1 | 2/2/2 | 1/1/2 | 94/119, 119/119, 197/119 | 51/67/77 | 1 | 8/1718/14 |

Totals: 34/31/29 levels; deaths 35/60/45; actions 3,891/4,841/4,366; sum of best-ever-per-game = 67 (twice a typical run). 18 of 25 games stall on level 1-2 in every run; only ft09, tu93, vc33, re86, lp85 ever pass level 3. Cleared levels cost about the human reference (median actions/base 0.9 rig, 1.3 Kaggle); the stalled level costs 1.7-2.0x base with a flailing tail (sp80 441/39, sb26 296/28, tn36 338/32).

### 1.2 Turn-level accounting

| metric | rig 09-09 | k0923 s50 | k0926 s199 |
|---|---|---|---|
| steps / attempts | 722 / 889 | 787 / 1,379 | 849 / 1,470 |
| model calls; per step | 1,419; 1.97 | 1,402; 1.78 | 1,472; 1.73 |
| median latency per call | 32 s (10% > 60 s) | 147 s (95% > 60 s) | 137 s (97% > 60 s) |
| steps hit by >= 1 yield | 15% | 33% | 36% |
| calls spent in attempts that ended in a yield | 29% | 44% | 43% |
| steps needing >= 3 attempts | 31 | 114 | 130 |
| tool calls: act / inspect-only | 723 / 691 | 778 / 561 | 844 / 583 |
| first tool call of a step acts | 60% | 65% | 64% |
| acting calls with any search code (BFS/DFS/heapq) | 3% | 4% | 1% |
| median / p90 actions per acting step | 3 / 13 | 4 / 14 | 3 / 12 |
| steps whose executed-action list was cut at 10 | 12% | 16% | 11% |
| world model carried into prompt (normal turns) | 44% | 84% | 46% |
| carried after a death / after a level-up | 0/35, 1/34 | 0/60, 0/31 | 0/45, 0/29 |
| next thinking admits surprise after an action (strict regex) | 7% | 10% | 10% |
| consecutive lives with identical first 3 actions | 12% (34) | 12% (50) | 5% (41) |
| Jaccard of action sets, consecutive lives | 0.62 | 0.54 | 0.53 |
| wall-clock after last level gain, mean / median | 63% / 72% | 71% / 77% | 62% / 70% |
| idle tail after the last executed action (sum) | 2,244 s | 17,912 s (9%) | 10,148 s (5%) |

Three facts dominate.

1. On Kaggle a call takes ~140 s (8 games share the GPU), so the 60 s yield fires after every call. The "inspect then act" loop cannot happen inside a turn: an inspect-only call ends the turn, the runner re-sends the full prompt plus a new image, and the next call starts over. A game gets ~56 calls; ~24 produce no action. The rig reached 34 levels with ~29 min per game (32 s calls); Kaggle got 31/29 with 2h10 per game. Levels scale with calls, not wall-clock.
2. Deaths are action-budget deaths. Life length at death is constant per game: sp80 30 (25 of 34 deaths) and 10; tn36 61 (11/11); tr87 128 (4/5); g50t 130 (3/3); lp85 60 (3/5); cd82 100 (2/4). The shrinking HUD bar the system prompt tells the model to ignore is the budget; the prompt never says how many actions remain.
3. Memory is wiped when it matters most. `tool_agent.py:1113-1126` blanks world/goal/action/plan on every game over and level-up; 0 of 140 post-death prompts carried any model. tu93 k0923 replays the identical fatal A1,A3,A3,A1 in lives 3, 6, 7, 9, 10. What survives is the ~9 turns of chat that fit in 32k.

### 1.3 The refusal loop

Four Kaggle games burned 40-67 min each after a death (k0923: ar25#29 18 attempts, sc25#29 21, su15#25 22; k0926: dc22#26 32 attempts, 67 min). The prompt says only "The game is over."; the model answers in prose "the run has ended, I will not take further actions" (dc22 k0926 s26, all 32 attempts, quoting the system prompt's "stop acting immediately"); the yield fires before the "You have not acted yet" follow-up is appended (`tool_agent.py:1904-1906`), and the identical prompt is re-sent. 212 minutes in two runs; zero on the rig, whose 32 s calls let the follow-up land.

## 2. Per-game diagnosis

A = knows the mechanic, cannot execute; B = executes, does not know the win; C = never forms the mechanic.

### 2.1 Six games one insight away

- vc33 (3/3/3, B). Water transfer +-3 rows verified in all runs (rig 15-16, k0923 28, k0926 23-29). All three conclude "handle can only reach rows 44-45, 14 short of the marker" (rig 19, k0923 35, k0926 31) and click inert objects until the click-timer kills them. Their own numbers (pool2 max surface 31, float rides 2 rows above surface: k0923 31, 36) put a float in pool2 exactly on the marker; nobody tests moving the float through the gray windows (rig 17 wrote the idea and dropped it). Missing: treat "impossible under my model" as an untested edge.
- sb26 (1/1/2, B). Select/place/swap/submit verified (rig 8, k0923 10). The target is an ordering along the pipe; rig enumerated 7, k0923 9, k0926 hit it on its 24th (23), could not state the rule, stalled on L3 at once (29). Missing: a discriminating probe instead of enumeration.
- ka59 (1/1/1, A). Shapes-to-holes and door-push known (rig 17, k0923 16, 30). rig 42 issues 9 LEFTs when the piece stops after 3, rig 48 UP x25 when it stops after 1; k0923 34 a piece refuses UP/LEFT and nobody asks why. Missing: per-move verification and search over piece positions.
- lp85 (1/3/2, A/B). Rings/rows mapped (k0923 6-7, 27). k0926 15 had mechanic and goal, then ~190 no-op clicks hunting a hit-box at the wrong row (15-22, found 33); k0923 28 printed the second bracket and did not connect it to the two-bracket goal it solved on L3 (20); rig 25-45 repeats "Plan: TG x10" through four deaths. Missing: carry the previous level's goal; check prediction vs observation before re-issuing.
- wa30 (1/1/1, A). Carry/drop (k0923 36), worker, 64-action timer, "avatar must deliver some boxes" (k0926 29) all known. Never delivers one box on L2: watches the worker with SPACE no-ops that tick the timer (rig 17-29); k0923 28 found "worker unblocked after avatar moved away", unused. Missing: reuse the L1 carry macro under a 64-action budget.
- sc25 (0/1/1, B). rig observed every ingredient (match shrinks the key tip 27, UP changes the cap row 13-14, LEFT clamps 16, 30); k0923 5-11 solved L1 by exactly shrink, UP, LEFT x3. rig never composes them; k0923 logged the shrink as a "penalty" (6) so L2 lost the link (21); k0926 cleared L1 by an accidental LEFT x4 loop and credited "a timeout" (30-31). Missing: composing verified effects; carrying causal facts across levels.

Also A with a known plan lost in execution: re86 (k0926 21 computed the rig's winning placement, then moved the wrong object); ft09 k0923 (rule cleared L1-L4, mis-generalised at L5, crashed 23); tu93 (rig 16-22 phase-table BFS cleared L4; k0923 replays the fatal path at 12, 18, 19); s5i5 (k0926 cleared L2 only after abstracting to four bar lengths and searching, 28); ls20 (route 37 moves vs 21-action budget, rig 8); cn04 k0923 (mapped select/rotate/mate at 14, then 26 yielded sub-turns: 2 actions in 66 min); bp35 k0923 (16 deaths draining the water under its own boat).

### 2.2 Four games where the mechanic never forms

- tn36 (0/0/0). "Only the 5 T-buttons matter; win = a 10-bit pattern" in every run (rig 5, k0923 24, k0926 29); sweeps 1024 states under a 61-click timer. The ball moved (k0923 25), filed as "a readout" (26) then "irrelevant" (31); k0926 38 clicks on ball/arch/cup all returned board_changed=True, never diffed. Missing: object-motion tracking over history.
- sp80 (0/0/0). "Blue bar is the player; sweep 108 positions" (k0923 14). k0926 27 searched colour 'P' for a node listed as 'M' and built five turns of theory on the "disappeared" object; rig 18/21 bound a stale frame in a default argument ("bar never moved"); k0923 18 "my UP/DOWN were inverted". 25 of 34 deaths at exactly 30 actions. Missing: object identity without hand-written detectors; budget awareness.
- tr87 (1/1/0). k0926 cycles pixel transforms blue->pink (dihedral, CA, XOR, Hamming, 11-21) and only tests exact equality; k0923 11-15 solved L1 with "blue glyphs are rotated tiles; pink[i] = partner of blue[i]'s class". rig L2 re-derived glyph offsets six times (10 v11-v39). Missing: a persistent canonical-glyph extractor (helpers are wiped every call).
- g50t (0/0/1). rig 18-23 had door and echo right ("cap slides iff player on (0,4)") but a 30-move timed wait ran out the 130-action timer (28); SPACE swaps two HUD icons (rig 4, 21), filed as HUD-only; k0926 cleared L1 by SPACE-from-cap then DOWN x6 (24-25) and still called the rule "fuzzy". Missing: treat a HUD change as a mode change and re-test controls.

Cross-run differences are approach, not luck: the same brain reads ft09's sprites twice (rig 16, k0923 15) and never once (k0926 22-27); finds ar25's MOUSE-select twice (rig 15, k0926 20) and declares it a no-op after one click once (k0923 6). Only sb26 L2, sc25 L1 (k0926) and lp85 L3 (k0923 21) were luck.

## 3. Ranked experiments

Base 34-40 on the public 25. Read = 25-game run, 2.2 GPU-h; leg = 10.5 GPU-h. Paired A/B against a same-day base; paired sd is ~3.5 levels, so a +3 effect is ~1 sd at n=25 and smaller claims need two reads. Rank = expected levels x probability / cost.

1. Fix game-over semantics and the refusal loop (1.3). Prompt: "Life lost after N actions; level reset to its start; play continues, progress kept." Drop "stop acting immediately" from `prompts.py`; append the "You have not acted yet" follow-up before the yield check; cap text-only attempts per step at 2. Cost 0 + 1 read. Pass: zero text-only attempts after death and >= +2 levels (the four looped games had 40-67 min left on 6-42-action levels). Counter: those levels may be unclearable; gain could be efficiency only.
2. Keep memory across deaths; capture all label variants (1.2 fact 3, section 4). Blank only on level-up; on death append "life N ended after K actions at <last actions>"; extractor matches `^world model\b.*?:`; keep a per-level verified-facts list (sc25/lp85 lost the L1 rule). Cost 0 + 1 read. Pass: identical first-3 actions across lives < 5%; >= +2 levels on tu93/bp35/sp80/r11l/ka59. Counter: wrong beliefs persist too (sp80's 'P' bug, tn36's "inert ball").
3. Action-budget awareness (1.2 fact 2). Detect equal life lengths; from life 2 inject "this level allows N actions per life; N-k left"; expose `actions_this_life`. Cost 0 + 1 read. Pass: cap-deaths on lives >= 3 halve; >= +1 level. Counter: a fitting route may not exist (ls20: 37 vs 21).
4. Call-based turn budget instead of 60 s (1.2 fact 1). Max 3 calls per step then must act; on yield send a one-line continuation, not the full prompt + image; show "~56 calls, 31 left". Cost 0 + 1 read. Pass: calls per executed action down 30%, >= +2 levels, actions/level < 1.5x. Counter: 62-71% of budget is already spent after the last gain; more actions on a stuck level may buy nothing.
5. Harness object tracker + verified batches (2.2). Every tool result gets an automatic per-object diff ("obj#3 blue 5x5 moved (35,29)->(35,34); 7 unchanged; HUD bar -2"); a batch stops at the first no-change action; expose `objects_by_step`. Cost 0 + 1 read. Pass: inspect-only calls down 30%, >= +2 levels. Counter: 150-300 extra tokens per result in a 32k window holding ~9 turns.
6. Hypothesis ledger with mandatory discriminating probe (2.1). Ledger (hypothesis, status, untested edges) in the prompt; each acting turn names what it discriminates; after 3 zero-reward submissions force "list untested interactions between known objects". Cost 0 + 1 read. Pass: >= 1 level in 2 of {vc33, sb26, lf52, sc25, r11l}. Counter: prompt levers are weak; the model ignores "write BFS" 96% of the time.
7. Fresh-context restart when stalled (1.1: best-ever sum 67 vs 29-34). No gain in 20 calls -> new chat session on the same game (engine state kept) with a 5-line handoff of verified facts. Cost 0 + 1 read. Pass: >= +2 levels, gains after restarts. Counter: discards context where the first approach was 80% done (re86 k0926, wa30).
8. Learned local simulator for dry-runs (2.1 precision failures). Harness fits an object x action -> displacement table from `history`; sandbox gets `simulate(actions)`; report predicted vs actual after execution. Cost 0.5 h + 1 read. Pass: no-change actions in batches down 70%, >= +1 level. Counter: wrong exactly where mechanics are novel; only the live game is truth.
9. Two-call turn, image only in the perceive call. Call 1 (image, no history): object list + diff + hypothesis in 300 tokens; call 2 (text, history): code + action; drop images from history. Cost 0 + 1 read. Pass: latency per step down 20%, >= +1 level. Counter: doubles minimum calls per step on a ~56-call budget.
10. Scripted exhaustive probe on stall. After 15 calls without gain on a level with base <= 30: click every object once, each key twice, report diffs, re-plan. Cost 0 + 1 read. Pass: >= +1 level (tn36, sp80, dc22 died without diffing every object). Counter: costs actions on timer levels.
11. SFT on human recordings as an effect model (C-class). `scratchpad/human_replays/*.zip`: 732 recordings, 6.8 GB, per-step frames and `action_input` for the 25 public games. Train (frame, action) -> object-diff + one-line mechanic hypothesis; leave 5 games out. Cost 1 leg + 2 reads = 15 h. Pass: mechanic named correctly in >= 50% of first-5 turns on held-out games, then >= +3 on a full read. Counter: public-only mechanics; the two fine-tunes here (31, 29) already lost to base (34).
12. Preference training, acted-and-progressed vs yielded/refused turns (44,811 turns with outcomes, 2,378 progress turns). One DPO leg + 1 read = 12.7 h. Pass: yielded attempts < 25%, >= +2 levels. Counter: harness-shaped behaviour that experiments 1-4 remove for free.

Order: 1+2+3 in one read (independent harness changes), then 4+5, then 7, then 6/8/10, training last.

## 4. Harness bugs and silent limiters

1. `tool_agent.py:1113-1126` blanks the world model on game over (0/140 post-death prompts carry memory).
2. `tool_agent.py:226-260` captures only a line starting exactly `World model:`; `World model (revised):`, `World model update:`, `World model L2:` are dropped: rig 179 captured vs 185 dropped, k0926 202 vs 314. In k0926 the carried block was empty in 43/58 lp85, 57/59 cd82, 58/58 sb26 turns. Often only the `Plan:` line survives.
3. `tool_agent.py:1210` prints "The game is over." while the runner has auto-reset (`solver.py:276-281`); `prompts.py` says "stop acting immediately"; with the yield firing before the follow-up (`tool_agent.py:1904-1906`) this gives the 32-attempt refusal loop.
4. `solver.py:109-121` strips RESET: the model can never reset voluntarily (humans reset a median 12-18 times on bp35/wa30/su15/tu93). Unwinnable positions (sb26 ordering, su15 merged the wrong tokens, ka59 overshoot) end only by dying.
5. `_describe_last_outcome` (`tool_agent.py:1070`) is never called: `board_changed`/`stop_reason` never reach the prompt, which says only "You are still on the same level." Blocked-move spam (ka59 rig 48 UP x25; dc22 k0923 30 RIGHT x16) is invisible unless the model prints it.
6. `LOCAL_ANALYZER_YIELD_SECONDS=60` vs 140 s Kaggle calls: every call yields; each yield re-sends the full prompt and a new image into 32k; 15% of steps needed >= 3 attempts, worst 27-32.
7. `_estimate_tokens` (`tool_agent.py:462`) counts base64 bytes/3: a 256 px frame is estimated at ~356 tokens vs ~64-84 real; history is trimmed ~2.5k tokens early (minor).
8. Executed-action list capped at 10 (`tool_agent.py:1199`); 11-16% of steps executed more.
9. Sandbox: fresh process per call, no persistence, no numpy, 30 s CPU (kills batches mid-loop: k0926 tr87 18, 20 "37 actions executed"; helpers re-broken every call, tr87 rig 10 v11-v39).
10. `previous_frame` after a batch is the frame before the last action, not before the batch (`python_tool_sandbox.py:331-354`); the prompt calls it "the most recent change".
11. No budget reaches the prompt: `time_remaining_seconds` exists only inside action results (0 mentions in any USER PROMPT); the model never knows it has ~56 calls or how many actions a life allows.
12. The system prompt tells the model a shrinking edge bar is "HUD, ignore it"; in sp80/tn36/tr87/g50t/lp85/cd82 that bar is the life budget that kills it.
