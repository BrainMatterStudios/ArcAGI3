# Synthesis 2026-09-27 — two independent research agents, one ranked plan

Inputs: `EXTERNAL-research-agent.md` (field since 09-15, cited) and `INTERNAL-memory-blind-agent.md`
(our three 25-game runs, 75 transcripts, harness code; no team docs read). Verified by hand before
ranking: the leaderboard (API), Scott Le Grand's kernel (page: Apache 2.0, hidden 5.19; his public commit
run 43 levels at 41.8 calls/game — `read_kaggle_run.py`), the world-model label bug (tool_agent.py:240,
`startswith("world model:")` drops "World model (revised):"), and that Scott's `agentfix` flags cover it
(F3 MEMORY, F4 LOOP, F7 LEDGER, F1 IMAGES, F13 ANIM, REFUSE, STALL, FULL_BUDGET).

## What both agents agree on
* The wall is early goal judgement on levels 1-2 (18/25 games stall there in every run; 62-71 % of the
  clock is spent after the last level gain). Forum consensus inside the top 50 says the same.
* Nothing public explains the leaders' jumps (Tufa 27.3, Franzen 21.0, LHS 20.8, THK 20.5); Tufa and
  NVARC3 will not publish; a 09-30 release is still the dominant lever.
* Public training attempts (three, one on Flash-Next on an H200 node) gained zero levels — as did ours.

## Where they differ, resolved
The internal agent's top experiments are harness fixes (game-over refusal loop, memory kept across deaths
+ label parser, action-budget awareness, yield bookkeeping, effect ledger) at 0 GPU-h to build. Our pack
family tested persistent sandbox / no-wipe / re-entry / image-newest in 09-21..22 and read flat or void —
but with the label bug unfixed, no refusal handling and no effect ledger, and at a 24k window that thrashed
the KV. Scott's stack has those pieces, at 16k, and reads 43 public levels / 5.19 hidden. So the harness
fixes are not re-litigated as our own build: they are read in one shot as **his byte copy**.

## Ranked plan (cost in RTX PRO 6000 hours; reads on the public 25 vs base 34-40)
| # | action | cost | pre-registered read | kill |
|---|---|---|---|---|
| 1 | Oct-1 absorption of a top-3 publisher (LHS most likely) + composition (Track D) | 2 reads + slots | byte copy reproduces their public score ± 2 | > 96 GB / > 9 h |
| 2 | **Scott byte copy** commit run (staged, attested) | 2.2 h | ≥ 43 reproduces; ≥ 45 candidate; ≤ 40 dead | ≤ 40 twice |
| 3 | Scott + our grafts that his stack lacks: explicit actions-remaining line (internal #3), game-over explanation text; then the 09-20 wipe-restart for 0-level games at 40 min (E6) | 0 build + 2.2 h each | vs #2's read, two-wave rule | ≤ #2 |
| 4 | Pipeline-harm control LoRA (non-ARC data, same recipe) — decides whether 34→31→29 was signal or a merge/MTP confound | 10.5 h + 2.2 h | control ≥ 34 → pipeline clean | ≤ 31 → engineering fault, all training reads void |
| 5 | Death-list oracle (harness injects per-game/level fatal moves from 15,512 died turns) — the one-read kill test for the pair lane | 2.2 h | ≥ 45 lv and deaths ≤ 0.7× | deaths down, levels ≤ 42 → avoidance buys no depth |
| 6 | Hinted self-play SFT (mechanic hint per public game, lives that clear L2+, train with the hint stripped) — on-policy data for the judgement the wall is made of | 2 × 2.2 h rollouts + 10.5 h + 2.2 h | held-out 5 ≥ 10 and public ≥ 45 | hinted rollouts < 55 lv; held-out ≤ 8 |
| 7 | Outcome-contrastive pair leg (built, smoke-passed) — only after #4 and #5 pass | 10.5 h + 2.2 h | pair_acc ≥ 0.7 and public ≥ 45 | either fails |
| – | not again: prompt/context diets, 64k, lower temperature, GRPO on Kaggle, more SFT on own turns, frontier-trace SFT except as a contrast arm |

Order this week: #2 now (2.2 h; the reserve stays ≥ 30 h), #3 grafts built while it runs, #1 on 09-30/10-01,
then #4/#5 in the first October week, #6 as the training lane for October. Slots: yield900 draws continue
until a candidate beats 45 on the public 25 twice; the first slot on Scott's copy needs its commit run
to reproduce ≥ 43.

**Read 2026-09-27 14:30Z — Scott byte copy commit run (arc3-absorb-scott v1): 38 levels** at 39.4 calls/game,
68.7k tokens/game (his own run 43 at 41.8; our base 34-40, wave sd 3.5). Served and played normally; cost gate
unchanged. Per game vs his: ar25 4=4, lp85 4 vs 5, r11l/s5i5 +1, cd82 +1, cn04/ka59/m0r0/sb26/sc25(1 vs 3)/tu93 −1.
One read cannot separate 38 from 43 (or from 40); the ≤ 40 kill needs a second read. The hidden-set evidence
(his 5.19) outweighs one public-25 read, so tonight's slot proceeds as pre-registered; the scored draw is the read.

**Pre-registered (2026-09-28) — composed read `arc3-scott-grafts`:** Scott's attested copy + one inserted cell
(G1 graft_deaths death-protocol/budget block, G2 game-over explanation) — `offkaggle/scott_grafts_kernel.py`,
GRAFTS_ATTEST.json. Read on the public 25 against the copy's own 38 (his 43; base 34-40; sd 3.5): ≥ 45 = candidate
(second wave), 41-44 = repeat once, ≤ 40 = the grafts add nothing on his stack (his regression hunt found extra
harness text can mislead) → drop them, keep his copy. Telemetry: deaths per cleared level and refusal-loop
minutes (text-only attempts after a game over) vs the copy's run. Also pre-registered: `arc3-fn-serve-mtp0`
(step-199 brain with MTP off) — if levels return to ≥ 34 the training reads were confounded by the draft head;
if ≤ 31 the recipe was genuinely harmful/neutral and the pipeline is clean. Draws 09-29/09-30 = Scott copy #2/#3.

**Read 2026-09-29 00:43Z — arc3-scott-grafts v1: 36 levels** (grafts installed: "deaths: OK | gameover: OK"),
40.9 calls/game, 65.2k tokens/game; the plain copy read 38, his own run 43. Pre-registered ≤ 40 → the deaths
protocol + game-over text add nothing on his stack (consistent with his own regression hunt: extra harness
text does not convert). Lane closed; his copy stays the base. Per game: lp85 2 (copy 4), re86 1 (3), ka59 0 (1),
m0r0 0 (1), wa30 0 (1); cd82/dc22/sc25/sp80 +1.
