# External research 2026-09-27 — the field since 09-15, and what could move us to 8-10

Written 2026-09-27 ~10:00 UTC from the Kaggle forum (browser), Kaggle CLI, Tong Hui Kang's leaderboard monitor, GitHub, arXiv and Hugging Face APIs, and pulled public notebooks. "Unverified" marks inference.

## 0. Bottom line

1. Nothing public explains the top's jump. Tong Hui Kang (THK) went 8.72 → 10.78 → 15.02 → 20.53 in three 9-hour runs (09-21/24/25) with no ARC-3 kernel, dataset, model, repo or post. Tufa jumped 18.81 → **27.29** on 09-26. Forum consensus from inside the top 50: the harness is tuned out; "the remaining lever is the model itself, or training that improves this [early goal] judgement".
2. The one public, runnable step above our base is Scott Le Grand's harness (hidden **5.19**, released 09-22, byte-descended from the keith bundle we fly; composable with our serving in one read).
3. 09-30 outlook: Tufa and NVARC3 will **not** publish; Lord Han Solo (20.80, #3) publishes if top-3 *among publishers* — which he now is; THK only if 1st (he is 4th); Franzen silent.
4. Three independent public RL/SFT attempts show zero level gain; the one on Flash-Next needed an H200 node.

## 1. The field since 09-15 — what is public

### 1.1 Leaderboard trajectories (public LB, 9-h reruns unless noted)

Source: https://arc3.huikang.dev/leaderboard/ (read 09-27 09:51 UTC) and `kaggle competitions leaderboard -s` (09-27).

| team | 09-18 | 09-19 | 09-20 | 09-21 | 09-22 | 09-24 | 09-25 | 09-26 | shape |
|---|---|---|---|---|---|---|---|---|---|
| Tufa Labs | 18.81 (since 09-13) | – | – | – | – | – | – | **27.29** | one step, +45 % |
| Daniel Franzen | 13.12 | – | – | – | – | 16.68 | – | **21.01** | two steps |
| Lord Han Solo | 11.54 | 15.60 | 18.42 | – | 19.40 | 19.45 | – | **20.80** | new best 6 of 8 days |
| Tong Hui Kang | 8.72 (09-16) | – | – | 10.78 | – | 15.02 | **20.53** | – | three steps in 5 days |
| Yi-Chia Chen | – | 12.88 | – | 15.98 | – | 18.63 | 18.80 (7 h 10 m) | – | steps; short runs |
| NVARC3 | – | 16.07 | – | – | – | – | – | – | flat since 09-19 |
| the last dance | – | 6.96 | 7.39 | 9.26 | 11.09 | 13.70 | – | – | daily climb |
| Third Intelligence | – | – | – | – | – | 8.81 | 9.76 | 12.31 | daily climb |
| keithtyser (author of our V14 base) | – | – | – | – | – | – | – | 8.62 (09-27) | public kernel unchanged since 09-01 |

Six teams above 13 improved on consecutive days; that is an engineering curve each, not draws (per-team live sd ~0.6).

### 1.2 What the top teams say (Kaggle forum, all read 09-27)

- **Tufa will not open-source for Milestone 2** (Cottaar, 09-23, https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801 ). Same thread: CPMP (NVARC3): "I don't think we will share either"; Lord Han Solo: shares "if I make the top 3 … among participants who have indicated their willingness to share"; xz: "a lot of the improvements simply came from squeezing more tokens out of the hardware and allocating them properly. But I am not sure if 27+ is doable with the base model"; Scott Le Grand to Tufa: "My guess is part of that is some fine tuning" (opinion). The prize "moves down the ladder" to the best publisher (Pellegrin; rule text not re-verified).
- **THK** (742935, 743624): "if I am indeed first place, I intend to share … if I am in second or third place, I do not intend to share". He is 4th. Public footprint: no ARC-3 kernels/datasets (`kaggle kernels list --user huikang`); GitHub `tonghuikang/arc3` is a July hackathon "autoresearch" repo, https://github.com/tonghuikang/arc3 ; no blog post. Track record: fine-tuning ("End-to-end finetuning for LB 0.85", Nemotron progress prize) and own vLLM forks. Inference, unverified: a model-side change on his own serving.
- **"Harness or model?"** (Makarov, 09-26, https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723 ): single-layer ablations — consensus sampling, reasoning-discipline block, higher-res boards, executable world model with replay validation — "almost every added layer scored at or below the baseline"; stuck vs. successful runs diverge "within the first few moves of a level … a judgement about the goal, formed early and then defended"; no harness-visible signal predicts it in time. Our A2/oracle-probe finding, replicated independently.
- **P3.1** (gedouluhui, 09-24, https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743060 ): kept = click hints, scoring/pacing prompt (hidden 1.43); rejected = 64k context (1.20), T=0.3 (0.95), archetype playbook (1.54). Lottery effect: 17/25 games cracked at least once over 4 runs, 5-8 per run.
- **Training threads**: AAAAAtjc built an RL pipeline for Flash-Next, "did not gain any performance … I used a full H200 node. rtx 6000 pro can not be used for training of any ~100B model" (742835). Down-weighting reasoning tokens by content produced 1,474 no-tool-call turns of 4,767 (vs 132/3,668 uniform) — the adapter lost the think→act handoff (743319). DeepSeek V4 Flash on one card: three reported failures (742788).

### 1.3 Public code above our base

**Scott Le Grand, `taaf-flashnext-sheetu12b-0922`** (09-22, 67 votes), https://www.kaggle.com/code/scottlegrand/taaf-flashnext-sheetu12b-0922 — hidden 5.19 "on harness fixes alone" (742801/742935); inputs are exactly our datasets and model (`keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1`, runtime v1, `qwen3-8-flash-next-nvfp4`), profile `kv5-bf16-mtp3-c16-cg32-ctx16k` (16 seqs, 16k analyzer window, same 5 GiB KV), 28-way concurrency, 7,920 s/game. Runtime patches ("agentfix", verbatim in the notebook), each tied to a measured defect: F1 drop history board images except the newest 2 ("median 8 obsolete boards per request, ~26 % of the budget; the estimator over-charges images 5-8x so reasoning/tool results get evicted"); F3 lenient world-model parser, game_over no longer wipes the world model; F13 animation frames exposed in the sandbox — "the only change that has ever moved the hidden leaderboard (3.20 → 3.71) … A harness-authored per-turn TEXT summary of those same frames did not transfer (2.57). Frames yes, narration no."; F19 all-frames contact-sheet image; F2/F5/F7 (structured action results, HUD-masked change detection, effect ledger) shipped off after a "regression hunt". His calibration: "10 to 15 on the public … translates to three to five on the hidden … at least 40 levels on the public and my record was 52."

**U4AR/qwen38-arc3-rl** (GitHub, updated 09-24), https://github.com/U4AR/qwen38-arc3-rl — GRPO-style LoRA RL of Qwen3.8-27B through the Duck harness on 2×H100, reward = level solved × token bonus, 5 train / 20 held-out games. `results/REPORT.md`: baseline 0.42 levels/episode (ARC 1.62); run 3 collapsed at iteration 2 (KL 6.4); commit 09-24: "token-matched A/B (update 1 vs Terse: no significant difference, p=0.71)". No adapter beats the start. Side datum from `train_history.jsonl`: ~152k generated tokens/episode gave 1.73 levels/episode on the 5 train games vs 0.80 at ~63k — 2.4× tokens → 2.2× levels on easy games with the 27B (a different regime from our wall-clock elasticity 0.2; noted, not reconciled).

Other kernels this week are byte-copies of keith V14 / "Anim Base" (our own anim-patch family) or unscored scaffolds.

### 1.4 Papers and datasets

arXiv API `all:"ARC-AGI-3"` by date (09-27): one paper since 09-15 — **Scaling Discovery through Test-Time Communication** (09-17, https://arxiv.org/abs/2609.21032 ): k communicating frontier agents match 4k independent ones; frontier compute. Everything else is August or earlier and frontier-only: Twin (https://arxiv.org/abs/2608.14490 , 179/183 levels), Tycho (2607.28287, 100 %), PRO-LONG (2607.20064), Rodionov (2607.15439: at max reasoning the plain textual agent is already at 99 % RHAE — scaffolds unnecessary for a strong model). No paper reports a level gain from training an open model on ARC-AGI-3. NVIDIA AVO (blog 08-21) is Opus 5 + closed code.

Hugging Face API (09-27): no new ARC-3 model since 07-21 (`ericmao/arc-agi3-qwen36-grpo`, card empty). New datasets: `ritwika96/arc-agi-3-procedural-games-v2` (09-27; 330 executable games, 2,640 levels — author-**deprecated**: "matches public action horizons but not public induction difficulty"), `guanning/arc-agi-3-schema-traces-gpt56-xhigh` (09-21; frontier trajectories with reasoning on the public 25), `AgentNativeResearchLab/arc-agi3-{kimi-k2.7,codex-gpt5.6sol}-<game>` (08-30, CC-BY-4.0, reasoning + code per action). Human data remains the 342 replays (https://arcprize.org/blog/arc-agi-3-human-dataset ).

**Answer to "what explains 8.7 → 20.5"**: nothing citable. Circumstantial evidence points at the model side (THK's fine-tuning record; the field's consensus that harness layers are exhausted; xz's "not doable with the base model") plus token allocation. It is not a public ingredient.

## 2. Experiments not yet closed, ranked by gain × P / cost

Base for reads: public-25 levels 34-40 (rig 34), Kaggle base family 36-40; two-wave rule ≥ 45 step / ≤ 42 dead.

| # | experiment | expected LB gain | P | cost | rank score |
|---|---|---|---|---|---|
| E1 | Oct-1 absorption of a released ≥ 15 kernel (LHS most likely) + our composition | +10-15 | 0.5 | 2 reads + 2 slots | highest |
| E2 | Fly Scott's agentfix stack (F1/F3/F13/F19 + c16-ctx16k) on our serving, byte copy first | +1-2 | 0.5 | 1 read + 1 slot | high |
| E3 | Pipeline-harm control: a LoRA trained on non-ARC text with the same recipe, served and read | decides E4-E6 | – | 1 leg + 1 read | high (gate) |
| E4 | Hinted self-play SFT (privileged-information distillation on our own brain) | +1-3 lv/game → +2-4 LB | 0.25 | 3 rollout reads + 1 leg + 1 read | medium-high |
| E5 | Outcome-contrastive pairs (built) with the §3 kill test first | +0.5-2 | 0.2 | 1 read (kill test) + 1 leg | medium |
| E6 | Context wipe + fresh draw for games at 0 levels after 40 min (built 09-20, never read) | +0.5-1 | 0.35 | 1 read | medium |
| E7 | E4 on arc-interactive (249 MIT games) for out-of-distribution game diversity | adds to E4 | 0.2 | +2 rollout reads | low-medium |
| E8 | Frontier-trace SFT (guanning / ARA traces converted to our format) as a contrast arm to E4 | +0-2 | 0.1 | 1 leg + 1 read | low (07-31 deliberation −18.9 %) |

**E1 — absorption.** A 20-point agent clears ~2 levels deeper on many games; convexity makes that 5× our score. Recipe: Track D bundle, byte copy first, then "their agent + our serving" / "their model + our fixes"; select by config mean over ≥ 3 draws. Read: the byte copy reproduces their public score ± 2. Kill: needs > 96 GB or > 9 h. Counter: 4,000 copies make the final a lottery around that kernel; only composition + mean-selection separates us.

**E2 — Scott's stack.** Levels, not efficiency: F1 stops the trimmer evicting reasoning and tool results, F3 stops wiping the world model on death, F13/F19 give the model the intermediate frames that decide push/timer games (his only hidden-verified mover). Recipe: notebook pulled (scratchpad), mount our datasets, run the public 25 offline. Read: ≥ 45 levels twice, then one slot; hidden ≥ 4.5 keeps it. Kill: ≤ 42 twice or hidden < 3.6. Counter: our 07-21 anim-metadata arm read 0.81 (n=1); 5.19 is his best of several draws; his 16k window is below the 24k we killed on KV thrash — fly his exact profile, do not cherry-pick.

**E3 — pipeline-harm control (before any more training).** SFT on own winning turns lowered held-out NLL 20 % and levels monotonically with steps (34 → 31 → 29; ft09 4 → 1). Better fit + worse play + monotone in steps is also the signature of a damaged merge or a draft-head mismatch (the NEXTN/MTP head stays base while attention moves; acceptance 64.8 % after tuning, base unrecorded). Recipe: same LoRA recipe and steps on ~5k generic chat/code records, merge, serve, read; plus step-199 vs base with MTP off. Read: control ≥ 34 rig levels → pipeline clean; ≤ 31 → every training read so far was confounded and the fix is engineering. Cost: one leg + one read. Three lanes (E4/E5/E8) hang on it.

**E4 — hinted self-play SFT.** The failure is early goal judgement (Makarov, P3.1, our A2). Our own brain, told the mechanic of a public game (from the 342 human replays and our all-25 decodes), reaches levels it never reaches unaided; record those lives; train **with the hint removed** so the model learns the judgement, not the hint. On-policy data keeps the deliberation signature (the 07-31 teacher distillation compressed it −18.9 %), and it supplies what SFT-v2 lacked: only 2,378 of 44,811 corpus turns are progress turns, nearly all on levels 1-2. Recipe: one-paragraph hint per game (goal, controls, what kills), 2 hinted rollouts of the public 25 (2 × 2.2 h), keep lives clearing level ≥ 2, strip hint references (regex + drop turns that quote it), one leg (~1,500 records at 25 s), merge, serve. Read: the 5 never-hinted games (cn04/ka59/re86/sb26/tu93) ≥ base 10 levels **and** public 25 ≥ 45. Kill: held-out ≤ 8 (memorisation), no-action rate > 5 % (743319), or hinted rollouts themselves < 55 levels (the brain does not act on hints; our carry/knowledge reads were flat).

**E6 — fresh draw for zero-level games.** Outcomes are set in the first minutes (P3.1: 17/25 crackable, 5-8 per run); a game at 0 levels at minute 40 spends 60 % of its clock defending a wrong hypothesis. Wipe its history (state kept, no engine RESET) for a new T=0.6 draw. Recipe: the 09-20 wipe-restart code, trigger = 0 levels at ≥ 40 min. Read: ≥ 45 levels and ≥ 9 games cracked. Kill: ≤ 42 or fewer cracked games. Counter: Scott and Makarov found no early stuck signal that beats waiting.

**E5** is §3. **E7** adds out-of-distribution games to E4 (arc-interactive: 249 hand-written games, 103 verified solvable levels in our repo; the author-deprecated `ritwika96` set shows synthetic games miss public induction difficulty). **E8** only as a contrast arm: frontier traces re-rendered into our format.

Not proposed (closed here): more prompt/perception hints (P3.1, Makarov), 64k context, lower temperature (P3.1), GRPO on Kaggle (U4AR collapse on 2×H100; AAAAAtjc needed an H200 node), DeepSeek V4 Flash, multi-agent communication.

## 3. Adversarial read of the outcome-contrastive plan

What is built (PLAN-flashnext-single-card-lora.md, commits 5aa7bdd/5a99bd5; smoke PASS 09-26: 689 pairs, base pair-accuracy 0.625, ~70 steps per 10.5 h leg).

Ways it fails:
1. **The negative is not the decision.** In timer games the "turn before GAME_OVER" is the last of many innocent moves; in patrol games it is textually identical to a clearing move elsewhere. A length-normalised NLL margin then learns surface correlates (phrasing, length, tool-call shape). The base already prefers chosen turns (0.625, +0.07 nats); the margin can be met by drifting away from "dying-life style" without changing any action.
2. **Different prompts on the two sides.** Chosen turns come from other lives, so this is not a same-prompt preference: lowering nll_c is SFT on winning turns (read: 34 → 29) and raising nll_r is unlearning inside losing-life contexts; both can be satisfied by favouring long clearing-life histories the model never sees in a hidden game's first minutes, where the score is decided.
3. **Depth mismatch.** 764 pairs over 36 game-levels, dominated by levels 1-2; the score is convex in depth and our loss is at levels 2+, where the corpus holds almost nothing.
4. **The pipeline confound (E3).** If merge/MTP costs 3-5 levels by itself, the ≥ 40 gate cannot pass whatever the signal, and the lane closes for the wrong reason.
5. **Handoff collapse.** Pushing down rejected turns whose tool call equals the chosen one pushes down the think→act boundary — 743319's mechanism. The current read does not monitor no-action rate.
6. **Budget.** 0.8 epoch is 70 steps; SFT had lost 3 levels by step 50.

Cheapest one-read kill test (no training, one 2.2 h public-25 run): **the death-list oracle.** Inject, per game and level, the harness-computed list of actions/positions that ended past lives there (from the 15,512 "died" turns) as a short "known fatal moves here" block — the ceiling of what the contrastive objective could teach. Pre-registered: levels ≥ 45 and deaths/game ≤ 0.7 × base → worth a leg; levels ≤ 42 with deaths down → avoiding death does not buy depth, close; deaths not down → the model does not act on the information, close. If it passes, the training read adds: no-action rate ≤ 2 %, a placebo pair set (rejected = random non-fatal turn from a dying life) the tuned model must **not** separate as well as real pairs, and E3's control before any level number is believed.
