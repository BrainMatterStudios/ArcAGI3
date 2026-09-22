# Review 2026-09-20 — the field moved; what our path to a high finish now looks like

Written 2026-09-20 (Sunday) from: the memory record and the 09-12 plan, the submission ledger, a
fresh Kaggle leaderboard pull (`leaderboard-2026-09-20.csv`, 3,188 teams), Tong Hui Kang's
per-day leaderboard history (arc3.huikang.dev), the competition forum, the public kernels and
models tabs, the Hugging Face API, and three memory-blind research agents (external field,
external methods, and a code-reading strategist who was forbidden from reading our docs).
Every number below is from one of those sources; nothing is carried from earlier notebooks.

## 1. Where we stand (verified)

| item | value | source |
|---|---|---|
| our best public draw | 4.31 (sub 56080757, yield900 draw 1, 09-07) | ledger + CSV |
| our rank today | **83 of 3,188** (was 41 on 09-11) | CSV |
| our config means | v4 byte copy 2.85 (n=4, sd 0.35); yield900 3.46 (n=4, sd 0.86); pooled family 3.20 | ledger |
| last submission | 09-15 (Track D live rehearsal, 3.21). **09-16 → 09-20 unused: 5 slots** | ledger, CLI |
| teams ≥ 4.31 / ≥ 5 / ≥ 6 / ≥ 8 / ≥ 10 / ≥ 15 | 85 / 37 / 23 / 9 / 6 / 3 | CSV |
| top 6 | Tufa 18.81, NVARC3 16.07, Lord Han Solo 15.60, Franzen 13.12, Yi-Chia Chen 12.88, Ludvig & Wang 11.64 | CSV |

Progress since the 09-12 plan, by step: step 0 done; step 1 (release watch) built, baseline 09-12,
diff run today (no top-team release yet); step 2 diagnostics done (oracle probe negative twice,
prefix caching closed); step 3 (bundle-agnostic runner + serving transplant) **done and live-legal**
(June-winner harness on Flash-Next: 39 levels in a commit run, 3.21 on the scored rerun, 09-15);
step 4 (wipe restart at the wall) built with unit tests and a real-engine dry run, **never wave-tested**;
step 5 serving riders **measured and closed** (calls saturate at ~70-73/game, live 2.94 / 2.71 in band);
step 6 (model-axis serving gate) not started; steps 7-9 are the October plan.

## 2. The field moved between 09-12 and 09-19 — and it was not variance

Tong Hui Kang's day-by-day history (every submission, best-so-far shown when it improves):

| team | trajectory | shape |
|---|---|---|
| Tufa Labs | 1.62 (08-08) → 4.71 (08-28) → **11.04 (09-06)** → **18.81 (09-13)** | two discrete steps, 2.3x then 1.7x |
| NVARC3 (NVIDIA) | first sub 3.32 on **09-06** → 5.96 → 6.17 → 7.69 → 8.40 (09-11) → 11.04 (09-16) → 16.07 (09-19); 15 subs total | monotone climb, new best on 8 of 15 subs |
| Lord Han Solo (solo) | 4.99 (08-23) → 5.04 (09-09) → 6.43 → 8.44 → 8.84 → 9.81 → 9.88 → 11.54 → 15.60 (09-19) | **a new best every single day 09-12 → 09-19** |
| Daniel Franzen | 7.63 (09-05) → 11.59 (09-16) → 13.12 (09-17); four sub-90-minute runs 09-12..14 | step after a burst of short runs |
| Yi-Chia Chen | 1.60 (08) → 3.24 (09-12) → 4.79 in a **2 h 55 m** run (09-17) → 12.88 (09-19); 6 subs total | step; the fast run says a very different agent |
| Ludvig & Wang | 4.86 (09-09) → 5.41 → 6.18 (09-17, 5 h 39 m) → 11.49 (09-18) → 11.64 | step |
| Tong Hui Kang | 5.13 (09-08) → 6.65 → 7.38 → 8.72 (09-16) | climb |
| Ebi | 4.90 (09-10) → 8.68 (09-12) | step |

The identical-bytes public notebook family (Tufa duck harness on Qwen3.8-Flash-Next NVFP4, our
base) draws 2.5-4.5 per run; its best public score across 34 users is 4.5 (Kaggle Models tab).
Nobody in the top 6 is inside that band, and none of them moved by one lucky draw: Lord Han Solo
improved on eight consecutive days, NVARC3 on eight of fifteen submissions. Those are engineering
curves, not lottery tickets. The most-copied public notebooks ("Duck Qwen3.8 Anim Base", 251 votes;
"Duck Qwen3.8 (Tuned)", 135 votes; "duck-harness-fast-eval", 27 votes) are **byte-identical or
3-line variants of keith V14** — our exact base. The public field has nothing above V14.

CPMP (NVARC3) on the forum, 2026-09-20: "we did not see any leaked solution … when some teams get a
high score, here Tufa Labs, other teams start catching up." Fususu (#11): "I think they might have a
finetuned model." Scott Le Grand: a harness change that gives more clock to games that reach L2+ took
his local public-25 score 7.6 → 13 but the leaderboard slightly down — "the hidden games are harder."

What the top-6 rosters have in common: Franzen (ARC-2024 winner, test-time training), Yi-Chia Chen
(GRPO / gpt-oss serving kernels), Tong Hui Kang (fine-tuning), NVARC3 (NVIDIA's AIMO team, training
infrastructure), Tufa (a research lab). Public fine-tunes already exist as proof of feasibility
(HF `ericmao/arc-agi3-qwen36-grpo`, `-sft-v3`: LoRA on Qwen3.6-27B via TRL, 2026-07-21).

## 3. Milestone 2 — the facts that set the calendar

* Open-source deadline **2026-09-30 23:59 UTC** (staff thread 713634; not "Oct 1"). Ranking is the
  public leaderboard at that instant. Prizes on Kaggle: $25k / $7.5k / $5k for the top 3 *who publish*;
  a non-publisher is skipped. Whatever is published must include every dependency the notebook needs
  — a fine-tuned model must be published with it (rules text quoted by Tong Hui Kang, 08-27).
* Milestone-1 precedent: Tufa published at ~22:00 UTC on the day (kernel + code dataset; kernel
  Apache-2.0, code MIT); "very unstable, 0.7-1.3" per Cottaar. Tufa's GitHub duck-harness repo has
  **zero commits since 08-01** — whatever produced 18.81 is not in public view.
* Expect: releases land in the last two hours of 09-30 UTC. A byte copy needs ~3 h to commit-run and
  9 h to score, so the first scored copies appear around 12:00 UTC on 10-01.

## 4. What the research says about *how* the top plays (external, memory-blind)

Everything ≥ 78 RHAE off-Kaggle uses a frontier model, but the mechanism is consistent across every
result and it is the mechanism, not the model, that transfers: (a) persistent, *searchable* memory of
verified transition facts (Strands: Opus 5 30 % → 99.95 % by adding a grep-able log; PRO-LONG +18 pp;
Rakha on the forum: memory helps only when it stores verified facts); (b) code execution with an
executable model of the level that is verified by exact replay before actions are spent (OPINE, Tycho,
Twin, Executable-WM); (c) plan-then-execute with mismatch detection; (d) retained reasoning across turns
and compaction instead of truncation (OpenAI 13 → 38 %). What does not transfer: per-game routing,
strategy libraries, multi-role pipelines at 5x calls, "think more".

Our own record on the same ideas (all measured on this brain): executable models are green on their
own level and 0-45 % on the next (they memorise geometry); the oracle probe showed the brain cannot
execute even a handed, engine-verified plan (0/5 x 3 at 3x budget); carry/compaction was flat; prompt
knowledge does not take. Under a fixed brain, the harness ceiling we measured is ≈ +0.3-1.0 LB.
That is exactly why the top-6 curves point at the model, not the loop.

## 5. Where the score is, in order

1. **Absorb on 09-30/10-01 (P ≈ 0.65-0.75 that at least one top-3 kernel is published and
   Kaggle-runnable).** This is the only event in the next six weeks that can move us from 3.2 to
   double digits. Everything else is preparation for it or composition on top of it.
2. **Compose on top of the release in October** — the transplant kit already exists for
   "their agent + our serving"; the same kit does "their agent + their fine-tuned model" (byte copy) and
   "release A's harness + release B's model" (two-bundle mount). Copiers will fly byte copies; the
   differentiation is composition read on a held-out instrument.
3. **Select the two finals by config mean**, never by public max (private is locked per run, no rerun).

The in-house lane's remaining items (wipe-restart wave, yield900 draw 5, KV riders) are each worth
≤ +0.5 on a 3.2 base and ≤ +0.5 on a 15 base; they are not what decides the finish. They stay only
where they compose with a release for free.

## 6. Decisions and the calendar (see §7 for the reasoning behind each)

_(filled after the memory-blind strategist and the ingredient hunt return — see §7-§9)_

## 7. The memory-blind code read (strategist forbidden from reading our docs) — and what our record says

The strategist read the live harness source and mined the 09-09 rig run (1,419 requests, vLLM
Prometheus deltas). Findings that are new or sharper than what we had:

* **A request is ~20k prompt tokens (mean 20,445, p90 25,542) and only ~6 % of it is evidence.**
  Breakdown of the latest snapshot per game: user prompt 31 % (2,657 of ~2,828 chars are the same
  static instructions, ~7 copies per window), prior-turn reasoning 30 % (re-sent because the server
  runs `preserve_thinking: true`), system 18 %, prior tool-call code 11 %, tool results 6 %. Every
  historical user turn also carries a 256-px PNG whose token count the trimmer estimates as
  `len(base64)/3` ≈ 1,182 "tokens" vs ~64-300 real.
* **The throughput ceiling is KV footprint, not prefill**: decode 21,514 s vs prefill 2,297 s; at
  ~20k tokens per sequence the 5 GiB cache holds 3 of the configured 8 seqs. Cutting the prompt to
  ~8k lets the same cache hold ~7. This is the mechanism behind our "87 % queue" number.
* **49 % of requests act on nothing** largely because every python call spawns a fresh interpreter
  and re-reads the whole state JSON (973 of 1,414 tool calls re-`def` helpers; the shipped
  `bfs_path`/`diff_frames` were used 0 times); the prompt tells the model code is not saved.
* **Memory is a regex on optional prose** (median assistant content = 0 chars → only 42 % of user
  prompts carry a world model) and it is blanked on `game_over` as well as on level change.
* **20 % of turns are cut by the 60 s yield mid-investigation**, each re-entry paying a full prompt + image.
* 9 of 25 rig games spent >2x the human baseline on an uncleared level with no loop-breaker.

Its ranked harness changes: (1) context diet with compaction not truncation; (2) persistent sandbox
namespace + harness-written verified-transition ledger, never wiped; (3) multi-action turns and a sane
yield; (4) stuck detector with systematic probing and level RESET; (5) progressive clock allocation
(last; the forum says it hurt hidden). Its stacked estimate: +0.8-1.2 levels/game → LB ~7-10.

**Reconciliation with our measured record (this is where the estimate has to come down):**
* We have already bought calls two ways and read the conversion: KV 10 GiB + MTP off = **+30 %
  calls/game, levels 36-40, live 2.94 / 2.71 — flat**; budget 3x = **elasticity 0.17-0.21**
  (56 vs 41 levels at 3x calls). Doubling calls by a context diet therefore buys ~+15-20 % levels,
  i.e. **+0.5-0.7 LB on a 3.2 base**, not +1.5-3. The strategist did not have those waves.
* The "window shrink is catastrophic" result (ctx12 = 12 levels, ctx16 = 21) is NOT a counter-
  example to the diet: those arms shrank the *window* while keeping the boilerplate, so history fell
  to ~1 turn. The diet keeps the window and removes the boilerplate. It is untested.
* Stripping retained reasoning cost −28 % calls (nr16: +46 % completion tokens) — so the diet must
  keep the last 1-2 turns of reasoning verbatim, exactly as the strategist proposes, and read the
  completion-tokens gate.
* The lean-history graft was shelved on 09-12 because "92 % boilerplate did not reproduce (59-66 %)";
  the new per-role breakdown (94 % non-evidence *including* reasoning and images) is a different
  and better-founded figure, but the conversion is still capped by the elasticity above.
* Persistent namespace + ledger memory: our A1/A2 arms tested *model-written* notes and carry (flat,
  zero uptake). A *harness-written* transition ledger is different in kind and was never run. The
  oracle probe (0/5 x 3) says the brain cannot execute a handed plan; it says nothing about whether a
  handed effect table stops it repeating no-ops. Cheap to build, honest P(step) ~15-20 %.

Net: the in-house harness pack is worth about **+0.5-1.0 LB on our base** and, more to the point,
it is *loop-agnostic* enough (prompt size, sandbox lifetime, ledger, yield) to compose with any
duck-descended release. That is its real value in October.

## 8. Was there a public ingredient behind the mid-September jump? No.

A memory-blind agent ran ~40 queries (Hugging Face API by createdAt/lastModified, arXiv, GitHub API,
PyPI, Kaggle CLI and pages, web search). Findings, all verified by fetch unless marked:
* No new base model fits 96 GB: DeepSeek-V4.1-Flash (09-10, 510 GB) and GLM-5.3-Flash (NVFP4 204 GB)
  do not; the fitting families are unchanged (Qwen3.8-27B / Flash-Next / Gemma-4 / Nemotron-3.5 /
  gpt-oss-120b). Official Qwen: nothing for text since Flash-Next (08-24).
* Zero new ARC-AGI-3 checkpoints or RL corpora on HF between 09-01 and 09-20. The only public
  post-training attempt in the window (`yuran986/arc-agi-3-agent-post-training`, GRPO on Qwen3-8B,
  pushed 09-18) reports zero level completions.
* Serving stack: `nvidia/Qwen3.8-Flash-Next-NVFP4` committed "Fix MTP serving metadata" on 09-05;
  vLLM v0.29.0 (09-09) made Flash-Next NVFP4 + MTP official; SM120 MTP acceptance-collapse bug
  #55357 still open. The public notebooks on this same stack still draw 4-4.5, so it is not the 2x.
* Tufa: last research post 07-18 ("Scaling Reinforcement Learning to the Stars"); duck-harness repo
  untouched since before 08-01. NVARC3's lineage is "Workspace Optimization" (arXiv 2605.09650, May)
  + `NVIDIA/dream-team` (multi-agent executable world model, 38.4 % public-25 with a frontier model).
  Franzen, Lord Han Solo: no public artifact. Lord Han Solo is an unknown solo engineer (Białystok),
  68 submissions, nothing public.
* Ranked explanations: (1) private harness/model work cashed in ahead of the 09-30 milestone,
  (2) best-of-N order statistics on a slowly rising mean (explains the daily ladder),
  (3) in-house fine-tuned/RL Flash-Next or 27B (plausible, no public evidence yet),
  (4) serving step (real but insufficient), (5) new base model (refuted), (6) variance (insufficient).
* Public-25 → LB divergence is large and one-directional (22.3 local → 5.4 LB; 17.3 → 5.2;
  15.7 → 7.4): the public 25 are not the instrument that separates 5 from 15.

Consequence: **there is nothing to transplant before 09-30.** The ingredient becomes visible only when
the milestone winners publish. Preparation, not hunting, is the September job.

## 9. Decisions (need Ahmed's go) and the calendar

**D1 — Resume a draw every day, starting tonight, with yield900 (svid 347926973).** Five slots
(09-16..20) went unused against the standing rule. Each unused day is a locked private-set draw we
never get back; yield900 is the fallback final (n=4 mean 3.46 vs v4 2.85) and every draw sharpens the
family mean the endgame selects by. Cost: zero quota (existing svid). Stop rule: none before 09-30;
from 10-01 the slot goes to the absorbed copy.

**D2 — READ 09-21/22 on Kaggle quota (3 commit runs): CLOSED as a step, KEPT as a rider.** v1 (32k) 37
levels = flat; v2/v3 (24k diet, with and without an admission cap) void on KV preemption thrash — at
5 GiB KV a shorter prompt lets a 4th sequence in whose decode overflows the cache, so calls/game fall,
not rise. Details and laws: `offkaggle/REGIME_WAVE_STATUS.md` "PACK CLOSURE". The v1 configuration is
the composable harness rider for October (persistent interpreter, notes kept through deaths, cheap
re-entry, one image per request, capped live-safe RESET).
**D2 (original) — BUILT 09-20 evening (see `CODE-READ-2026-09-20-harness-redesign.md` and the `keith_pack`
pre-registration in `offkaggle/REGIME_WAVE_STATUS.md`): `submission/_throughput_v1/graft_pack.py`
(15/15 unit tests, real-engine dry run PASS, runner loopback PASS), arm `keith_pack` in the rig, and a
staged Kaggle kernel `submission/_keith_copy/push_pack` (NOT pushed). What remains is only WHERE to read
it — Modal (~$14 for two waves) or Kaggle quota (~6 h) — your call. Original text of the decision:**
Build the loop-agnostic harness pack this week (09-21..25) and read it in Kaggle geometry.
Contents, in order of evidence: (a) context diet — static block moved to the system prompt, images
only on the newest user turn, verbatim reasoning kept for the last 2 turns and a 1-line harness digest
for older ones, trimmer calibrated from the previous response's `usage.prompt_tokens`, `max_tokens`
capped ~4k; (b) sandbox kept alive per game + harness-written per-level transition ledger (action,
board_changed, moved/appeared/disappeared, state hash) rendered as a short table, never wiped on
`game_over`, demoted (not deleted) at level change; (c) yield re-entry as a 1-line "continue" instead
of a full prompt + image; (d) the wipe-restart trigger already built. Gates before any level read:
mean prompt tokens ≤ 10k, calls/game ≥ 85 (from ~56), completion tokens/game ≤ 1.3x. Level read: two
waves per arm against the corrected bar (38.5 / sd 3.5), paired per game. Where: Kaggle commit runs
cost ~3 h quota each (4 runs ≈ 12 h) and the 09-26 → 10-02 reserve week must stay untouched, so the
waves either run on this week's quota or on Modal at ~$3/h (~$30 for 4 waves). Ahmed's call.
Expected value on our base: +0.5-1.0 LB. Real value: composes with any duck-descended release.

**D3 — Absorption war-room for 09-30.** The release window is the last 2 hours of 09-30 UTC.
Prepare now: (i) point `release_watch.py` at the 26 member accounts of the top-8 teams (kernels,
datasets, models) and run it every 10 min from 09-30 12:00 UTC; (ii) pre-write the go/no-go card:
license → stage → `diff` regime → pull their public output for the cost gate (levels, calls, tokens) →
commit run in Kaggle geometry → push the unmodified byte copy at the first slot; (iii) keep ≥ 30 h of
quota unspent and the rsna kernel schedule known; (iv) if the release runs a fine-tuned model, the
transplant kit mounts their model under their harness unchanged — do NOT re-serve on Flash-Next first.
Priority if several publish: highest public rank first; kill rule unchanged (draw 1 < 4.0 → next).

**D4 — October composition and selection (unchanged from the 09-12 plan, restated).** Copiers fly
byte copies and select by public max. We: (a) two-bundle compositions (release harness + best model,
release + the D2 pack) read on the rig before any slot; (b) select the two finals by config MEAN;
(c) no per-game routing, no strategy libraries, no multi-role pipelines — all refuted publicly and
privately.

**Honest target.** First place is not reachable by Nov 2: the leader is at 18.8 with training
infrastructure and a three-month head start, and the top-5 line is already ~13 and rising. What is
reachable: with an absorbable top-3 release, 10-16 in October and a top-10 finish, top-5 if the
composition lane beats the copiers' mean by ~1; without a release, 3.5-4.5 and rank ~60-100.

| date | action |
|---|---|
| 09-20 (tonight) | D1: yield900 draw at the next slot |
| 09-21..25 | D2 build + gates + 2 waves/arm; daily draws continue |
| 09-26..30 | reserve week: no fresh commits, ≥ 30 h quota held; watch cadence raised 09-30 12:00 UTC |
| 09-30 20:00-24:00 UTC | war-room: stage, diff, cost gate, commit run of the strongest release |
| 10-01 first slot | unmodified byte copy, draw 1 (with go) |
| 10-02..20 | draws 2-3 by the kill rule; compositions on the rig; second release if any |
| 10-08 → 11-02 | select-by-mean endgame; every slot a surviving config |
