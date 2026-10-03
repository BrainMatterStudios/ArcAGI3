# Milestone-2 releases digest (2026-10-03)

Sources read first-hand unless marked. `$S` = `/private/tmp/claude-501/-Users-ahmed-Documents-ArcAGI3/4d7d4f42-bb27-4b02-a442-8a405f4279ce/scratchpad`.
Tags: **[V]** verified in a file or log I read; **[W]** read by the web sub-agent in a browser, not re-read by me; **[I]** my inference; **[U]** unverified.

## 0. Four corrections to the brief

1. **The 34-minute commit run is a demo, not the scored regime.** Outside a competition rerun the notebook plays 10 of the 25 public games for 25 min each; in the rerun it sets `concurrency = 120` and `max_runtime_s_per_game = 532*60` (notebook cell 16; `$S/franzen/cell16_code.txt`). His scored run already uses 532 of 540 minutes. "Give it more time" is not available. [V]
2. **A copy is worth about 27, not 31–36.** Franzen's own leaderboard score is 27.89 (rank 181). Teams whose single submission came after the release: n = 35, mean 27.4, sd 2.7, max 32.3. The 32–36 group is the best draw of several hundred copying teams (182 teams sit at or above 27.89). (`$S/web/lb/*.csv`, pulled 07:58 UTC.) [V] A forum count gives mean 25.8, sd 3.9 for single-shot copies. [W]
3. **The third winner is rellik13 (Lohit Siriki, 22.53), not Tong Hui Kang.** THK published a fine-tuned model and a comparison table, but no notebook or harness. [V model files; W for the winners post]
4. **≥ 40 is about +13 points over a copy's mean,** roughly 4 sd of a single draw. None of the cheap compositions below plausibly delivers that alone.

## A. Franzen

Patch: `$S/franzen/harness.patch` (10,085 lines, 16 files, +8,405 / −197 code lines; applies cleanly to our `june_stock`, so `june_stock` = Tufa `7652836`). Write-up: `$S/web/dafr-arc-agi-3-solution/WRITEUP.md`. Commit-run outputs: `$S/fr_out/` (serve.log, benchmark.json, request logs).

### A1. Serving regime, measured from his commit run

| Item | Ours (keith V14, vLLM) | Franzen (SGLang Pennyroyal v2.5.3) | Evidence |
|---|---|---|---|
| Target weights on GPU | NVFP4, 74–82 GiB | Intel AutoRound W4A16, 69.85 GB | serve.log:47 |
| Draft | built-in MTP | separate albucino INT4 MTP, 3.79 GB, 3 steps, strict accept (thresholds 1.0) | serve.log:58; cell 12 |
| KV cache | bf16, 5 GiB = 105,202 tokens | fp8_e4m3, **1,011,264 tokens** in 11.58 GB | serve.log:61 |
| Context (server / harness) | 32,768 | 139,264 / 131,072, 12,288 reserved for output | cell 4, 12 |
| Running streams | 3 running, 20 queued | mean 8.9 running, **queue 0.01** | serve.log, 991 decode lines |
| Aggregate decode | 235 tok/s | mean **671**, p90 833, peak 946 tok/s | same |
| Speculative accept length | ~60 % acceptance | mean 2.67 tokens (accept rate 0.56) | same |
| Prompt tokens served from cache | n/a | **94.2 %** (32.2 M of 34.2 M) | 616 prefill lines |
| Requests per game | 56 per 132 min | 53 per 25 min | request logs |
| Prompt size per request | ≤ 31k | mean 63k, every game reached 114–119k | request logs |

Serving patches beyond Pennyroyal: Mamba checkpoint retention (keep only the end-of-prefill state, refresh its LRU slot), speculative-state memory accounting fix, low-M BF16 GEMM, shard prefetch, Marlin scale dtype fix (WRITEUP §1). The PLE table (95 GB BF16) lives in host RAM.

### A2. Harness mechanisms that are switched on (cell 4 env block)

| Mechanism | What changed vs stock | Patch lines |
|---|---|---|
| **Long raw history** | Window 32k → 128k. History cap 30 → 150 assistant messages. No summaries, and the stock world-model notes are turned **off** (`ARC3_MEMORY_SECTIONS=off`). Thinking is kept in history. | 1484–1565, 2729–2735 |
| **Trim hysteresis** | When the prompt hits ~118k, drop down to ~59k in one cut instead of shaving every turn. One cache invalidation per ~59k tokens of new context. | 1504–1550 |
| **Calibrated token estimate** | Chars-per-token taken from the server's own `prompt_tokens`; images counted by patch size (402 tokens at 10×). Stock over-counted text by ~40 % and so evicted early. | 4004–4075 |
| **Priority gate** | All 110 games start at once; only 10 hold a server slot. A game keeps its slot until its next trim, then re-queues by `P = (A+B)·C`: A = level × efficiency, B = value of later levels (8/7/5/0 by levels left), C = decay in actions and tokens spent on the level (fitted on 725 level attempts). B fades to zero over the last 20 % of the run. | 261–400, 3219–3360, 6942–6985 |
| **Turn yield in tokens** | Turn ends after 2,048 generated tokens (was 60 s of wall clock), history preserved on yield and on read timeout. | 1469–1475, 2095–2110 |
| **Persistent functions** | Functions the model defines are re-created in every later sandbox call for the whole game. | 3541–3615, 9690–9996 |
| **Perception** | Image scale 4× → 10×; a diff image after each acting turn; the fatal frame after a death; animation frames and a text timeline exposed as Python variables; `frame_diff()` object-level diff. | 7664–7944, 8875–9526 |
| **UNDO** | Stock advertised ACTION7 but refused to execute it. Now executable as `UNDO`. | 1–54 |
| **Guards** | Batch stops at the first action that changes nothing inside a 4-cell border; a second action after a no-op is refused (from level 2); no acting after death or level-up (uncatchable by `except Exception`; the stale-state refusal is catchable). | 8069–8130, 896–950 |
| **Prompts** | Game-over explanation and diagnosis recipe, level-transfer guidance, action meanings, stale-outcome labelling on re-prompts. | 401–725 |
| **Tool output** | 1,024 → 3,072 tokens, middle truncation, one-line action echo. | 6033, 8082 |
| **Startup safety** | One warm-up RESET before the server is up (Kaggle's 15-minute rule); 900 s first-request grace. | 8041–8052 |

Tried and left off (WRITEUP §6): summaries, structured world-model variants, death ledger, repeat-state guards, composite animation images, pace-adjusted priorities.

### A3. Why the commit run takes 34 minutes

About 9 min to boot, then 10 games × 25 min on 10 streams. In that run: 40 levels on 10 games (4.0 per game), mean score 36.6, 885,700 generated tokens (588 tok/s), sb26 won 8/8 (`$S/fr_out/summary.txt`). [V]

### A4. What accounts for 4 → 28

Franzen publishes no ablation numbers ("It does not attribute a measured score gain to a single mechanism", CONFIGURATION.md [W]). Three independent readings:

1. **Equal tokens, better harness.** His demo spends ~95k generated tokens per game, the same as our base (2.24 M / 25 = 90k). On the same 10 games our wave cleared 25 levels (`offkaggle/REGIME_WAVE_STATUS.md:820`); his cleared 40. That is 1.6× the levels at equal tokens, from context, perception and tools. One wave each, so indicative only. [I]
2. **More tokens.** 671 tok/s × 532 min ÷ 110 games ≈ 195k generated tokens per game in the scored run, about twice ours. [I] In his demo, level clears arrive at a steady rate in tokens: 10, 21, 31, 39 levels cleared by 20k, 40k, 60k, 80k tokens per game (benchmark.json). He says the same: "scores still improving near the end of runs". [V]
3. **rellik13's score ladder** is the only public step-by-step record (`$S/web/rellik13-m2/WRITEUP.md`): 3.81 Flash-Next on vLLM (our position) → 6.42 SGLang → 7.14 49k context → 9.96 solved-level memory → 13.40 object segmentation and sandbox → 14.49 UNDO, game-over text, animation → **22.53 FP8 KV cache plus 57k history, no prompt change**. Single runs, noisy by his own account.

My ranking of causes: (1) the 1M-token FP8 KV pool with prefix caching, which makes 100k+ histories and zero queueing possible; (2) keeping the game's own history instead of evicting it; (3) UNDO, animations and 10× images; (4) priority scheduling. Our own audits already pointed at (1) and (2): 87 % of each call was queue, and eviction was the measured loss.

## B. Lord Han Solo and Tong Hui Kang

### B1. LHS (best 23.84)

His bundle is not a patch but a re-generated TAAF bundle from a private fork (commit `ca1bd02`, not in Tufa's public repo; `$S/lhs_ds/git_status.txt`). About 7,000 changed lines; `tool_agent.py` rewritten (1,745 lines).

| Area | LHS | Evidence |
|---|---|---|
| Serving | vLLM nightly `e975732` with overlays; mixed NVFP4/FP8 checkpoint with built-in MTP head, 3 draft tokens, 32k draft vocabulary; fp8 KV; fine-grained prefix cache with Mamba state kept across turns; `embed_tokens` (1.18 GiB) pinned in host RAM; vision profiling capped to the grid image | `$S/lhs_ds/setup_cmd_0.txt:25–125, 505–548` |
| Pool and speed | KV pool 1,417,100 tokens, 14 streams, peak 1,135 tok/s | THK table `$S/web/tonghuikang-franzen-fork/kaggle/SUMMARY.md` (not re-measured) |
| Context | Server 147,072; harness 127,488; trims down to 81,536 | `configs/inference.json` |
| Budget | Fixed 3,918 s per game, 14 at a time (8 waves over 110 games). No priority scheduling. | `preamble.txt` |
| Tools | `save_module` / `load_module` with regression tests that must pass before a module is replaced; a `plan` string stored with every action; whole-game `history`; `game_overs` list; animation readings (tween, path, blink) | `inference/agent/prompts.py:70–125` |
| Prompts | Rewritten system prompt that states the scoring rule; strategy-audit block once a level has used 25 % of the game's time; reasoning effort `xhigh`; image scale still 4× | `prompts.py:11–46`, `solver.py:239` |

His own verdict: "The key observation was that the score follows the number of turns each game gets" and "I cannot confirm that any of these changes improved the score." [W]

### B2. THK (20.53)

No notebook, harness or write-up is public. [W] The model's own files give the training recipe (`$S/web/huikang_model_small/training_run.json`). [V]

| Item | Value |
|---|---|
| Base | RadixArk/Qwen3.8-Flash-Next-NVFP4 @ `7b71922` (the same base as ours) |
| Method | LoRA rank 16 on attention **and expert MLPs** (`train_attn`, `train_mlp` true), 2.79 B adapter parameters, merged and re-quantized to NVFP4 |
| Data | 300 per-level transcripts (`corpus/<game>/<run>/lvNN.jsonl`) from 292 runs of **13 public games**: dc22 45, sk48 33, ka59 32, cn04 28, ls20 27, lf52 23, bp35 23, tr87 21, tn36 19, wa30 18, cd82 15, g50t 13, su15 3. Levels: lv1 94, lv2 186, lv3 14, lv4+ 6. Mean 49k tokens per sample. |
| Objective | Weighted next-token cross-entropy; 7.8 M unmasked, 4.7 M masked, 2.2 M vision tokens |
| Schedule | 99 steps (one per 65,536 unmasked tokens), lr 2e-4, one pass; loss 0.40 → 0.37 |
| Hardware | One NVIDIA B300 (268 GiB) on Modal; started 2026-09-30 04:20 UTC |
| Format | 84 GB: NVFP4 experts + BF16 dense; no PLE included (assemble with keithtyser's FP8 PLE via `assemble.py`) |

Not stated anywhere: whether the transcripts are only winning levels, which harness produced them, the masking rule. [U] Earlier versions v11–v14 follow the same recipe on 139–472 samples. He posted that he was 1st on 09-25, just after v12. [W] His datasets: `arc3-sglang-v0520` is a stock SGLang 0.5.20 wheelhouse; `arc-agi-3-games` is the 25 public games under 110 scrambled IDs, a load rig. [W]

## C. Combinations

Baseline for every read below: the Franzen copy on all 25 public games at proportional budget (`demo_excluded_games = []`, concurrency 25, 121 min per game; 2.2 h). Caution: public-25 does not predict the leaderboard (rellik13: 37 in practice → 9.98 live; our own law). Reads are for tokens, cache hits and levels at equal tokens.

| # | Combination | Gain mechanism | Kaggle recipe | Risks | Pre-registered public-25 read |
|---|---|---|---|---|---|
| C1 | Franzen + longer budget | none | — | Already at 532/540 min | **Closed.** |
| C2 | Franzen + more streams | Levels track tokens. LHS and rellik13 run 14–16 streams at ~1,150 tok/s peak against his 946. | Cell 12 `MAXREQ`, `CUDAGRAPH_MAXBS`, `MEMFRAC`; cell 4 `ARC3_MAX_ACTIVE_STREAMS`. ~5 lines. | His pool already runs 56 % full on average, 95 % at peak; more streams can evict prefixes and lose the cache. Only 4.25 GB GPU headroom. | Pass: harness-side tok/s ≥ +15 % with cache reuse ≥ 90 %. |
| C3 | Franzen harness + LHS serving | 40 % larger KV pool, 14 streams | Our transplant kit: replace cell 12 with LHS's setup command, mount his two datasets and model, set streams to 14. ~40 lines. | Different checkpoint (mixed NVFP4/FP8); vLLM prefix reuse depends on his overlays; image token accounting. | Pass: tok/s ≥ +15 % and cache reuse ≥ 90 %. |
| C4 | Franzen stack + THK's model | A tuned brain | Mount THK v15 + keithtyser PLE, run `assemble.py`, drop the launcher's `auto-round` assert, pass the NVFP4 quantization flag. 30–60 lines. | (a) NVFP4 as a *target* on Pennyroyal 2.5.3 is not documented [U] (Franzen says he ran it earlier). (b) FP8 PLE needs a loader that applies the scale, or embeddings are silently wrong. (c) Draft head was trained against the base; acceptance may fall. (d) **His training games are public games**, so only the 12 he did not train on are a clean read: ar25, ft09, lp85, m0r0, r11l, re86, s5i5, sb26, sc25, sp80, tu93, vc33. (e) No evidence it beats the base in an equal harness: he scored 20.5, the base scores 27 under Franzen. | Pass: levels on the clean 12 ≥ baseline + 5 at equal tokens, tok/s ≥ 85 % of baseline. |
| C5 | Franzen stack + our attention LoRA | A tuned brain without touching experts | The AutoRound checkpoint leaves `self_attn` and `linear_attn` in BF16 (`$S/hf/intel_README.md`), exactly the tensors our LoRA touches. Rewrite those tensors in a copy of his re-sharded checkpoint. In SGLang the separate draft is verified strictly, so MTP can stay on. | Tensor names and shard layout after his re-shard are unchecked [U]. Our adapters so far tie the base. Our corpus was played at 32k context in the old harness. | Gate 1 (15 min): accept length ≥ 2.3. Gate 2: held-out games ≥ baseline + 1 sd. |
| C6 | Franzen + pinned solved-level notes (rellik13) or LHS modules and audit | Evidence survives the 118k → 59k trim | One hook at level-up; ~60 lines | rellik13 measured +2.8 at 37k context; Franzen found summaries inconclusive at 128k; LHS could not confirm his own changes. | Pass: levels after the first trim ≥ baseline + 5. |

## D. What Tufa (52.5) and Yi-Chia Chen (48.1) likely have

No technical statement exists from either. [W]
- Tufa (Jeroen Cottaar, 09-23): will not share on 09-30, "fully committed to sharing our final solution when the competition ends". Their public repo has no commits after `7652836`. [V via `gh`]
- Circumstantial: on 09-09 the Tufalabs GitHub org forked `radixark/miles` and `verl` (RL post-training) along with vLLM, SGLang and flashinfer, with no visible commits. [W] They have 153 submissions.
- Yi-Chia Chen: declined to open-source "given the complexity of the process", 19 submissions. THK's guess is "a significantly better finetuned model". [W]

My reading [I]: the public harness-and-serving recipe tops out near 27–30 in expectation. A 20-point gap that survives on 19 submissions is unlikely to be more prompt work. A post-trained Flash-Next is the most probable extra ingredient. This is a guess, not a finding.

## E. Next experiments, ranked

| Rank | Experiment | GPU h | Kill criterion |
|---|---|---|---|
| 1 | **Baseline read of the Franzen copy on all 25 public games**, request logs kept. Gives tokens per game, cache reuse, levels-by-tokens curve, and ~70 cleared-level transcripts as training data. My expectation: 60–80 levels (our base: 39). | 2.4 | None; it is the instrument. If it lands under 50 levels, re-check the copy before anything else. |
| 2 | **C2 streams 12 and 14** in the same stack | 2.4 each | Harness-side tok/s gain < 15 %, or cache reuse < 90 %, or any OOM. |
| 3 | **Self-distillation in Franzen's harness (C5)**: train our attention LoRA on cleared-level transcripts from runs 1–2, 20 games in, 5 held out; merge into AutoRound; serve with MTP on. Honest limit: our single card OOMed near 7k tokens per record, and these transcripts run 50–118k; THK used a 268 GiB card. Needs a truncation scheme or rented memory. | ~8 (2 train, 0.5 smoke, 2.4 read, margin) | Accept length < 2.3 at smoke; or held-out games not above baseline by 1 sd at equal tokens. |
| 4 | **C4 THK v15 in Franzen's stack**, read on the clean 12 games | 0.5 smoke + 2.4 | Smoke fails to load or PLE check fails; or clean-12 levels < baseline + 5; or tok/s < 85 %. |
| 5 | **C3 LHS serving under Franzen's harness** | 0.5 boot + 2.4 | tok/s gain < 15 % over the better of runs 1–2, or cache reuse < 90 %. |

Not ranked, costs no quota: each leaderboard draw of the copy is about 27 ± 3, so repeated submissions drift toward 32–34 by selection alone. That lifts the public rank, not the private-set score, and the final picks two submissions.

Weekly quota is 60 h; this list is about 21 h. Runs 2, 4 and 5 can each move the score by a few points at most, which a single leaderboard draw cannot resolve. Only the model lane (3 and 4) has a path to 40, and its prior is weak: our tuned brains tie the base, and a public fine-tune rellik13 tried was no better per token and 35 % slower.

## Open items

- The sub-agent's browser left 12 untracked snapshot files dated 10-03 in `.playwright-mcp/`.
- Not read: ARC Prize Discord; X posts by Tufa or Yi-Chia Chen; LHS's write-up page (quotes are [W]).
- Who produced the 31.47 shown on Franzen's notebook page is unknown.
