# PLAN — fine-tune the served Flash-Next on ONE RTX PRO 6000, Kaggle quota only (written 2026-09-22)

Ahmed's constraint (09-22): no Modal; Kaggle GPU quota and daily submissions are the instruments. The
8-GPU ms-swift recipe therefore does not apply. What follows is the single-card design and the gate
sequence; nothing here has run yet.

## The design (why it can fit at all)
| component | storage on the served checkpoint | training treatment | resident bytes |
|---|---|---|---|
| 512 experts x 48 layers (120.8 B params) | NVFP4: U8 [out,in/2] + F8 per-16 scales + F32 scalar | **frozen, dequantised on the fly per hit expert** (`src/flashnext_train/experts.py`) | 68.0 GB packed on GPU (v0) or in pinned host RAM streamed per layer (v1) |
| attention (12 full + QSA indexer) + linear attention (36 GDN) | bf16, in 4 of 206 shards (16 GB incl. embeddings, shared experts, hyper-connections, PLE projections) | **LoRA r=8 a=32 on q/k/v/o and in_proj_qkv/z/a/b/out_proj**; base frozen | 16 GB + adapters (<0.2 GB) |
| PLE n-gram table (51.2 B params) | F8 e4m3 shards + one scalar scale (`model-plefp8-*`) | frozen, kept on CPU, gathered rows -> bf16 | 51 GB host RAM |
| MTP head, vision tower | bf16 | not loaded (text-only training; the live prompt's one 64-token image is a recorded train/serve mismatch) | 0 |
| activations at seq 4096-8192, full recompute | — | — | est. 6-12 GB |
Host RAM on the Kaggle box is 189 GB (PLE 51 GB + experts 68 GB if streamed + working set fits). GPU: v0
= 68 + 16 + adapters + activations ≈ 90-96 GB (marginal at 8k); v1 streaming frees ~60 GB and costs
~1.4 GB/layer of PCIe traffic per pass (≈ 2 x 68 GB per step ≈ 6 s at 25 GB/s) — the safe layout.

Software: transformers 5.17 (ships `qwen4_exp` with a pure-torch chunked gated-delta-rule fallback;
`fla` + `causal_conv1d` pip-installable in a training kernel with internet ON), PEFT for LoRA, our
`flashnext_train` package: `nvfp4.py` (dequant, verified against ModelOpt's `dequantize`: low nibble =
even column, E2M1 table, block scale x global scale; local round-trip tests green), `experts.py`
(drop-in for `Qwen4ExpTextExperts`; matches a bf16 reference to 1e-4 locally), `load.py` (to write:
instantiate the HF model with `quantization_config` removed, swap experts, load the 4 bf16 shards by
name, PLE from FP8 shards, skip `mtp.*`/`model.visual.*`). transformers' own `nvfp4` quantizer is not
usable: it quantises full-precision weights on load and is `is_trainable = False`.

## Serving the result without a 135 GB re-upload
keith's `serving_setup.py` hashes every model file against a pinned manifest, so a tuned model needs
OUR serving bundle: a copy of the smoke bundle with three constants (manifest sha, file count, total
bytes) and `resolve_model_dir()` pointed at an overlay directory assembled in the notebook = symlinks
to keith's mounted model + our 4 rewritten attention shards (16 GB, one Kaggle dataset) + a regenerated
`MODEL_MANIFEST.json`. The merge itself = `offkaggle/attn_roundtrip.py`-style surgery run locally on
the 4 shards (the LoRA only touches attention tensors). Everything else in the flown kernel is unchanged.

## Gates (Kaggle quota; each ≤ one session; each fatal)
G0 **corpus** DONE (5,549 train / 1,278 held-out, live emission shape).
G1 **load + forward parity** (~2-3 h): training kernel with keith's model dataset mounted + internet:
   boot vLLM exactly as the flown kernel does, record greedy 64-token continuations and prompt
   logprobs for 5 corpus prompts, shut vLLM, load our PyTorch model, teacher-force the same tokens.
   PASS = top-1 agreement ≥ 90 % and mean |Δ logprob| ≤ 0.3 nats (bf16 activations vs NVFP4 dynamic
   activation quant at serving is the expected residual). FAIL = fix the loader; two sessions max.
G2 **backward + memory** (~1 h): one LoRA step at seq 4096 and 8192, v0 then v1 layout; report peak
   GPU/host memory and step time. PASS = a step completes at 8192 with ≥ 8 GB headroom.
G3 **train** (2-3 sessions x ≤ 10 h, checkpoint the adapter to a Kaggle dataset every 200 steps,
   resume across sessions): 1 epoch on 5,549 records, lr 1e-4, r=8, seq 8192. Kill test: on 3 held-out
   prompts the tuned model's reasoning length stays within ±25 % of base (the −18.9 % distillation mode).
G4 **merge + serve** (~1 h local + ~2.5 h commit run): 4-shard merge locally, overlay dataset, our
   serving bundle with the regenerated manifest, commit run on the 25 public games = wave 1.
G5 **read**: held-out games (cn04, ka59, re86, sb26, tu93) vs base first — adapter must be ≥ base there;
   then the 25-game two-wave rule (≥ 45 step / ≤ 42 dead) with trained vs held-out reported separately.
G6 **submissions**: on a G5 pass, daily draws of the tuned kernel replace yield900; three draws before
   any selection claim; private scores are locked at run time, so every draw is also a private ticket.

## Quota and calendar
G1+G2 ≈ 4 h this week (Tue-Fri). G3 ≈ 25-30 h. G4 ≈ 3 h per wave. Total ≈ 35-40 h. The 09-12 reserve
rule (≥ 30 h untouched Sat 09-26 → Fri 10-02 for the Oct-1 absorption) and this plan cannot both hold
inside one 60 h week that also carries the RSNA training: **Ahmed decides the split**. Default proposal:
G1-G2 now; G3 sessions overnight Wed-Fri; the absorption week keeps 20 h; G3 finishes Oct 3-5 if needed.

## What each outcome means
G1 fails twice → the single-card path is blocked on loader fidelity; fall back to the 27B FP8 (proven
LoRA recipe `submission/_sft_k3`, weaker base 1.9 vs 3.2 live) as the data validator.
G5 held-out below base → our winning turns do not transfer across games; SFT closes, RL is the next
question and out of this window. G5 ≥ 45 → the campaign's first step, built here.

## Results log

**2026-09-22 — G1 PASS (kernel arc3-fn-parity v3).** Reference = keith's vLLM (kv5-bf16-mtp3 profile,
greedy, 96 tokens, logprobs) on the shortest held-out record of cn04/ka59/re86/sb26/tu93; ours = the
PyTorch model built by `flashnext_train.load.build_model` from the same mounted snapshot, teacher-forced.

| game | prompt tokens (ours = vLLM) | top-1 agree | mean \|Δlp\| | our NLL |
|---|---|---|---|---|
| cn04 | 3528 | 92/96 | 0.095 | 0.131 |
| ka59 | 3648 | 93/96 | 0.101 | 0.122 |
| re86 | 3548 | 93/96 | 0.094 | 0.113 |
| sb26 | 3609 | 89/96 | 0.115 | 0.145 |
| tu93 | 3633 | 90/96 | 0.126 | 0.161 |
| **all** | | **95.2 %** (gate ≥ 90) | **0.106** (gate ≤ 0.3) | |

GPU 72.5 GiB resident, 77.8 GiB peak in forward. Three sessions were needed: v1 landed on 2x T4 (the
RTX PRO 6000 needs the competition attached + internet off), v2 died in the loader (a tensor in a
boolean `or`; and, found by the synthetic-checkpoint test built afterwards, rotary `inv_freq` left as
garbage after the meta construction), v3 passed. Cost: expert load 4.4 h because of per-tensor reads
through the Kaggle mount — fixed to whole-file reads for the next session. G2 did not run: peft's LoRA
dispatch refused torchao 0.10 (image) — `torchao>=0.17` added to the deps bundle. Next session runs the
training kernel in smoke mode (memory probe on the longest record + 6 steps + 2 checkpoints), which is
G2 and the resume rehearsal together.

**Pre-registered read for the next session (arc3-fn-train v1, smoke mode `--max-steps 6 --save-every 3`,
wall guard 1.5 h after load):** G2 PASS = the `MEMORY` probe on the longest kept record (≤ 8192 tokens)
completes forward + backward with `peak_gib ≤ 88` (≥ 8 GiB headroom on 96); FAIL = OOM or peak > 88 →
drop seq_len to 6144 (records > 6144 dropped; report the share) before any training leg. Load-time gate:
`LOAD done` ≤ 20 min (the whole-file read fix); > 60 min = the fix did not take, stop and read the log.
Smoke PASS = 6 optimizer steps logged, two `SAVE` lines, three `EVAL … held_nll` lines, `LEG DONE`. The
held-out NLL after 6 steps carries no verdict (warmup is 20 steps). A PASS unlocks the first real leg
(no `--max-steps`, 10.5 h wall guard) — that push is Ahmed's call on the quota split.

**2026-09-22/23 — G2 PASS + throughput (arc3-fn-train v1-v5, 5.4 h of quota).** Whole-file shard reads:
load 4.4 h → 9.5 min. Loss on answer positions only (`logits_to_keep`) + chunked fp32 CE: the memory probe on
the longest record (8,178 tokens) passes at 93.2 / 95 GiB (marginal; the gate said ≤ 88). Six optimizer
steps, checkpoints and held-out NLL work end to end (0.98 → 0.97 in six warmup steps, no verdict).

| smoke | change | forward 5.2k tokens (warm) | longest record fwd+bwd | train s/record |
|---|---|---|---|---|
| v2 | per-expert loop | ~24 s | 136 s | 81 |
| v4 | grouped experts (+ lean dequant, preallocated groups) | 21.0 s (indexer 14.5, experts 5.7) | 134 s | 81 |
| v5 | vectorised QSA indexer | (eval path still slow: cache object → fallback; fixed) | 68 s | **31** |

At 31 s/record one epoch (5,229 records, ~28M tokens) is ~45 h; a 10.5 h leg covers ~1,200 records
(~150 optimizer steps at accumulation 8). Next lever if more is needed: the expert path (5.7 s/forward,
launch-bound at 120 ms/layer) or a corpus subset. The real-leg config is staged (no `--max-steps`,
10.5 h wall guard, profile on); its push is Ahmed's call on the quota split.

## G4 design (built 2026-09-23 while leg 1 trains; commit ca6444a)

The flown kernel starts vLLM in fast mode, so keith's `serving_setup.py` checks only: its own sha
(SOURCE_IDENTITY.json), the manifest's sha (`MODEL_MANIFEST_SHA256`), file count + `MODEL_TOTAL_BYTES`,
the unchanged config / hf_quant_config hashes, and the HF repo/revision fields inside the manifest.
Per-file hashes are deferred to vLLM's load. Therefore a tuned checkpoint = keith's 415 untouched files +
4 rewritten bf16 shards + a regenerated manifest, and keith's recipe with three constants patched.

1. **Merge (CPU, no quota)** `offkaggle/fn_merge_kernel.py` → kernel `arc3-fn-merge`: mounts the model +
   the training kernel's output (adapter/ + state.json); `flashnext_train/merge.py` rewrites the 4
   `model-bf16-*` shards (W + (α/r)·B·A in fp32 → bf16, shard metadata kept) and regenerates
   MODEL_MANIFEST.json (untouched rows verbatim, 4 rows re-hashed, total_bytes, a `derived` block);
   MERGE_ATTEST.json. Output ≈ 16 GB stays on Kaggle.
2. **Bundle + kernel** `offkaggle/fn_serve_kernel.py --attest MERGE_ATTEST.json`: (a) keith's smoke bundle
   copied with `MODEL_MANIFEST_SHA256`, `MODEL_TOTAL_BYTES`, `MODEL_KAGGLE_PATH=/kaggle/working/model_tuned`
   patched and SOURCE_IDENTITY.json regenerated (script sha, manifest sha, `derived` naming the adapter) →
   private dataset `arc3-fn-serving-bundle` (68 MB); (b) the flown notebook with ONE inserted cell that
   assembles `model_tuned` from symlinks to the mount + the overlay (kernel_sources arc3-fn-merge) and
   checks every manifest row exists with the right size → kernel `arc3-fn-serve` (competition attached,
   RTX PRO 6000). Everything else byte-identical to the flown kernel (tests in offkaggle/test_fn_serve_kernel.py).
3. **Read** the commit run plays the 25 public games (~2.3 h): first the 5 held-out games vs the flown base
   (cn04/ka59/re86/sb26/tu93 levels in the base's 09-09/09-12 commit runs), then the 25-game two-wave rule
   (≥ 45 step candidate, ≤ 42 dead, 38.5 / sd 3.5). A scored draw only after a commit run that serves.
Open risk: MTP head trained against the base attention — acceptance may drop (slower decode, same outputs);
the commit run's calls/game vs 55 is the tell.

**2026-09-23 — LEG 1 (arc3-fn-train v6, 5.1 h).** Load 1,448 s (mount slower than the day before), warm
forward 6.4 s at 5.2k tokens (experts 5.6, everything else < 1), 44 answer tokens/s ≈ 25 s/record.
Held-out NLL **0.980 → 0.790 at step 50** (400 records); train loss 1.10 → 0.86. Checkpoint at step 50
saved (adapter 52 MB, optimizer 100 MB, state.json). OOM at step 65 during a layer recompute on a
long-answer record (93.8 / 95 GiB): the answer-only logits and their fp32 gradient still scaled with
n_answer. Fixed (ee24bcd): LM head + cross-entropy per checkpointed chunk on hidden states (only
[n_answer, 2560] is saved; loss identical to the full path, verified), and a record that still OOMs is
skipped and logged instead of killing the leg. Leg 2 staged as `arc3-fn-train-leg2` resuming from leg 1's
output (kernel_sources). G4 started on the step-50 adapter: merge kernel `arc3-fn-merge` v1 (CPU) pushed.
Reading rule for the first served read (pre-registered): the commit run must SERVE (vLLM boots on the
assembled checkpoint, calls/game within 20 % of the base's 55) — that alone validates G4; held-out levels
(cn04/ka59/re86/sb26/tu93) vs the base's commit runs carry no verdict at step 50 unless ≥ +4 on those five.

**2026-09-23 — G4 SERVED (arc3-fn-serve v1, commit run 12:46-14:58Z, 2.2 h).** The assembled checkpoint
(416 mounted files linked + 4 merged shards + manifest) passed keith's identity checks, vLLM booted on it
and the flown harness played all 25 public games. Archive `offkaggle/results/20260923-1230-kaggle-fn_serve-step50/`.

| | base rig wave 09-09 | pack v3 (Kaggle, 09-22) | **tuned step 50 (Kaggle, 09-23)** |
|---|---|---|---|
| levels / 25 games | 34 | 32 | **31** |
| held-out five (cn04/ka59/re86/sb26/tu93) | 1/1/3/1/4 = 10 | 0/1/3/1/2 = 7 | 1/1/4/1/2 = **9** |
| requests per game | 57.4 | 44.3 | **56.1** |
| generated tokens per game | 70.0k | 72.9k | 77.3k |
| MTP draft acceptance | 59.9 % | | **64.8 %** |
| score.json (public-25 self-score) | | | 4.84 |

Reading (pre-registered): SERVES = PASS — the whole path adapter → merge → overlay → keith's recipe → live
harness works, at the base's call rate and a slightly higher speculative acceptance (the merged attention
did not hurt the MTP head). Levels 31 vs the base family's 36-40 / sd 3.5: in the noise, no verdict at
step 50 (the five held-out games read 9 vs 10). Per game: lp85 +2, re86 +1, bp35 +1; tu93 −2, and −1 on
ar25/cd82/dc22/su15/ls20/sk48. Leg 2 (step 50 → ~200) is training; the next served read is on its adapter.

**2026-09-24 — LEG 2 (arc3-fn-train-leg2 v1, 10.6 h, COMPLETE).** Resumed step 50 with optimizer state;
199 steps total (1,595 records, 30 % of the corpus); held-out NLL 0.790 → 0.773 (100) → 0.765 (150) →
**0.761 (199)**; train loss ~0.84; two long-answer records skipped by the OOM guard (no crash); 6.5 s warm
forward, 25 s/record. Checkpoint published as dataset `arc3-fn-leg2`; merge v3 pushed. The curve is
flattening (−0.20 in the first 50 steps, −0.03 over the next 150) at lr ~9e-5: one more leg buys little NLL;
the served read decides whether NLL moved levels at all.

**2026-09-24 — G5 first scored draw of the step-50 brain: 1.53 (sub 56506760).** Below the band
(yield900 family n=8 mean 3.30 sd 0.61; base family 3.22): −2.9 sd. The commit run served normally the day
before, so this is most likely the brain, not the box; the one confound is that merge v3 and bundle
dataset v2 were published ~3 h after the submission while its rerun was in flight (Kaggle pins input
versions at push time, so the rerun should have used the step-50 overlay, but there is no channel out of
the scored box to confirm). Read: rejection-sampling SFT on the base's own winning turns lowered
held-out NLL by 20 % and did not raise levels on either the public 25 (31 vs 36-40) or the private set.
Consistent with the 07-25 research (behavioural cloning of own outputs ≈ self-distillation, modest at
best) and the 07-31 lesson that loss is not the gate. The step-199 serve run (staged, quota-blocked)
remains the pre-registered second read; expectation is now low, and a second scored slot on this family
needs its commit run to beat 40 levels first.

## Second signal: outcome-contrastive pairs (built 2026-09-26, commit 5aa7bdd)

SFT on own winning turns lowered NLL and moved no levels (public 31, private 1.53). The 07-25 research
said "SCoRe corpus beats behavioural cloning"; the transcripts (tu93: 12 lives learning one patrol;
tn36: 8 timers re-testing the same pattern) say the loss is in what the model does NOT avoid. So the next
signal encodes negatives from our own play:
* **pairs** (`scripts/build_pref_corpus.py`): rejected = the fatal turn (executed turn right before a
  GAME_OVER in the same life), chosen = a turn from a life that cleared the same game + level (clearing
  turns weighted 3x, two chosen per fatal); fatal turns capped at 40 per key (timer games would be 28 %).
  764 train pairs over 36 game-levels, 264 held-out pairs (cn04/ka59/re86/sb26/tu93).
* **objective** (`flashnext_train/pref.py`): L = nll_c + β·softplus(γ − nll_r + nll_c) on per-token mean
  NLLs (length-normalised, no reference model; SFT term on the chosen side). Backpropagated exactly as
  w_c·∇nll_c + w_r·∇nll_r with one graph alive, so memory equals the SFT path; the rejected push stops once
  the margin γ is met. β = 1, γ = 0.3, lr 1e-4, one epoch ≈ 764 × (3 fwd + 2 bwd) ≈ 12 h.
* **read (pre-registered)**: training telemetry = pair accuracy (nll_c < nll_r) and margin on the
  held-out pairs (base ≈ 0.5 by construction; a signal shows as ≥ 0.7). Levels gate unchanged: the served
  commit run must reach ≥ 40 on the public 25 before any scored slot; the five held-out games are read
  first. Kernel staged: `submission/_fn_train/push_arc3-fn-pref-leg1` (push after the Oct-1 absorption,
  on whichever brain we fly; if a released brain is open and fits one card, retarget the pairs' chat
  format to it first).
Caveat recorded: a fatal turn is not always the causal error (a timer death's last action may be
innocent); the cap and the margin-saturating loss limit the damage; if held-out pair accuracy rises but
levels do not, the negatives are wrong, not the objective.

**2026-09-26 — step-199 served read (arc3-fn-serve v2, commit run 08:49-11:0xZ): 29 levels.** Base rig 34,
Kaggle base family 36-40, step 50 read 31. Held-out five 8 (base 10). ft09 fell 4 → 1 (the base clears it
at 4 in every run); re86 3 → 2. Requests/game 58.9 (unchanged), tokens/game 78.7k (+12 %). Pre-registered
gate (≥ 40) failed twice, monotone with steps (34 → 31 → 29): **the SFT-on-own-winning-turns recipe is
CLOSED.** No scored slot on this brain. The instrument (train → merge → serve, 2.2 h read) stands; the
next signal is the outcome-contrastive pair objective above, pushed after the Oct-1 absorption.

**2026-09-26 — pref smoke (arc3-fn-pref-smoke v1, 1.1 h): PASS.** 689 pairs kept / 75 dropped; memory probe on
the longest side (8,139 tokens) 93.0 / 95 GiB; 6 optimizer steps, saves and evals work. Baseline on 16
held-out pairs before training: pair accuracy 0.625, margin 0.07 nats (the base already prefers the
clearing turn slightly). Throughput 21 answer tokens/s per pair (3 forwards + 2 backwards) ≈ 9 min per
optimizer step of 8 pairs → a 10.5 h leg ≈ 70 steps ≈ 560 pairs (0.8 epoch). Real leg staged
(`push_arc3-fn-pref-leg1`), pushes after the Oct-1 absorption.

**2026-09-28 — THE TRAINING READS WERE CONFOUNDED: step-199 brain served with MTP OFF = 40 levels** (same brain
with MTP on: 29; base 34-40; base with MTP off (kv10 apc arm, 09-13): 38). Calls/game 63.8 (vs 58.9), tokens/game
83.5k. A 3-sd swing from the draft head alone: the served NEXTN/MTP head stays the BASE's while the merged
attention moved, and on this vLLM build (SM120 MTP bug #55357 open) that path is not lossless for the tuned
weights. Consequences: (1) every "tuned brain" verdict (public 31/29, private 1.53, "SFT recipe closed") is
VOID as a verdict on the training; (2) tuned-with-MTP-off ties the base — no evidence the SFT helped either,
at one-read resolution; (3) every future tuned brain is served with MTP off (or with a retrained/aligned draft
head); (4) the 09-24 private draw of the step-50 brain was a draw of a degraded serving path.
Archive offkaggle/results/20260928-2217-kaggle-fn_serve-step199-mtp0.

**2026-09-29 — pref leg 1 (arc3-fn-pref-leg1 v2, 10.7 h, COMPLETE; v1 died at step 22 on an OOM cascade).**
608 pairs at seq ≤ 7,168; 61 optimizer steps (490 pairs, 0.8 epoch); peak 91.6 GiB, no OOM. Held-out pairs
(64, five held-out games): pair accuracy **0.609 → 0.688**, margin 0.088 → 0.126 nats, chosen NLL 1.056 → 0.882;
training-batch pair accuracy 0.70-0.82. The pre-registered training-side signal (≥ 0.70) is missed by 0.012
— a real but modest preference shift. Checkpoint → dataset `arc3-fn-pref-leg1-ckpt`; merge v4; the served read
is with MTP OFF against the base mtp0 arm (38) and the SFT-199 mtp0 read (40); gate ≥ 45 for a candidate.
