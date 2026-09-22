# PRE-REGISTRATION — model axis v2: fine-tune the served brain on our own winning turns (written 2026-09-22, BEFORE any training)

## Why this, why now
Every harness-side lever has been read on this brain and is flat or dead: prompt aids (evid/hypo/probe/
fx), memory (carry/workspace), throughput (KV riders, cadence, the 09-21/22 pack: at 5 GiB KV a prompt
diet cannot buy calls). The transcripts say the model plans well once it holds a correct level model and
fails at goal discovery and at learning from deaths. The six teams that doubled in the week of 09-12..19
have fine-tuning/RL people and nothing public. **No fine-tune has ever been served and scored in this
campaign; every earlier attempt died at serving, on a different brain.** The 09-12 audit reopened this lane
("blocked on unproven software, not scale") and the unproven pieces are now resolved by facts:

| question | fact (verified 2026-09-22) |
|---|---|
| model code for training | `transformers>=5.16.0` ships `qwen4_exp` (Qwen4ExpText* incl. GatedDeltaNet, QSA indexer, PLE n-gram layer, gradient checkpointing) |
| a documented LoRA recipe | ms-swift `docs/source/BestPractices/Qwen3_8-Flash-Next-Best-Practice.md` + `examples/models/qwen4_exp/megatron_sft.sh` and `megatron_grpo.sh`: 8 GPUs, `PLE_CPU_OFFLOAD=1`, LoRA r=8 α=32 on `in_proj out_proj linear_proj linear_qkv`, TP2/EP4/PP2, seq 8192, padding-free, full recompute; measured peak 63.6 GiB/card at seq 4096 and 77.7 GiB at 8192 (script header "8*70G") |
| what the adapter touches in the SERVED checkpoint | the NVFP4 checkpoint keeps every attention / linear-attention tensor bf16 and "byte-identical to the source" (RadixArk card); all 441 attention tensors live in 4 of 206 shards → a merged attention-only LoRA is a 4-shard rewrite, **no re-quantisation** |
| serving gate tooling | `offkaggle/attn_roundtrip.py` (selftest green): identity / perturb rewrite of those 4 shards into a sibling model dir on the `arc3-hf-cache` volume; served by `modal_flashnext_serve.py` |
| license | Qwen Community 1.0 (MIT-style grant incl. weights; derivative works allowed; notice clause for commercial use; separate license only for model-as-a-service businesses) — compatible with open-sourcing our kernel |
| corpus (M0, DONE) | `scripts/build_turn_corpus.py` → 984 game-runs, 44,811 unique turns with served-model provenance; `scripts/select_sft_corpus.py` → Flash-Next turns in lives that went on to clear the level, executed a tool call, not re-entries: **5,619 train (20 games) / 1,304 held-out (cn04, ka59, re86, sb26, tu93), ~17M tokens**; manifest `M0-sft-manifest.json` (train sha 23d3566d8ace294a) |

## What we train, and what we deliberately do not
* **Rejection-sampling SFT on our OWN trajectories (STaR):** target = the model's own reasoning + tool
  call on turns from lives that cleared the level, in the harness's exact live format (system prompt +
  user prompt → `<think>` reasoning + `<tool_call>` markup). On-policy data keeps the model's own
  deliberation style; the 07-31 distillation from a stronger teacher compressed deliberation −18.9 % and
  is NOT repeated here.
* Attention-only LoRA (r=8, α=32, the recipe's targets), experts frozen — the only tensors we can merge
  back into the NVFP4 checkpoint without re-quantising.
* Not now: GRPO (the recipe exists; rollouts at ~2 h per game are too slow for 6 weeks), full fine-tune,
  human-replay imitation (Fususu's negative; no code/reasoning in replays), any per-game routing.
* Context: train at seq 8192 with the system prompt + newest user prompt kept and history trimmed from
  the front (the live window is 32k; mismatch is a recorded risk, mitigated by the held-out read).

## Gates, in order, each fatal
**M2 (serving gate) — FIRST, ~$10, ≤ 1 session.** `modal run offkaggle/attn_roundtrip.py::roundtrip --mode
identity` then `--mode perturb` (eps 5e-3, above bf16 resolution); serve each with `FLASHNEXT_MODEL_DIR`
pointed at the new dir; 3 greedy probes on a game prompt. PASS = identity output byte-identical to the base
AND perturb boots with coherent tool-calling output. FAIL = the lane is dead for engineering reasons —
report as such, not as evidence about training.
**M1 (training) — ~$150-250.** 8×H100 (or 8×H200) on Modal (H100 ≈ $3.95/h → ≈ $32/h): weights into a
volume (360 GB bf16 base, ≈ 1 h), ms-swift Megatron LoRA per the recipe on the 5,619-record set, 1 epoch,
lr 1e-4, seq 8192, global batch 8 (≈ 700 steps; ≈ 3-4 h estimated, unmeasured), export merged HF weights,
take the 4 attention shards, rewrite them into the NVFP4 checkpoint via the M2 path. Deliberation-signature
kill test before any wave: mean reasoning chars per call on a 3-game smoke within ±25 % of base (the
distillation failure mode was −18.9 %).
**M3 (held-out rig read) — ~$10.** The 5 held-out games, adapter vs base, same geometry and seeds, 2 draws
each. Adapter must be ≥ base on held-out levels; below = DEAD (does not transfer between games).
**M4 (full rig wave) — ~$10/wave.** 25 games at the live geometry vs the flat pool (38.5, sd 3.5); two-wave
rule (≥ 45 step / ≤ 42 dead); report trained vs held-out games separately — a gain concentrated on trained
games is memorisation and dead.
**M5 (slot).** Only after M4 clears and only with Ahmed's go; three live draws before any selection claim.
**Kaggle legality:** the merged checkpoint is published as our own Kaggle model (≈ 135 GB, within the
mount we already use); the kernel changes only `model_sources`. Open-sourcing: our adapter + data pipeline.

## Budget and calendar
M2 $10 (Sept 23) → M1 $150-250 (Sept 23-25, one attempt; a second attempt only if the first fails on a
diagnosed engineering cause, not on a level read) → M3/M4 $30 (Sept 25-27, Modal so Kaggle quota stays
reserved for the Oct-1 absorption) → decision by Sept 28. Total ≈ $200-300. Stop rule: M2 not passed in one
session, or M1 not training by Sept 25 → stop and report; the Oct-1 absorption keeps the pack rider.

## What each outcome means
M2 fails → nothing is learned about training; the brain cannot be edited on this serving stack.
M3 below base → our winning turns do not transfer across games; the lane closes for SFT and the honest
next question is RL with the engine as environment, which is out of this window.
M4 flat → engaged-and-flat; the model is not starved of its own successful patterns.
M4 ≥ 45 → the first step of the campaign, obtained without anyone else's release.
