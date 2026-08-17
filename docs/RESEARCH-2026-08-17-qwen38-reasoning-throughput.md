# Qwen3.8 Reasoning-Throughput Harness Hypothesis

**Date:** 2026-08-17
**Status:** preregistered; no behavioral conclusion yet
**Model constraint:** Qwen/Qwen3.8-27B-FP8 only

## Finding

The scored notebook is a literal model-name swap in a Qwen3.6 harness. It
starts Qwen3.8 with the correct `qwen3` reasoning parser and `qwen3_coder` tool
parser, but the client request still:

- omits `reasoning_effort`, so Qwen3.8 uses its `xhigh` default;
- leaves `max_tokens` unset;
- sends inherited Qwen3.6 sampling (`temperature=0.6`, `top_p=0.95`,
  `top_k=20`);
- serves a 65,536-token window while the agent manages a 32,768-token prompt
  window;
- runs 28 games concurrently on one Kaggle RTX PRO 6000.

This matters because Qwen3.8 introduced prompt-conditioned reasoning-depth
control. The official model card says `xhigh` is the default and recommends
temperature 1.0 for thinking mode. The current vLLM recipe demonstrates a
short `max_tokens=2048` client example, documents the Qwen template values
`reasoning_effort={xhigh,medium,low}`, and describes the model's built-in MTP
draft head. The 2,048-token example is not a recommendation for this agentic
workload; Qwen separately recommends very large output capacity for agentic
tasks and warns that lower effort can increase retries and total latency.

Primary sources:

- https://huggingface.co/Qwen/Qwen3.8-27B-FP8
- https://recipes.vllm.ai/Qwen/Qwen3.8-27B

## Exact local evidence

Source block:
`offkaggle/results/qwen38-factorial-b2-38102-r1`, Qwen3.8, seven official
development games, one-hour per-game boxes.

| Arm | Responses | Reasoning chars | Mean | P95 | Max | Tool calls | Mean score | Levels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| inherited temp 0.6 | 282 | 2,015,280 | 7,146.4 | 21,496 | 74,723 | 280 | 7.5191 | 9 |
| temperature 1.0 only | 340 | 1,811,969 | 5,329.3 | 14,592 | 47,750 | 336 | 6.1790 | 8 |

The control generated about 107k--112k analyzer tokens in every game hour.
Every game consumed approximately its whole time box. Temperature 1.0
alone increased response/action opportunities but reduced score and depth, so
it remains killed as a standalone promotion arm. It does not test reasoning
effort or bounded output.

The more exact behavioral comparison is less favorable to a pure-throughput
explanation: temperature 1.0 produced 20.6% more responses and 20.0% more tool
calls, but only 2.1% more real actions, 15.3% fewer actions per response, and
17.8% lower mean score. The seven paired score deltas have mean -1.3401,
standard deviation 6.3221, and an approximate 95% interval of -7.19 to +4.51.
This is compatible with decision-quality loss and also shows that one
seven-game seed cannot establish a winner. The reasoning-character P95 above
uses the lower-order-statistic convention; linear interpolation gives
22,051.75 for control.

The completed live Qwen3.8 submission scored 1.29, inside the historical
byte-identical Qwen3.6 band (0.69--1.30), despite the seven-game local model
swap result. This is consistent with either hidden-distribution non-transfer or
throughput starvation; it does not distinguish them.

## Hypothesis

On the scored RTX workload, the `xhigh` prompt-conditioning instruction may
spend too much of the fixed wall-clock budget inside each reasoning response.
A `medium` reasoning-effort request and/or bounded output budget may increase
useful observe/act cycles without changing the model, tools, vision, or policy.

This is a harness hypothesis, not a claim that shorter reasoning is inherently
better. Qwen's own model card warns that low effort can cause retries. The
optimum must be measured on action progress, not token throughput alone.

## Preregistered experiment ladder

### R0: zero-GPU contract work

Add fail-closed request identity fields for `reasoning_effort`, explicit
`max_tokens`, `min_p`, presence/repetition penalties, preserved-thinking mode,
KV dtype, and MTP configuration. Prove legacy requests remain byte-for-byte
unchanged when the arm is disabled.

The pinned vLLM 0.19 top-level request schema does not accept Qwen's `xhigh`
value: it accepts `none|low|medium|high`, while Qwen's chat template accepts
`xhigh|medium|low` and rejects `high`. Transport the exact Qwen enum through
`chat_template_kwargs`, alongside `enable_thinking`, using an arm enum of
`inherit|xhigh|medium|low`. Prove on the exact tokenizer that inherited control
and explicit nested `xhigh` render identical prompt token IDs. Record the exact
request, response token IDs, finish reason, latency, seed, and realized server
settings. Kill the mechanism on any real-endpoint rejection or inherited
request drift.

### R1: cheap GPU request replay

**Protocol v3 amendment (2026-08-17, before R1 execution):** static AST
inspection cannot establish whether Python code executed or whether an action
was behaviorally appropriate. The original five-point phase-action threshold
is retained for diagnostic comparison, but removed from every decision path;
R2 executed evidence is now mandatory for behavioral promotion.

Replay at least 120 paired responses from a frozen, disjoint set of real
first-turn and continuation prompts to one Qwen3.8 endpoint. Stratify by game,
first/continuation turn, prompt-length quartile, and inspect-versus-act phase;
use three fixed seeds and balanced request order. Compare the minimal
orthogonal four-cell design at temperature 0.6:

1. A: inherited `xhigh`, unbounded output;
2. B: `medium`, unbounded output -- effort-only effect;
3. C: inherited `xhigh`, 8,192 output tokens -- cap-only effect;
4. D: `medium`, 8,192 output tokens -- interaction.

Test 4,096 and `low` only if D survives. Measure exact prompt/generated token
IDs, reasoning/content characters, finish reason, latency, valid native
Python-tool-call rate, empty/final-only responses, markup recovery, and
the static-AST phase-action heuristic. Preserved control histories make this
an off-policy transport/truncation assay; it may eliminate broken arms but
cannot select a behavioral winner. `direct_action_syntax_present` and
`phase_appropriate_action_regression_pp` remain transparent diagnostics, but
static syntax is not executed behavior or ground truth.

Kill an arm if a paired 95% upper confidence bound shows HTTP/parse/empty
regression above 2 percentage points, native Python-call regression above 3
points, or truncation above 2%. Report phase-appropriate-action regression
against its original 5-point reference threshold with status
`diagnostic_only`; exclude it from every R1 kill, survival, selection, and
promotion decision. Also require at least a 20% improvement in median
completion tokens or latency with P95 latency no worse than +5%. Carry every
non-dominated R1 survivor into R2; R1 never promotes an arm behaviorally.

### R2: isolated behavioral A/B

Run unchanged Qwen3.8 control versus each surviving R1 arm on separate warmed
server restarts, ABBA-balanced order, the identical seven-game development
panel, and at least two new seeds. Exact paired score is the sole primary
metric; completed levels, action cycles, generated tokens per real action,
no-ops, malformed calls, and deadline coverage are diagnostics. Do not combine
temperature, MTP, KV dtype, context expansion, or Stage1 in this attribution
run. A behavioral promotion verdict requires these executed-game or
behavioral-replay outcomes plus an attested executed-action trace; static AST
diagnostics cannot substitute for R2 evidence.

Advance only if both seed-level score deltas are positive, pooled improvement
exceeds `max(10% of control, 0.2712)`, leave-one-game-out deltas remain
positive, and reliability/action-goodput are noninferior. Use the one-use
protected panel only after freezing the finalist.

### R3: serving-only throughput screen

Only if R2 is positive, benchmark scored prompt lengths and arrival patterns at
concurrency 1/7/14/28. Test MTP with one speculative token first, escalating to
2/3 only if acceptance and goodput justify it. Test calibrated FP8 KV cache in
a separate arm; uncalibrated default scale 1.0 is not an accuracy-neutral
assumption. MTP is theoretically distribution-preserving, but floating-point
and batching may still change realized seeded outputs. Run an interaction test
before combining serving winners.

Require at least 15% more valid action-bearing responses per wall-clock hour,
P95 latency no worse than +5%, and no increase in preemption or deadline
starvation. H100 runs may reject arms, but the scored geometry is RTX PRO 6000,
96 GB, concurrency 28 and roughly 110 queued games; a performance-only RTX PRO
6000 saturation gate is mandatory before Kaggle promotion.

## Promotion bar

No Kaggle slot from request replay alone. A reasoning-throughput arm must pass
the Stage0 result contract, Stage1 provenance mechanism if applicable,
isolated/blocked behavioral replication, runtime geometry at 110 games and
concurrency 28, and the one-use protected validation rule. Temperature 1.0
alone remains killed. The corrected decision is therefore GO for R0 and the
orthogonal R1 assay, but NO-GO for the superseded confounded R1--R3 design.
