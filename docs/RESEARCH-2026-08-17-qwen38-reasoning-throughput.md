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

This matters because Qwen3.8 introduced explicit reasoning-effort control. The
official model card says `xhigh` is the default and recommends temperature 1.0
for thinking mode. The current vLLM recipe demonstrates `max_tokens=2048`,
documents `reasoning_effort={xhigh,medium,low}`, and recommends enabling the
model's built-in MTP draft head for throughput.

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

The completed live Qwen3.8 submission scored 1.29, inside the historical
byte-identical Qwen3.6 band (0.69--1.30), despite the seven-game local model
swap result. This is consistent with either hidden-distribution non-transfer or
throughput starvation; it does not distinguish them.

## Hypothesis

On the scored RTX workload, `xhigh` spends too much of the fixed wall-clock
budget inside each reasoning response. A `medium` reasoning-effort request with
a bounded output budget may increase observe/act cycles and completed levels
without changing the model, prompt, tools, vision, or policy.

This is a harness hypothesis, not a claim that shorter reasoning is inherently
better. Qwen's own model card warns that low effort can cause retries. The
optimum must be measured on action progress, not token throughput alone.

## Preregistered experiment ladder

### R0: zero-GPU contract work

Add fail-closed request identity fields for `reasoning_effort`, explicit
`max_tokens`, `min_p`, presence/repetition penalties, preserved-thinking mode,
KV dtype, and MTP configuration. Prove legacy requests remain byte-for-byte
unchanged when the arm is disabled.

### R1: cheap GPU request replay

Replay a frozen, disjoint set of real first-turn and continuation prompts to
one Qwen3.8 endpoint. Randomize request order and compare:

1. inherited `xhigh`, unbounded output, temperature 0.6;
2. `medium`, 4,096 output tokens, temperature 0.6;
3. `medium`, 8,192 output tokens, temperature 0.6;
4. `low`, 4,096 output tokens, temperature 0.6.

Measure exact prompt/generated/reasoning/content tokens, latency, valid native
Python-tool-call rate, empty/final-only responses, markup recovery, and action
presence. Do not select on prose quality. Kill an arm if valid tool-call rate
falls by more than its preregistered reliability margin.

### R2: isolated behavioral A/B

Run unchanged Qwen3.8 control versus the single R1 winner on separate server
restarts, balanced order, identical seven-game development panel and new
seeds. Primary metrics are exact score and completed levels; secondary metrics
are action cycles, generated tokens per real action, no-ops, malformed calls,
and deadline coverage. Do not combine temperature, MTP, KV dtype, or Stage1 in
this attribution run.

### R3: serving-only throughput screen

Only if R2 is directionally positive, test MTP (`num_speculative_tokens=3`)
and FP8 KV cache as serving-only variants. Require byte-equivalent accepted
tool/action semantics and measure concurrency-28 saturation. These settings may
raise throughput but are not assumed behavior-neutral until verified.

## Promotion bar

No Kaggle slot from request replay alone. A reasoning-throughput arm must pass
the Stage0 result contract, Stage1 provenance mechanism if applicable,
isolated/blocked behavioral replication, runtime geometry at 110 games and
concurrency 28, and the one-use protected validation rule. Temperature 1.0
alone remains killed.
