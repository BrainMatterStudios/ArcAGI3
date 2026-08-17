# Qwen3.8 Reasoning Request-Control Plan

**Goal:** Test whether Qwen3.8's prompt-conditioned reasoning depth and/or
completion cap improve scored action goodput, without confounding prompt
trimming, request identity, serving configuration, or instrumentation.

**Model:** `Qwen/Qwen3.8-27B-FP8`, revision
`017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`.

**Constraints:** No GPU is required for R0. No Kaggle write, upload,
submission, push, merge, or deployment is part of R0. R1 may start only after
R0 is independently verified and the real endpoint passes the transport gate.

## Verified local premise

On the downloaded model and Transformers 5.14.1, omitted reasoning effort and
explicit nested `xhigh` produced identical rendered text and token IDs for
first-text, first-vision-placeholder, and continuation/tool histories (305,
308, and 362 tokens). The local template uses
`reasoning_effort|default('xhigh')`.

This is not proof for vLLM 0.19 preprocessing. Pinned-runtime and real-endpoint
equivalence remain kill gates. R1 control arms A/C use omitted `inherit`, even
if explicit `xhigh` is killed.

## Task 1: Exact request-control type

Create `offkaggle/qwen38_request_controls.py` and its focused tests. Define an
immutable exact control with:

- `enabled: bool`;
- `reasoning_effort: inherit|xhigh|medium|low`;
- `max_output_tokens: null|4096|8192`;
- `token_trace: disabled|exact_vllm_token_ids_v1`;
- `prompt_reply_reserve_tokens: 512`.

Reject subclasses, bool/int equivalence, floats, whitespace/signed strings,
unknown keys, unsupported caps, and disabled controls with non-inherited
settings. Canonical JSON and SHA-256 must be stable.

Derived requests never use top-level `reasoning_effort`. `inherit` preserves
the existing nested object exactly; explicit efforts add only nested
`chat_template_kwargs.reasoning_effort`. Unbounded requests omit `max_tokens`.

## Task 2: Scored-client transport without legacy drift

Modify the exact scored reference client's `build_chat_payload` and caller to
accept the control. Preserve byte-identical request JSON for controls disabled
and for enabled/inherit/unbounded.

Separate the HTTP completion cap from prompt trimming. The cap must not change
the current 512-token reply reserve; otherwise the cap-only arm also changes
history retention. Invalid environment values fail during setup, before any
request.

RED tests cover golden legacy bytes, all three explicit effort values, absence
of the top-level field, capped/unbounded message identity, and import-time
failure for invalid controls.

## Task 3: Immutable arm and manifest identity

Extend `run_wave.py`, `qwen38_screen.py`, and focused tests with an optional
`request_controls_v1`. Omit the field entirely for legacy arms. Freeze the
orthogonal four-cell block:

- A: inherit, unbounded;
- B: medium, unbounded;
- C: inherit, 8192;
- D: medium, 8192.

Runtime environment derives from the already-loaded immutable manifest, never
untrusted CLI drift. Manifest mutation, copied settings, extra keys, bad caps,
bad enums, or runtime drift fail before harness import/network.

## Task 4: Runtime/result attestation

Extend the patch-closure request recorder and result consumer with a new schema
version that attests exact reasoning effort, max-token presence/value,
`enable_thinking`, preserved-thinking source, fixed prompt reserve, and omitted
sampling controls (`min_p`, presence penalty, repetition penalty). Keep schema
v1 exact and unchanged.

The recorder derives `inherit` from field absence and rejects top-level effort,
unexpected nested keys, `high`, subclasses, cap presence/value mismatch, and
any request differing from the manifest.

## Task 5: Realized server identity

Pin the model revision in the Qwen3.8 Modal serving wrapper. Add a secret-free
authenticated identity response containing model revision, selected
tokenizer/template hashes, runtime library versions, reasoning/tool parsers,
default template kwargs, max model length, KV dtype, and MTP configuration.
The result contract compares this realized identity to the immutable manifest.
Never include headers, bearer values, request bodies, URLs, environment values,
or backend exception text.

## Task 6: Frozen replay trace

Create a replay manifest before networking that binds ordered prompt IDs,
corpus hash, model/tokenizer/template identity, arm controls, seeds, balanced
order, capture protocol, and server identity.

Trace rows contain only record/request digests, exact prompt/generated token-ID
arrays, finish reason, monotonic latency, seed, usage counts, safe realized
controls, server digest, and fixed outcome class. Token IDs are reversible
content and are allowed only for the frozen audited replay corpus. Missing or
incomplete server token IDs kill token-trace mode; never substitute local
retokenization.

## Task 7: Equivalence and promotion gates

Before R1, require:

1. exact tokenizer/template hashes;
2. local omitted-vs-nested-xhigh rendered-text and token-ID equality;
3. `medium` and `low` differ from control;
4. pinned vLLM 0.19 preprocessing agrees;
5. one real endpoint accepts nested `xhigh`, rejects `high`, and reports equal
   prompt IDs for inherit versus explicit `xhigh`.

If gates 4-5 fail, kill explicit `xhigh`; do not relabel it equivalent. R1 then
uses the preregistered A/B/C/D assay and numeric reliability bars in
`docs/RESEARCH-2026-08-17-qwen38-reasoning-throughput.md`. Replay can reject an
arm but cannot promote one. R2 uses paired exact score as the sole primary
metric, and an RTX PRO 6000 concurrency-28 saturation gate remains mandatory
before any Kaggle candidate is presented for approval.
