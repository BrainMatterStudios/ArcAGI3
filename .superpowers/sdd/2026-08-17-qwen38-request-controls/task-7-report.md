# Task 7 — vLLM transport gate report

## Scope

Implemented a local-only Task 7 transport gate.  The Modal function is a
one-shot `@app.function`, not a web server and not a deployment.  It mounts the
existing Modal secret, starts vLLM and the auth proxy inside one H100 container,
binds its gate proxy to `127.0.0.1`, makes localhost Chat Completions requests,
returns a strict redacted receipt, and force-reaps the child process.

The receipt compares a realized `/v1/identity` response against independently
frozen constants:

- revision: `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`
- tokenizer SHA-256: `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`
- chat-template SHA-256: `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`
- runtime pins: vLLM `0.19.0`, Torch `2.10.0`, FlashInfer `0.6.6`

It records only statuses, count/digests, equality predicates, and public
identity fields.  It never returns prompts, image data, token arrays, URLs,
headers, error bodies, or the bearer token.

## Matrix

For first text, valid PNG vision, continuation, and tool histories, the gate
uses the Task 6 `extract_exact_vllm_token_ids` extractor on real non-streaming
`return_token_ids=true` Chat Completions responses.  Per history it requires:

- omitted effort prompt IDs equal nested `xhigh` exactly in memory;
- nested `medium` and `low` prompt IDs differ from omission;
- nested `high` rejects with no token fields.

It also checks top-level `reasoning_effort="xhigh"` rejects with no token
fields, bad bearer returns 401, and identity equals the frozen contract.

## TDD evidence

Initial focused test run (before the helper existed):

```text
ERROR collecting offkaggle/test_qwen38_transport_gate.py
ImportError: cannot import name 'qwen38_transport_gate' from 'offkaggle'
```

After implementation, run from
`/Users/ahmed/Documents/ArcAGI3/.worktrees/qwen38-promotion`:

```text
.venv/bin/python -m pytest -q offkaggle/test_qwen38_transport_gate.py
.....                                                                    [100%]
5 passed in 0.04s

.venv/bin/python -m py_compile offkaggle/qwen38_transport_gate.py offkaggle/modal_vllm_serve_qwen38.py
git diff --check -- offkaggle/modal_vllm_serve_qwen38.py offkaggle/qwen38_transport_gate.py offkaggle/test_qwen38_transport_gate.py
```

The focused tests cover the frozen-identity mismatch rejection, native Task 6
token extractor, redacted receipt, all four safe histories, nested-only
controls, bad bearer, top-level/nested rejections, one-shot/non-web H100
configuration, default public proxy bind, loopback gate bind, hard deadlines,
and forced cleanup wiring.

An adjacent Task 6 compatibility run was intentionally not made a gate for
this task because that worktree had active Task 6 TDD failures unrelated to
Task 7: `138 passed, 9 failed`, all in existing PNG validation and malformed
tool-argument expectations in `test_qwen38_replay_trace.py`.  No Task 6 files
were edited for those failures.

## Non-execution

No Modal command, deployment, GPU invocation, model download, network request,
or secret read was performed while implementing this task.

## Review round 1 remediation

Commit `2ded21d` was reviewed as **NEEDS FIXES**.  The following local-only
remediation was added before any remote gate execution:

- Rejection evidence is now semantic-only: `high` and top-level `xhigh` must
  return vLLM's expected `400` / `BadRequestError` envelope.  The gate rejects
  401, 403, 404, 408, 429, every 5xx, malformed errors, and any error carrying
  token fields.  Receipts contain only a digest of the allowlisted error class.
- The bad-bearer probe now sends an actual synthetic wrong bearer and separately
  checks a missing bearer; both must be 401, with no token fields.
- Every gate request now uses the scored vLLM envelope: system-message position,
  scored Python-tool shape, `tool_choice="auto"`, temperature 0.6, top-p 0.95,
  and top-k 20.  A focused test calls the scored `build_chat_payload` function
  and compares its exact omit-payload projection after the native-token trace opt-in.
- Empty native prompt-token arrays now fail.  The vision fixture is a decodable
  2x2 RGB grid, and the gate requires native prompt IDs to differ from an
  identical text-only twin.  Equality is an explicit NO-GO because it cannot
  establish multimodal token processing.
- The Modal function is now `single_use_containers=True`; the proxy returns
  handles and is explicitly shutdown/closed/joined; the vLLM command starts a
  new session and cleanup signals the entire process group even if the leader
  already exited.  The private client zeroes its bearer field in `finally`.
- The client no longer imposes a 120-second per-request cap.  A request may use
  the remaining 1,420-second internal budget, leaving the 80-second outer cap
  reserve for forced cleanup.  The startup wait is clamped to the remaining
  budget; deadline exhaustion is inconclusive infrastructure failure, never a
  semantic-control rejection.

TDD evidence for this remediation:

```text
Initial adversarial RED: 14 failed
  - status 401/403/404/408/429/500/502/503 false-GO cases
  - malformed semantic error, empty native IDs, scored-envelope absence
  - no single-use/proxy cleanup and orphan process-tree case

Parent-exited worker RED: 1 failed
  - cleanup returned early after leader exit and left its worker alive

.venv/bin/python -m pytest -q offkaggle/test_qwen38_transport_gate.py
.................                                                        [100%]
17 passed in 0.09s

.venv/bin/python -m pytest -q \
  offkaggle/test_qwen38_transport_gate.py \
  offkaggle/test_qwen38_server_identity.py
57 passed in 0.15s
```

A complete combined run including `test_qwen38_replay_trace.py` was attempted
after this Task 7 work.  It reported `191 passed, 33 failed`; all failures were
in concurrently modified Task 6 replay-trace tests (PNG metadata/palette,
public-synthetic scanning, and response-schema cases).  Task 7 did not edit
that file, so those active Task 6 RED cases are not attributed to this change.

Task 7 gate 5 remains **open / NO-GO** until a separately approved real Modal
one-shot invocation returns this stricter receipt.  This remediation did not
invoke Modal, a GPU, network, deployment, or a secret.
