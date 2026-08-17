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
