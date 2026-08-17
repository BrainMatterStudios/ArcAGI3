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

## Review round 2 remediation

Commit `5bb8bbc` was reviewed as **NEEDS FIXES**.  This local-only follow-up
closes the four specified offline false-GO paths:

- Each semantic rejection now requires exactly the pinned vLLM wrapper
  `{"error": {"message", "type", "param", "code"}}`, HTTP 400,
  `BadRequestError`, null `param`, and code 400.  The nested `high` and
  top-level `xhigh` controls additionally require distinct preregistered
  messages and independently frozen SHA-256 digests.  The receipt retains
  only the approved digest, never the raw error text.  Correct status/type
  responses for `model does not exist` and `invalid media` now fail closed.
- The gate reads its Python-tool declaration from
  `run_wave.registered_tool_schema()` and verifies the exact canonical hash
  `259b74e297c3ac5bf018d43c8f14dc217807a3e4423468ea4d318f0528b035a7`
  before building payloads.  The projection test independently uses that
  scored source rather than the gate fixture.
- The no-image vision twin remains a list of the original text part, with only
  the `image_url` part removed.  A representation-sensitive fake that ignores
  image parts now fails the gate, so differing IDs establish image contribution
  rather than a string/list rendering difference.
- Process cleanup gives the process group a short SIGTERM grace period, probes
  group liveness independently of the leader, and sends SIGKILL to surviving
  members.  The regression worker publishes `READY` only after installing
  `SIG_IGN` for SIGTERM; it is gone after the production helper returns.

TDD evidence:

```text
Initial focused RED: 6 failed, 15 passed
  - arbitrary 400/BadRequestError reasons "model does not exist" and
    "invalid media" were accepted
  - list-form vision control was a string and a representation-only fake
    falsely passed
  - the gate fixture differed from the shipped schema and scored projection

python3 -m pytest -q \
  offkaggle/test_qwen38_transport_gate.py \
  offkaggle/test_qwen38_server_identity.py
.............................................................            [100%]
61 passed in 3.33s

python3 -m py_compile offkaggle/qwen38_transport_gate.py \
  offkaggle/modal_vllm_serve_qwen38.py
git diff --check
```

No Modal command, GPU invocation, deployment, network request, model download,
or secret read occurred in this round.  Gate 5 remains open pending separate
approval for the real one-shot run and independent receipt inspection.

Combined local check (including the concurrently modified Task 6 replay suite):

```text
python3 -m pytest -q offkaggle/test_qwen38_transport_gate.py \
  offkaggle/test_qwen38_server_identity.py offkaggle/test_qwen38_replay_trace.py
235 passed, 2 failed in 22.93s
```

Both failures are pre-existing concurrent Task 6 work in
`test_qwen38_replay_trace.py`: public-synthetic authority validation and the
public-synthetic data-image schema acceptance fixture.  This round did not
edit the replay-trace production or test files.

## Modal source-packaging remediation

The first approved live Task 7 attempt stopped before model loading because
Modal mounted only `modal_vllm_serve_qwen38.py`; neither the top-level replay
receipt module nor the `offkaggle` package was present remotely.  No model,
GPU request, volume operation, deployment, or secret read occurred in that
failed attempt.

The serving image now ends with
`add_local_python_source("offkaggle")`, which mounts only Python package
sources and excludes result/artifact files.  The source mount must be the
final image step under Modal; a regression test pins that ordering.  A separate
minimal image/function, `package_import_probe`, has no GPU, volumes, secrets,
or application network action.  It imports the exact Task 7 dependencies
`qwen38_replay_receipt`, `qwen38_replay_trace`, and
`qwen38_transport_gate`.  The `packaging_probe` local entrypoint calls that
CPU function so the remote import is observable rather than inferred from
image construction.

TDD and CPU-only packaging proof:

```text
Initial local RED: 1 failed
  - no add_local_python_source("offkaggle") directive or import probe

Ordering RED: 1 failed
  - Modal requires add_local_* to be the final image step

python3 -m pytest -q offkaggle/test_qwen38_transport_gate.py \
  offkaggle/test_qwen38_server_identity.py
..............................................................           [100%]
62 passed in 3.36s

modal run offkaggle/modal_vllm_serve_qwen38.py::packaging_probe
{"imports": ["qwen38_replay_receipt", "qwen38_replay_trace", "qwen38_transport_gate"], "package": "offkaggle"}
```

The first CPU probe build surfaced the source-mount ordering error before any
container execution; it was corrected and the second CPU-only probe returned
the import receipt above.  No second GPU attempt was made.  Gate 5 remains
open pending separate authorization for the corrected one-shot transport run.

## Live attempt 2 and CPU schema diagnosis

The second approved one-shot transport attempt reached the exact pinned
snapshot and vLLM 0.19 server successfully.  It completed all 16 accepted
effort requests and all four nested-`high` 400 rejections, then stopped at the
top-level `reasoning_effort="xhigh"` semantic discriminator.  It produced no
receipt and is therefore **INCONCLUSIVE / not GO**.  The Modal app was stopped
with no live tasks after the failure.  The partial accepted/nested evidence is
not a substitute for a completed gate receipt.

The failure was the brittle full-English Pydantic message pin.  An exact-image,
CPU-only probe now imports vLLM 0.19's actual
`vllm.entrypoints.openai.chat_completion.protocol.ChatCompletionRequest` and
tests both direct model validation and a FastAPI-bound route for the same
top-level `xhigh` request.  It returns no request body or raw message:

```text
modal run offkaggle/modal_vllm_serve_qwen38.py::top_level_schema_probe_run
{
  "direct_errors": [{"loc": ["reasoning_effort"], "type": "literal_error",
                     "message_sha256": "65cd060153226d9d4ff081cebe52ff613fc55534d7296324c4c24c43663ee846"}],
  "fastapi_errors": [{"loc": ["body", "reasoning_effort"], "type": "literal_error",
                      "message_sha256": "65cd060153226d9d4ff081cebe52ff613fc55534d7296324c4c24c43663ee846"}],
  "fastapi_status": 422,
  "schema_version": 1,
  "vllm_version": "0.19.0"
}
```

The probe function requests no GPU, volume, secret, or application network
access; its CUDA base image reported that no driver was available.  No model
was loaded and no deployment occurred.

Top-level rejection handling now keeps the exact response shape/status
requirements (only `{"error": {"message", "type", "param", "code"}}`,
400, `BadRequestError`, null `param`, code 400), but pins stable validation
semantics rather than the Pydantic help-URL prose.  The bounded message must
identify `ChatCompletionRequest`, an isolated `reasoning_effort` field, the
submitted `xhigh`, `literal_error`, and exactly the allowed enum `none`, `low`,
`medium`, `high`.  The receipt commits only a fixed digest of that structured
classification.  Arbitrary model/media 400s, a wrong Pydantic type, and a
literal-error message lacking the allowed enum all fail closed.

TDD evidence:

```text
Top-level structural RED: 1 failed, 3 passed
  - a reasoning_effort/xhigh/literal_error message lacking the allowed enum
    was previously accepted

python3 -m pytest -q offkaggle/test_qwen38_transport_gate.py \
  offkaggle/test_qwen38_server_identity.py
...................................................................      [100%]
67 passed in 3.37s
```

No further GPU attempt was made.  A completed remote gate receipt remains
required before any GO decision.

## Top-level structural-proof redesign

The final top-level review found that the prior message parser could accept
smuggled substrings and had not exercised vLLM's custom 400 serializer.  The
top-level proof no longer parses error prose at all.

An exact-image CPU probe now invokes vLLM 0.19's own
`validation_exception_handler` with the real `ChatCompletionRequest`
validation error.  Its safe result is:

```text
schema authority SHA-256:
14965e12cc2ec99e4987dfd8e3a7739b4475c33c30576310b2c5e7325eaff376

authority:
  vllm=0.19.0, fastapi=0.141.1, pydantic=2.13.4
  field=reasoning_effort
  allowed_values=[none, low, medium, high]
  rejected_value=xhigh
  validation={loc:[reasoning_effort], type:literal_error, input:xhigh}

vLLM validation_exception_handler:
  status=400
  body_keys=[error]
  error_keys=[code, message, param, type]
  type="Bad Request", param=null, code=400
  message_byte_length=525
  message_sha256=7554119ac74909d57b8cd354192bd38a53b171c4adc83c84f084fd3390348127
```

The same runtime authority is re-derived inside the one-shot serving container
and passed to the gate.  The gate requires its exact canonical digest and
content before issuing any completion request.  It then sends two otherwise
byte-identical top-level payloads: `reasoning_effort=low` must return 2xx with
native prompt IDs, while `reasoning_effort=xhigh` must return only the bounded
handler envelope above (including a 4 KiB message limit and no token fields).
The existing first-history nested `xhigh` request independently remains 2xx.
Thus the rejected top-level value, schema authority, accepted allowed twin,
and accepted nested twin establish the causal difference without trusting
English error text.

New full-gate adversarial coverage rejects a wrong authority enum/digest,
allowed-twin failure, unrelated error type, extra error/body keys, and an
oversized error body.  Existing model/media and infrastructure attacks remain
fail-closed.  No GPU retry was performed during this redesign.

## Trusted schema-authority boundary

The production `run_transport_gate` API no longer accepts a
`top_level_schema_authority` argument.  It now derives the authority itself
from the exact pinned vLLM runtime immediately before it sends any completion
request, then validates the result against the frozen authority and canonical
digest.  The Modal transport function calls this closed, no-argument gate API;
there is no caller-supplied authority path through the serving entrypoint.

Offline tests monkeypatch only the private runtime-derivation helper so they
remain independent of the image.  An attack regression asserts both that the
public signature has no authority parameter and that an attempted caller
keyword injection raises `TypeError`.  The existing low/top-level-xhigh and
nested-xhigh causal controls and the CPU-only real-handler probe are unchanged.

TDD evidence:

```text
RED:
2 failed, 30 deselected
  - public run_transport_gate still exposed top_level_schema_authority
  - Modal transport path still passed caller-derived authority

python3 -m pytest -q offkaggle/test_qwen38_transport_gate.py \
  offkaggle/test_qwen38_server_identity.py
........................................................................ [100%]
72 passed in 3.38s

python3 -m py_compile offkaggle/qwen38_transport_gate.py \
  offkaggle/modal_vllm_serve_qwen38.py
```

No GPU, model load, volume mount, secret, deployment, or remote transport run
was performed for this boundary-only change.
