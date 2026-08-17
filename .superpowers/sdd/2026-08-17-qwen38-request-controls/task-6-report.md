# Task 6 report — frozen replay trace

## Status and scope

Implemented the zero-GPU frozen replay contract and closed every round-1
review finding. This round changed only:

- `offkaggle/qwen38_replay_trace.py`
- `offkaggle/test_qwen38_replay_trace.py`
- `offkaggle/modal_vllm_serve_qwen38.py`
- `offkaggle/test_qwen38_server_identity.py`
- this report

No GPU, endpoint, external network, Modal, Kaggle, protected-artifact
reconstruction, secret access, deployment, or shared-state action was
performed. The pre-existing dirty ledger, result, and harness-artifact paths
were not modified or staged.

## Round-1 closure

### Executable manifest-gated capture

- `ReplayCaptureSession.from_paths` safely loads the parent-anchored manifest,
  raw parent challenge, corpus authority, endpoint fingerprint, bearer token,
  and trace head before any endpoint call.
- Every scheduled request is checked before authenticated identity lookup and
  checked again immediately before append.
- The CLI supports `--capture-order-index`, `--finalize`, and the original
  `--preflight-only`. Protected/default requests enter only through a bounded
  inherited JSON file descriptor (`--request-fd`); they are never loaded by
  pathname or printed. Public-synthetic requests may be derived only from the
  separately authorized exact-schema corpus.
- The client retains native vLLM prompt/generated token IDs and appends them
  through the same production writer exercised by direct capture tests.

### Corpus, controls, identity, and outcome binding

- Protected request descriptors now bind the canonical digest of the exact
  `{model,messages}` request projection. Unrelated prompt content fails before
  identity/network/write and again at direct append.
- The public-synthetic schema is a closed OpenAI-compatible allowlist. It
  rejects unknown fields and kinds, credential/header/environment containers,
  non-built-in JSON values, excess images, malformed data URLs, non-PNG bytes,
  and oversized corpora. Valid bounded PNG `image_url` parts are accepted.
- Prompt/response IDs and protected/default game strata are pattern bounded;
  finish reason and outcome are closed enums. Outcome is derived from the
  response structure and cannot be supplied by a caller.
- Authenticated `/v1/identity` must exactly match the manifest's realized
  revision/runtime/tokenizer/template/parser identity. The endpoint
  fingerprint, identity digest, and run challenge are bound into capture.

### Freshness and replay rejection

- The parent supplies a 256-bit raw challenge whose digest is manifest-bound.
  Identity and each request use deterministic, domain-separated correlation
  IDs. The proxy echoes only exact lowercase 64-hex correlations.
- The authenticated identity correlation is consumed exactly once with
  `O_CREAT|O_EXCL` in the mounted-cache challenge ledger
  (`/cache/arc3-replay-challenges`, configurable for tests). Reusing the same
  parent anchor in a second capture session returns a generic 409. Because the
  ledger is on the Modal cache volume, the rejection survives container
  restart while that volume is retained.
- The writer recomputes the scheduled request correlation rather than trusting
  the caller. Response IDs must be safe and unique within the run.

### Complete, adversarially checked traces

- Immutable sequence envelopes remain chained to the manifest and previous
  envelope. Head, record files, and final marker are exact-directory checked.
- Reads use `lstat`, regular-file and single-link checks, `O_NOFOLLOW`, and
  device/inode/size stability. Directory identity and entries are rechecked
  after the read to reject swaps and sidecars.
- Prefix validation is explicitly in-progress and never completion. Complete
  validation requires exactly all 120 scheduled rows and reuses the full
  schedule/control/challenge/correlation/identity/uniqueness validator.
- Finalization is one-shot via exclusive `trace-final.json`. It commits the
  manifest, challenge, exact record count, final envelope, and ordered response
  IDs. Eligibility requires the separately parent-held final commitment digest;
  tail deletion and coordinated record/head/final rewrites are rejected.

### Schedule and offline behavior

- The schedule test now asserts balance by arm and within-block position.
- The offline CLI test injects a `sitecustomize` socket blocker. Its successful
  subprocess run therefore demonstrates that preflight does not attempt
  network access rather than relying on proxy environment variables.

## RED evidence

The first adversarial review selection was run against the prior implementation:

```text
.venv/bin/python -m pytest -q offkaggle/test_qwen38_replay_trace.py \
  -k 'manifest_gated_capture or unrelated_prompt or wrong_run_challenge or \
      complete_trace_requires or closed_leakage or public_synthetic_exact_schema or \
      safe_preflight or outcome_is_derived or matching_authenticated_identity or \
      schedule_is_balanced'
14 failed, 54 deselected
```

The server correlation test initially failed before proxy echo support:

```text
1 failed, 37 deselected
```

The direct-writer correlation and coordinated-rewrite tests were then added
against the partially fixed implementation and both failed as intended:

```text
2 failed, 68 deselected
```

The protected request-FD CLI test initially failed because `--request-fd` did
not exist:

```text
1 failed, 70 deselected
```

Finally, the one-shot server challenge test initially observed a second 200
before the persistent consumption ledger was added:

```text
1 failed, 37 deselected
```

## GREEN and verification evidence

Focused adversarial selection after the main fix:

```text
14 passed, 54 deselected in 2.00s
```

Complete Task 6 replay suite after the final hardening changes:

```text
71 passed
```

Task 6 plus request-control, result-consumer, server-identity, and serving
fidelity suites:

```text
.venv/bin/python -m pytest -q \
  offkaggle/test_qwen38_replay_trace.py \
  offkaggle/test_qwen38_request_controls.py \
  offkaggle/test_qwen38_result_contract.py \
  offkaggle/test_qwen38_server_identity.py \
  offkaggle/test_offkaggle.py
389 passed in 9.47s
```

Fresh syntax, changed-file Ruff, whitespace, and repository-diff checks:

```text
.venv/bin/python -m py_compile <four changed Python files>
ruff check <four changed Python files>
git diff --check
All checks passed!
```

## Remaining operational facts

- Existing artifacts remain replay-ineligible. A newly approved corpus,
  token-ID audit authority, fresh never-reused parent challenge, and 120 fresh
  endpoint responses are still required for R1.
- The one-shot server ledger depends on retention of the mounted cache volume.
  Deleting that volume is an explicit administrative reset and must not occur
  during an audited replay campaign.
- No live endpoint comparison was performed; Task 7 remains responsible for
  the actual approved identity artifact and live gate.

---

# Task 6 report — round 2 authenticated persistent replay

## Status and scope

All round-2 critical and important findings are closed locally. The supported
capture workflow is now a single persistent process that authenticates one
server session, captures the exact 120-row schedule, semantically validates
every row, and only then creates and prints the final commitment.

This round changed only:

- `offkaggle/qwen38_replay_receipt.py`
- `offkaggle/qwen38_replay_trace.py`
- `offkaggle/modal_vllm_serve_qwen38.py`
- `offkaggle/test_qwen38_replay_trace.py`
- `offkaggle/test_qwen38_server_identity.py`
- this report

No external network, GPU, Modal, Kaggle, deployment, secret rotation, or live
volume operation was performed. The pre-existing dirty submission ledger,
result directory, and harness artifacts were not modified or staged.

## Round-2 closure

### Persistent exact-120 capture

- The per-row/finalize CLI was replaced with one `--capture-all` workflow.
  Protected/default capture accepts one bounded inherited `--requests-fd`
  document containing the exact ten prompt requests; it does not read them by
  path or print their contents. The same authenticated session captures all
  120 scheduled rows. A real subprocess test completes the production capture
  coordination and finalization path.
- R1 construction requires exactly ten prompt projections. The deterministic
  schedule is exactly 10 prompts × 3 seeds × 4 arms = 120 rows. Finalization
  runs the complete schedule, control, identity, correlation, signed-receipt,
  uniqueness, and sequence validator before creating `trace-final.json`.
  An off-schedule 120th row cannot produce an anchor.

### Server-authenticated, artifact-verifiable receipts

- A new Ed25519 receipt module uses canonical bounded JSON and strict signed
  documents. The manifest carries the public verification key only; the
  server private key is supplied at runtime through
  `ARC3_REPLAY_RECEIPT_PRIVATE_KEY` and is never written into replay records.
- The signed session authority binds a domain, manifest, one-shot challenge,
  random session ID, server identity, receipt public key, and exact row count.
  The signed per-response receipt binds a separate domain, session/challenge,
  sequence, exact request digest/correlation, response ID, raw response-body
  digest, trace/token claims digest, server identity, and a one-use append
  capability digest.
- The raw 256-bit append capability is returned only with the live response,
  verified by the writer, and omitted from the trace. Consequently a copied
  signed artifact alone cannot invoke the exported writer. Wrong signatures,
  bodies, requests, correlations, identities, sequences, capabilities,
  duplicate response receipts, in-run receipt replay, and second-session
  challenge reuse all fail closed.

### Scored request and outcome fidelity

- Exact bounded request projection now supports the scored OpenAI shape:
  system/user/assistant/tool roles, multimodal PNG user content, assistant
  reasoning and tool calls, tool result linkage by `tool_call_id`, the exact
  Python tool definition, and `tool_choice`. First-turn and continuation/tool
  history fixtures are covered without protected content.
- Text is bounded for size, control characters, JSON depth/node count, and
  secret-bearing patterns. PNG data URLs are bounded and fully parsed through
  chunk framing, CRC checks, a unique valid IHDR with positive bounded
  dimensions, IDAT presence, and terminal IEND.
- Tool-call arguments must parse as exact bounded JSON. Outcome derivation also
  enforces finish-reason consistency for content, tool calls, empty output,
  length, and content filtering. Malformed or inconsistent responses become
  `parse_error`.

### Filesystem and durability hardening

- Every authorized path ancestor is checked as a real non-symlink directory.
  File reads compare `lstat`, the opened descriptor, and a post-read `lstat`
  for device, inode, type, link count, and size, while directory identity and
  entries are rechecked. Symlinked ancestors, hardlinks, aliases, sidecars,
  and same-name swaps are rejected.
- The challenge/session ledger is safely opened, serialized with a lock, and
  advanced by exact sequence. State and parent directory are fsynced before a
  response is released. Production wiring explicitly calls
  `hf_cache_vol.commit`; the local server test verifies 121 persistence-hook
  calls (one session plus 120 responses), failure-closed behavior, row replay
  rejection, and raw-challenge reuse rejection.
- The final commitment binds ordered unique receipt hashes and the one signed
  session authority in addition to the existing chain commitments.

## Fresh RED evidence

The new adversarial tests were first run against the round-1 implementation or
the relevant partially hardened implementation:

```text
request-schema/PNG/secret-policy selection:
8 failed, 1 passed, 71 deselected

receipt module before implementation:
1 failed

direct writer fabrication/replay/capability attacks:
5 failed

signed server session before protocol support:
1 failed

semantic finalization before full validation:
1 failed

real production-process --capture-all workflow before CLI redesign:
1 failed

symlinked ledger ancestor before ancestor validation:
1 failed

inconsistent empty length outcome before derivation hardening:
1 failed
```

Each selection was rerun green after its implementation. The real-process
test alone completed in 5.84 seconds, and the combined replay/server suites
completed with 127 passing tests.

## Final GREEN and verification evidence

The fresh complete regression command was:

```text
.venv/bin/python -m pytest -q \
  offkaggle/test_qwen38_replay_trace.py \
  offkaggle/test_qwen38_request_controls.py \
  offkaggle/test_qwen38_result_contract.py \
  offkaggle/test_qwen38_server_identity.py \
  offkaggle/test_offkaggle.py
407 passed in 30.48s
```

Fresh syntax, lint, and whitespace checks also passed:

```text
.venv/bin/python -m py_compile <five changed Python files>
ruff check <five changed Python files>
git diff --check
All checks passed!
```

## Remaining operational facts

- A real campaign must provision a server private key whose public key exactly
  matches the approved manifest. No private key was generated for production,
  persisted in this repository, rotated, or deployed by this task.
- Restart durability is implemented through explicit Modal volume commit and
  locally verified through the persistence-hook contract. A live Modal restart
  was not exercised, so this report does not claim live infrastructure proof.
- Existing artifacts remain replay-ineligible. A newly approved exact ten-
  prompt corpus, fresh never-reused parent challenge, live authenticated
  identity, and 120 fresh endpoint responses remain required for R1.

---

# Task 6 report — round 3 exact request/outcome validation

## Status and scope

Closed the round-3 validation findings on top of the signed persistent replay
implementation. This round changed only:

- `offkaggle/qwen38_replay_trace.py`
- `offkaggle/test_qwen38_replay_trace.py`
- this report

Task 7 commit `2ded21d` landed concurrently. No Task 7 transport-gate or Modal
server code was edited or staged by this round. The pre-existing dirty ledger,
results, and harness artifacts remain untouched.

## Round-3 closure

### Exact scored tool history

- Pending assistant tool calls are now an ordered queue. While it is nonempty,
  only the next exact tool result is legal. Every call ID is unique across the
  complete history, calls cannot be resolved out of order, and the request may
  not end or continue to another role with unresolved calls.
- Python arguments in both scored request history and response outcomes must be
  exact JSON objects containing only a string `code` field. Lists, missing or
  unknown keys, additional keys, and non-string code are rejected; they can no
  longer become `success_tool_call`.

### Fail-closed response outcomes

- A response choice with a missing or non-object `message` is always
  `parse_error`, for every allowed finish reason. A valid `empty_response`
  therefore still requires a structurally valid message object.
- Tool-call outcome classification reuses the exact dispatchable Python
  argument validator before returning success.

### Bounded public-artifact content

- Public-synthetic text detection now covers colon/equal and whitespace,
  underscore, or hyphen separators for authorization, API keys, passwords,
  passphrases/passcodes, credentials, private/client/secret keys, client
  secrets, token assignments, PEM private-key markers, and common `sk-`
  values.
- An additional conservative detector rejects unlabeled 32+-character token
  candidates only when they span at least three character classes and have at
  least 4.0 bits/character of Shannon entropy. Benign discussion such as API
  key rotation or credential-handling guidance remains accepted. Public
  requests are still bound byte-for-byte to the separately supplied audited
  corpus authority digest.

### Real PNG image streams

- PNG validation derives exact decompressed row widths from IHDR color type,
  bit depth, dimensions, and either non-interlaced or all seven Adam7 passes.
- The concatenated IDAT data must be one complete zlib stream with no trailing
  or unconsumed data, its output must equal the exact bounded scanline length,
  and every row filter byte must be 0–4. Empty IDAT, invalid zlib, truncated or
  oversized scanlines, invalid filters, and decompression expansion now fail.

## Fresh RED evidence

The first focused round-3 attack selection against the round-2 implementation
produced:

```text
16 failed, 4 passed, 84 deselected
```

After reading the full review, the attack matrix was expanded and observed
failing before its corresponding implementation:

```text
unresolved/out-of-order/user-interleaved/reused tool IDs: 4 failed
missing/non-object message across every finish reason: 8 failed, 8 passed
passphrase/private-key/PEM/high-entropy credential variants: 4 failed
decompression-expansion PNG: 1 failed, 1 passed
non-dispatchable request-history Python arguments: 3 failed
```

## Final GREEN and verification evidence

Complete Task 6 replay suite:

```text
.venv/bin/python -m pytest -q offkaggle/test_qwen38_replay_trace.py
132 passed in 21.13s
```

Fresh five-suite regression after the final exact request-argument change:

```text
.venv/bin/python -m pytest -q \
  offkaggle/test_qwen38_replay_trace.py \
  offkaggle/test_qwen38_request_controls.py \
  offkaggle/test_qwen38_result_contract.py \
  offkaggle/test_qwen38_server_identity.py \
  offkaggle/test_offkaggle.py
452 passed in 26.07s
```

Changed-file syntax, Ruff, and whitespace checks passed. No network, GPU,
Modal, Kaggle, deployment, shared-state write, or push was performed.

---

# Task 6 report — round 4 closed public artifacts and response messages

## Status and scope

Closed the expanded round-4 findings on top of Task 7 commits `2ded21d` and
`5bb8bbc`. This round changed only:

- `offkaggle/qwen38_replay_trace.py`
- `offkaggle/test_qwen38_replay_trace.py`
- this report

No Task 7 transport or Modal server code was edited or staged. Existing dirty
ledger, result, and harness-artifact paths remain untouched.

## Round-4 closure

### Explicit public-string authority

- Public-synthetic authority is no longer only a corpus digest plus a text
  heuristic. Its exact schema now requires `allowed_string_sha256s`, the
  sorted unique SHA-256 allowlist of every persisted string value in the
  corpus. Legacy/self-incomplete authority documents fail closed. Changing any
  persisted public string therefore requires a separately audited authority
  update as well as a corpus-digest update.
- Defense-in-depth scanning now reaches prompt IDs, string strata, assistant
  tool-call IDs, matching tool-result IDs, message/reasoning/tool text, and the
  parsed Python `code` string. Flexible separator/spelling cases for
  authorization, API keys, `secret`, `passwd`, client secrets, GitHub tokens,
  and existing private-key/token patterns reject. Benign policy discussion
  remains accepted.
- Existing public-synthetic authorities from before this round are
  intentionally invalid and must be regenerated and independently audited.
  Protected/default replay corpus contracts are unchanged.

### Metadata-free strict PNG state machine

- Only `IHDR`, validated `PLTE`, one or more consecutive `IDAT` chunks, and
  terminal `IEND` are accepted. Text, compressed text, international text,
  EXIF, unknown ancillary, and unknown critical chunks are rejected rather
  than retained in the ordinary public artifact.
- `PLTE` must occur at most once before IDAT, has an exact nonempty RGB-triplet
  length, is required for indexed color, forbidden for grayscale types, and
  cannot exceed the indexed bit-depth capacity. IDAT chunks cannot be
  interleaved with any other chunk.
- Indexed scanlines are unfiltered for all PNG filter types and Adam7 passes;
  every decoded palette index must refer to an actual palette entry. The prior
  exact zlib-size, filter-byte, dimension, and decompression bounds remain.

### Exact response assistant messages

- Outcome derivation requires `role="assistant"`, required `content`, only the
  allowed `role/content/reasoning/tool_calls` keys, exact content/reasoning
  types, and finish-compatible tool calls. Missing role/content, user role,
  list content, unknown fields, invalid reasoning, non-tool null content, and
  content mixed with tool calls become `parse_error`.
- Tool-call responses are bounded to 1–8 exact calls with unique IDs. Python
  arguments remain the exact `{code: string}` schema and code must now contain
  at least one non-whitespace character, matching the scored dispatch path.

## Fresh RED evidence

The combined expanded attack selection was run before production changes:

```text
33 failed, 21 passed, 113 deselected
```

Those failures covered five alternate low-entropy credential strings, two
secret tool IDs, two secret corpus identifiers, five metadata/unknown PNG
chunks, nonconsecutive IDAT, five palette violations, ten malformed assistant
message dictionaries, and three blank Python programs. The separate explicit
authority test also failed against the legacy three-field authority:

```text
1 failed, 167 deselected
```

## Final GREEN and verification evidence

Expanded round-4 focused selection:

```text
55 passed, 113 deselected
```

Complete Task 6 replay suite:

```text
.venv/bin/python -m pytest -q offkaggle/test_qwen38_replay_trace.py
168 passed in 20.37s
```

Fresh five-suite regression:

```text
.venv/bin/python -m pytest -q \
  offkaggle/test_qwen38_replay_trace.py \
  offkaggle/test_qwen38_request_controls.py \
  offkaggle/test_qwen38_result_contract.py \
  offkaggle/test_qwen38_server_identity.py \
  offkaggle/test_offkaggle.py
488 passed in 26.22s
```

Changed-file `py_compile`, Ruff, and repository whitespace checks passed. No
network, GPU, Modal, Kaggle, deployment, shared-state write, or push occurred.

---

# Task 6 report — round 5 anchored authority and request-linked tool outcomes

## Status and scope

Closed every finding in the frozen round-5 review of commit `5e4fb7e`. This
round changed:

- `offkaggle/qwen38_replay_trace.py`
- `offkaggle/test_qwen38_replay_trace.py`
- `offkaggle/modal_vllm_serve_qwen38.py`, only to pass the already available
  decoded request into the shared trace-claims calculation
- `offkaggle/test_qwen38_server_identity.py`, only to keep the signed-server
  integration fixture on the exact replay request shape
- this report

The Modal hunk preserves all Task 7 transport-gate behavior. Existing dirty
ledger, result, and harness-artifact paths remain untouched.

## Round-5 closure

### Independent public-synthetic trust root

- Public-synthetic validation now requires a separately supplied expected
  SHA-256 of the exact authority document. Exact equality is checked before
  the authority can authorize the corpus; changing the corpus and generating
  a matching new authority no longer passes under the parent-held digest.
- The manifest freezes that authority digest, validates its role-dependent
  presence, and requires the same digest again when loading the corpus for
  preflight or capture. The chain is therefore parent-held expected manifest
  digest -> immutable manifest -> frozen authority digest -> exact authority
  -> exact raw corpus digest. No production helper creates or blesses an
  authority from a candidate corpus.
- Attacks using `password is hunter2`, `api key is value-123`, an authorization
  token string, and `password=hunter2` encoded directly in valid RGB pixel
  bytes all reject when paired with a freshly generated attacker authority.
  PNG semantic secret-scanning is unnecessary because the independent
  commitment pins the exact audited corpus bytes.
- Older public-synthetic manifests and authorities without this parent-held
  commitment are intentionally incompatible and must be rebuilt after audit.

### Every persisted identifier channel

- The common identifier validator now rejects recognized credential forms for
  all corpus roles, projected prompt/game identifiers, request-history tool
  IDs, response IDs, and stored trace identifiers. It includes the standard
  AWS access-key shape `AKIA` plus 16 uppercase alphanumeric characters, as
  well as the existing OpenAI/GitHub forms.
- The identifier policy intentionally uses exact credential patterns rather
  than the public-text entropy heuristic, so normal vLLM UUID-shaped response
  IDs remain valid.

### Request-linked tool-call outcomes and signed claims

- Outcome derivation now receives the originating request. A response tool
  call is `success_tool_call` only when the exact request projection validates
  and contains the exact Python tool declaration plus `tool_choice="auto"`.
  No-tools and mismatched-declaration responses become `parse_error`; the
  valid declared-Python case remains successful.
- The client append path and server receipt path call the same request-aware
  trace-claims helper. The server passes the decoded canonical request body,
  so the signed receipt and client recomputation cannot disagree.
- The real proxy/process integration exercised all 120 responses as
  unsolicited Python calls and verified that every signed, captured row was
  `parse_error` while the one-session sequence and durability properties
  remained intact.

## Fresh RED evidence

The first parent-trust and identifier attack batch failed before production
changes:

```text
7 failed, 168 deselected
```

The separate changed-corpus/fresh-authority attack failed before exact
parent-digest equality was added:

```text
1 failed, 175 deselected
```

The first centralized identifier implementation overreached into the public
text entropy heuristic; a realistic vLLM UUID-shaped response ID caught that
false positive before the implementation was narrowed:

```text
1 failed, 177 deselected
```

After reading the frozen review, the exact AWS and request-linkage attacks
failed while the already implemented alternate-string and RGB-pixel trust-root
attacks passed:

```text
7 failed, 4 passed, 178 deselected
```

## Final GREEN and verification evidence

Frozen-review focused attack selection:

```text
11 passed, 178 deselected
```

Real 120-row proxy/capture integration with unsolicited tool responses:

```text
1 passed, 188 deselected
```

Complete Task 6 replay suite:

```text
.venv/bin/python -m pytest -q offkaggle/test_qwen38_replay_trace.py
190 passed in 20.95s
```

Fresh five-suite regression:

```text
.venv/bin/python -m pytest -q \
  offkaggle/test_qwen38_replay_trace.py \
  offkaggle/test_qwen38_request_controls.py \
  offkaggle/test_qwen38_result_contract.py \
  offkaggle/test_qwen38_server_identity.py \
  offkaggle/test_offkaggle.py
510 passed in 26.17s
```

Changed-file `py_compile`, Ruff, and repository whitespace checks passed. No
network, GPU, Modal, Kaggle, deployment, shared-state write, or push occurred.

---

# Task 6 report — round 6 closed identifier namespaces

## Status and scope

Closed the round-6 identifier probes without extending the credential-family
blacklist. This round changed:

- `offkaggle/qwen38_replay_trace.py`
- `offkaggle/test_qwen38_replay_trace.py`
- `offkaggle/test_qwen38_server_identity.py`, only to use the pinned vLLM
  response-ID shape in its signed-server fixture
- `offkaggle/test_qwen38_transport_gate.py`, only to use the same response-ID
  shape in its loopback fixture and remove an unused import
- this report

Existing dirty ledger, result, and harness-artifact paths remain untouched.

## Round-6 closure

- The former shared open identifier grammar is replaced by closed namespaces
  matching the replay protocol and scored fixtures:
  - protected/default prompt IDs: `p-NN`
  - public-synthetic prompt IDs: `public-N`
  - protected/default games: `gN`
  - public-synthetic game: exact `synthetic`
  - vLLM response IDs: `chatcmpl-` plus exactly 32 lowercase hex characters
  - scored tool-call IDs: `call_` plus exactly five decimal digits
- Corpus, projected-manifest, response extraction, request-history tool calls,
  and stored trace records all use their role-specific validator. The generic
  identifier allowlist is no longer used for these persisted channels.
- Exact `passwd-hunter2`, temporary AWS `ASIAIOSFODNN7EXAMPLE`, and
  fine-grained `github_pat_...` probes reject in prompt, game, response, and
  public tool-ID positions as applicable. The existing 32-hex vLLM response
  positive control remains accepted.
- Synthetic tool-ID fixtures were aligned with the scored trace source, which
  emits `call_NNNNN`; response fixtures were aligned with the pinned vLLM UUID
  shape. No transport-gate production behavior changed.

## Fresh RED evidence

The first omitted hyphen-separated password probe failed in protected/default
prompt IDs and the response ID before production changes:

```text
3 failed, 1 passed, 189 deselected
```

After expanding the reviewer matrix and separating prompt/game cases so every
channel executed independently, the exact attack selection failed:

```text
15 failed, 4 passed, 195 deselected
```

Those failures covered ASIA in prompt/game/response/tool channels,
`github_pat_...` in prompt/game/response channels, and `passwd-hunter2` in
prompt/game/response/tool channels. Existing regex defenses accounted for the
four already-green public cases; the persisted closed namespaces account for
the final result.

## Final GREEN and verification evidence

Expanded identifier attack matrix plus normal vLLM UUID positive control:

```text
20 passed, 194 deselected
```

Complete Task 6 replay suite:

```text
.venv/bin/python -m pytest -q offkaggle/test_qwen38_replay_trace.py
214 passed in 20.51s
```

The first six-suite run correctly exposed 14 transport-gate test fixtures
still using `chatcmpl-gate-1`; the other 541 tests passed. After aligning that
fixture and the signed-server fixture with the pinned vLLM response-ID shape:

```text
.venv/bin/python -m pytest -q \
  offkaggle/test_qwen38_transport_gate.py \
  offkaggle/test_qwen38_replay_trace.py \
  offkaggle/test_qwen38_request_controls.py \
  offkaggle/test_qwen38_result_contract.py \
  offkaggle/test_qwen38_server_identity.py \
  offkaggle/test_offkaggle.py
555 passed in 29.09s
```

The transport gate also passed independently:

```text
.venv/bin/python -m pytest -q offkaggle/test_qwen38_transport_gate.py
21 passed in 3.22s
```

Changed-file `py_compile`, Ruff, and repository whitespace checks passed. No
network, GPU, Modal, Kaggle, deployment, shared-state write, or push occurred.

---

# Task 6 report — round 7 corrected the pinned vLLM response-ID shape

## Status and scope

Corrected the round-6 response-ID grammar to the exact pinned vLLM v0.19
protocol. That release's `random_uuid()` produces 16 lowercase hex characters,
so native IDs are `chatcmpl-{16hex}`, not the 32-hex form assumed in round 6.
This round changed only:

- `offkaggle/qwen38_replay_trace.py`
- `offkaggle/test_qwen38_replay_trace.py`
- `offkaggle/test_qwen38_server_identity.py`, fixture shape only
- `offkaggle/test_qwen38_transport_gate.py`, fixture shape only
- this report

No other identifier namespace or transport behavior changed. Existing dirty
ledger, result, and harness-artifact paths remain untouched.

## TDD evidence

Before the production grammar changed, a real 16-hex native ID failed while
all independently specified malformed/credential cases already rejected:

```text
1 failed, 6 passed, 213 deselected
```

After changing only the response-ID length boundary:

```text
7 passed, 213 deselected
```

The focused cases prove exact acceptance of `chatcmpl-0123456789abcdef` and
rejection of 15-hex, 17-hex, nonhex, ASIA, fine-grained GitHub PAT, and
hyphen-separated password variants.

## Final GREEN and verification evidence

Complete Task 6 replay suite:

```text
.venv/bin/python -m pytest -q offkaggle/test_qwen38_replay_trace.py
220 passed in 21.10s
```

Transport-gate suite:

```text
.venv/bin/python -m pytest -q offkaggle/test_qwen38_transport_gate.py
21 passed in 3.19s
```

Fresh six-suite regression:

```text
.venv/bin/python -m pytest -q \
  offkaggle/test_qwen38_transport_gate.py \
  offkaggle/test_qwen38_replay_trace.py \
  offkaggle/test_qwen38_request_controls.py \
  offkaggle/test_qwen38_result_contract.py \
  offkaggle/test_qwen38_server_identity.py \
  offkaggle/test_offkaggle.py
561 passed in 29.89s
```

Changed-file `py_compile`, Ruff, and repository whitespace checks passed. No
network, GPU, Modal, Kaggle, deployment, shared-state write, or push occurred.
