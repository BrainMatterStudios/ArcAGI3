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
