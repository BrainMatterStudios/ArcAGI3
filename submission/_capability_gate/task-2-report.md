# Capability Gate — Task 2 Report

## RED

`/.venv/bin/python -m pytest submission/_capability_gate/test_serving_probe.py -q`
was run before `serving_probe.py` existed. It failed as intended: **7 failed**, each
with `ModuleNotFoundError: No module named 'serving_probe'`.

## GREEN

The focused Task 2 suite is now **7 passed**. It uses a local `127.0.0.1` fake
OpenAI-compatible HTTP server and exercises `/models`, `/chat/completions`, wrong
aliases, malformed responses, HTTP failure, a request timeout, crashed process,
CPU-offload log evidence, early completion, and both candidates' launch flags.

The final capability suite command was:

```text
.venv/bin/python -m pytest submission/_capability_gate -q
```

Result: **117 passed in 5.17s**.

`py_compile` passed for the new module and test, and `git diff --check` reported
no whitespace errors.

## Review hardening — round 1

Fresh reviewer counterexamples initially produced **16 failed / 4 passed** in the
focused suite. They exposed raw-quantization equality, substring path matching,
unvalidated `*.index.json` files, best-effort live dependencies, ambiguous CPU
offload log handling, unchecked chat response models/choices, and raw dependency
exceptions.

The hardened focused suite is now **25 passed**. It verifies that:

- extra official-like Qwen quantization metadata is retained only in `raw_config`,
  while the selected projection is Task 1-compatible and classifies as `GO`;
- roots use exact path components and reject symlink roots/escapes; only one
  canonical, parsed Hugging Face index with a nonempty string `weight_map` is valid;
- a complete live proof requires an alive process handle, argv reader, launch time,
  complete log evidence, successful `/models`, valid chat envelopes, and affirmative
  zero-offload evidence for a clean result;
- local fake HTTP tests reject malformed/wrong-model fingerprint and throughput
  responses, while a real static-plus-live result composes to Task 1 `GO` and its
  CPU-offload/crash variants classify as `INFRA_FAILURE`.

Final round-1 verification: `.venv/bin/python -m pytest submission/_capability_gate -q`
reported **135 passed in 10.77s**; `py_compile` and `git diff --check` were also run.

## Review hardening — round 2

Round-2 counterexamples added argv/log evidence conflicts, malformed CPU-offload
arguments, a process that exits while its log is read, and temperature-zero response
boundary attacks. The new focused cases initially failed because argv offload settings
were not incorporated into the final proof, log parsing returned on the first zero,
fingerprint validation did not bind its response to the 16-token request, and the
last process status check preceded log collection.

The probe now parses one normalized `--cpu-offload-gb` value as a finite nonnegative
number, rejects malformed or duplicate values, and lets any positive argv or log
observation dominate zero/disabled evidence. Log states and quantities are evaluated
per occurrence. It polls immediately after log collection/parsing and again just
before the clean return. Fingerprints require nonempty assistant text, `1..16`
integer completion usage, and one logprob entry per completion token.

Focused verification: **30 passed in 15.81s**.

## Review hardening — round 3

Explicit zero-quantity phrases are parsed before the generic `offloading … to CPU`
fallback. `Offloading 0 layers to CPU` and `Offloading 0 GiB to CPU` now record
clean zero-offload evidence; a positive quantity remains affirmative offload.
The focused regression suite reported **30 passed in 15.83s**.

## Evidence contract

`resolve_model_path` accepts exactly one safe, non-symlinked config root matching
the selected raw config fields and candidate path token. `collect_static_identity`
records raw `config.json`, raw-byte and exactly-one weight-index hashes, selected
Task 1 fields, and `_name_or_path` only when observed. `probe_server` returns only
the final `serve` object; all process, command-line, log, request, and clock
boundaries are injectable for deterministic local tests.
