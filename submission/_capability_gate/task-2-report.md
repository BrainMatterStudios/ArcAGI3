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

## Evidence contract

`resolve_model_path` accepts exactly one safe, non-symlinked config root matching
the selected raw config fields and candidate path token. `collect_static_identity`
records raw `config.json`, raw-byte and exactly-one weight-index hashes, selected
Task 1 fields, and `_name_or_path` only when observed. `probe_server` returns only
the final `serve` object; all process, command-line, log, request, and clock
boundaries are injectable for deterministic local tests.
