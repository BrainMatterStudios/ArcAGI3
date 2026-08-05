# Capability model gate — Task 1 report

Implementation commit: `ed1cac0401d3d2c2a981bddc059a2403bd0c62b2`

## RED

- Initial schema test run: collection failed with
  `ModuleNotFoundError: No module named 'capability_config'`, because the new
  decision module did not exist.
- Defensive malformed-status test run: 2 failures proved that non-boolean
  `timed_out` row values and non-boolean serve `healthy` values were being
  accepted as `GO`.

## GREEN

- `.venv/bin/python -m pytest submission/_capability_gate/test_capability_config.py -q`
  → `34 passed`.
- `.venv/bin/python -m py_compile submission/_capability_gate/capability_config.py submission/_capability_gate/test_capability_config.py`
  → exit 0.
- `git diff --check` → exit 0 before the implementation commit.

## Frozen decision behavior

- `INVALID`: malformed or missing candidate identity/configuration, malformed
  values, or a missing/duplicate panel or baseline row.
- `INFRA_FAILURE`: CPU offload, server crash, or an unhealthy server.
- `NO_GO`: a well-formed run misses a behavioral/resource criterion.
- `GO`: at least 95% successful tool executions per assistant turn, at least
  two target first-level completions, combined control regression below two
  levels, and no serve/game budget breach.

Selection excludes non-GO runs and resolves ties by target unlocks, target-level
gains versus the baseline, protocol success, tokens per second, then candidate
key.
