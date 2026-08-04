# Task 3 report — production-shaped GPU-free dry run

## Delivered

- Added `submission/_ab_patch_closure/dry_run.py`.
  - `dry_run_arm(arm, output_dir)` writes `patch_closure_result.json` and
    returns that same complete result object.
  - The deterministic local fake sessions emit exactly `k000` through `k027`,
    all required classifier source games, terminal states, action/tool/token
    counters, source and patch hashes plus matching `identity`, captured and
    queried animation evidence, one candidate grinder-age trigger, and the
    canonical local terminal/heartbeat/close evidence.  In particular,
    `stale_close_count` is `null`.
  - Both arms have equal levels; the real classifier therefore returns the
    genuine neutral `NO_GO`, never a forced `GO`.
- Added `test_dry_run_emits_classifiable_pair` to
  `submission/_ab_patch_closure/test_build_patch_closure.py`.

## TDD evidence

### RED

Command:

```sh
.venv/bin/python -m pytest submission/_ab_patch_closure/test_build_patch_closure.py::test_dry_run_emits_classifiable_pair -q
```

Output before the implementation:

```text
ModuleNotFoundError: No module named 'dry_run'
1 error in 0.03s
```

### GREEN

The same targeted command after the implementation:

```text
.                                                                        [100%]
1 passed in 0.03s
```

## Runtime and verification

```sh
.venv/bin/python submission/_ab_patch_closure/dry_run.py
```

Output:

```text
wrote .../scratchpad/patch_closure_dry_run/base/patch_closure_result.json
wrote .../scratchpad/patch_closure_dry_run/candidate/patch_closure_result.json
state=NO_GO
```

The produced artifact was then read by the real CLI classifier.  It reported
`state: NO_GO`, `levels_excluding_ft09_delta: 0`, no first unlocks, a 1.0
animation-query rate, one grinder-age engagement, safe scorecard evidence, and
`stale_close_count: null`.

Additional checks:

```sh
.venv/bin/python -m py_compile submission/_ab_patch_closure/dry_run.py
.venv/bin/python -m pytest submission/_ab_patch_closure -q
git diff --check
```

Results: compile succeeded, the patch-closure suite passed (`28 passed`), and
the diff check was clean.  The transient dry-run artifacts were moved out of
the worktree after verification.

## Self-review

- The dry run imports the existing classifier configuration and diagnostics
  collectors rather than duplicating their safety rules.
- It hashes the same source notebook and patch file used by the builder, so the
  top-level identity fields and nested identity block cannot diverge.
- The test reaches the observable boundary: real JSON artifacts pass through
  the frozen classifier and assert the intended neutral verdict.
- Invalid arm names fail explicitly before creating output.

## Concern

The requested combined command

```sh
.venv/bin/python -m pytest submission/_ab_patch_closure submission/_duck_patched -q
```

does not pass in this checkout, independent of this task.  It fails after the
existing generated-hook tests in `test_build_patch_closure.py` leak patched
`tool_agent` state into `_duck_patched/test_animation_sandbox.py`:
`test_prompt_gains_exactly_one_line` sees duplicate animation prompt lines.
The failure reproduces when the new Task 3 test is deselected; running
`submission/_duck_patched` alone and `submission/_ab_patch_closure` alone both
pass.  No reviewed production interface was changed to address this unrelated
test-isolation defect.
