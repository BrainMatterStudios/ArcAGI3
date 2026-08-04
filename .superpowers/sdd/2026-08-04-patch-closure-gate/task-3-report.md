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

## Round 1/5 review follow-up

### Additional RED evidence

The persisted-artifact test was changed to call `dry_run_arm`, read both
`patch_closure_result.json` files back with `json.loads`, and classify those
loaded objects.  A second test compares the result's contract fields with
`notebook_contract(build_arm(...))` and locks the exact public shape returned
by `behav_probe.report`.

Before the implementation change, the focused test run was red:

```sh
.venv/bin/python -m pytest submission/_ab_patch_closure/test_build_patch_closure.py::test_dry_run_emits_classifiable_pair submission/_ab_patch_closure/test_build_patch_closure.py::test_dry_run_uses_builder_contract_and_production_behavior_schema -q
```

```text
.F
AssertionError: {'token_counters', 'tool_counters'} !=
{'unresolved_games', 'n_games', 'corpus', 'per_game'}
1 failed, 1 passed in 0.11s
```

The generated notebook hook was also proved to leak parent-process state before
isolation:

```sh
.venv/bin/python -m pytest submission/_ab_patch_closure/test_build_patch_closure.py::test_generated_hook_exec_does_not_mutate_parent_process -q
```

```text
F
Differing items: tool_agent.run_sandboxed_python,
tool_agent._build_system_prompt, and python_tool_sandbox.run_sandboxed_python
1 failed in 1.02s
```

### Fix and GREEN evidence

- `dry_run.py` now calls the builder's public `build_arm` and
  `notebook_contract` interface in a unique temporary directory, then uses that
  generated contract verbatim as the result envelope.
- Its `behavior` object now matches `behav_probe.report` exactly at the public
  levels: `unresolved_games`, `n_games`, `corpus`, and `per_game`.  Tool/action
  and token evidence remains in the production row fields (`actions_total` and
  `gen_tokens`), rather than inventing a second behavior-counter schema.
- The mutation-heavy generated-hook tests re-execute themselves in isolated
  subprocesses.  Their child processes use unique temporary working/artifact
  directories.  The parent-process regression snapshots the tool-agent sandbox
  and prompt builders, sandbox runner, solver class, scorecard class, and
  diagnostics functions before and after the child run.

Focused isolation tests:

```sh
.venv/bin/python -m pytest submission/_ab_patch_closure/test_build_patch_closure.py::test_generated_hook_exec_does_not_mutate_parent_process submission/_ab_patch_closure/test_build_patch_closure.py::test_generated_hook_counts_animation_read_after_an_action_creates_frames submission/_ab_patch_closure/test_build_patch_closure.py::test_generated_hook_win_replay_extra_finish_calls_preserve_scorecard_safety -q
```

```text
...                                                                      [100%]
3 passed, 14 warnings in 3.36s
```

Dry run plus closure suite:

```sh
PATCH_CLOSURE_DRY_RUN_DIR="$(mktemp -d /tmp/arcagi3-task3-round1-XXXXXX)" \
  .venv/bin/python submission/_ab_patch_closure/dry_run.py
.venv/bin/python -m pytest submission/_ab_patch_closure -q
```

```text
wrote /tmp/arcagi3-task3-round1-.../base/patch_closure_result.json
wrote /tmp/arcagi3-task3-round1-.../candidate/patch_closure_result.json
state=NO_GO
30 passed, 14 warnings in 3.25s
```

Finally, the exact required combined command was run once, sequentially:

```sh
.venv/bin/python -m pytest submission/_ab_patch_closure submission/_duck_patched -q
```

It completed successfully (exit 0).  The terminal progress output was:

```text
........................................................................ [ 36%]
...........................................................sssssssssssss [ 73%]
sssssssssssss...........................
```

The prior cross-suite contamination concern is resolved by process isolation.
