# INVALID — stopped after shared-state collision was detected

Do not use this partial block for any behavioral conclusion.

The paired control/temperature-1.0 run was stopped shortly after launch when
live filesystem inspection proved both processes were updating the shared
repository-level `taaf_harness_artifacts` directory instead of their declared
isolated output roots. The Qwen3.8 Modal container was then explicitly
terminated.

The root cause is the same as the re-audited block-1 attempt: `pc_driver.py`
constructs a new `Benchmark` without `job_dir`, and `Benchmark.run()` resets the
solver's previously assigned `job_dir` to `None`.

This block consumed startup plus a short partial run only. It produced no
final score rows and has zero evidentiary weight.

