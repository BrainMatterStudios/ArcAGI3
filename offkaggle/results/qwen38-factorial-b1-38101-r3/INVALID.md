# INVALID — shared solver artifact state

Do not use this block for promotion or temperature/vision conclusions.

The attempted isolation in `offkaggle/run_wave.py` assigned a unique
`solver.job_dir` before invoking `pc_driver.pc_main`. Inside `pc_main`, however,
a new `taaf.benchmark.Benchmark` was constructed without `job_dir`. During
`Benchmark.run()`, the framework copied `Benchmark.job_dir` (`None`) back onto
the solver, causing all four concurrent processes to fall back to the shared
repository-level `taaf_harness_artifacts` directory.

Consequently, identically named clone state, prompts, and transcripts could be
read or overwritten across arms. The generated `screen_summary.json` is not
valid scientific evidence even though all result files reached `stage=done`.

Root-cause chain:

1. `run_wave.isolate_solver_artifacts()` assigns the intended unique path.
2. `pc_driver.pc_main()` constructs `wave_bm` without `job_dir`.
3. `Benchmark.run()` executes `self.solver.job_dir = self.job_dir`, assigning
   `None`.
4. `HarnessSolver` falls back to `Path.cwd()/taaf_harness_artifacts`.

