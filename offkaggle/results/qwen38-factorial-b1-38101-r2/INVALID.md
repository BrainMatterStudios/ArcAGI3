# Invalid screening block

This block was terminated deliberately and must not be used for promotion.

Reasons:

- The four concurrent processes inherited `solver.job_dir=None`, so same-named
  `k000` through `k006` runtime-state, prompt, and transcript files collided
  under the shared worktree-level `taaf_harness_artifacts` directory.
- Three analyzer requests hit Modal's default 300-second web-function timeout,
  despite the analyzer contract allowing turns up to 900 seconds.

The block was stopped before completion to contain GPU cost. Fixes are in local
commit `910e2fc`; rerun only after the updated Qwen3.8 Modal app is explicitly
approved and deployed.
