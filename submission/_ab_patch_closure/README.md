# Patch-closure GPU gate

This directory contains the paired private Kaggle kernels for the frozen
patch-closure A/B gate. The base and candidate arms must be built from the
same checked-in rig source, run independently, and classified only from their
downloaded result artifacts.

## Reviewed canonical-pair preflight

The checked-in pair is the reviewed default. Do **not** run the preparer before
using it. Verify the existing artifacts without rewriting them:

```bash
.venv/bin/python -m pytest submission/_ab_patch_closure submission/_duck_patched -q
.venv/bin/python submission/_ab_patch_closure/verify_pair.py
git status --short
git diff --check
```

`verify_pair.py` derives the commit that last changed the canonical manifest,
requires the manifest and both notebooks to byte-match that artifact commit,
validates every relevant build/classification input from the manifest's real
implementation commit, and rejects any staged or unstaged tracked drift. It
prints the reviewed pair ID and execution order. Untracked local environments
and scratch outputs do not invalidate the reviewed tracked artifacts.

To audit a specific reviewed artifact commit rather than deriving it:

```bash
.venv/bin/python submission/_ab_patch_closure/verify_pair.py \
  --artifact-commit <reviewed-artifact-commit>
```

## Preparing a fresh pair for a later review

Fresh preparation is a development workflow, never an immediate pre-push step:

1. Commit all relevant builder, classifier, patch, probe and diagnostics changes
   on the working branch. The preparer rejects dirty relevant inputs.
2. Run `.venv/bin/python submission/_ab_patch_closure/prepare_pair.py` once. It
   creates a cryptographically random pair ID/order and regenerates the manifest
   plus both notebooks against the clean implementation commit.
3. Review the local diff, run the full suite, and commit exactly the canonical
   manifest and notebooks as a separate artifact commit.
4. Obtain independent review of both the implementation commit and canonical
   artifact commit. Do not request push approval for an unreviewed pair.
5. After review, run `verify_pair.py --artifact-commit
   <reviewed-artifact-commit>` from a zero-tracked-drift worktree.
6. Only then request explicit approval for the two Kaggle pushes and follow the
   verifier/manifest's numbered randomized order.

## Shared-state approval gate

Do not run either emitted command until Ahmed explicitly approves the
shared-state Kaggle action. Each push creates or updates a private GPU kernel.
After approval, copy the two commands printed by the preparer and execute them
in their numbered randomized order. The commands below are a path reference,
not a fixed order:

```bash
kaggle kernels push -p submission/_ab_patch_closure/base --accelerator NvidiaRtxPro6000
kaggle kernels push -p submission/_ab_patch_closure/candidate --accelerator NvidiaRtxPro6000
```

After both kernels have completed, download their outputs into separate local
directories:

```bash
kaggle kernels output ahmedmobasher86/arc-agi-3-patch-closure-base -p scratchpad/patch_closure/base
kaggle kernels output ahmedmobasher86/arc-agi-3-patch-closure-candidate -p scratchpad/patch_closure/candidate
```

## Classify downloaded artifacts

Run the frozen classifier on the two downloaded JSON artifacts:

```bash
.venv/bin/python submission/_ab_patch_closure/classify.py \
  --pair-manifest submission/_ab_patch_closure/pair-manifest.json \
  scratchpad/patch_closure/base/patch_closure_result.json \
  scratchpad/patch_closure/candidate/patch_closure_result.json
```

For an archived pair, pass its archived manifest with `--pair-manifest PATH`
from a clean checkout whose relevant tracked inputs byte-match the manifest's
implementation commit. Classification intentionally rejects a newer or dirty
implementation being attributed to an older archived run.

The classifier exits successfully only for a valid `GO` or `NO_GO` result.
Treat `INVALID` and `INFRA_FAILURE` as investigation outcomes, not as an
approval to repeat or interpret the experiment.

## Offline interpretation boundary

An offline `GO` does not observe the live Kaggle gateway and therefore does
not measure stale scorecard-close behavior; offline artifacts must keep
`stale_close_count=null`. It is not approval to transfer the candidate to a
live submission. Attribution ablation and a separately approved live transfer
probe remain required before interpreting the result for live use.
