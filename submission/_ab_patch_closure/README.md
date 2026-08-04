# Patch-closure GPU gate

This directory contains the paired private Kaggle kernels for the frozen
patch-closure A/B gate. The base and candidate arms must be built from the
same checked-in rig source, run independently, and classified only from their
downloaded result artifacts.

## Local preflight

Run the tests first, then preregister exactly one fresh pair before requesting
approval for either Kaggle push:

```bash
.venv/bin/python -m pytest submission/_ab_patch_closure submission/_duck_patched -q
.venv/bin/python submission/_ab_patch_closure/prepare_pair.py
.venv/bin/python submission/_ab_patch_closure/build_patch_closure.py --all \
  --pair-manifest submission/_ab_patch_closure/pair-manifest.json
git status --short
git diff --check
```

The preparer uses a cryptographically random pair ID and arm order, writes the
immutable local `pair-manifest.json`, regenerates both notebooks, and prints the
only authorized execution order for that pair. Do not rerun it between pushes:
that would create a different preregistration. The builder command above is only
a deterministic regeneration check against the already-written manifest. Review
the following `git status --short` output before proceeding so any unexpected
generated-notebook drift is visible and can be investigated.

Confirm that the generated notebooks and metadata are present in both
`submission/_ab_patch_closure/base` and
`submission/_ab_patch_closure/candidate`. The builder prints each arm's source
hash and frozen environment mapping; keep that output, the pair manifest, and
the preparer's emitted order with the run record.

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
  scratchpad/patch_closure/base/patch_closure_result.json \
  scratchpad/patch_closure/candidate/patch_closure_result.json
```

The classifier exits successfully only for a valid `GO` or `NO_GO` result.
Treat `INVALID` and `INFRA_FAILURE` as investigation outcomes, not as an
approval to repeat or interpret the experiment.
