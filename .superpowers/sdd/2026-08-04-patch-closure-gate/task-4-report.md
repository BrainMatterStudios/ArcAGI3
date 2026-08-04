# Task 4 report — approval-gated GPU runbook

## Files

- `submission/_ab_patch_closure/README.md`
- `.superpowers/sdd/2026-08-04-patch-closure-gate/task-4-report.md`

## Delivered

The README records the exact local preflight commands, then places both Kaggle
push commands behind an explicit Ahmed approval gate. It also records the
separate base/candidate artifact-download commands and the frozen classifier
invocation. No Kaggle command was executed.

## Safe local verification

Verified these referenced local paths exist:

- `.venv/bin/python`
- `submission/_ab_patch_closure/base/kernel-metadata.json`
- `submission/_ab_patch_closure/base/patch-closure-base.ipynb`
- `submission/_ab_patch_closure/candidate/kernel-metadata.json`
- `submission/_ab_patch_closure/candidate/patch-closure-candidate.ipynb`
- `submission/_ab_patch_closure/build_patch_closure.py`
- `submission/_ab_patch_closure/classify.py`

Parser checks:

```sh
.venv/bin/python submission/_ab_patch_closure/build_patch_closure.py --help
.venv/bin/python submission/_ab_patch_closure/classify.py --help
git diff --check
```

Results:

```text
usage: build_patch_closure.py [-h] [--all] [--arm {base,candidate}]
usage: classify.py [-h] base candidate

positional arguments:
  base
  candidate
```

Both parsers exited 0, and `git diff --check` was clean.

## Commit

`docs(patch-gate): add GPU execution runbook`

The commit uses the required body and `Co-Authored-By: Codex
<noreply@openai.com>` footer.

## Shared-state boundary

The documented Kaggle push and output-pull commands remain unexecuted. GPU
kernel creation or updates require Ahmed's explicit approval.

## Fix round 1 — local builder mutation

### Finding

The runbook had labeled its preflight "Read-only", but
`build_patch_closure.py --all` regenerates the local base and candidate
notebook artifacts. That wording could hide unexpected local generated-file
drift.

### Resolution and verification

The heading is now **Local preflight**. The README explicitly says that the
builder regenerates local artifacts and adds `git status --short` immediately
after the builder command, with instructions to review it before requesting
Kaggle approval.

Safe checks run (no builder execution and no Kaggle action):

```sh
.venv/bin/python submission/_ab_patch_closure/build_patch_closure.py --help
.venv/bin/python submission/_ab_patch_closure/classify.py --help
git diff --check
```

Both parser commands exited 0, `classify.py --help` still exposes the `base`
and `candidate` positional arguments, and the diff check was clean.
