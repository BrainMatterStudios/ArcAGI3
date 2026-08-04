# Patch-closure whole-plan integration fix 1 report

## Critical fix A — randomized pair order and immutable paired identity

Implementation commit: `e4efef5e15ecc0a9108b1399cd5321a9a20b8e87`

Canonical prepared-artifact commit: `ffb2d7abb2ec96d7851d1394b69cd5486be9e05a`

Final local preregistration:

- pair ID: `patch-closure-1b1bc72441173e76c18838e7e1ddad4f`
- randomized execution order: candidate (position 1), base (position 2)
- bound implementation commit: `e4efef5e15ecc0a9108b1399cd5321a9a20b8e87`
- no Kaggle command or other shared-state action was executed

### RED evidence

1. Preparer and artifact binding:

   ```text
   .venv/bin/python -m pytest submission/_ab_patch_closure/test_prepare_pair.py -q
   2 failed
   ModuleNotFoundError: No module named 'prepare_pair'
   ```

   The failing tests required one randomized preregistration, one shared pair
   ID, complementary arm positions, and both emitted notebook contracts bound
   to the same immutable identity.

2. Classifier review counterexamples:

   ```text
   .venv/bin/python -m pytest submission/_ab_patch_closure/test_patch_closure_config.py -q
   9 failed, 17 passed
   ```

   All nine failures incorrectly returned `NO_GO` instead of `INVALID` for:
   self-consistent but non-local source/patch hashes, wrong hypothesis,
   mismatched pair IDs, noncomplementary positions, reordered arm order,
   mismatched commit/probe/diagnostics identity, and a wrong arm hypothesis.

### GREEN evidence

```text
.venv/bin/python -m pytest \
  submission/_ab_patch_closure/test_patch_closure_config.py \
  submission/_ab_patch_closure/test_prepare_pair.py -q
28 passed

.venv/bin/python -m pytest submission/_ab_patch_closure -q
41 passed, 14 pre-existing warnings

.venv/bin/python -m pytest submission/_ab_patch_closure submission/_duck_patched -q
180 passed, 26 skipped, 15 pre-existing warnings
```

Additional checks:

- `prepare_pair.py --help`, `build_patch_closure.py --help`, and
  `classify.py --help` all exited 0.
- Deterministic regeneration from `pair-manifest.json` rebuilt both notebooks
  with the same source hash and frozen arm environments.
- The production-shaped dry run wrote both result files and returned
  `state=NO_GO`.
- `git diff --check` exited 0.

### Implemented contract

- The local preparer uses `secrets.SystemRandom` for arm order and a 128-bit
  `secrets.token_hex` run identifier. Deterministic RNG/ID injection is exposed
  only as a test seam; the CLI has no seed option.
- The checked pair manifest and both result headers bind pair ID, exact order,
  arm position, common and arm hypotheses, expected arm environment, source
  notebook hash, patch hash, builder/patch/probe/diagnostics hashes,
  implementation commit, notebook contract identity, model identity, and
  bundle identity.
- The classifier validates each arm against the local pair manifest, requires
  exact equality of shared identity across arms, and requires positions to be
  complementary to the recorded order.
- The runbook invokes the preparer and instructs the operator to execute only
  its emitted numbered order after explicit approval.

### Files

- `submission/_ab_patch_closure/prepare_pair.py`
- `submission/_ab_patch_closure/patch_closure_identity.py`
- `submission/_ab_patch_closure/pair-manifest.json`
- `submission/_ab_patch_closure/build_patch_closure.py`
- `submission/_ab_patch_closure/classify.py`
- `submission/_ab_patch_closure/patch_closure_config.py`
- `submission/_ab_patch_closure/README.md`
- generated base and candidate notebooks
- focused builder, classifier, and preparer tests

### Deviations and preserved rulings

- Per the narrowed assignment, this commit addresses only critical fix A. It
  does not implement or weaken the separate infra/completeness, clone mapping,
  runtime snapshot, or emitted-orchestration harness findings.
- The approved offline ruling is unchanged: `stale_close_count` remains JSON
  `null`; no live gateway claim is inferred from the local run.
