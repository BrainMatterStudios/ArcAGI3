# Patch-closure whole-plan integration fix 1 report

## Critical fix A — randomized pair order and immutable paired identity

Initial implementation commit (superseded by review round 1):
`e4efef5e15ecc0a9108b1399cd5321a9a20b8e87`

Initial prepared-artifact commit (superseded by review round 1):
`ffb2d7abb2ec96d7851d1394b69cd5486be9e05a`

Review-round-1 implementation commit (superseded by determinism review):
`fe3628fcdc60453d2f5a2efe20427ad3649482d2`

Review-round-1 prepared-artifact commit (superseded by determinism review):
`84a0ad88082f2cc3a002d1b6df5da1f1a17615f8`

Current implementation commit:
`83bc48bcc379a26be6ba762b0a6e9751e7213a21`

Current canonical prepared-artifact commit:
`92d70d4c28d9d503a8e25408b3a448ef26c68646`

Final local preregistration:

- pair ID: `patch-closure-4071e725b0edee35d5e400decb6993ac`
- randomized execution order: candidate (position 1), base (position 2)
- bound implementation commit: `83bc48bcc379a26be6ba762b0a6e9751e7213a21`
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

## Critical fix A review round 1

### RED evidence

```text
.venv/bin/python -m pytest \
  submission/_ab_patch_closure/test_prepare_pair.py \
  submission/_ab_patch_closure/test_verify_pair.py \
  submission/_ab_patch_closure/test_patch_closure_config.py::test_cli_classifies_an_archived_pair_with_explicit_manifest \
  -q
5 failed, 2 passed
```

The failures proved that the implementation had no Git-commit byte reader,
accepted arbitrary commit attribution, had no canonical artifact/clean-tree
verifier, and exposed no archived-pair classifier option.

### GREEN evidence

```text
# Real-Git commit/dirty-input and canonical-verifier primitives
4 passed

# Complete focused provenance, verifier and classifier tests
33 passed

.venv/bin/python -m pytest submission/_ab_patch_closure -q
46 passed, 14 pre-existing warnings

.venv/bin/python -m pytest submission/_ab_patch_closure submission/_duck_patched -q
185 passed, 26 skipped, 15 pre-existing warnings
```

Canonical verification on the final committed state:

```text
.venv/bin/python submission/_ab_patch_closure/verify_pair.py
canonical_artifact_commit=84a0ad88082f2cc3a002d1b6df5da1f1a17615f8
pair_id=patch-closure-cca5a71b5639b08afe63e7d45ac19f3f
execution_order=candidate,base
tracked_drift=0
```

The explicitly pinned `verify_pair.py --artifact-commit 84a0ad...` path emitted
the same values. Classifier and verifier parser checks exited 0, deterministic
checks preserved the canonical files, and `git diff --check` exited 0.

### Review-round implementation

- `implementation_commit` is resolved as a real Git commit object. Source,
  builder, patch, probe, diagnostics, configuration, identity, classifier,
  preparer and verifier hashes are computed from `git show <commit>:<path>`
  bytes. Preparation, building and classification reject any current relevant
  input that does not byte-match that commit.
- `verify_pair.py` derives or accepts the reviewed artifact commit, requires the
  manifest and both notebooks to byte-match it, validates notebook bindings,
  and rejects all staged or unstaged tracked drift.
- The default runbook verifies the existing canonical pair without rewriting
  it. A fresh pair now requires a clean implementation commit, a separate
  canonical-artifact commit, independent review, canonical verification, and
  only then a request for push approval.
- `classify.py --pair-manifest PATH` supports archived manifests while retaining
  the clean implementation-byte requirement.

### Deviations and preserved rulings

- Per the narrowed assignment, this commit addresses only critical fix A. It
  does not implement or weaken the separate infra/completeness, clone mapping,
  runtime snapshot, or emitted-orchestration harness findings.
- The approved offline ruling is unchanged: `stale_close_count` remains JSON
  `null`; no live gateway claim is inferred from the local run.

## Critical fix A determinism review

### RED evidence

After canonical verification had passed, rebuilding the notebooks from the
persisted manifest exposed a byte-level ordering defect:

```text
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_prepare_pair.py::test_prepared_notebooks_byte_match_a_reload_regeneration
1 failed
```

The preparer wrote a key-sorted manifest but passed its original insertion-
ordered dictionary to the builder. Reloading the persisted JSON therefore
embedded a different dictionary representation in each notebook contract.

### GREEN evidence

```text
# Exact determinism regression
1 passed

.venv/bin/python -m pytest -q submission/_ab_patch_closure
47 passed, 14 pre-existing warnings

.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure submission/_duck_patched
186 passed, 26 skipped, 15 pre-existing warnings
```

The preparer now normalizes the manifest through sorted JSON before both
writing it and generating notebooks. A reload-driven deterministic rebuild of
the permanent pair preserved both notebook bytes exactly:

```text
base_sha256=ed916c933279d0490b0eef476bc5957d67108dd525b13a5c7cce7080fe4fe246
candidate_sha256=a34b6e8a6564da2251714f937f2278e1438f60bc502dd0fd40271a53f33c9e3e
regeneration_byte_stable=yes
```

The regression was developed against a real temporary Git commit object so
strict committed-byte provenance remained active during RED/GREEN testing.
The permanent implementation commit and separately frozen artifact commit are
listed at the top of this report. No Kaggle command or shared-state action was
executed.

Canonical verification on the committed report checkpoint passed in both
derived and explicitly pinned artifact modes:

```text
canonical_artifact_commit=92d70d4c28d9d503a8e25408b3a448ef26c68646
pair_id=patch-closure-4071e725b0edee35d5e400decb6993ac
execution_order=candidate,base
tracked_drift=0
```

The preparer, builder, classifier, and verifier parser help checks also exited
zero.
