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

Determinism-review implementation commit (superseded by payload review):
`83bc48bcc379a26be6ba762b0a6e9751e7213a21`

Determinism-review prepared-artifact commit (superseded by payload review):
`92d70d4c28d9d503a8e25408b3a448ef26c68646`

Payload-review implementation commit (superseded by Fix B):
`8d9534481e5ac7c0d448b0a4e215600135464741`

Payload-review prepared-artifact commit (superseded by Fix B):
`78622ada0cc117e97c383e1bf29f7ba43ccb39ca`

Current implementation commit:
`03eb77116a4efe6e4a48095051503602768e6ada`

Current canonical prepared-artifact commit:
`c1111b587a0a3f56ccb1149ddd5f494516251c68`

Final local preregistration:

- pair ID: `patch-closure-c7558433fd2fd552c5c3956ee8bf5f66`
- randomized execution order: candidate (position 1), base (position 2)
- bound implementation commit: `03eb77116a4efe6e4a48095051503602768e6ada`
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

## Critical fix A review round 2 — complete push payload

### RED evidence

```text
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_verify_pair.py
2 failed, 2 passed
```

A clean Git commit made after the pinned artifact commit could change
`base/kernel-metadata.json` without rejection because the verifier's canonical
byte list contained only the manifest and notebooks. The second failure proved
there was no invariant rejecting an added tracked file in a push directory.

The metadata regression was then exercised for both base and candidate.

### GREEN evidence

```text
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_verify_pair.py
5 passed

.venv/bin/python -m pytest -q submission/_ab_patch_closure
50 passed, 14 pre-existing warnings

.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure submission/_duck_patched
189 passed, 26 skipped, 15 pre-existing warnings
```

The canonical bytes now include the manifest and all four tracked push files:

```text
submission/_ab_patch_closure/base/kernel-metadata.json
submission/_ab_patch_closure/base/patch-closure-base.ipynb
submission/_ab_patch_closure/candidate/kernel-metadata.json
submission/_ab_patch_closure/candidate/patch-closure-candidate.ipynb
```

Both `git ls-tree` at the pinned canonical commit and `git ls-files` in the
current checkout must equal that exact four-file payload beneath the two push
directories. Missing files and unreviewed added tracked files are rejected.
The metadata bytes are therefore protected along with notebook bytes, covering
changes to `code_file`, dataset sources, privacy, GPU, or any other field.

Deterministic preparation and reload-driven regeneration preserved the final
notebook bytes; the metadata hashes included in the pinned tree were:

```text
base_metadata_sha256=e9d790c636eedbb4088f6700bf996dc9f713baaa0e586bd76bfdb8924d3c1c69
candidate_metadata_sha256=d9e77afd22010cede708ba49ef287558e291698936660de67ddb3c741a9e671b
regeneration_byte_stable=yes
```

Canonical verification passed in both derived and explicitly pinned modes:

```text
canonical_artifact_commit=78622ada0cc117e97c383e1bf29f7ba43ccb39ca
pair_id=patch-closure-2910045a8aaf038af6e6d67776ed33eb
execution_order=candidate,base
tracked_drift=0
```

Changing the verifier required a fresh pair because the verifier's committed
hash is part of `shared_identity`. The implementation and regenerated pair
were committed separately at the current commits listed above. No Kaggle
command or other shared-state action was executed.

## Whole-plan Fix B — classifier envelope and exact geometry

Design commit: `c5bab119d15c3c049950379c9bae832f88d6ec29`

Implementation-plan commit: `18e5d4e942ebc7b0ca117adb750f67ef6c3d831d`

### RED evidence

The infrastructure/envelope cycle initially produced:

```text
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_patch_closure_config.py \
  -k 'infra or completed_marker'
8 failed, 3 passed, 26 deselected
```

Zero-row setup, partial-row serve, and incomplete-scorecard benchmark failures
were incorrectly `INVALID` because complete row and scorecard validation ran
before infrastructure classification. `None`, integers, a float, and a string
were also accepted as completion markers. Identity/config contamination
controls remained `INVALID`.

The exact geometry and strict-level cycle produced:

```text
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_patch_closure_config.py \
  -k 'twelve_source or reordered_clone or wrong_source_mapping or json_integer_levels or require_levels_total or exceed_total'
15 failed, 40 deselected
```

The prior repeated-12-source attack returned `GO`; reordered clone rows and a
wrong cross-arm source mapping returned `NO_GO`; boolean, string, null, float,
negative, missing, and overflow level evidence also returned `NO_GO` instead
of `INVALID`. Existing duplicate/missing/extra row rejection was separately
confirmed at `3 passed` before the implementation change.

A mutation check then removed explicit benchmark-exception handling and proved
its dedicated regression fails independently:

```text
1 failed
E AssertionError: assert 'INVALID' == 'INFRA_FAILURE'
```

### GREEN evidence

```text
# Authenticated infrastructure slice
11 passed, 26 deselected

# Geometry and level slice, including duplicate/missing/extra rows
18 passed, 37 deselected

# Final complete classifier module
59 passed

.venv/bin/python -m pytest -q submission/_ab_patch_closure
82 passed, 14 pre-existing warnings

.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure submission/_duck_patched
221 passed, 26 skipped, 15 pre-existing warnings
```

### Implemented classification order

1. Both envelopes must authenticate against the local reviewed pair, exact arm
   environment, geometry, identity, pair ID, and execution order. `completed`
   must have exact boolean type. Contamination is always `INVALID`.
2. For authenticated envelopes, a recorded error, non-success stage,
   `completed=false`, or explicit benchmark exception is `INFRA_FAILURE` before
   any row or scorecard completeness requirement.
3. Only two completed, non-infrastructure results must supply all 28 terminal
   rows and complete scorecard evidence before `GO`/`NO_GO` metrics are read.

The realistic zero-row setup, four-row serve, and incomplete-scorecard
benchmark fixtures now return `INFRA_FAILURE`. Supplemental partial-evidence
tests independently exercise error, stage, and `completed=false`. Failed
fixtures with identity or environment contamination remain `INVALID`.

### Frozen source geometry and levels

The 25 official source IDs were checked against local `environment_files` and
frozen in sorted order. The exact clone/source mapping is:

```text
k000 ar25   k001 bp35   k002 cd82   k003 cn04   k004 dc22
k005 ft09   k006 g50t   k007 ka59   k008 lf52   k009 lp85
k010 ls20   k011 m0r0   k012 r11l   k013 re86   k014 s5i5
k015 sb26   k016 sc25   k017 sk48   k018 sp80   k019 su15
k020 tn36   k021 tr87   k022 tu93   k023 vc33   k024 wa30
k025 ar25   k026 bp35   k027 cd82
```

Completed results require that exact clone order and source at every position,
with no duplicate, missing, or extra rows and an equal mapping across arms.
Both `levels_completed` and `levels_total` require exact Python/JSON integer
type—not bool, string, null, or float—must be nonnegative, and must satisfy
`levels_completed <= levels_total`. Aggregation runs only after validation.
The local dry run now emits the same production-shaped 28-clone mapping.

### Canonical pair verification

Reload-driven regeneration preserved the final notebook bytes:

```text
base_notebook_sha256=158570eb4f514401b78d6f6bd59bae1e5e48e02ec1c820b7e2d4d2265d6269cb
candidate_notebook_sha256=9fe66574595ab05e37ead922d6bee001bbfc300ebf1b50f64d84709dd0e8c4fd
regeneration_byte_stable=yes
```

Derived and explicitly pinned canonical verification both emitted:

```text
canonical_artifact_commit=c1111b587a0a3f56ccb1149ddd5f494516251c68
pair_id=patch-closure-c7558433fd2fd552c5c3956ee8bf5f66
execution_order=candidate,base
tracked_drift=0
```

The classifier parser check exited zero, `git diff --check` exited zero, and
the offline scorecard ruling remains `stale_close_count=null`. No setup status
writer, runtime snapshot validator, emitted-run-cell harness, Kaggle command,
or other shared-state action was added or executed.
