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
`a965a2d81d62bce9d53f11f5d461b47f845f8067`

Current canonical prepared-artifact commit:
`86e1cc123ca88655721e6c5fb57fa13ecadf4c02`

Final local preregistration:

- pair ID: `patch-closure-57abd8059f7e0765b48c180d3a2aa062`
- randomized execution order: base (position 1), candidate (position 2)
- bound implementation commit: `a965a2d81d62bce9d53f11f5d461b47f845f8067`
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

## Critical fix B review round 1 — production source-tag normalization

Design commit: `1c17e6f4ac912c83ba1c0288d6e61a52288986a5`

Implementation-plan commit: `d58a1aaf35064b6d037dd3e13aff3f94b79498ba`

Implementation commit: `b6b7942b3251d40fa330bc1156148f5b3ae13828`

Canonical prepared-artifact commit:
`99cd12f0817786323a67fdaec5e00829cbd027ab`

### RED evidence

The production-emitter and completed-provenance slice initially produced:

```text
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_build_patch_closure.py \
  submission/_ab_patch_closure/test_patch_closure_config.py \
  -k 'source_tag or versioned_source or source_game_versions'
10 failed, 72 deselected in 3.08s
```

The shared normalizer and clone-map helper did not exist, the generated run
cell retained the full version tag in `source_game`, and completed results
accepted missing or changed version provenance. The generated-code regression
builds a real notebook, executes its embedded definitions and actual producer
assignment against all 28 production-shaped clone environments, and then
executes the generated row collector and JSON dump. It does not assert emitted
source text.

### GREEN evidence

```text
# Focused source boundary and provenance regressions
10 passed, 72 deselected in 2.91s

# Complete builder module
18 passed, 14 pre-existing warnings

.venv/bin/python -m pytest -q submission/_ab_patch_closure
92 passed, 14 pre-existing warnings

.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure submission/_duck_patched
231 passed, 26 skipped, 15 pre-existing warnings
```

The exact frozen version map is:

```text
k000 ar25-0c556536   k001 bp35-0a0ad940   k002 cd82-fb555c5d
k003 cn04-2fe56bfb   k004 dc22-fdcac232   k005 ft09-0d8bbf25
k006 g50t-5849a774   k007 ka59-38d34dbb   k008 lf52-271a04aa
k009 lp85-305b61c3   k010 ls20-9607627b   k011 m0r0-492f87ba
k012 r11l-495a7899   k013 re86-8af5384d   k014 s5i5-18d95033
k015 sb26-7fbdac44   k016 sc25-635fd71a   k017 sk48-d8078629
k018 sp80-589a99af   k019 su15-1944f8ab   k020 tn36-ef4dde99
k021 tr87-cd924810   k022 tu93-0768757b   k023 vc33-5430563c
k024 wa30-ee6fef47   k025 ar25-0c556536   k026 bp35-0a0ad940
k027 cd82-fb555c5d
```

The shared normalizer requires exact lowercase
`<four-alphanumeric>-<eight-hex>` syntax, official base membership, and the
reviewed full version for that base. Tests reject bare IDs, uppercase hex,
unknown bases, unreviewed hashes, non-string values, and missing, duplicate,
or unknown clone tags. The helper requires both the normalized 28-clone map
and preserved 28-clone map to equal their frozen contracts.

Production rows now write the normalized four-character ID to `source_game`
and the exact full ID to `source_game_versioned`; the result envelope writes
the complete `source_game_versions` map. Completed-result classification
validates both maps, normalizes every preserved row ID back to `source_game`,
and requires equal provenance across arms. Authenticated infrastructure
failures remain exempt from completed evidence, and the local dry run emits
the same production-shaped provenance.

### Canonical pair verification

The fresh local preregistration is
`patch-closure-2c55eb47b9829aa5ab79346bab9ab964`, with randomized execution
order candidate then base and implementation binding
`b6b7942b3251d40fa330bc1156148f5b3ae13828`. Reload-driven regeneration from
the persisted manifest was byte-stable:

```text
base_notebook_sha256=53e0788287fa168208cf25c06f4d9c0bacabcae8da47a3abbde669bf250cacd9
candidate_notebook_sha256=6cf50a7f3baa2103d1aa61963c5f96e159920243174eb228688bd190599dba56
regeneration_byte_stable=yes
```

Derived and explicitly pinned canonical verification both emitted:

```text
canonical_artifact_commit=99cd12f0817786323a67fdaec5e00829cbd027ab
pair_id=patch-closure-2c55eb47b9829aa5ab79346bab9ab964
execution_order=candidate,base
tracked_drift=0
```

The preparer, builder, and classifier parser checks and `git diff --check`
exited zero. No Kaggle, push, merge, production database, or other shared-state
action was executed. The existing offline ruling remains
`stale_close_count=null`.

## Critical fix C1 — effective runtime attestation

Design commit: `f48fa60bedac4d74e94ce28fa943071bffed9bf3`

Implementation-plan commit: `93ca0c9b0845c1bb16d972a099fbb2a7050e0091`

Implementation commit: `f222151b64af58a7e3de6cfbc2af87e829b9702d`

Canonical prepared-artifact commit:
`ebdd9e0ec39241da7347b1a4739e744a63f935ff`

### Authoritative provenance

Runtime pins came only from the reviewed scored notebook/bundle and read-only
checked Kaggle artifacts. Model dataset
`driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot` supplied `config.json` SHA-256
`6122cae6a3eb778c512277fed9feba16fc81f00e8d1f1c599fe973a1b07674f7` and the
selected Qwen 3.5 compressed-tensors/float-quantized config identity. Bundle
dataset `ahmedmobasher86/taaf-src-hybrid` supplied marker SHA-256
`52f844965b2b80de6e6ef759dfc9ffa3258f42407e0ed1788ec28ff250a7a8cb`, setup
commands SHA-256
`650c2cfe94b972c38883861a2c648e4e32f35d7eefb6af43afaa5b844d0a6bf6`, and
loaded module hashes:

```text
inference.agent.tool_agent 535ee88b81b262fa5aedb785466ade9f3183a6417656fb6733427242baac7c9d
inference.framework.solver be99d87b20c325a0cfe9045ba616ceb2f12dd30ca22da5cb78fa5ede24cece0e
taaf.benchmark             d273e8056f83a3d1557d31c50c9716ed205258c8b1ba31747367a743d51c9497
```

The newer untracked `submission/_adopt` bytes were not used as authoritative
pins. Analyzer context `32768` is intentionally distinct from the served vLLM
`--max-model-len 65536`.

### RED evidence

The first classifier-order slice produced:

```text
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_patch_closure_config.py \
  -k 'runtime_snapshot or runtime_mismatch or runtime_identity or runtime_contamination'
9 failed, 1 passed, 64 deselected
```

Completed partial evidence incorrectly classified `NO_GO`, an observed analyzer
context mismatch incorrectly classified `INFRA_FAILURE`, and declared
environment, solver-attribute, config hash, process, model path, bundle hash,
and cross-arm served-alias contamination were ignored. The collector test
module separately failed collection with the expected
`ModuleNotFoundError: No module named 'patch_closure_runtime'` before its
implementation existed.

Adversarial self-review added three further counterexamples after initial
GREEN. All failed before their fixes: nonnumeric solver runtime contamination
raised before being recorded, analyzer declarations disappeared when
resolution raised, and a valid process/API link to a recorded model realpath
was rejected.

### GREEN evidence

The immutable-byte gate used real temporary implementation commit
`724322a8857a077e054e07c630672cebfaf42d31` and ephemeral pair
`patch-closure-7d47340aca6244c13dac1de413605f3d`. This made actual generated
notebook code executable during TDD without weakening pair validation:

```text
# Injected collectors plus AST-executed generated capture statements
5 passed

# Classifier ordering and contamination attacks
10 passed, 64 deselected

# Adversarial self-review counterexamples after fixes
3 passed, 5 deselected
```

The first package run found one integration-fixture omission while executing
the generated result dump (`1 failed, 106 passed`). After the fixture provided
and asserted the new snapshot, the package passed `107 passed, 14 warnings`.
Three later self-review regressions bring the current package total to 110.

Final committed verification produced:

```text
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure submission/_duck_patched
249 passed, 26 skipped, 15 warnings in 130.06s

# Focused final runtime/generated-code module
8 passed

# Focused final classifier runtime slice
10 passed, 64 deselected
```

The production-shaped dry run wrote complete snapshots for both arms and
returned `state=NO_GO`. Preparer, builder, and classifier parser checks and
`git diff --check` exited zero.

### Implemented runtime contract

- The generated run cell creates `runtime_snapshot` before its existing run
  `try`, progressively captures effective analyzer declarations/constants,
  actual resolver output, scored bundle files/modules, model config, live PID
  process argv, normalized flags, and a fresh `/v1/models` response, then
  captures the solver/benchmark after every supported runtime assignment.
- The three phases permit only truthful prefix evidence. Every observed field
  is validated before infrastructure classification; authenticated earlier
  failures may be phase-partial, while completed artifacts require full
  `benchmark_configured` evidence.
- The classifier requires exact effective analyzer values, `HarnessSolver`
  geometry and sole `max_runtime_s_per_game=7920.0` support, authoritative
  hashes/config, live process and exact launcher flag set, served alias, and
  model-path linkage. A mismatch is `INVALID`, including with an infrastructure
  marker.
- Absolute mounts, realpaths, PID-file locations, and API timestamps are
  recorded but excluded from cross-arm invariants. Process/API model roots
  normalize only after each arm proves linkage to its own mount/realpath.
  Stable analyzer, solver, model, config, and bundle identity must agree.
- The runtime collector is a separately hashed pair executable. Tests inject
  filesystem/process/API boundaries and execute AST-extracted actual capture
  calls from a generated notebook rather than inspecting decorative text.

### Canonical pair verification

The fresh preregistration is
`patch-closure-df600301e7acb3bc25beb1a553b038b8`, order candidate then base,
bound to `f222151b64af58a7e3de6cfbc2af87e829b9702d`. Reload-driven regeneration
preserved exact bytes:

```text
manifest_sha256=043bfc466bfac339bec09d79021e424196a59f78f7c261c11909892febbdb422
base_notebook_sha256=b4f27786421af3e68332d24e01c70c3620d4e8d1d17ee2d5befb020971c2cbd9
candidate_notebook_sha256=51242cad9b44fb6f1ac35411b1bacef3c3218fbb448e385b8912e581accc6440
regeneration_byte_stable=yes
```

Derived and pinned verification both emitted:

```text
canonical_artifact_commit=ebdd9e0ec39241da7347b1a4739e744a63f935ff
pair_id=patch-closure-df600301e7acb3bc25beb1a553b038b8
execution_order=candidate,base
tracked_drift=0
```

No Kaggle, push, merge, deployment, production database, or shared-state action
was executed. No early setup status writer or broader failure harness was
added; cells before the generated run cell remain outside C1's observable
result boundary.

## C1 review round 1 — attached bundle mapping

Implementation commit: `a965a2d81d62bce9d53f11f5d461b47f845f8067`

Canonical prepared-artifact commit:
`86e1cc123ca88655721e6c5fb57fa13ecadf4c02`

### Root cause and bounded correction

The checked-in source rig still names
`jeroencottaar/taaf-kaggle-source-share` as `DATASET_SOURCES[0]`, while both
generated kernel metadata files attach the frozen authoritative bundle
`ahmedmobasher86/taaf-src-hybrid`. The generated `kaggle_input_paths` therefore
published the obsolete key even though its value came from the new bundle's
marker-discovered mount. Runtime capture then used
`Path(input_paths.get(BUNDLE_DATASET_SOURCE, "")).absolute()`, so a missing
authoritative key silently became the working directory. Completed validation
accepted a forged self-consistent `bundle.path == bundle.real_path` without
proving either path belonged to the mapped bundle mount.

The builder now replaces exactly the one reviewed obsolete bundle source in
the setup cell of both emitted arms and refuses to build if that source anchor
drifts. The wheelhouse and model dataset mappings are unchanged. Runtime
capture requires a nonempty absolute mapping for
`ahmedmobasher86/taaf-src-hybrid`, records its resolved mount, and requires the
bundle path and bundle realpath to be contained by the mapped mount and mapped
mount realpath. Completed validation independently requires those nonempty
absolute mount fields and the same two containment relationships.

### RED evidence

The generated setup execution attack initially produced:

```text
1 failed, 18 deselected
```

It observed the obsolete `jeroencottaar/taaf-kaggle-source-share` key in the
actual emitted setup program. The refined collector attacks produced:

```text
3 failed, 13 deselected
```

Missing, empty, and unrelated bundle mappings were all accepted. The
classifier contamination attack produced:

```text
1 failed, 6 passed, 68 deselected
```

A completed result with an unrelated `dataset_mount_path` incorrectly
classified `NO_GO` rather than `INVALID`.

### GREEN evidence

The pair identity gate was kept intact. Generated-code GREEN used real
implementation commit `a965a2d81d62bce9d53f11f5d461b47f845f8067` and disposable
pair `patch-closure-7204faa500f999448b7420d550d77607`. The exact review slice
then covered both emitted arms, missing/empty/unrelated capture mappings,
completed mount forgeries, and classifier contamination:

```text
17 passed, 94 deselected in 4.72s
```

The three directly affected modules passed before canonicalization:

```text
111 passed, 14 warnings in 50.82s
```

After committing the fresh canonical pair, final combined verification
produced:

```text
.venv/bin/python -m pytest \
  submission/_ab_patch_closure submission/_duck_patched -q
260 passed, 26 skipped, 15 warnings in 130.95s
```

### Canonical pair verification

The fresh preregistration is
`patch-closure-57abd8059f7e0765b48c180d3a2aa062`, order base then candidate,
bound to `a965a2d81d62bce9d53f11f5d461b47f845f8067`. Reload-driven regeneration
preserved exact bytes:

```text
manifest_sha256=433750dba360ec39268ae04b3c5505fde64b6be7882199c5768bb6a99d3290fe
base_notebook_sha256=09ef93c916a86e40a77db36f15ddbdf2b8d7f87af03e36ab95209becae667dec
candidate_notebook_sha256=797ac9937d87a25c91abd7866b6a4874307b0a45f5c3a61c7e2532d943974552
regeneration_byte_stable=yes
```

Derived and pinned verification both emitted:

```text
canonical_artifact_commit=86e1cc123ca88655721e6c5fb57fa13ecadf4c02
pair_id=patch-closure-57abd8059f7e0765b48c180d3a2aa062
execution_order=base,candidate
tracked_drift=0
```

`git diff --check` and syntax checks exited zero. No Kaggle, push, merge,
deployment, production database, or other shared-state action was executed.
The model mapping remained
`driessmit1/vrfai-qwen3-6-27b-fp8-hf-snapshot` throughout.

## C2 — authenticated early status and emitted failure closure

Current implementation commits:

- `3919eae1d896e0b32ab1e8427c2d357f819ea9c7` — bootstrap, guards, durable
  status writer, run orchestration, dry-run/verdict changes, and initial tests.
- `90335b06839bac7f1a5b167c2a437a28c9149c98` — real emitted serve-loop
  subprocess execution, completed-envelope enforcement, and the live-transfer
  README boundary.
- `98c877f7e092959e61cc35e9805b0db06157c63c` — explicit incomplete
  artifact-kind matrix without relaxing immutable identity or runtime checks.

Current canonical prepared-artifact commit:
`e86dda45e776fda31b0c131b55f33d59004f7d55`

### Implemented contract

- The generated bootstrap atomically writes an authenticated `status` envelope
  immediately after `WORKING_DIR` exists. Guards write the truthful next stage
  before install, input resolution, bundle preparation, serving, benchmark
  loading, hook installation, and kernel execution.
- Every early envelope has `status_schema_version=1`, immutable contract and
  identity fields, `runtime_snapshot.capture_phase="notebook_started"`, empty
  rows/source versions, `completed=false`, and no fabricated `behavior` or
  `patch_diagnostics` fields.
- The emitted run cell persists each transition, replaces rather than appends
  collected rows in frozen clone order, first writes its core partial artifact
  on an exception, and only then independently tries real behavior/diagnostic
  enrichment. Completed artifacts are `artifact_kind="result"`; generated
  incomplete ones remain `artifact_kind="status"`.
- Classifier validation now requires `artifact_kind` and
  `status_schema_version`. Completed `status` artifacts and missing kinds are
  `INVALID`; authenticated incomplete `status` and partial `result` envelopes
  are both `INFRA_FAILURE` after immutable/runtime validation. Thus prior
  partial-result compatibility cannot turn an incomplete run into a verdict.
- The dry-run uses each persisted arm pin: base animation evidence is literal
  `0/0`, candidate is `1/1`; verdict output exposes separate
  `metrics.graph.veto` and `metrics.graph.grinder` fields, with the sole graph
  criterion reading `grinder_age_trigger`.
- README now states that offline `GO` leaves `stale_close_count=null`, does not
  observe the live Kaggle gateway or authorize transfer, and still requires an
  attribution ablation plus separately approved live transfer probe.

### RED evidence

The four persisted subprocess scenarios were first run against the emitted
notebooks:

```text
.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_patch_closure_orchestration.py::test_emitted_orchestration_persists_and_classifies_from_disk --tb=short
4 passed in 4.80s
```

They covered zero-row setup, actual setup-command/vLLM serve failure, partial
benchmark failure, and normal completion; all reload their JSON from disk
before classification. Review then found an untested classifier hole: mutating
a complete candidate to `artifact_kind="status"` returned `NO_GO`.

```text
AssertionError: assert 'NO_GO' == 'INVALID'
```

After enforcing the completed-result rule, the full package exposed seven
honest compatibility failures: previously valid partial/error fixtures start
as `result` then set `completed=false`, while the generated C2 writer uses
`status`. The final explicit matrix records both as truthful incomplete
envelopes, keeps status-completed and missing-kind envelopes invalid, and does
not weaken the identity/runtime checks that precede `INFRA_FAILURE`.

### GREEN evidence

```text
# Artifact kind/status/real emitted orchestration slice
11 passed, 77 deselected in 8.46s

.venv/bin/python -m pytest -q submission/_ab_patch_closure
140 passed, 14 warnings in 81.00s

.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure submission/_duck_patched
279 passed, 26 skipped, 15 warnings in 149.55s

.venv/bin/python -m pytest -q \
  submission/_ab_patch_closure/test_prepare_pair.py::test_prepared_notebooks_byte_match_a_reload_regeneration
1 passed in 2.07s
```

### Canonical pair verification

Fresh preregistration:

- pair ID: `patch-closure-008a3c1c456d770affe37cbf3e56a981`
- randomized execution order: candidate (position 1), base (position 2)
- bound implementation commit: `98c877f7e092959e61cc35e9805b0db06157c63c`

Reload-driven generation was byte-stable. Committed artifact bytes:

```text
manifest_sha256=62ee0a5ba843e588c4aac37215983f97ef616b6d9274e2c6b50019dd9eda2408
base_notebook_sha256=c65f30dd80ebb6ec7b8f487317a39392469cdb36b20cdcc09fb9d65fe0347092
candidate_notebook_sha256=546a166b159f828e7c569756a6cc8ab529b1a02d74d1978db90d011c9723e1af
regeneration_byte_stable=yes
```

Derived and explicitly pinned verifier runs both produced:

```text
canonical_artifact_commit=e86dda45e776fda31b0c131b55f33d59004f7d55
pair_id=patch-closure-008a3c1c456d770affe37cbf3e56a981
execution_order=candidate,base
tracked_drift=0
```

`git diff --check` exited zero. No Kaggle command, push, merge, deployment,
production-database write, or other shared-state action was executed.
