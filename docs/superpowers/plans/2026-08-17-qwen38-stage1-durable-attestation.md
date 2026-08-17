# Qwen3.8 Stage 1 Durable Attestation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Stage 1 adoption evidence independently verifiable after the runner exits, while keeping candidate-local usefulness validation separate from the later signed control reliability comparison.

**Architecture:** Each explicitly registered Stage 1 experiment arm receives a unique Ed25519 public key in its immutable arm contract before the manifest is written. The corresponding raw 32-byte private seed crosses into exactly one child over a bounded anonymous descriptor, is consumed and closed before harness setup, and signs one arm-local projection only after live per-session HMAC validation. The standalone result consumer reopens the exact signed artifact graph and recomputes all projections; the block summarizer separately combines a signed candidate projection with signed control attempt counters.

**Tech Stack:** Python 3.12, `cryptography==48.0.1`, Ed25519, SHA-256, anonymous POSIX pipes/socket pairs, canonical JSON, pytest.

**Spec:** `docs/superpowers/plans/2026-08-17-qwen38-stage1-typed-state.md` Task 7 and the approved Slice B trust-boundary direction in the 2026-08-17 session.

## Global Constraints

- Qwen3.8 remains the only model used for Stage 1 experiments.
- The private seed never appears in argv, environment values, files, logs, results, exceptions, or object representations.
- Legacy manifests and shipped/base runs without the explicit Stage 1 comparison protocol remain unchanged and reject an attestation descriptor.
- Candidate-local validation never waits for, consumes, or claims a pass from control data.
- The full comparative pass is computed only after independently signed candidate and control results are available.
- Missing, extra, truncated, replayed, cross-arm, mutable, aliased, hard-linked, symlinked, unsealed, or post-hoc evidence fails closed.
- No GPU request, Kaggle write, submission, push, merge, or deployment is part of this plan.

---

### Task 1: Exact Ed25519 Key Contract and One-Shot Descriptor

**Files:**
- Create: `offkaggle/qwen38_attestation.py`
- Create: `offkaggle/test_qwen38_attestation.py`
- Modify: `pyproject.toml`
- Modify: `uv.lock`

**Interfaces:**
- Produces: `generate_arm_signer() -> ArmSigner`
- Produces: `ArmSigner.public_contract() -> dict[str, object]`
- Produces: `ArmSigner.raw_seed_once() -> bytearray`
- Produces: `read_one_shot_signer(fd: int, expected: Mapping[str, object]) -> OneShotSigner`
- Produces: `OneShotSigner.sign(payload: Mapping[str, object]) -> dict[str, object]`
- Produces: `verify_signed_payload(envelope, expected_public_contract, expected_payload) -> tuple[str, ...]`

- [x] **Step 1: Write RED tests for exact public contract and secret-free representations**

```python
def test_generated_signer_exposes_only_exact_public_identity():
    signer = generate_arm_signer()
    public = signer.public_contract()
    assert set(public) == {"schema_version", "algorithm", "public_key", "key_id"}
    assert public["algorithm"] == "Ed25519"
    assert "private" not in repr(signer).casefold()
```

- [x] **Step 2: Write RED tests for exact descriptor consumption**

```python
@pytest.mark.parametrize("payload", [b"", b"x" * 31, b"x" * 33])
def test_descriptor_rejects_short_or_extra_seed(payload):
    read_fd, write_fd = os.pipe()
    os.write(write_fd, payload)
    os.close(write_fd)
    with pytest.raises(ValueError):
        read_one_shot_signer(read_fd, expected_public_contract)
```

- [x] **Step 3: Run the focused tests and confirm missing-interface failures**

Run: `./.venv/bin/python -m pytest -q --import-mode=importlib offkaggle/test_qwen38_attestation.py`

- [x] **Step 4: Pin `cryptography==48.0.1` and implement canonical Ed25519 helpers**

Use raw 32-byte Ed25519 keys, lowercase hex public keys/signatures, SHA-256 key IDs, `allow_nan=False`, exact built-in JSON types, one signature per signer, exact EOF after 32 seed bytes, unconditional descriptor close, and generic error messages that contain no secret-derived bytes.

- [x] **Step 5: Verify clean locked-environment behavior and commit**

Run: `uv lock --check && UV_PROJECT_ENVIRONMENT=$(mktemp -d /tmp/q38-attest.XXXXXX)/.venv uv sync --locked`

Commit: `feat(qwen38): add one-shot arm attestation keys`

---

### Task 2: Precommit Public Keys and Launch Private Seeds

**Files:**
- Modify: `offkaggle/qwen38_screen.py`
- Modify: `offkaggle/run_wave.py`
- Modify: `offkaggle/test_qwen38_screen.py`

**Interfaces:**
- Consumes: Task 1 `ArmSigner` and `read_one_shot_signer`
- Produces: optional explicit `stage1_adoption_v1` config fields in each participating arm contract
- Produces: `run_block(specs, signing_authorities=None)` with one pipe per participating arm
- Produces: runner-owned one-shot signing callback passed into `pc_main`

- [x] **Step 1: Write RED manifest tests**

Assert each participating arm has a unique exact public key/key ID before `screen_manifest.json` is written, the block/arm digests change if any public key changes, and no private material appears anywhere in serialized manifest/argv/env.

- [x] **Step 2: Write RED launch tests**

Patch `Popen` with a descriptor-aware fake and assert one unique read descriptor is passed to each child, the parent closes both ends correctly, and legacy launch specs receive no descriptor.

- [x] **Step 3: Write RED runner boundary tests**

Assert Stage 1 protocol runs reject missing/extra/short/wrong-key descriptors before setup or network; legacy runs reject descriptor input; host-check verifies only the public contract and does not require a private seed.

- [x] **Step 4: Implement manifest precommit and pipe launch**

Do not put descriptor numbers into the immutable manifest. Append only a non-secret descriptor selector at process launch, set `close_fds=True`, pass only the intended read descriptor, close it immediately in the child, and erase temporary mutable seed buffers after the write.

- [x] **Step 5: Run Stage 0/Stage 1 gates and commit**

Commit: `feat(qwen38): precommit arm signing identities`

---

### Task 3: Candidate-Local Authenticated Projection

**Files:**
- Modify: `offkaggle/stage1_adoption.py`
- Modify: `offkaggle/test_stage1_adoption.py`
- Modify: `submission/_qwen38_stage1/stage1_patch.py`
- Modify: `submission/_qwen38_stage1/test_stage1_patch.py`
- Modify: `submission/_qwen38_stage1/evidence_store.py`

**Interfaces:**
- Produces: `evaluate_candidate_adoption(attempts, turns, registry, owners, registry_verifier) -> CandidateAdoptionReport`
- Produces: `aggregate_candidate_reports(reports) -> CandidateAdoptionProjection`
- Produces: `project_sealed_sessions(evaluator) -> dict[str, object]` on the installed Stage 1 context
- Retains: `evaluate_adoption(...)` as a compatibility composition over candidate projection plus control comparison

#### Security freeze

The initial Task 3 draft is superseded by these requirements. The existing
registry HMAC is not sufficient: it authenticates issued receipts, outcomes,
and engine events, but not every artifact from which the candidate projection
is computed.

- A runtime candidate evaluator consumes exactly one session and one game.
  Cross-session aggregation occurs only after every constituent report has
  independently authenticated its own sealed artifact graph.
- Add a final domain-separated session seal using
  `arcagi3.qwen38.stage1-session-seal.v1`. Its canonical HMAC payload binds the
  session ID, game ID, artifact-root basename, exact transition/event counts,
  and the relative path, kind, byte size, SHA-256, and record count where
  applicable for `attempts.jsonl`, `turns.jsonl`,
  `issued_receipt_registry.json`, `evidence_owners.json`, `events.jsonl`,
  `evidence/evidence.sqlite3`, and `evidence/evidence.seal.json`.
- The exact sealed manifest has only `schema_version`, `status`,
  `session_seal_payload`, and `session_seal`; the nested seal has only
  `schema_version`, `algorithm`, and lowercase 64-hex `mac`. Missing or extra
  keys fail. Canonical JSON uses sorted keys, compact separators, UTF-8,
  `allow_nan=False`, and exact built-in JSON types.
- JSON authority files must equal their canonical encoding byte for byte.
  JSONL is one canonical object plus one newline per record, with no blank or
  partial lines and no duplicate JSON keys. The evidence database must match
  its evidence-seal receipt exactly, with no nonempty WAL/SHM sidecars.
- Seal order is final registry/owners/turns, evidence database seal and close,
  final session-seal event, file and directory fsync, exact file-record
  computation, session HMAC, no-overwrite atomic manifest publication, then
  transition to SEALED. A failure makes the session terminal invalid.
- Retain an `O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC` root descriptor and captured
  root `(st_dev, st_ino)` for every live session. Projection opens every
  authority file relative to retained directory descriptors with `O_NOFOLLOW`,
  requires regular unique single-link inodes, reads bounded bytes through the
  descriptor, and checks identity/size/timestamps both before and after the
  read. Exact root/evidence directory entry sets reject missing, extra,
  symlinked, hard-linked, temporary, `INVALID`, WAL, SHM, device, FIFO, socket,
  copied, shared, or replaced authority.
- Cap each sealed graph at `MAX_SEALED_GRAPH_BYTES = 512 * 1024 * 1024` before
  allocation. Keep all graph descriptors open through seal verification and
  evaluation. Require unique root and file identities across sessions.
- Add an exact context lifecycle `OPEN -> PROJECTING -> PROJECTED|FAILED` under
  one context `RLock`. An incomplete session raises a non-consuming
  `ProjectionNotReady` and leaves the context OPEN. Once a ready projection
  attempt starts, all mutation/new-session entry points reject, a concurrent
  caller never waits or reuses a result, and success or any failure consumes
  every verifier authority. Projection is returned exactly once.
- Replace runtime raw `bytes` verifier keys with a private one-use
  `LiveHmacAuthority` owning the sole application-retained `bytearray(32)`.
  Its states are ISSUING, SEALED, DESTROYED. Expose only domain-fixed,
  exact-once registry and session-seal verification capabilities; never expose
  a key, conversion, copy, pickle, generic MAC oracle, or secret-bearing repr.
  Destruction overwrites the owned buffer and drops all references. This is a
  bounded best-effort CPython guarantee, not a claim of forensic erasure in
  interpreter or cryptography-library allocations.
- Move the evidence-store recovery HMAC authority into mutable owned state and
  destroy it on seal/close. Clear batch capabilities at the same boundary.
- Runtime `evaluate_candidate_adoption` is a total/no-raise evidence validator
  and receives a narrow `RegistryVerifier`, not key bytes. The legacy public
  `evaluate_adoption(..., receipt_verifier_key: bytes)` signature and exact
  output/error precedence remain observationally compatible. The evaluator
  validates the bounded exact outer registry/schema/authority/MAC shape before
  invoking the capability exactly once. `RegistryVerifier.verify_registry`
  returns the exact built-in lowercase 64-hex SHA-256 of the authenticated
  sealed manifest on success or `None`; an invalid return or any verifier
  `BaseException` totalizes to one generic non-secret invalid report.
- Candidate reports and aggregate projections are integer-authoritative. Rates
  are never averaged. Overall usefulness is `eligible > 0 and 5*useful >=
  4*eligible`; per-game usefulness is `eligible < 10 or 10*useful >=
  7*eligible`; early usefulness is `eligible < 3` or at least one of the first
  three eligible turns by authenticated `completion_sequence` is useful.
  Completion sequences are globally unique across aggregated reports;
  direct/retrospective overlap counts once.
- Each valid candidate report carries its authenticated
  `session_seal_sha256` and an internal exact ordered tuple of
  `(completion_sequence, display_id)` for eligible turns. Report invariants
  require `attempts == raw_responses + request_errors`, `eligible == finalized
  - actionless`, and `useful <= eligible <= finalized <= attempts <=
  MAX_EVENTS`, with exact built-in canonical IDs. The sum of missing-tool,
  malformed-args, invalid-Python, unknown-tool, and schema-rejection counters
  cannot exceed raw responses; markup recoveries plus invalid markup calls
  cannot exceed raw responses; context retries cannot exceed attempts.
- The signing-ready projection has the exact top-level keys `schema_version`,
  `projection_type` (`candidate_local`), `sessions`, `games`, `totals`,
  `useful_turn_ids`, and `local_gates`. Session entries contain only
  `session_id`, `game_id`, and `session_seal_sha256`; game entries contain only
  `game_id`, integer `eligible_turns`, integer `useful_turns`, and the
  per-game/early local gates. `totals` contains attempts, finalized/eligible/
  useful turns, and the integer counters. Useful IDs contain only `direct`,
  `retrospective`, and `union`; top-level local gates contain exactly overall,
  per-game, and early usefulness. There is no candidate-malformed gate,
  `passed`, control, noninferiority, comparative field, float, secret,
  dataclass, tuple, set, mapping proxy, path, or bytes. Sessions sort by
  `(game_id, session_id)`, games by game ID, IDs lexicographically; canonical
  encode/decode and report permutations reproduce the exact value and bytes.
- The bounded guarantee is live-run path/inode binding inside one POSIX owner
  process. A perfect offline copy cannot be distinguished without an external
  path anchor; Task 4 therefore authenticates logical runtime identity while
  permitting an explicitly authorized whole-bundle relocation. Unsupported
  filesystems fail closed.

- [ ] **Step 1: Freeze legacy golden outputs and write candidate-split RED tests**

Freeze exact outputs and validation precedence for the existing valid/invalid
fixtures before refactoring. Prove the runtime candidate evaluator has no
control parameter, does not invoke `_compare`, validates exact
receipt/outcome/event consumption, and exposes no full comparative verdict.

- [ ] **Step 2: Write session-seal, artifact-graph, and authority RED tests**

Mutate every authenticated file/identity/count field; exercise wrong and
cross-session authorities, stale MACs, canonicality violations, root/file
symlinks, hard links, shared inodes, copied/repointed trees, path replacement
during reads, missing/extra/oversized files, WAL/SHM/temporary/INVALID entries,
and unsealed evidence. Test one-use domain separation, buffer destruction,
secret-free repr/errors/tracebacks, and evidence recovery-key cleanup.

- [ ] **Step 3: Write lifecycle, concurrency, cardinality, and aggregation RED tests**

Cover non-consuming not-ready, two-thread exactly-one evaluator execution,
new-session/finalizer/action races, second calls, evaluator `BaseException`,
wipe failure, and all terminal states. Inject a second session/game at every
evidence boundary. Verify integer-weighted aggregation, direct/retrospective
overlap, first-three ordering, permutation-stable canonical bytes, exact JSON
types, and the absence of `passed`, control, floats, or secrets.

- [ ] **Step 4: Implement the sealed graph and candidate evaluator without changing frozen metric semantics**

Implement the frozen seal schema, retained no-follow descriptors, mutable
domain-restricted authorities, lifecycle, one-session evaluator, and exact
integer projection. Move candidate parsing/projection ahead of `_compare`;
keep comparative malformed and missing-response gates out of the local path.
On any post-PROJECTING failure, destroy all authorities/descriptors, discard
partial values, transition FAILED, then raise one generic unavailable error
outside the backend exception handler.

- [ ] **Step 5: Run focused suites, legacy golden equivalence, and adversarial review before commit**

Commit: `feat(qwen38): project live Stage1 adoption evidence`

---

### Task 4: Signed Arm Envelope and Independent Result Consumer

**Files:**
- Modify: `submission/_ab_patch_closure/pc_driver.py`
- Modify: `offkaggle/run_wave.py`
- Modify: `offkaggle/qwen38_result_contract.py`
- Modify: `offkaggle/test_qwen38_result_contract.py`
- Modify: `offkaggle/test_qwen38_screen.py`

**Interfaces:**
- Produces result field: `authenticated_projection`
- Produces exact signed payload domain: `arcagi3.qwen38.arm-projection.v1`
- Consumes manifest public contract and Task 3 candidate projection
- Produces consumer validation that reopens every signed file identity before signature acceptance

- [ ] **Step 1: Write RED exact-envelope and replay tests**

Reject missing/extra fields, bad signature, wrong public key/key ID, second signature, changed block/arm/run/session/source/request/install identity, cross-arm transplant, and candidate-local projection labeled as the full pass.

- [ ] **Step 2: Write RED artifact graph tests**

Reject any missing, symlinked, hard-linked, shared, copied, changed-size, changed-digest, changed-count, unsealed, or `INVALID` Stage 1 file. Bind Stage 1 session roots to the existing session runtime attestations and exact clone map.

- [ ] **Step 3: Finalize and sign only after result data is complete**

The driver sets final timestamps/rows/request/source/install identities, asks the live Stage 1 context for the candidate projection, builds the canonical payload, invokes the one-shot signer callback, attaches the envelope, then performs the final atomic result write. Intermediate checkpoint results never contain a valid envelope.

- [ ] **Step 4: Recompute in the standalone consumer**

The consumer ignores echoed authority fields, derives the expected signed payload from the immutable manifest plus reopened result/artifact graph, verifies Ed25519, and requires an exact Stage 1 envelope for every Stage 1 result. Legacy results retain their prior schema behavior.

- [ ] **Step 5: Run gates and commit**

Commit: `feat(qwen38): verify durable Stage1 arm projections`

---

### Task 5: Separately Signed Control Reliability Comparison

**Files:**
- Modify: `submission/_ab_patch_closure/pc_driver.py`
- Modify: `offkaggle/stage1_adoption.py`
- Modify: `offkaggle/qwen38_result_contract.py`
- Modify: `offkaggle/qwen38_screen.py`
- Modify focused tests

**Interfaces:**
- Produces: neutral host-authored control attempt projection for explicit `stage1_adoption_v1` control arms
- Produces: `compare_signed_reliability(candidate_projection, control_projection) -> AdoptionDecision`
- Produces: block summary field separating `candidate_local_valid` from `comparative_passed`

- [ ] **Step 1: Write RED control-equivalence tests**

The neutral recorder must not import Stage 1 or change the control request, response, tool dispatch, or action bytes. Its signed counters must be derived from host-observed attempts and match the exact frozen counter schema.

- [ ] **Step 2: Write RED delayed-comparison tests**

A candidate result must finish and validate locally when control is absent. Block summarization remains incomplete/invalid until a separately signed exact control projection is present, then recomputes Newcombe noninferiority and comparative malformed gates without modifying either arm result.

- [ ] **Step 3: Implement explicit protocol-only control recording**

Install observational recording only when the immutable arm contract names the control role. Legacy shipped/base paths remain untouched and reject protocol descriptors.

- [ ] **Step 4: Implement pure later comparison**

Use only verified signed counters, preserve the frozen `+0.01` noninferiority margin and perturbation diagnostic, and expose the full `passed` verdict only in the block summary.

- [ ] **Step 5: Run gates and commit**

Commit: `feat(qwen38): compare signed Stage1 reliability arms`

---

### Task 6: Full-Path Verification and Adversarial Review

**Files:**
- Modify: `docs/test-artifacts-2026-08-17/STAGE1-ZERO-GPU.md`
- Modify tests only for accepted review findings

**Interfaces:**
- Consumes all prior tasks
- Produces a reviewable zero-GPU Task 7 evidence record

- [ ] **Step 1: Run clean-environment dependency verification**

Create a fresh temporary `UV_PROJECT_ENVIRONMENT`, run `uv sync --locked`, and execute the focused descriptor, crypto, candidate projection, result consumer, and delayed-comparison tests.

- [ ] **Step 2: Run authoritative Stage 0 and Stage 1 suites**

Run the exact Stage 0 nine-file command and Stage 1 four-file command from the Stage 1 plan, plus `py_compile`, `uv lock --check`, and `git diff --check`.

- [ ] **Step 3: Dispatch independent artifact and methodology adversaries**

Require explicit review of secret leakage, signature replay, live-HMAC timing, result self-reference, artifact graph aliasing, legacy equivalence, and candidate/control separation.

- [ ] **Step 4: Apply accepted findings with fresh RED/GREEN cycles**

Every accepted Critical/Important finding receives a failing focused test before code changes and a separate commit where practical.

- [ ] **Step 5: Record exact evidence and stop before GPU/shared-state actions**

Commit: `docs(qwen38): record durable Stage1 attestation gate`

## Self-Review

- Spec coverage: immutable identity, FD-only secret transport, live HMAC validation, candidate-local projection, durable signature, independent file revalidation, later signed control comparison, legacy isolation, and adversarial gates each map to Tasks 1–6.
- Placeholder scan: no deferred implementation decisions or unspecified test categories remain.
- Type consistency: Task 1 signer/public-contract types feed Task 2; Task 3 candidate projection feeds Task 4; Task 5 consumes only Task 4 verified projections; only Task 5 produces a full comparative verdict.
