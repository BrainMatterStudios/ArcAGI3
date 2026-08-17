# Qwen3.8 Stage 0 Evaluation-Fidelity Audit

Date: 2026-08-16/17 (Africa/Cairo)

Branch: `codex/qwen38-promotion`

Audited range: `89654930192510b822e93910120a8a7ee1795f5b..bab5e28408729d1f2e06f9f10dc26ffb148bd608`

Verdict: **APPROVE Stage 0 for local Stage 1 entry, subject to the explicit gates below.**

This verdict is about evaluation fidelity. It is not evidence of a better model score, GPU saturation, endpoint throughput, Kaggle gateway parity, submission readiness, or leaderboard improvement.

## 1. Scope and outcome

Stage 0 built and adversarially reviewed:

1. fail-closed result, manifest, artifact, and quarantine contracts;
2. effective serving/request/environment/code identity;
3. blinded one-use panels and exact-score decision rules;
4. monotonic deadline/admission and cleanup-parity primitives;
5. deterministic FIFO runtime geometry and typed telemetry;
6. fresh independent replay attestation bound to executed runtime bytes; and
7. complete block/request/replay/summary provenance through consumption.

The final supported-API correctness review approved the implementation with no Critical or Important findings. It ran 615 focused tests, 84 targeted lifecycle tests, and 2,151 recursive malformed-evidence mutations without an exception.

The work consists of 42 local commits after the audited base. The three pre-existing dirty paths were preserved and excluded from every commit:

- `docs/submission-ledger.json`
- `offkaggle/results/`
- `taaf_harness_artifacts/`

No GPU, external endpoint, Kaggle submission, protected panel, deployment, push, merge, or other shared-state mutation was used in Stage 0.

## 2. Commit inventory

| Task | Principal commits | Result |
|---|---|---|
| 1. Result contract | `ea61077`, `97c3650`, `d2ac6b2` | Atomic fail-closed result lifecycle, quarantine, immutable manifest expectations. |
| 2. Effective identity | `59b46bf` through `06afd7d`, `d593e1d` | Effective served/request/runtime/code/environment identity and isolated import/session evidence. |
| 3. Blinded decisions | `336de6d` through `07ecfb8`, `ce8bf68` | Default-deny external authority, one-use evidence, preregistered schedules, exact panel/replication ownership. |
| 4. Deadline/cleanup | `dbad489`, `3734ccd`, `38711d0` | Fair post-semaphore local admission observations and pinned cleanup-loop parity. |
| 5. Runtime geometry | `2712b99` through `b2fbeea`, `5b5dd36` | Deterministic FIFO geometry, finite arithmetic, explicit reserve provenance, typed telemetry. |
| 6. Replay attestation | `6a72858`, `d1827c8`, `3b55e48`, `9d30e4a`, `7ba053a` | Fresh scorecard replay, executed runtime binding, hidden-score handling, runtime RESET support. |
| 7. Final provenance audit | `b2ec4d6`, `968a374`, `f7dfe0a`, `187cecb`, `bab5e28` | Full-block/request/replay/summary binding, safe live consumption, exact schemas, malformed-evidence totality. |

## 3. Final verification matrix

### Exact Stage 0 gate

```bash
/Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib \
  offkaggle/test_deadline_policy.py \
  offkaggle/test_evaluation_panels.py \
  offkaggle/test_offkaggle.py \
  offkaggle/test_paired_decision.py \
  offkaggle/test_qwen38_result_contract.py \
  offkaggle/test_qwen38_screen.py \
  offkaggle/test_replay_attestation.py \
  offkaggle/test_runtime_geometry.py \
  offkaggle/test_scorecard_cleanup_parity.py
```

Result: **615 passed in 9.12s** in the controller reproduction; the independent closure reviewer reproduced **615 passed in 9.61s**.

### Targeted consumption and malformed-evidence gate

```bash
/Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib \
  offkaggle/test_qwen38_result_contract.py \
  offkaggle/test_qwen38_screen.py \
  offkaggle/test_replay_attestation.py \
  -k 'validate_arm_result_is_total_for_malformed_request_log_evidence or request_recorder_validates_every_request_before_send_and_hashes_log or result_contract_revalidates_every_recorded_request_exactly or consumable_summary_reopens_and_revalidates_complete_evidence_graph or promotion_consumer_rederives_and_semantically_revalidates_replay_graph or core_contract_rejects_queue_stress_promotion_before_projection or validate_replay_set_requires_exact_clone_set_without_duplicates_or_extras'
```

Result: **84 passed, 257 deselected in 1.73s**.

The final reviewer also recursively mutated the request-sample tree 1,020 times and the rehashed request-log tree 1,131 times with NaN, infinity, wrong containers, scalars, lists, and mappings. Result: **0 escaped exceptions**.

### Methodology/runtime gate

```bash
/Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib \
  offkaggle/test_evaluation_panels.py \
  offkaggle/test_paired_decision.py \
  offkaggle/test_deadline_policy.py \
  offkaggle/test_scorecard_cleanup_parity.py \
  offkaggle/test_runtime_geometry.py \
  offkaggle/test_replay_attestation.py
```

Result: **339 passed in 6.13s**. A separately selected one-use/calibration/deadline/cleanup/geometry/replay set passed **22 tests in 1.73s**.

### Compilation and diff checks

```bash
/Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m py_compile \
  offkaggle/qwen38_result_contract.py offkaggle/qwen38_screen.py \
  submission/_ab_patch_closure/pc_driver.py offkaggle/replay_attestation.py \
  offkaggle/runtime_geometry.py offkaggle/deadline_policy.py \
  offkaggle/evaluation_panels.py offkaggle/paired_decision.py offkaggle/run_wave.py
git diff --check
git status --short
```

Result: compilation and diff checks passed. Status contained only the three preserved pre-existing dirty paths.

## 4. Adversarial audit and dispositions

The methodology/runtime adversary approved the implementation, subject to the wording limits in Section 6. The artifact/provenance adversaries initially rejected it. Every accepted finding received a fresh RED/GREEN cycle and a separate commit.

Material defects found and closed included:

- mutable block-level fields outside the arm hash;
- nested/hard-linked cross-arm and same-arm artifact aliases;
- first-request-only evidence and drift in later model requests;
- summaries remaining consumable after deletion, mutation, replacement, symlinking, or quarantine;
- omitted benchmark/environment/replay/runtime authority dependencies;
- caller-selected replay dependency maps;
- derived summary scores/deltas not recomputed at consumption;
- unsafe file reopening and same-size mutation races;
- empty or mismatched arm sets reaching `complete_valid`;
- promotion queue-stress bypassing a screen-only rule;
- permissive nested assistant/tool-call structures and conversation transitions;
- bool/int/float loose-equality substitutions in immutable request controls; and
- malformed NaN/container evidence aborting validation instead of returning `invalid`.

Final review result: **APPROVE**, no Critical or Important supported-API correctness findings.

## 5. Local diagnostics

### Fresh simulator replay

The authoritative ordered histories in historical `benchmark.json` files were replayed through a fresh local `CompetitionArcadeServer` scorecard. These results exactly matched stored rows:

| Historical game | Levels | Actions per level | Actions | Fresh score |
|---|---:|---|---:|---:|
| r4 control `ar25` | 2 | `[64,32,9,0,0,0,0,0]` | 105 | 7.0833 |
| r4 control `vc33` | 2 | `[8,9,4,0,0,0,0]` | 21 | 10.7143 |
| r4 control `ft09` | 2 | `[25,7,16,0,0,0]` | 48 | 14.2857 |
| r4 temp1 `vc33` with RESET | 2 | `[11,12,76,0,0,0,0]` | 99 | 9.6606 |

The RESET replay was independently repeated twice with identical deterministic scorecard projections. The loaded `arc_agi.scorecard` digest matched the pinned reference: `1cc830e48008bec60b8a98ae14d3e9312e8408f102a9878bad42744aa9e489b7`.

These historical replays are diagnostic only. The old runs lack the new immutable block/run/request provenance and do not attest Kaggle gateway behavior.

### Runtime geometry

For 110 deterministic 7,920-second jobs at concurrency 28, FIFO geometry gives tranches `[28,28,28,26]`, makespan 31,680 seconds, and 720 seconds raw slack against 32,400 seconds. An explicitly hypothetical 900-second reserve makes the final 26 jobs 180 seconds late.

This is arithmetic sensitivity, not measured GPU saturation or endpoint-throughput evidence.

## 6. Mandatory limitations

- **Deadline:** The pure monotonic policy and actual fair post-semaphore admission are verified. The current local runner remains observational: it does not call `cycle_admissible`, `request_timeout_s`, or `tool_timeout_s`, and does not enforce request cancellation. The scored notebook remains unchanged.
- **Cleanup:** The real pinned gateway cleanup loop was exercised successfully against a backdated scorecard. This proves behavioral parity of the primitive, not that the local runner starts that loop; its attested mode remains `local_server_no_cleanup_loop`.
- **Telemetry:** Historical records establish only game end-to-end duration. Harness-slot launch, client RTT, endpoint queue, service, and generation timing remain unknown.
- **Protected evaluation:** Production is default-deny without an external durable protected-evaluation authority. The exposure ledger is empty. One-use lifecycle properties are locally tested, but no registered finalist evaluation has occurred.
- **Calibration:** Calibration logic is verified on controlled fixtures, but no real qualified eight-variant calibration report exists.
- **Replay:** Fresh local replay establishes local engine parity only. Historical r4 runs lack new immutable provenance and remain diagnostic.
- **Remote identity:** Current real screens remain ineligible because remote endpoint runtime identity is unavailable.
- **Trust boundary:** Python evidence records validate supported constructors, serialized inputs, and consumption APIs. Deliberate same-process object-model or memory mutation is not treated as cryptographic authenticity. Fresh replay and live file revalidation are the trust anchors.

Any stronger claim about hard-deadline enforcement, active local cleanup, GPU saturation, endpoint throughput, real calibration, finalist use, Kaggle readiness, or leaderboard improvement would be an overclaim.

## 7. Broad-suite baseline

The focused Stage 0 gate is authoritative for this work. The repository-wide suite has independent pre-existing collection/fixture problems:

```bash
/Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --collect-only
```

Result: `602/609 tests collected (7 deselected), 1 error in 1.37s`, caused by duplicate `tests/engineered/test_planner.py` and `tests/test_planner.py` module names.

A repository-wide importlib run was allowed to continue for 242.40 seconds and then interrupted at 70% because environment-dependent tests continued with unavailable `environment_files`. At interruption it reported 401 passed, 43 failed, 6 errors, 7 deselected, and 1 xfailed. The failures/errors were dominated by empty game discovery/fixture availability. This is deliberately not presented as a completed broad-suite result.

## 8. Stage 1 entry gate

Stage 1 may begin **locally** on typed visible-state and indexed-history representation work.

The following remain blocked:

- overall `promotion_ready=true`;
- Kaggle submission/readiness claims;
- Qwen3.8 endpoint saturation or concurrency-28 throughput claims;
- selection based on reused historical panels; and
- leaderboard-uplift or winning claims.

Those claims require, at minimum:

1. measured concurrency-28 endpoint/GPU saturation telemetry with the typed timing contract;
2. effective remote runtime/model/quantization identity;
3. a real qualified calibration report where required;
4. one externally authorized, preregistered, one-use finalist evaluation; and
5. a complete fresh replay/consumption graph for that registered run.

Until those gates exist, the correct status is: **Stage 0 evaluation fidelity complete; Stage 1 local research authorized; promotion and Kaggle readiness not established.**
