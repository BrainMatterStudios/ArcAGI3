# Task 2 report — Effective Serving, Request, Environment, and Artifact Identity

## Status

`DONE_WITH_CONCERNS`

Original commit: `59b46bf feat: attest qwen38 effective runtime identity`

Correction commit: this report's commit, `fix: close qwen38 fidelity review gaps`.

No GPU, Modal, Kaggle notebook, external API, or production system was used.

## Reviewer correction outcome

All eight independent-review findings were addressed:

- The manifest now contains a canonical credential-free endpoint fingerprint.
  The runner rejects `--base-url` authority/scheme/path drift before creating an
  output directory or installing runtime environment state. Serving evidence
  must equal the base endpoint fingerprint and request evidence must equal its
  exact `/chat/completions` derivative.
- Configured, observed, and unknown serving identity are separate exact-schema
  objects. Mandatory unavailable remote-runtime fields produce an explicit
  `INELIGIBLE:` violation; a result with only that violation summarizes as
  `ineligible`, never `complete_valid` or consumable. Corrupt results remain
  `invalid` even when remote identity is also unknown.
- Failure artifacts contain only a fixed code, stage, and exception class.
  Prompt excerpts, traceback text, exception messages, raw `/models` metadata,
  arbitrary header names, solver notes, and diagnostic exception strings are
  not serialized. Serving and request evidence use recursive exact allowlists.
- The request recorder has a replaceable current sink and is restored after a
  driver run. Sequential-arm regression coverage proves the second arm receives
  its own sample.
- Environment identity hashes only the ordered official metadata and game
  implementation allowlist plus toolkit revision. Code identity uses explicit
  regular-file paths, including selected toolkit files. `lstat`, no-follow
  opening, and inode checks reject symlink/non-regular/raced inputs; cache/VCS/
  unrelated files do not affect the digest.
- Code/environment bytes are re-attested after wave construction and after the
  run. Either drift aborts the run with a safe failure artifact.
- The complete ordered official environment-ID sequence is pinned on both the
  block and every arm, propagated through runner provenance, and compared by
  exact list equality. Reordering, omission, addition, and incomplete official
  sets are covered.
- A zero-GPU integration test calls the real `pc_main`, captures an actual
  sanitized analyzer POST through the recorder, writes its JSON artifact, and
  feeds that file to `summarize_block`. It covers endpoint binding, three-phase
  re-attestation, unknown-runtime ineligibility, exact schemas, malicious
  prompt/header/`/models` metadata rejection, action accounting, and the public
  production-reader path.

The integration test also found and fixed a pre-existing live-path defect:
session diagnostics overwrote the canonical row `action_count`, making an
otherwise valid emitted result fail action accounting.

## Preserved RED/GREEN evidence

| Cycle | Observed RED | GREEN |
| --- | --- | --- |
| Endpoint/order/ineligibility contract | 39 failures while the new endpoint helper and expectation fields were absent. | `39 passed`. |
| Runner/driver focused regressions | Missing endpoint gate, stale recorder sink, unsafe failures, and permissive hashing failed the new tests. | Focused subsets green. |
| Post-run drift | `_pc_verified_attestation` was absent. | Drift rejection test green. |
| Mandatory real driver path | Production summary returned `invalid`: the emitted row's canonical `action_count=3` had been overwritten to `0` by session diagnostics. | Driver JSON → `summarize_block` returns explicit `ineligible`; secret assertions green. |
| Full Task 2 suite | Intermediate contract/driver schema mismatches failed during the correction pass. | `95 passed`. |

## Verification

```text
/Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib \
  offkaggle/test_qwen38_result_contract.py offkaggle/test_qwen38_screen.py
95 passed in 1.01s

/Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib \
  submission/_ab_patch_closure/test_true_score.py \
  -k 'aggregation or exclusion or missing_scores'
3 passed, 9 deselected in 0.01s

python -m py_compile [four implementation files]
exit 0

git diff --check
exit 0

Real local environment identity check
25 ordered official IDs; digest e8e21ad56d802d7e896b63d6df0a25479b90bbfb7aa44b51c001c69a6750855
```

The prescribed three-file command was run fresh and reported `99 passed, 8
failed`. The same eight pre-existing banked-wave rescoring cases fail with
`ZeroDivisionError`: `scripts/rescore_waves.py` hardcodes this worktree's absent
`environment_files` path instead of using the available main-checkout copy.
No scoring implementation or fixture was changed in Task 2.

## Remaining concern

The remote endpoint still does not expose effective quantization, dtype,
tokenizer/processor bytes, vLLM/runtime versions, tool/reasoning parsers, chat
template, or launch flags. The implementation now represents that honestly as
mandatory unknown evidence and makes every such run non-consumable. Promotion
requires endpoint-side attestation for those fields; configured serving code or
model aliases are not treated as proof of the deployed process.

## Repository hygiene

The protected pre-existing dirty paths `docs/submission-ledger.json`,
`offkaggle/results/`, and `taaf_harness_artifacts/` were not staged or changed by
this correction. The Kaggle notebook was not changed.

## Fix round 2 — canonical identity and execution binding

Status remains `DONE_WITH_CONCERNS`: the four new blocking findings are fixed,
while endpoint-side runtime fields remain explicit non-consumable unknowns.

- Endpoint fingerprints now canonicalize scheme/host case, default ports,
  duplicate/trailing path separators, and dot path components. Quality-arm
  uniqueness compares canonicalized endpoint URLs rather than raw spelling or
  untrusted declared fingerprints. Effective serving and request URLs reject
  malformed authorities, userinfo, query, fragment, whitespace, and unexpected
  API paths before network use/evidence creation.
- Request-recorder restorers now own a specific binding. Nested rebinding
  restores the prior sink; the outer binding restores the original function.
  The public `pc_main` wrapper restores from an unconditional `finally`, so
  `KeyboardInterrupt`, cancellation, and other `BaseException` exits cannot
  leave the process-global wrapper installed.
- The direct execution allowlist now contains 28 explicit regular files,
  including `build_shipped_screen.py`, `dry_run.py`, `behav_probe.py`, both
  config modules, `duck_patches.py`, `deploy_target.pkl`, both scored pickles,
  the directly imported inference/TAAF modules, and the prior runner/driver/
  serving/toolkit inputs. Attestation rejects symlink ancestors. The runner
  snapshots verified bytes once and executes/loads the setup modules, driver,
  patch bytes, and pickles from that immutable snapshot, closing a
  mutate-and-restore filesystem race for those execution inputs.
- Configured retry/cancellation/cleanup policy is again manifest identity, but
  is separated from observed policy evidence. Retry evidence is derived from
  the live `ToolAgent.analyze` code object; cancellation from the actual
  `soft_end_time` passed to the benchmark; cleanup from the started server API
  object's callback state. The validator rejects each observed-policy drift.

Fresh RED evidence covered canonical endpoint aliases/shared endpoints, unsafe
effective request/serving URLs, nested recorder restoration, `KeyboardInterrupt`
cleanup, symlink ancestors, omitted direct inputs, immutable-byte execution
across mutate/restore, and all three policy mutations. After implementation:

```text
pytest -q offkaggle/test_qwen38_result_contract.py offkaggle/test_qwen38_screen.py
110 passed in 0.90s

live ToolAgent code-object policy probe
context_overflow_trim_retry
```

The fresh prescribed three-file run reported `114 passed, 8 failed`; the eight
failures are the unchanged banked-wave `ZeroDivisionError` cases described
above.

## Fix round 3 — pre-network rejection and recursive source snapshot

- The request recorder now validates/canonicalizes the effective URL before it
  invokes the wrapped HTTP function. Unsafe authority, userinfo, query,
  fragment, or request paths cannot reach the network. CLI validation now uses
  the same canonical fingerprint/path authority and accepts equivalent `/v1`
  spellings consistently.
- The runner now captures every `.py` file under five bounded roots (AB, RIG,
  ARC3-Inference, TAAF, and toolkit), rejecting symlinks and excluding VCS/cache/
  non-code noise. The canonical recursive graph digest is manifest identity.
  Captured bytes are materialized under the arm output, live project roots are
  removed from `sys.path`, and only snapshot roots are installed for transitive
  imports and pickle global resolution. Core setup modules retain snapshot
  `__file__` origins, and the runner verifies all direct module origins before
  proceeding.
- RED/GREEN regressions prove unsafe recorder URLs never call HTTP, canonical
  CLI aliases have one outcome, and a transitive helper imported while the live
  file is mutated still executes verified snapshot bytes and reports a snapshot
  origin.

Fresh focused verification: `113 passed in 1.20s`.

## Fix round 4 — canonical import isolation and pre-pickle origin checks

- `_install_paths` now resolves every nonempty `sys.path` entry before comparing
  it with resolved live roots, so relative, dot-component, and symlink aliases
  are all removed. The empty current-directory entry and unrelated paths remain
  unchanged.
- Before snapshot imports, cached file-backed live modules are evicted by
  resolved `__file__` origin. Live regular packages, their loaded descendants,
  and namespace packages whose `__path__` points beneath a live root are
  removed; retained parents are detached from evicted children. Unrelated
  project, stdlib/site-package, and originless non-package modules are
  preserved.
- The installed snapshot defines its owned top-level module names. Any loaded
  owned module must have a file beneath the snapshot; namespace packages are
  accepted only when every nonempty package path is beneath it. Owned modules
  with None, pseudo, or outside origins fail closed.
- Snapshot paths are installed before verified config imports. Origin checks
  now run before harness behavior calls, before each scored pickle load, after
  each load, and before the shipped prelude. The prior post-setup explicit
  origin list remains as an additional assertion.

RED command and result:

```text
/Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib \
  offkaggle/test_qwen38_screen.py \
  -k 'install_paths_removes_relative or install_paths_evicts_preloaded or preloaded_live_pickle_global or install_paths_rejects_relevant'
4 failed, 69 deselected in 0.13s
```

The failures independently showed retained relative/dot/symlink aliases,
retained live package/submodule cache entries, a pickle global executing the
live (`"live"`) implementation instead of the snapshot (`"snapshot"`), and no
fail-closed rejection for a relevant preloaded outside module.

GREEN commands and results:

```text
/Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib \
  offkaggle/test_qwen38_screen.py \
  -k 'install_paths_removes_relative or install_paths_evicts_preloaded or preloaded_live_pickle_global or install_paths_rejects_relevant'
4 passed, 69 deselected in 0.17s

/Users/ahmed/Documents/ArcAGI3/.venv/bin/python -m pytest -q --import-mode=importlib \
  offkaggle/test_qwen38_result_contract.py offkaggle/test_qwen38_screen.py
117 passed in 1.51s
```

The prescribed three-file run reported `121 passed, 8 failed`. The same eight
pre-existing banked-wave rescoring cases fail with `ZeroDivisionError` because
the worktree lacks the rescoring environment path, matching the earlier report;
no scoring code or fixture was changed in this round.
