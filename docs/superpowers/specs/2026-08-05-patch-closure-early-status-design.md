# Patch-Closure Early Status and Evidence Design

## Scope

C2 makes every generated patch-closure notebook persist an authenticated,
machine-readable artifact before setup, model serving, hook installation, or
kernel execution can fail. It also exercises the emitted orchestration in a
subprocess harness, corrects dry-run animation evidence, separates graph veto
and grinder verdict diagnostics, and documents the remaining live-transfer
requirements. It does not change the frozen benchmark geometry, analyzer,
model, source bundle, source-game provenance, or offline
`stale_close_count=null` rule.

## Chosen architecture

The builder inserts a small bootstrap cell immediately after emitted code cell
2, after `WORKING_DIR` exists and before code cell 4 installs `arc-agi`. The
bootstrap embeds the arm's immutable `PATCH_CLOSURE_CONTRACT`, defines one
atomic status writer, and persists the first incomplete artifact. Generated
guard cells precede each later risky source/generated cell. This avoids
syntactically wrapping source cells, which is fragile around IPython magics,
future imports, and top-level `await`.

The rejected alternatives are per-cell source wrapping and an external
notebook controller. Per-cell wrapping changes Python/IPython execution
semantics, while an external controller is not guaranteed to run inside a
Kaggle commit kernel and cannot itself guarantee an artifact in
`/kaggle/working`.

## Cell placement and stage model

The checked source has risky code at indices 4, 6, 8, 10, 12, and 14. The
builder preserves those source cells and adds status behavior at these
boundaries:

| Boundary | Persisted stage before risk |
| --- | --- |
| Bootstrap after code cell 2, before install cell 4 | `install_arc_runtime` |
| Guard before input-discovery cell 6 | `resolve_inputs` |
| Guard before source/setup cell 8 | `prepare_bundle` |
| Immediately before cell 8's `setup_commands.json` loop | `serve_model` |
| Guard before pickle-load cell 10 | `load_benchmark` |
| Guard before generated hook cell 12 | `apply_hook` |
| Guard before generated run cell 14 | `run_kernel` |

The run cell reuses the same writer and persists before
`run_preamble`, `runtime_identity`, `start_arcade_server`,
`build_benchmark`, `run_benchmark`, and `collect`. Only the final exact-clone,
terminal-state, and behavioral-probe checks advance the artifact to
`completed` with `completed=true`.

If a source/setup/hook cell stops notebook execution, its preceding durable
artifact remains. The artifact truthfully records the last stage entered and
leaves `error=null` because the next cell's traceback was not observable by
the earlier guard. Run-cell exceptions are observable inside the existing
`try` and therefore persist the exact failing stage and traceback.

## Artifact schema and atomicity

Every early artifact uses the normal contract result path and contains:

```json
{
  "schema_version": 1,
  "artifact_kind": "status",
  "status_schema_version": 1,
  "hypothesis": "<frozen contract>",
  "arm": "<base or candidate>",
  "arm_hypothesis": "<frozen contract>",
  "pair_id": "<frozen contract>",
  "execution_order": ["<frozen order>"],
  "arm_position": 1,
  "arm_env": {"<frozen pins>": "<values>"},
  "source_base_sha256": "<frozen hash>",
  "patch_sha256": "<frozen hash>",
  "geometry": {"clones": 28, "per_game_s": 7920, "concurrency": 28},
  "identity": {"<complete frozen identity>": "<values>"},
  "source_game_versions": {},
  "runtime_snapshot": {"schema_version": 1, "capture_phase": "notebook_started"},
  "rows": [],
  "stage": "<current stage>",
  "completed": false,
  "error": null
}
```

`behavior` and `patch_diagnostics` are omitted until their real collectors
successfully return. They are never represented by fabricated empty evidence.
The classifier validates the immutable envelope and any observed runtime
evidence, then recognizes the incomplete stage before it asks for completed
rows, behavior, or diagnostics. Thus a valid early artifact is
`INFRA_FAILURE`; a contaminated early artifact remains `INVALID`.

The runtime snapshot adds `notebook_started` as the only truthful phase before
the generated run cell. Existing phases retain their meaning:
`run_cell_started`, `identity_observed`, and `benchmark_configured`. Completed
artifacts still require `benchmark_configured`.

The writer serializes to a same-directory temporary file, flushes the complete
JSON bytes, and uses `os.replace` to publish it. A process interruption before
the replace leaves the previous valid artifact in place. No status write uses
an environment-controlled output path or failure trigger.

## Run failure and partial rows

The run cell owns an idempotent `_patch_closure_collect_rows()` helper. Each
call derives a fresh mapping keyed by `clone_id` from the currently observed
`_patch_closure_rig.game_runs`, then replaces `_patch_closure_rows` in frozen
`k000` through `k027` order. It never appends to existing rows. Calling it
during normal collection and again during exception finalization cannot
duplicate a clone.

On an exception after the rig exists, finalization attempts this real partial
collection, persists the incomplete artifact immediately, and then attempts
behavior and diagnostic collection independently. Successfully returned
evidence may enrich the artifact; unavailable or raising collectors remain
absent. No enrichment failure can erase the already-persisted incomplete
artifact. Server cleanup happens only after persistence and does not rewrite a
completed experiment as failed.

## Emitted execution harness

Tests build a real arm notebook and execute selected emitted cells in a fresh
child Python interpreter per scenario. The generated bootstrap defines a
production no-op `_patch_closure_after_status_write(stage)` callback and calls
it only after the atomic replace. The child harness replaces that callback to
raise at exact stage boundaries; there is no environment-variable trigger and
normal emitted execution keeps the no-op.

The serve scenario executes the actual emitted `setup_commands.json` loop with
a precise fake for the external shell boundary. The benchmark scenarios
execute the actual emitted run-cell orchestration with a fake async rig. The
partial-failure rig exposes real-shaped `game_runs`, adds rows, and raises;
normal completion returns all 28 rows. Each parent test reads the resulting
JSON file from disk and classifies it with a separately persisted counterpart.
No assertion classifies the mutable child namespace.

Required scenarios are:

- zero-row setup failure at `prepare_bundle`;
- setup-command/vLLM failure at `serve_model`;
- benchmark exception after a strict subset of game runs exists;
- normal 28-row completion.

The harness also proves early artifacts omit unavailable behavior/diagnostics,
partial collection is duplicate-free after repeated finalization, failure
artifacts classify `INFRA_FAILURE`, and normal persisted pairs reach the
ordinary `GO`/`NO_GO` decision path.

## Dry-run and verdict evidence

Dry-run animation evidence follows the frozen arm pin. The base arm
(`TAAF_ANIMATION=0`) instantiates the real observer but performs no capture or
read-after-action query, producing literal zero counters. The candidate arm
may exercise a real capture and parsed `last_animation` read. Both persisted
dry-run artifacts are reloaded before classification.

Classifier output nests graph evidence without conflating mechanisms:

```json
{
  "metrics": {
    "graph": {
      "veto": {"issued": 0, "capped": 0},
      "grinder": {
        "engagements": 0,
        "age_triggers": 0,
        "actions": 0,
        "levels_unlocked": 0,
        "narrations": 0
      }
    }
  },
  "criteria": {"grinder_age_trigger": false}
}
```

The GO criterion remains the reviewed minimum of one candidate
`grinder_age_triggers`; veto counts and other grinder metrics are diagnostic,
not new gates. Tests use different literal values for every field so a swapped
or mislabeled field fails.

## Documentation and release flow

The README states that offline `GO` does not observe the live Kaggle gateway
and therefore cannot measure stale scorecard close behavior. It does not
authorize transfer. Attribution ablation and a separately approved live
transfer probe remain mandatory before interpreting the experiment for live
use.

Implementation follows strict RED/GREEN cycles. Because builder, classifier,
runtime, and dry-run inputs are pair-hashed, generated-code GREEN uses a real
temporary implementation commit and disposable pair. The permanent
implementation commit is followed by a distinct fresh canonical pair commit,
byte-stable regeneration, focused and combined local suites, derived and
pinned zero-drift verification, and an integration-report commit. No Kaggle,
push, merge, deployment, production database, or other shared-state action is
part of C2.
