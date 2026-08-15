# Qwen3.8 Local Screening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the highest-value ARC-AGI-3 experiments off Kaggle while spending Qwen3.8 GPU quota only on a preflighted, balanced four-arm screen.

**Architecture:** Extend the existing off-Kaggle wave runner with explicit, allowlisted analyzer overrides and focus-game geometry. Add a separate orchestration/report module that launches four isolated seven-clone processes against one Qwen3.8 Modal server, records a manifest before launch, enforces an aggregate concurrency cap of 28, and summarizes paired per-game score/depth without treating the subset as a certification wave.

**Tech Stack:** Python 3.12, pytest, existing ARC competition simulator, existing Modal vLLM Qwen3.8 endpoint.

**Spec:** `docs/RESEARCH-2026-08-15-field-sweep-and-qwen38.md` plus the user's 2026-08-16 instruction to use available GPU quota only where needed and efficiently.

## Global Constraints

- The armed Kaggle notebook and submission runner must not be modified.
- All implementation remains in the existing `codex/qwen38-promotion` worktree.
- GPU work starts only after host-only tests, manifest dry-run, model-ID preflight, and quota/app inspection pass.
- The subset is a screening experiment, never a Kaggle-score estimate or certification wave.
- Aggregate live concurrency must be at most 28 and Modal `max_containers` must remain 1.
- The four arms use the same games, time box, seed block, Qwen3.8 model, and Duck harness.
- Arms form a 2x2 factorial: fixed temperature 0.6/upscale 4; fixed temperature 1.0/upscale 4; fixed temperature 0.6/upscale 8; fixed temperature 1.0/upscale 8. The 16x arm was killed by the zero-GPU estimator audit because it charged roughly 2,100-2,983 tokens for one selected-game image versus 374-743 at 4x.
- Focus games are `ar25,cd82,sc25,vc33,ft09,dc22,tr87`.
- No Kaggle submission, dataset upload, push, deployment change, or publication is authorized by this plan.

---

### Task 1: Zero-GPU evidence and baseline gates

**Files:**
- Read: `scratchpad/ft09_ablation/ft09-base/taaf_harness_artifacts/transcripts/*.txt`
- Read: `submission/_adopt/taaf-src/src/ARC3-Inference/inference/agent/tool_agent.py`
- Read: `offkaggle/modal_vllm_serve_qwen38.py`

**Interfaces:**
- Consumes: banked transcripts and current source.
- Produces: recorded counts for hidden-reasoning/empty-content tool turns, exact shipped sampling, current visual upscale, and Modal safety settings.

- [ ] **Step 1: Count memory-risk turns from banked transcripts**

Run an AWK state machine over every `[MODEL RESPONSE META]` block and report total tool responses plus responses with `reasoning_chars>0` and `content_chars=0`.

- [ ] **Step 2: Verify exact shipped sampling from source**

Run a fresh Python subprocess against `scratchpad/taaf_scored_ref` and assert temperature `0.6`, top-p `0.95`, top-k `20`, seed `-1`, and absence of the later `_pass_sampling` helper. The off-Kaggle rig and Q38 promotion build use this scored-ref source, not the newer `submission/_adopt` copy.

- [ ] **Step 3: Verify GPU safety settings**

Inspect the Qwen3.8 Modal app and require `max_containers=1`, scale-to-zero, and a finite hard lifetime before any request is sent.

### Task 2: Allowlisted overrides and focus geometry

**Files:**
- Modify: `offkaggle/run_wave.py`
- Create: `offkaggle/test_qwen38_screen.py`

**Interfaces:**
- Produces: `parse_focus_games(raw: str) -> tuple[str, ...]`, `validated_env_overrides(values: dict[str, str]) -> dict[str, str]`, and `_install_env(..., env_overrides: dict[str, str] | None = None)`.
- CLI additions: `--games`, `--analyzer-temperature`, `--analyzer-seed`, and `--multimodal-upscale`.

- [ ] **Step 1: Write failing tests for focus-game parsing**

Tests require ordered comma parsing, duplicate rejection, empty rejection, and rejection of games outside `OFFICIAL_GAMES`.

- [ ] **Step 2: Run the focus tests and verify RED**

Run: `.venv/bin/pytest offkaggle/test_qwen38_screen.py -q`

Expected: import failure because `parse_focus_games` does not exist.

- [ ] **Step 3: Implement the minimal focus parser and geometry wiring**

Add `geometry["games"]` only when `--games` is supplied. Post-assertions must require exactly the focused sources for subset runs and retain the exact 25-game assertion for certification runs.

- [ ] **Step 4: Run focus tests and verify GREEN**

Run: `.venv/bin/pytest offkaggle/test_qwen38_screen.py -q`

- [ ] **Step 5: Write failing tests for analyzer overrides**

Tests require fixed temperature `0.6/1.0`, integer seed, and upscale `4/8/16`; reject non-finite temperature, non-positive upscale, and unknown keys.

- [ ] **Step 6: Run override tests and verify RED**

Run the targeted override tests and confirm failure because `validated_env_overrides` is absent.

- [ ] **Step 7: Implement allowlisted overrides after the scored `SETUP_ENV` is installed**

The override layer must execute after `os.environ.update(SETUP_ENV)` and before any harness import, so the experiment values cannot be silently overwritten.

- [ ] **Step 8: Run the complete off-Kaggle host suite**

Run: `.venv/bin/pytest offkaggle/test_qwen38_screen.py -q && .venv/bin/python offkaggle/test_offkaggle.py`

### Task 3: Quota-safe four-arm orchestrator and report

**Files:**
- Create: `offkaggle/qwen38_screen.py`
- Extend tests: `offkaggle/test_qwen38_screen.py`

**Interfaces:**
- Produces: `ArmSpec`, `build_screen_commands(...)`, `validate_screen_budget(...)`, `summarize_block(...)`, and CLI modes `--dry-run`, `--run-block`, and `--summarize`.
- Consumes: the extended `offkaggle/run_wave.py` CLI.

- [ ] **Step 1: Write failing tests for the four arm contracts**

Require four seven-clone commands, total concurrency 28, identical focus games and seed, unique output roots, Qwen3.8 served-model override, and these isolated deltas:

```text
control: temperature 0.6, upscale 4
temp1: temperature 1.0, upscale 4
vision8: temperature 0.6, upscale 8
temp1_vision8: temperature 1.0, upscale 8
```

- [ ] **Step 2: Run arm-contract tests and verify RED**

Run the targeted tests and confirm failure because the orchestrator does not exist.

- [ ] **Step 3: Implement command construction and budget validation**

Reject aggregate concurrency above 28, per-game time above 3600 seconds for the initial screen, missing token, non-Qwen3.8 model ID, duplicate output paths, and fewer/more than seven focus games.

- [ ] **Step 4: Run arm-contract tests and verify GREEN**

Run the targeted tests and confirm all arm-contract tests pass.

- [ ] **Step 5: Write failing tests for paired reporting**

Synthetic result files must produce per-arm score mean, completed levels, nonzero games, action totals, L1/L2 counts, and paired deltas versus control. Missing games or failed stages must make the block invalid.

- [ ] **Step 6: Implement the minimal reporter**

Write `screen_manifest.json` before launch and `screen_summary.json` only after all four arms finish successfully. Never label the subset result as a certification score.

- [ ] **Step 7: Run the entire new test module**

Run: `.venv/bin/pytest offkaggle/test_qwen38_screen.py -q`

### Task 4: Preflight, efficient GPU screen, and evidence handoff

**Files:**
- Create at runtime: `offkaggle/results/qwen38-screen-<timestamp>/...`
- Do not commit runtime results containing full trajectories.

**Interfaces:**
- Consumes: a deployed Qwen3.8 endpoint and `ARC3_VLLM_TOKEN`.
- Produces: three block manifests/results and an aggregate screen report.

- [ ] **Step 1: Run all host-only verification**

Run the new tests, existing off-Kaggle tests, and compile checks. Stop on any failure.

- [ ] **Step 2: Generate and inspect a dry-run manifest**

Require 4 arms, 7 clones each, concurrency 28 total, 3600 seconds/game, the exact focus games, and no command capable of submitting to Kaggle.

- [ ] **Step 3: Inspect Modal account/app state without waking a GPU**

Confirm authentication, the Qwen3.8 app name, and that no second container/app would be created. If available quota cannot be confirmed, do not launch.

- [ ] **Step 4: Run one authenticated tool-call smoke**

Wake the single Qwen3.8 server once, attest the exact served model ID, and require one valid Python tool call. Reuse the warm container immediately for block 1.

- [ ] **Step 5: Run block 1 and apply successive halving**

Launch all four arms concurrently. Kill an arm from later blocks if it has malformed tools, infrastructure errors, or a clear depth regression with no compensating score gain.

- [ ] **Step 6: Run only surviving arms in blocks 2 and 3**

Keep aggregate concurrency at or below 28; redistribute no quota merely to fill capacity if an arm has failed its gate.

- [ ] **Step 7: Aggregate and verify results**

Report paired per-game deltas, completed levels, L1/L2 counts, useful turns, tokens, and action inflation. Recommend a full-25 wave only if an arm is positive in at least two blocks with no L1/L2 regression and zero malformed tool calls.

- [ ] **Step 8: Stop the Modal app after the final result is copied**

Explicitly stop the app so scale-down is not the only cost guard.
