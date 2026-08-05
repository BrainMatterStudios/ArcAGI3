# Pre-reset Frozen-Kernel Slots Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Spend the Thursday and Friday submission slots on frozen, already-published configurations while preserving identity, safety and honest interpretation.

**Architecture:** The sanctioned gated submitter binds an immutable remote kernel version to an exact local notebook and pre-registered message. Thursday's completed score selects one of two frozen Friday branches; Saturday returns control to the GPU-gated campaign.

**Tech Stack:** Kaggle CLI/API, Python 3, `scripts/submit_gated.py`, JSON/Markdown ledgers

## Global Constraints

- Do not call `kaggle kernels push` before the Saturday GPU reset.
- One public score is only actionable outside the frozen 0.69--1.27 historical band.
- Use the current remote versions only: retune v1 and variance v1.
- Use `scripts/submit_gated.py` for every live submission.
- Competition submissions are approved for this Thursday/Friday conditional schedule; any different arm or threshold requires a new approval.
- Preserve all unrelated and untracked worktree files.

---

### Task 1: Freeze and attest both candidate identities

**Files:**
- Modify: `docs/superpowers/specs/2026-08-05-pre-reset-slot-amendment.md`
- Test: `submission/_duck_retune/duck-retune.ipynb`
- Test: `submission/_duck_variance/duck-variance.ipynb`

**Interfaces:**
- Consumes: Kaggle current kernel metadata and freshly pulled notebooks
- Produces: exact version/hash pairs consumed by Tasks 2 and 3

- [x] **Step 1: Query remote version, accelerator and run status**

Run the authenticated Kaggle metadata query and `kaggle kernels status` for both
slugs. Expected: retune v1 and variance v1; both private, GPU-enabled,
`NvidiaRtxPro6000`, `COMPLETE`.

- [x] **Step 2: Pull and hash current notebook code cells**

Use a fresh `mktemp -d` destination, `kaggle kernels pull`, and hash newline-joined
code-cell sources with SHA-256. Expected exact hashes:

```text
retune   86f56b37d4978a5e42bb220c525b912c6340be2c1658114a855018f7fc0e3096
variance 71c25dc27bd9d619d6ec7a765402a4c5b77d64eff69ea6a0d121440b20510c1b
```

- [x] **Step 3: Dry-run the sanctioned submitter**

Run `scripts/submit_gated.py --dry-run` once per arm with the exact messages from
Tasks 2 and 3. Expected: builder honesty OK, kernel COMPLETE, all pre-submit gates
passed, and `NOT submitting`.

- [x] **Step 4: Commit the approved amendment and runbook**

```bash
git add docs/superpowers/specs/2026-08-05-pre-reset-slot-amendment.md \
  docs/superpowers/plans/2026-08-05-pre-reset-frozen-kernel-slots.md
git commit -q -m "docs(submissions): plan frozen pre-reset probes" \
  -m "- Freeze retune and variance kernel identities" \
  -m "- Register Thursday/Friday conditional thresholds" \
  -m "Co-Authored-By: Codex <noreply@openai.com>"
```

### Task 2: Submit and classify Thursday retune v1

**Files:**
- Modify after completion: `docs/SUBMISSION-LEDGER.md`
- Modify after completion: `docs/submission-ledger.json`
- Test: `submission/_duck_retune/duck-retune.ipynb`

**Interfaces:**
- Consumes: retune v1 and hash from Task 1
- Produces: `RETUNE_RESULT` in `{HIGH_OUTLIER, LOW_OUTLIER, IN_BAND, INFRA_FAILURE}` for Task 3

- [ ] **Step 1: Re-attest remote identity immediately before submission**

Pull the current v1 notebook and require its code-cell SHA-256 to equal
`86f56b37d4978a5e42bb220c525b912c6340be2c1658114a855018f7fc0e3096`.
Abort if the current version is not 1, status is not COMPLETE, or the hash differs.

- [ ] **Step 2: Submit through the gated path**

```bash
python3 scripts/submit_gated.py \
  --kernel ahmedmobasher86/arc-agi-3-duck-retune \
  --version 1 \
  --notebook submission/_duck_retune/duck-retune.ipynb \
  --message "Frozen retune-only exploratory arm [retune-v1-86f56b37]: plain base duck plus vLLM KV reservation 65536->40960 and adaptive raise-only per-game runtime. Model, prompt, sampling, concurrency and game list unchanged. PURPOSE: screen the throughput hypothesis against base-v2 n=8 mean 0.929 sd 0.195. Only a score outside 0.69-1.27 is individually actionable; an in-band draw is inconclusive."
```

Expected: ten-minute COMPLETE settle, a new submission ref, and no alarm during the
90-minute watch. Do not push a kernel.

- [ ] **Step 3: Verify and classify the completed run**

Fetch the authoritative submission row. Require status COMPLETE and `totalBytes >
3500`. Classify `<0.69` as `LOW_OUTLIER`, `>1.27` as `HIGH_OUTLIER`, inclusive
`0.69..1.27` as `IN_BAND`; all other outcomes are `INFRA_FAILURE`.

- [ ] **Step 4: Record the authoritative result**

Add the submission ref, UTC date, score, total bytes, kernel v1, bound
`scriptVersionId`, full code hash and classification to both ledger files. Validate
JSON with:

```bash
jq empty docs/submission-ledger.json
```

- [ ] **Step 5: Commit the retune result**

```bash
git add docs/SUBMISSION-LEDGER.md docs/submission-ledger.json
git commit -q -m "docs(submissions): record retune probe" \
  -m "- Bind the completed score to frozen retune v1" \
  -m "- Apply the pre-registered variance-band classification" \
  -m "Co-Authored-By: Codex <noreply@openai.com>"
```

### Task 3: Execute the registered Friday branch

**Files:**
- Modify after completion: `docs/SUBMISSION-LEDGER.md`
- Modify after completion: `docs/submission-ledger.json`
- Test conditionally: `submission/_duck_retune/duck-retune.ipynb`
- Test conditionally: `submission/_duck_variance/duck-variance.ipynb`

**Interfaces:**
- Consumes: `RETUNE_RESULT` from Task 2
- Produces: the final pre-reset live result and handoff to Saturday's private patch pair

- [ ] **Step 1: Select the arm without changing thresholds**

If `RETUNE_RESULT` is `HIGH_OUTLIER` or `LOW_OUTLIER`, select retune v1 again. If it
is `IN_BAND`, select variance v1. If it is `INFRA_FAILURE`, investigate the failure;
do not substitute a different scientific arm under the same interpretation.

- [ ] **Step 2: Re-attest the selected remote identity**

For retune require v1/hash `86f56b37...e3096`; for variance require v1/hash
`71c25dc2...10c1b`. Require status COMPLETE before continuing.

- [ ] **Step 3: Submit the selected arm through the gated path**

For a retune repeat, reuse Task 2's exact command with the marker changed from
`[retune-v1-86f56b37]` to `[retune-v1-repeat2-86f56b37]`. For the in-band variance
branch, run:

```bash
python3 scripts/submit_gated.py \
  --kernel ahmedmobasher86/arc-agi-3-duck-variance \
  --version 1 \
  --notebook submission/_duck_variance/duck-variance.ipynb \
  --message "Frozen sampling-variance exploratory arm [variance-v1-71c25dc2]: plain base duck with only analyzer sampling changed from temp/top_k/top_p 0.6/20/0.95 to 0.9/50/0.98; unseeded. Model, prompt, serving, concurrency, budgets and game list unchanged. PURPOSE: large-effect and rank-upside screen, not a one-draw estimate of mean or variance. Only a score outside 0.69-1.27 is individually actionable."
```

- [ ] **Step 4: Verify, record and commit the Friday result**

Require a genuine COMPLETE row with `totalBytes > 3500`; update both ledgers with the
same identity fields as Task 2; validate with `jq empty`; commit using Conventional
Commit format and the Codex co-author footer.

- [ ] **Step 5: End the amendment on Saturday**

Record that GPU-gated work resumes with the already-reviewed private patch pair in
candidate->base order. Do not infer a GO from either public frozen-arm score and do
not push a replacement competition kernel until the private gate produces a valid
result.
