#!/usr/bin/env python3
"""Stage bundle v3 of ahmedmobasher86/arcagi3-bundle-35b. NEVER uploads.

v2 facts (verified 2026-08-08 against the live Kaggle dataset):
- 73 files: the pristine scored-dataset TAAF tree (README.dataset.md,
  benchmark_initial.pkl, deploy_target.pkl, git_status.txt, preamble.txt,
  setup_commands.json, taaf-kaggle-bundle.json, teardown_commands.json, src/).
- v2's src/ is the ORIGINAL scored dataset: it has no geodesic_postpass files
  and its solver.py lacks the local Jul-27 geodesic additions, so
  scratchpad/taaf_scored_ref is NOT a byte-faithful base. v3 must be assembled
  from a fresh download of v2 itself.
- v2's setup_commands.json is the 35B serve config (cmechevalier
  Qwen3.6-35B-A3B-FP8, TP=1, max-len 65536) WITHOUT --max-num-seqs.

v3 = v2 with setup_commands.json replaced by the amended copy whose only delta
is the vLLM launch flags `'--max-num-seqs', '512'` (Qwen3.6-35B-A3B on
Blackwell fails KV-cache block allocation at the vLLM default of 1024).

Usage:
    # 1. Download v2 (read-only):
    kaggle datasets download ahmedmobasher86/arcagi3-bundle-35b -p <v2dir> --unzip
    # 2. Stage v3:
    .venv/bin/python scripts/build_bundle_35b_v3.py --v2-dir <v2dir> --output <outdir>
    # 3. Upload happens ONLY via the printed command, ONLY after Ahmed's go.
"""

from __future__ import annotations

import argparse
import ast
import filecmp
import json
import shutil
import sys
from pathlib import Path

DATASET_ID = "ahmedmobasher86/arcagi3-bundle-35b"
DATASET_TITLE = "ArcAGI3 TAAF bundle (35B Qwen3.6)"
EXPECTED_FILE_COUNT = 73
DEFAULT_SETUP_COMMANDS = Path(__file__).resolve().parent / "bundle_35b_v3" / "setup_commands.json"
REQUIRED_MARKERS = (
    "face-of-agi-qwen36-35b-fp8-weights",
    "cmechevalier/Qwen3.6-35B-A3B-FP8",
    "'--max-num-seqs',",
    "'512',",
)


def _files(root: Path) -> list[Path]:
    return sorted(
        path.relative_to(root)
        for path in root.rglob("*")
        if path.is_file() and path.name != "dataset-metadata.json"
    )


def _setup_script(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], str):
        raise SystemExit(f"{path}: setup_commands.json must be a single-command JSON list")
    command = payload[0]
    marker = "<<'PYSETUP'\n"
    start = command.index(marker) + len(marker)
    end = command.rindex("\nPYSETUP")
    return command[start:end]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-dir", required=True, type=Path, help="extracted v2 download")
    parser.add_argument("--output", required=True, type=Path, help="staging dir for v3")
    parser.add_argument(
        "--setup-commands",
        type=Path,
        default=DEFAULT_SETUP_COMMANDS,
        help="amended 35B setup_commands.json (default: the committed copy)",
    )
    args = parser.parse_args()

    v2_dir = args.v2_dir.resolve()
    output = args.output.resolve()
    amended = args.setup_commands.resolve()

    v2_files = _files(v2_dir)
    if len(v2_files) != EXPECTED_FILE_COUNT:
        raise SystemExit(f"v2 dir has {len(v2_files)} files, expected {EXPECTED_FILE_COUNT}")
    if Path("setup_commands.json") not in v2_files:
        raise SystemExit("v2 dir has no setup_commands.json")

    # The amended script must be the v2 script plus exactly the two flag lines.
    v2_script = _setup_script(v2_dir / "setup_commands.json")
    new_script = _setup_script(amended)
    ast.parse(new_script)
    for m in REQUIRED_MARKERS:
        if m not in new_script:
            raise SystemExit(f"amended setup_commands is missing required marker: {m!r}")
    added = [line for line in new_script.splitlines() if line not in v2_script.splitlines()]
    removed = [line for line in v2_script.splitlines() if line not in new_script.splitlines()]
    if removed or [line.strip() for line in added] != ["'--max-num-seqs',", "'512',"]:
        raise SystemExit(
            f"amended script delta is not exactly the --max-num-seqs 512 lines "
            f"(added={added!r}, removed={removed!r})"
        )

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    for relative in v2_files:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(v2_dir / relative, target)
    shutil.copy2(amended, output / "setup_commands.json")
    (output / "dataset-metadata.json").write_text(
        json.dumps({"id": DATASET_ID, "title": DATASET_TITLE, "licenses": [{"name": "other"}]}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    # File-for-file parity proof: identical listing; identical bytes except
    # setup_commands.json, which must match the amended source exactly.
    staged = _files(output)
    if staged != v2_files:
        raise SystemExit("staged file listing does not match v2")
    changed = []
    for relative in staged:
        if not filecmp.cmp(output / relative, v2_dir / relative, shallow=False):
            changed.append(str(relative))
    if changed != ["setup_commands.json"]:
        raise SystemExit(f"staged bytes differ from v2 beyond setup_commands.json: {changed}")
    if (output / "setup_commands.json").read_bytes() != amended.read_bytes():
        raise SystemExit("staged setup_commands.json does not match the amended source")

    print(f"staged bundle v3 at {output}: {len(staged)} files, parity with v2 verified")
    print("upload (ONLY after explicit approval):")
    print(f'  kaggle datasets version -p {output} -m "v3: --max-num-seqs 512" --dir-mode zip')
    return 0


if __name__ == "__main__":
    sys.exit(main())
