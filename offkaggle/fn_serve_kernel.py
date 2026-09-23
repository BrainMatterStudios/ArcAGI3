#!/usr/bin/env python3
"""fn_serve_kernel.py — G4 step 2 (2026-09-23): serve the LoRA-merged Flash-Next under the flown harness.

keith's `serving_setup.py` (fast-start mode, the flown default) checks: SOURCE_IDENTITY.json's
serving_setup_sha256 == sha of the script itself, MODEL_MANIFEST.json's sha == MODEL_MANIFEST_SHA256,
file count / total_bytes, config + hf_quant_config hashes (unchanged), the pinned HF repo/revision fields
inside the manifest (kept), and then lets vLLM load the files. So a tuned checkpoint needs exactly:
  bundle   a copy of keith's smoke bundle with THREE constants patched (MODEL_MANIFEST_SHA256, MODEL_TOTAL_BYTES,
           MODEL_KAGGLE_PATH -> the assembled dir) and SOURCE_IDENTITY.json regenerated (script sha, manifest sha,
           model.manifest_sha256 / total_bytes, plus a `derived` block naming the adapter) -> our own private
           dataset `arc3-fn-serving-bundle`;
  notebook the flown notebook + ONE inserted cell (before the setup-commands cell) that assembles
           /kaggle/working/model_tuned: symlinks to every mounted model file except the rewritten shards and
           the manifest, which come from the merge kernel's output (kernel_sources);
  metadata dataset_sources = [our bundle, keith's runtime]; kernel_sources = [arc3-fn-merge]; keith's model;
           competition attached + internet off (RTX PRO 6000); keith's docker digest.
Usage:
  python3 offkaggle/fn_serve_kernel.py --attest <MERGE_ATTEST.json>   # or --manifest-sha ... --total-bytes ...
  # then: kaggle datasets create -p submission/_fn_serve/bundle   (first time; `version` afterwards)
  #       kaggle kernels push -p submission/_fn_serve/push --accelerator NvidiaRtxPro6000   (Ahmed's go)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OWNER = "ahmedmobasher86"
SLUG = "arc3-fn-serve"
BUNDLE_SLUG = "arc3-fn-serving-bundle"
SRC_NB = REPO / "submission/_keith_copy/push/arc3-keith-copy.ipynb"
OUT_ROOT = REPO / "submission/_fn_serve"
KEITH_BUNDLE_DEFAULT = Path("/private/tmp/claude-501/-Users-ahmed-Documents-ArcAGI3/4d7d4f42-bb27-4b02-a442-8a405f4279ce/scratchpad/keith_bundle")
KEITH_RUNTIME = "keithtyser/qwen38-flash-next-vllm-nvfp4-runtime-v1"
KEITH_MODEL = "keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1"
MODEL_MOUNT = "/kaggle/input/models/keithtyser/qwen3-8-flash-next-nvfp4/pytorch/radixark-modelopt-fp4/1"
TUNED_DIR = "/kaggle/working/model_tuned"
MERGE_KERNEL = f"{OWNER}/arc3-fn-merge"

ASSEMBLE_CELL = r'''
# Assemble the LoRA-merged checkpoint: every mounted model file by symlink, the rewritten bf16 shards and the
# regenerated MODEL_MANIFEST.json from the merge kernel's output. serving_setup.py (our bundle) points at it.
import glob, json, os
from pathlib import Path
_MODEL_MOUNT = Path("__MODEL_MOUNT__"); _TUNED = Path("__TUNED_DIR__")
_ov = [Path(c) for pat in ("/kaggle/input/*/overlay", "/kaggle/input/*/*/overlay", "/kaggle/input/*/*/*/overlay", "/kaggle/usr/lib/*/*/overlay") for c in sorted(glob.glob(pat))]
if not _ov:
    raise RuntimeError("overlay (merge kernel output) not mounted: " + repr(sorted(glob.glob("/kaggle/input/*")) + sorted(glob.glob("/kaggle/input/*/*"))))
_OVERLAY = _ov[0]
_attest = json.loads((_OVERLAY / "MERGE_ATTEST.json").read_text())
if _attest["manifest_sha256"] != "__MANIFEST_SHA__":
    raise RuntimeError(f"overlay manifest {_attest['manifest_sha256']} != pinned __MANIFEST_SHA__")
_overlay_files = {p.name for p in _OVERLAY.iterdir() if p.name.endswith(".safetensors")} | {"MODEL_MANIFEST.json"}
if _TUNED.exists():
    import shutil; shutil.rmtree(_TUNED)
_TUNED.mkdir(parents=True)
_n_link = 0
for _p in sorted(_MODEL_MOUNT.iterdir()):
    if _p.name in _overlay_files:
        continue
    os.symlink(_p, _TUNED / _p.name); _n_link += 1
for _name in sorted(_overlay_files):
    os.symlink(_OVERLAY / _name, _TUNED / _name)
_man = json.loads((_TUNED / "MODEL_MANIFEST.json").read_text())
_missing = [r["path"] for r in _man["files"] if not (_TUNED / r["path"]).is_file() or (_TUNED / r["path"]).stat().st_size != int(r["size"])]
if _missing:
    raise RuntimeError(f"assembled checkpoint incomplete: {_missing[:5]} (+{max(0, len(_missing) - 5)})")
print(f"TUNED_MODEL {_TUNED}: {_n_link} mounted files linked + {len(_overlay_files)} overlay files; manifest files {len(_man['files'])} total_bytes {_man['total_bytes']}; derived {json.dumps(_man.get('derived', {}).get('adapter_config', {}).get('r'))}r step {_attest.get('adapter_state', {}).get('step')}", flush=True)
'''


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _patch_constant(src: str, name: str, new_literal: str) -> str:
    pat = re.compile(rf"^{name} = .*?$(?:\n(?!\S).*?\))?", re.M | re.S) if name == "MODEL_KAGGLE_PATH" else re.compile(rf"^{name} = .*$", re.M)
    if name == "MODEL_KAGGLE_PATH":
        pat = re.compile(r'^MODEL_KAGGLE_PATH = Path\(\n.*?\n.*?\n\)', re.M)
    m = pat.search(src)
    if not m:
        raise RuntimeError(f"constant {name} not found")
    return src[: m.start()] + f"{name} = {new_literal}" + src[m.end():]


def stage_bundle(keith_bundle: Path, out: Path, *, manifest_sha: str, total_bytes: int, derived: dict) -> dict:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(keith_bundle, out, ignore=shutil.ignore_patterns("__pycache__"))
    setup = out / "serving_setup.py"
    src = setup.read_text()
    before = {"MODEL_MANIFEST_SHA256": re.search(r'^MODEL_MANIFEST_SHA256 = "(\w+)"', src, re.M).group(1),
              "MODEL_TOTAL_BYTES": int(re.search(r"^MODEL_TOTAL_BYTES = ([\d_]+)", src, re.M).group(1).replace("_", ""))}
    src = _patch_constant(src, "MODEL_MANIFEST_SHA256", f'"{manifest_sha}"')
    src = _patch_constant(src, "MODEL_TOTAL_BYTES", f"{total_bytes}")
    src = _patch_constant(src, "MODEL_KAGGLE_PATH", f'Path("{TUNED_DIR}")  # LoRA-merged checkpoint assembled by the notebook (fn_serve_kernel.py)')
    setup.write_text(src)
    ident_path = out / "SOURCE_IDENTITY.json"
    ident = json.loads(ident_path.read_text())
    ident["serving_setup_sha256"] = sha256_file(setup)
    ident["model_manifest_sha256"] = manifest_sha
    ident["model"]["manifest_sha256"] = manifest_sha
    ident["model"]["total_bytes"] = total_bytes
    ident["derived"] = {"kind": "lora-merged Flash-Next (our fine-tune) served by keith's recipe", "base_bundle": "keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1",
                        "base_model_manifest_sha256": before["MODEL_MANIFEST_SHA256"], "assembled_dir": TUNED_DIR, "staged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **derived}
    ident_path.write_text(json.dumps(ident, indent=2) + "\n")
    (out / "dataset-metadata.json").write_text(json.dumps({"title": BUNDLE_SLUG, "id": f"{OWNER}/{BUNDLE_SLUG}", "licenses": [{"name": "CC0-1.0"}]}, indent=1) + "\n")
    changed = {"serving_setup.py": {"before_sha256": sha256_file(keith_bundle / "serving_setup.py"), "after_sha256": ident["serving_setup_sha256"], "constants_before": before,
                                    "constants_after": {"MODEL_MANIFEST_SHA256": manifest_sha, "MODEL_TOTAL_BYTES": total_bytes, "MODEL_KAGGLE_PATH": TUNED_DIR}},
               "SOURCE_IDENTITY.json": {"before_sha256": sha256_file(keith_bundle / "SOURCE_IDENTITY.json"), "after_sha256": sha256_file(ident_path)}}
    (out / "BUNDLE_ATTEST.json").write_text(json.dumps(changed, indent=2) + "\n")
    return changed


def stage_kernel(out: Path, *, manifest_sha: str, bundle_ref: str) -> dict:
    nb = json.loads(SRC_NB.read_text())
    cells = nb["cells"]
    setup_idx = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "setup_commands.json" in "".join(c["source"]))
    cell = {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
            "source": ASSEMBLE_CELL.replace("__MODEL_MOUNT__", MODEL_MOUNT).replace("__TUNED_DIR__", TUNED_DIR).replace("__MANIFEST_SHA__", manifest_sha).splitlines(keepends=True)}
    cells.insert(setup_idx, cell)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{SLUG}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    meta = json.loads((SRC_NB.parent / "kernel-metadata.json").read_text())
    meta.update({"id": f"{OWNER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "is_private": True, "enable_internet": False,
                 "dataset_sources": [bundle_ref, KEITH_RUNTIME], "kernel_sources": [MERGE_KERNEL], "competition_sources": ["arc-prize-2026-arc-agi-3"],
                 "model_sources": [KEITH_MODEL], "machine_shape": "NvidiaRtxPro6000"})
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    return {"inserted_before_code_cell": setup_idx, "inserted_cell_sha256": hashlib.sha256("".join(cell["source"]).encode()).hexdigest(), "metadata": meta}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attest", type=Path, default=None, help="MERGE_ATTEST.json from the merge kernel output")
    ap.add_argument("--manifest-sha", default=None)
    ap.add_argument("--total-bytes", type=int, default=None)
    ap.add_argument("--keith-bundle", type=Path, default=KEITH_BUNDLE_DEFAULT)
    a = ap.parse_args(argv)
    derived = {}
    if a.attest:
        att = json.loads(a.attest.read_text())
        a.manifest_sha, a.total_bytes = att["manifest_sha256"], int(att["total_bytes"])
        derived = {"adapter_ref": att.get("adapter_ref"), "adapter_sha256": att.get("adapter_sha256"), "adapter_state": att.get("adapter_state"), "rewritten_shards": sorted(att.get("rewritten", {}))}
    if not (a.manifest_sha and a.total_bytes):
        ap.error("--attest or both --manifest-sha and --total-bytes")
    b = stage_bundle(a.keith_bundle, OUT_ROOT / "bundle", manifest_sha=a.manifest_sha, total_bytes=a.total_bytes, derived=derived)
    k = stage_kernel(OUT_ROOT / "push", manifest_sha=a.manifest_sha, bundle_ref=f"{OWNER}/{BUNDLE_SLUG}")
    print(json.dumps({"bundle": b, "kernel": k}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
