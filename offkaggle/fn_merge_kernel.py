#!/usr/bin/env python3
"""fn_merge_kernel.py — G4 step 1 (2026-09-23): stage the CPU kernel that merges a training leg's LoRA adapter
into the served snapshot's 4 bf16 shards and regenerates MODEL_MANIFEST.json.

Inputs (mounted): keith's model (read-only, 135 GB) + the training kernel's output (kernel_sources) holding
adapter/adapter_model.safetensors + adapter_config.json + state.json. Output (/kaggle/working/overlay):
model-bf16-000{01,10,11,12}.safetensors (~16 GB), MODEL_MANIFEST.json, MERGE_ATTEST.json — consumed by the
serving kernel through kernel_sources (no 16 GB round trip through the laptop).
CPU, no GPU quota. Internet OFF (no competition needed; the model mounts without it).
Push:  python3 -m kaggle kernels push -p submission/_fn_merge/push
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "submission/_fn_merge/push"
OWNER = "ahmedmobasher86"
SLUG = "arc3-fn-merge"
MODEL_SOURCE = "keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1"
MODEL_DIR = "/kaggle/input/models/keithtyser/qwen3-8-flash-next-nvfp4/pytorch/radixark-modelopt-fp4/1"
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:57e612b484cf3df5026ee4dcc3cb176974b22b2bc0937fb1e16132a8be4cb13c"

CELL = r'''
import base64, io, tarfile, json, glob, sys, time, os, shutil
from pathlib import Path
WORKING_DIR = Path("/kaggle/working"); SRC_DIR = WORKING_DIR / "fnsrc"; SRC_DIR.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("__SRC_TAR_B64__")), mode="r:gz") as tf:
    tf.extractall(SRC_DIR)
sys.path.insert(0, str(SRC_DIR))
from flashnext_train.merge import merge_into_snapshot, sha256_file
MODEL_DIR = Path("__MODEL_DIR__"); assert (MODEL_DIR / "MODEL_MANIFEST.json").is_file(), MODEL_DIR
ADAPTER_REF = "__ADAPTER_REF__"
cands = [c for pat in ("/kaggle/input/*/adapter", "/kaggle/input/*/*/adapter", "/kaggle/input/*/*/*/adapter", "/kaggle/usr/lib/*/*/adapter") for c in sorted(glob.glob(pat))]
cands = [c for c in cands if ADAPTER_REF.split("/")[-1] in c] or cands
if not cands:
    raise RuntimeError("adapter dir not mounted: " + repr(sorted(glob.glob("/kaggle/input/*")) + sorted(glob.glob("/kaggle/input/*/*"))))
ADAPTER = Path(cands[0]); print("ADAPTER", ADAPTER, sorted(os.listdir(ADAPTER)), flush=True)
state = json.loads((ADAPTER.parent / "state.json").read_text()) if (ADAPTER.parent / "state.json").is_file() else {}
print("ADAPTER state step", state.get("step"), "consumed", state.get("consumed"), "legs", len(state.get("legs", [])), "last held_nll", [x for x in state.get("log", []) if "held_nll" in x][-1:] , flush=True)
OUT_DIR = WORKING_DIR / "overlay"
t0 = time.time()
attest = merge_into_snapshot(MODEL_DIR, ADAPTER, OUT_DIR, log=lambda s: print(s, flush=True))
attest["adapter_ref"] = ADAPTER_REF; attest["adapter_state"] = {k: state.get(k) for k in ("step", "consumed", "elapsed_s")}
attest["adapter_held_nll"] = [x for x in state.get("log", []) if "held_nll" in x]
(OUT_DIR / "MERGE_ATTEST.json").write_text(json.dumps(attest, indent=2) + "\n")
shutil.copy(ADAPTER / "adapter_config.json", OUT_DIR / "adapter_config.json")
print(f"MERGE DONE in {time.time()-t0:.0f}s manifest_sha256={attest['manifest_sha256']} total_bytes={attest['total_bytes']} files={attest['file_count']}", flush=True)
print("MERGE OUT", sorted((p.name, p.stat().st_size) for p in OUT_DIR.iterdir()), flush=True)
'''


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-kernel", default=f"{OWNER}/arc3-fn-train", help="kernel whose output holds adapter/ + state.json")
    ap.add_argument("--adapter-dataset", default=None, help="alternatively a dataset owner/slug holding adapter/ + state.json")
    a = ap.parse_args(argv)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(REPO / "src/flashnext_train", arcname="flashnext_train", filter=lambda ti: None if "__pycache__" in ti.name or "/test_" in ti.name else ti)
    src_b64 = base64.b64encode(buf.getvalue()).decode()
    ref = a.adapter_dataset or a.adapter_kernel
    cell = CELL.replace("__SRC_TAR_B64__", src_b64).replace("__MODEL_DIR__", MODEL_DIR).replace("__ADAPTER_REF__", ref)
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": cell.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{SLUG}.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
    meta = {"id": f"{OWNER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [a.adapter_dataset] if a.adapter_dataset else [], "kernel_sources": [] if a.adapter_dataset else [a.adapter_kernel],
            "competition_sources": [], "model_sources": [MODEL_SOURCE], "docker_image": DOCKER}
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"staged": str(OUT), "adapter": ref, "metadata": meta}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
