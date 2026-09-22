#!/usr/bin/env python3
"""attn_roundtrip.py — M2 serving gate for the model axis (2026-09-22): can we REWRITE the bf16 attention
tensors of the served NVFP4 checkpoint and serve the result unchanged?

Facts (RadixArk/Qwen3.8-Flash-Next-NVFP4 @ 7b71922, index fetched 2026-09-22): 296,475 tensors in 206
shards; the quantization ignore-list keeps `*.self_attn.*`, `*.linear_attn.*`, `*.mlp.gate*`, embeddings
and MTP in bf16; the 441 attention tensors (12 full-attention + 36 linear-attention layers + MTP) sit in
exactly 4 shards. A merged attention-only LoRA therefore changes 4 shard files and nothing else — no
re-quantisation — IF vLLM accepts the rewritten shards. That is what this gate proves, before any training.

Two modes, pure PyTorch/safetensors, no model code:
  identity  : read the 4 shards, write them back byte-for-byte equivalent (tensors re-serialised)
  perturb   : add N(0, eps*|w|) to every 2-D bf16 attention weight (default eps=5e-3: bf16 has ~3
              significant digits, so anything below ~4e-3 relative rounds away — a 1e-6 "perturbation"
              would be the identity) so the pipeline a real merge would use is exercised end to end
Produces a NEW model directory next to the snapshot: hard links for the 202 untouched shards + config,
tokenizer, chat template and index; the 4 rewritten shards copied. Emits ROUNDTRIP.json with per-tensor
max |delta|, tensor counts and sha256 of the new shards. Serving it is `modal_flashnext_serve.py` with
FLASHNEXT_MODEL_DIR pointed at the new dir (see modal function `roundtrip` below); pass = boots, identity
= byte-identical greedy output on 3 probes vs the base, perturb = coherent tool-calling output.

Local test: `python3 offkaggle/attn_roundtrip.py --selftest` builds a tiny fake snapshot and round-trips it.
Modal:      `modal run offkaggle/attn_roundtrip.py::roundtrip --mode perturb` (CPU, ~minutes, reads the
            arc3-hf-cache volume), then serve with FLASHNEXT_MODEL_DIR=<printed dir>.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ATTN_MARKERS = (".self_attn.", ".linear_attn.")


def attention_shards(index: dict) -> tuple[dict[str, list[str]], int]:
    wm = index["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for name, shard in wm.items():
        if any(m in name for m in ATTN_MARKERS):
            by_shard.setdefault(shard, []).append(name)
    return by_shard, sum(len(v) for v in by_shard.values())


def rewrite_snapshot(src: Path, dst: Path, *, mode: str = "identity", eps: float = 5e-3, seed: int = 0) -> dict:
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    index = json.loads((src / "model.safetensors.index.json").read_text())
    by_shard, n_attn = attention_shards(index)
    dst.mkdir(parents=True, exist_ok=True)
    report = {"mode": mode, "eps": eps, "attention_tensors": n_attn, "rewritten_shards": sorted(by_shard),
              "linked_files": 0, "max_abs_delta": {}, "sha256": {}, "started": time.strftime("%FT%TZ", time.gmtime())}
    gen = torch.Generator().manual_seed(seed)
    for entry in sorted(src.iterdir()):
        if entry.is_dir():
            continue
        target = dst / entry.name
        if target.exists() or target.is_symlink():
            target.unlink()
        if entry.name in by_shard:
            tensors = load_file(str(entry))
            for name in by_shard[entry.name]:
                w = tensors[name]
                if mode == "perturb" and w.ndim == 2 and w.dtype in (torch.bfloat16, torch.float16, torch.float32):
                    noise = torch.randn(w.shape, generator=gen, dtype=torch.float32) * (eps * w.float().abs())
                    new = (w.float() + noise).to(w.dtype)
                    report["max_abs_delta"][name] = float((new.float() - w.float()).abs().max())
                    tensors[name] = new.contiguous()
                else:
                    report["max_abs_delta"][name] = 0.0
            save_file(tensors, str(target), metadata={"format": "pt"})
            report["sha256"][entry.name] = hashlib.sha256(target.read_bytes()).hexdigest()
        else:
            try:
                os.link(entry, target)
            except OSError:
                shutil.copy2(entry, target)
            report["linked_files"] += 1
    report["finished"] = time.strftime("%FT%TZ", time.gmtime())
    (dst / "ROUNDTRIP.json").write_text(json.dumps(report, indent=1))
    return report


def selftest() -> int:
    import tempfile  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "snap", Path(tmp) / "rt"
        src.mkdir()
        t_attn = {"model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(8, 4).bfloat16(),
                  "model.language_model.layers.1.linear_attn.in_proj_qkv.weight": torch.randn(6, 4).bfloat16(),
                  "model.language_model.layers.0.self_attn.q_norm.weight": torch.ones(4).bfloat16()}
        t_exp = {"model.language_model.layers.0.mlp.experts.0.w1.weight": torch.randint(0, 255, (8, 2), dtype=torch.uint8)}
        save_file(t_attn, str(src / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
        save_file(t_exp, str(src / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
        (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {
            **{k: "model-00001-of-00002.safetensors" for k in t_attn}, **{k: "model-00002-of-00002.safetensors" for k in t_exp}}}))
        (src / "config.json").write_text("{}")
        r = rewrite_snapshot(src, dst, mode="identity")
        assert r["attention_tensors"] == 3 and r["rewritten_shards"] == ["model-00001-of-00002.safetensors"] and r["linked_files"] == 3, r
        back = load_file(str(dst / "model-00001-of-00002.safetensors"))
        assert all(torch.equal(back[k], t_attn[k]) for k in t_attn), "identity round-trip changed a tensor"
        assert (dst / "model-00002-of-00002.safetensors").stat().st_ino == (src / "model-00002-of-00002.safetensors").stat().st_ino
        r2 = rewrite_snapshot(src, Path(tmp) / "rt2", mode="perturb", eps=2e-2)
        back2 = load_file(str(Path(tmp) / "rt2" / "model-00001-of-00002.safetensors"))
        d = (back2["model.language_model.layers.0.self_attn.q_proj.weight"].float() - t_attn["model.language_model.layers.0.self_attn.q_proj.weight"].float()).abs().max()
        assert 0 < float(d) < 0.5 and torch.equal(back2["model.language_model.layers.0.self_attn.q_norm.weight"], t_attn["model.language_model.layers.0.self_attn.q_norm.weight"]), float(d)
        print("attn_roundtrip selftest OK", json.dumps({k: r2[k] for k in ("attention_tensors", "rewritten_shards", "linked_files")}))
    return 0


# ----------------------------------------------------------------------------- modal
try:
    import modal  # noqa: F401
    _HAS_MODAL = True
except Exception:  # noqa: BLE001
    _HAS_MODAL = False

if _HAS_MODAL:
    import modal

    app = modal.App("arc3-attn-roundtrip")
    vol = modal.Volume.from_name("arc3-hf-cache", create_if_missing=False)
    img = modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.8.0", "safetensors==0.5.3", "huggingface_hub")

    @app.function(image=img, volumes={"/cache": vol}, cpu=8.0, memory=65536, timeout=3 * 3600)
    def roundtrip(mode: str = "perturb", eps: float = 5e-3) -> dict:
        from huggingface_hub import snapshot_download  # noqa: PLC0415
        os.environ["HF_HOME"] = "/cache/flashnext/cache"
        src = Path(snapshot_download(repo_id="RadixArk/Qwen3.8-Flash-Next-NVFP4",
                                     revision="7b719225242aacd3dbd3f9407468c2ee9a9d2594", local_files_only=True))
        dst = Path(f"/cache/flashnext/roundtrip-{mode}")
        r = rewrite_snapshot(src, dst, mode=mode, eps=eps)
        vol.commit()
        r["model_dir"] = str(dst)
        print(json.dumps({k: v for k, v in r.items() if k != "max_abs_delta"}, indent=1))
        return r


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--src", type=Path)
    p.add_argument("--dst", type=Path)
    p.add_argument("--mode", choices=("identity", "perturb"), default="identity")
    p.add_argument("--eps", type=float, default=5e-3)
    a = p.parse_args()
    if a.selftest:
        return selftest()
    if not (a.src and a.dst):
        p.error("--src and --dst (or --selftest)")
    r = rewrite_snapshot(a.src, a.dst, mode=a.mode, eps=a.eps)
    print(json.dumps({k: v for k, v in r.items() if k != "max_abs_delta"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
