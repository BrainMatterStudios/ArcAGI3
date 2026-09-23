"""Merge a PEFT LoRA adapter into the served snapshot's bf16 shards and regenerate keith's MODEL_MANIFEST.json.

Only the `model-bf16-*` shards hold LoRA targets (attention + GDN projections); every other file (206 NVFP4
expert shards, 129 PLE shards, index, configs, tokenizer) is untouched and re-used by path from the mounted
snapshot. Output = the rewritten shards + MODEL_MANIFEST.json (rows of untouched files copied verbatim,
rewritten rows re-hashed, total_bytes recomputed, a `derived` block naming the adapter) + MERGE_ATTEST.json.

W' = W + (lora_alpha / r) * B @ A, computed in fp32 and stored in the shard's original dtype (bf16), which is
exactly what `PeftModel.merge_and_unload()` does (test_merge.py checks against it).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import torch

LORA_KEY = re.compile(r"^base_model\.model\.(.+)\.lora_(A|B)\.weight$")


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_adapter(adapter_dir: Path) -> tuple[dict[str, dict[str, torch.Tensor]], float, dict]:
    from safetensors.torch import load_file  # noqa: PLC0415
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
    if cfg.get("use_rslora"):
        scaling = float(cfg["lora_alpha"]) / (float(cfg["r"]) ** 0.5)
    raw = load_file(str(adapter_dir / "adapter_model.safetensors"))
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in raw.items():
        m = LORA_KEY.match(k)
        if not m:
            raise ValueError(f"unexpected adapter key {k}")
        pairs.setdefault(m.group(1) + ".weight", {})[m.group(2)] = v
    for name, ab in pairs.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"incomplete LoRA pair for {name}: {sorted(ab)}")
    return pairs, scaling, cfg


def merge_into_snapshot(model_dir: Path, adapter_dir: Path, out_dir: Path, *, log=print) -> dict:
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415
    model_dir, adapter_dir, out_dir = Path(model_dir), Path(adapter_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs, scaling, cfg = load_adapter(adapter_dir)
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    missing = [n for n in pairs if n not in index]
    if missing:
        raise ValueError(f"{len(missing)} LoRA targets not in the snapshot index, e.g. {missing[:3]}")
    shards = sorted({index[n] for n in pairs})
    manifest = json.loads((model_dir / "MODEL_MANIFEST.json").read_text())
    rows = {row["path"]: dict(row) for row in manifest["files"]}
    rewritten = {}
    t0 = time.time()
    for shard in shards:
        targets = [n for n in pairs if index[n] == shard]
        src = model_dir / shard
        with safe_open(str(src), framework="pt", device="cpu") as f:
            meta = f.metadata()
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        n_merged = 0; max_rel = 0.0
        for name in targets:
            w = tensors[name]
            A, B = pairs[name]["A"].float(), pairs[name]["B"].float()
            delta = scaling * (B @ A)
            if delta.shape != w.shape:
                raise ValueError(f"{name}: delta {tuple(delta.shape)} vs weight {tuple(w.shape)}")
            new = (w.float() + delta).to(w.dtype)
            max_rel = max(max_rel, float(delta.abs().max() / (w.float().abs().max() + 1e-12)))
            tensors[name] = new.contiguous(); n_merged += 1
        dst = out_dir / shard
        save_file(tensors, str(dst), metadata=meta)
        size, sha = dst.stat().st_size, sha256_file(dst)
        rewritten[shard] = {"merged_tensors": n_merged, "size": size, "sha256": sha, "size_before": rows[shard]["size"],
                            "sha256_before": rows[shard]["sha256"], "max_delta_over_weight": max_rel}
        rows[shard].update({"size": size, "sha256": sha})
        log(f"[merge] {shard}: {n_merged} tensors merged, {size} bytes, sha {sha[:12]} ({time.time() - t0:.0f}s)")
        del tensors
    manifest["files"] = [rows[r["path"]] for r in manifest["files"]]
    manifest["total_bytes"] = sum(int(r["size"]) for r in manifest["files"])
    manifest["derived"] = {"kind": "lora-merge", "adapter_config": cfg, "targets": len(pairs), "scaling": scaling,
                           "rewritten_shards": sorted(rewritten), "merged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out_dir / "MODEL_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    attest = {"manifest_sha256": sha256_file(out_dir / "MODEL_MANIFEST.json"), "total_bytes": manifest["total_bytes"],
              "file_count": len(manifest["files"]), "rewritten": rewritten, "lora_targets": len(pairs), "scaling": scaling,
              "adapter_sha256": sha256_file(adapter_dir / "adapter_model.safetensors"), "model_dir": str(model_dir)}
    (out_dir / "MERGE_ATTEST.json").write_text(json.dumps(attest, indent=2) + "\n")
    log(f"[merge] manifest sha {attest['manifest_sha256']} total_bytes {attest['total_bytes']} files {attest['file_count']}")
    return attest
