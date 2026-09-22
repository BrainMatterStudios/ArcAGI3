#!/usr/bin/env python3
"""modal_swift_lora.py — M1 of the model axis v2 (drafted 2026-09-22, UNTESTED until the budget go).

Three Modal functions on the shared `arc3-hf-cache` volume:
  warm    CPU: snapshot Qwen/Qwen3.8-Flash-Next (bf16, ~360 GB) into /cache/flashnext-bf16 (~1 h).
  train   8 GPU: the ms-swift Megatron LoRA recipe verbatim (BestPractices/Qwen3_8-Flash-Next-Best-Practice.md,
          examples/models/qwen4_exp/megatron_sft.sh) on our swift_train.jsonl; PLE table CPU-offloaded;
          LoRA r=8 a=32 on in_proj/out_proj/linear_proj/linear_qkv; seq 8192; then `swift export --merge_lora`
          to HF safetensors. Output under /cache/flashnext-lora/<run>.
  merge   CPU: take the merged HF model's attention tensors (the ONLY ones the LoRA changed), copy them into
          the 4 attention shards of the served NVFP4 snapshot via attn_roundtrip.rewrite_snapshot-style
          surgery -> /cache/flashnext/lora-<run>; served by modal_flashnext_serve.py with FLASHNEXT_MODEL_DIR.

Cost sheet (Modal H100 $3.95/h -> 8 x = $31.6/h): warm ~$1, train ~3-5 h estimated (UNMEASURED) ~$100-160,
merge ~$1, plus one serving session per gate (~$5-10). Kill test before any wave: mean reasoning chars per
call on a 3-game smoke within +-25 % of base.

Usage (each needs Ahmed's go):
  modal run offkaggle/modal_swift_lora.py::warm
  modal run offkaggle/modal_swift_lora.py::train --run r8-sft-v1
  modal run offkaggle/modal_swift_lora.py::merge --run r8-sft-v1
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

APP = "arc3-swift-lora"
VOLUME = "arc3-hf-cache"
CACHE = "/cache"
BASE_REPO = "Qwen/Qwen3.8-Flash-Next"
BASE_DIR = f"{CACHE}/flashnext-bf16"
OUT_ROOT = f"{CACHE}/flashnext-lora"
NVFP4_REPO = "RadixArk/Qwen3.8-Flash-Next-NVFP4"
NVFP4_REV = "7b719225242aacd3dbd3f9407468c2ee9a9d2594"
N_GPU = 8
GPU = f"H100:{N_GPU}"
REPO = Path(__file__).resolve().parents[1]
DATA_LOCAL = REPO / "scratchpad/turn_corpus/swift_train.jsonl"
HELDOUT_LOCAL = REPO / "scratchpad/turn_corpus/swift_heldout.jsonl"

app = modal.App(APP)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)

# NGC PyTorch carries CUDA + transformer_engine + apex; the rest follows the ms-swift best-practice doc verbatim.
train_image = (
    modal.Image.from_registry("nvcr.io/nvidia/pytorch:25.08-py3", add_python=None)
    .apt_install("git")
    .pip_install("ms-swift", "transformers>=5.16", "qwen_vl_utils>=0.0.14", "mcore-bridge", "huggingface_hub")
    .run_commands(
        'pip install -U "flash-linear-attention>=0.5.2" --no-build-isolation',
        "pip install -U git+https://github.com/Dao-AILab/causal-conv1d --no-build-isolation",
    )
    .add_local_file(str(DATA_LOCAL), "/data/swift_train.jsonl")
    .add_local_file(str(HELDOUT_LOCAL), "/data/swift_heldout.jsonl")
)
cpu_image = modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.8.0", "safetensors==0.5.3", "huggingface_hub")


@app.function(image=cpu_image, volumes={CACHE: vol}, cpu=8.0, memory=32768, timeout=6 * 3600)
def warm() -> dict:
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    t0 = time.time()
    p = snapshot_download(repo_id=BASE_REPO, local_dir=BASE_DIR)
    vol.commit()
    n = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
    return {"dir": p, "bytes": n, "seconds": round(time.time() - t0)}


@app.function(image=train_image, volumes={CACHE: vol}, gpu=GPU, cpu=32.0, memory=512 * 1024, timeout=12 * 3600)
def train(run: str = "r8-sft-v1", epochs: int = 1, lr: float = 1e-4, max_length: int = 8192) -> dict:
    out = Path(OUT_ROOT) / run
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PLE_CPU_OFFLOAD": "1", "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(N_GPU))),
           "NPROC_PER_NODE": str(N_GPU), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    cmd = ["megatron", "sft", "--model", BASE_DIR, "--dataset", "/data/swift_train.jsonl",
           "--val_dataset", "/data/swift_heldout.jsonl", "--num_train_epochs", str(epochs),
           "--tuner_type", "lora", "--lora_rank", "8", "--lora_alpha", "32",
           "--target_modules", "in_proj", "out_proj", "linear_proj", "linear_qkv",
           "--tensor_model_parallel_size", "2", "--expert_model_parallel_size", "4", "--expert_tensor_parallel_size", "1",
           "--pipeline_model_parallel_size", "2", "--decoder_first_pipeline_num_layers", "12",
           "--sequence_parallel", "true", "--moe_permute_fusion", "true",
           "--recompute_granularity", "full", "--recompute_method", "uniform", "--recompute_num_layers", "1",
           "--padding_free", "true", "--max_length", str(max_length), "--micro_batch_size", "1", "--global_batch_size", "8",
           "--lr", str(lr), "--save_steps", "200", "--eval_iters", "20", "--output_dir", str(out / "megatron")]
    t0 = time.time()
    with open(out / "train.log", "w") as log:
        rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    result = {"run": run, "rc": rc, "train_seconds": round(time.time() - t0), "out": str(out)}
    if rc == 0:
        # export merged HF weights (bf16); only attention tensors differ from the base
        ckpts = sorted((out / "megatron").glob("**/iter_*"))
        exp = ["swift", "export", "--mcore_adapters", str(ckpts[-1]) if ckpts else str(out / "megatron"),
               "--to_hf", "true", "--merge_lora", "true", "--output_dir", str(out / "hf-merged")]
        with open(out / "export.log", "w") as log:
            result["export_rc"] = subprocess.call(exp, env=env, stdout=log, stderr=subprocess.STDOUT)
    vol.commit()
    (out / "RESULT.json").write_text(json.dumps(result, indent=1))
    return result


@app.function(image=cpu_image, volumes={CACHE: vol}, cpu=8.0, memory=65536, timeout=3 * 3600)
def merge(run: str = "r8-sft-v1") -> dict:
    """Copy the merged model's attention tensors into the served NVFP4 snapshot's 4 attention shards."""
    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415
    os.environ["HF_HOME"] = f"{CACHE}/flashnext/cache"
    src = Path(snapshot_download(repo_id=NVFP4_REPO, revision=NVFP4_REV, local_only=True) if False else
               snapshot_download(repo_id=NVFP4_REPO, revision=NVFP4_REV, local_files_only=True))
    merged = Path(OUT_ROOT) / run / "hf-merged"
    m_index = json.loads((merged / "model.safetensors.index.json").read_text())["weight_map"]
    n_index = json.loads((src / "model.safetensors.index.json").read_text())
    by_shard: dict[str, list[str]] = {}
    for name, shard in n_index["weight_map"].items():
        if ".self_attn." in name or ".linear_attn." in name:
            by_shard.setdefault(shard, []).append(name)
    dst = Path(f"{CACHE}/flashnext/lora-{run}")
    dst.mkdir(parents=True, exist_ok=True)
    report = {"run": run, "replaced": 0, "missing_in_merged": [], "max_abs_delta": 0.0, "shards": sorted(by_shard)}
    cache: dict[str, dict] = {}
    for entry in sorted(src.iterdir()):
        target = dst / entry.name
        if target.exists():
            target.unlink()
        if entry.name in by_shard:
            tensors = load_file(str(entry))
            for name in by_shard[entry.name]:
                mshard = m_index.get(name)
                if mshard is None:
                    report["missing_in_merged"].append(name); continue
                if mshard not in cache:
                    cache = {mshard: load_file(str(merged / mshard))}
                new = cache[mshard][name].to(tensors[name].dtype)
                report["max_abs_delta"] = max(report["max_abs_delta"], float((new.float() - tensors[name].float()).abs().max()))
                tensors[name] = new.contiguous(); report["replaced"] += 1
            save_file(tensors, str(target), metadata={"format": "pt"})
        else:
            os.link(entry, target)
    (dst / "MERGE.json").write_text(json.dumps(report, indent=1))
    vol.commit()
    report["model_dir"] = str(dst)
    return report
