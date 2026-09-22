"""Build a trainable PyTorch Flash-Next from the served NVFP4 snapshot on one 96 GB card.

  * transformers>=5.16 `Qwen4ExpForConditionalGeneration`, constructed on the meta device (a real init
    would allocate 160 GB of fused bf16 expert tensors), `quantization_config` stripped;
  * every text layer's `mlp.experts` swapped for `NVFP4Experts` (packed storage, on-the-fly dequant);
  * the PLE n-gram table swapped for `CPUFP8Embedding` (51 GB of F8 rows stay in host RAM; rows are
    gathered and scaled per lookup — the HF forward already routes ids to `.weight.device`);
  * bf16 tensors loaded by name from the 4 `model-bf16-*` shards (attention, GDN, hyper-connections,
    routers, shared experts, embeddings, lm_head, PLE projections); `mtp.*` and `model.visual.*` skipped;
  * 384 `layer-*-experts-*` shards streamed into the expert modules (to GPU or pinned host memory).
Text-only forward; images are not used in training (recorded mismatch: the live prompt carries one 64-token PNG).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import torch
from torch import nn

from .experts import NVFP4Experts

SKIP_PREFIXES = ("mtp.", "model.visual.")
EXPERT_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2|input_scale)$")
PLE_SHARD_RE = re.compile(r"^(model\.language_model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$")


class CPUFP8Embedding(nn.Module):
    """nn.Embedding stand-in whose table is F8_E4M3 rows in host RAM with one scalar scale."""

    def __init__(self, num_rows: int, dim: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.weight = torch.empty(num_rows, dim, dtype=torch.float8_e4m3fn)     # plain attr, not a Parameter
        self.scale = torch.tensor(1.0)
        self.out_dtype = dtype
        self.filled_rows = 0

    def fill(self, start: int, block: torch.Tensor) -> None:
        self.weight[start:start + block.shape[0]] = block
        self.filled_rows += block.shape[0]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self.weight[ids.reshape(-1).cpu()]
        out = rows.to(torch.float32) * self.scale.to(torch.float32)
        return out.to(self.out_dtype).view(*ids.shape, -1)


def _iter_shard_tensors(path: Path, whole_file: bool = True):
    """Yield (name, tensor) from one shard. `whole_file` reads the file in ONE sequential read and parses
    it in memory: on Kaggle's /kaggle/input mount a per-tensor `get_tensor` costs ~22 ms of round trip,
    which made the 384 expert shards (1,536 small tensors each) take 4.4 h on 2026-09-22; a sequential
    read of the same bytes runs at disk speed (the 16 GB bf16 + 51 GB PLE shards, few large tensors,
    loaded in under a minute the same day)."""
    if whole_file:
        from safetensors.torch import load as st_load  # noqa: PLC0415
        for name, t in st_load(path.read_bytes()).items():
            yield name, t
        return
    from safetensors import safe_open  # noqa: PLC0415
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for name in f.keys():
            yield name, f.get_tensor(name)


def build_model(model_dir: str | Path, *, experts_device: str = "cuda", device: str = "cuda",
                dtype: torch.dtype = torch.bfloat16, attn_implementation: str = "sdpa", log=print) -> nn.Module:
    from transformers import AutoConfig  # noqa: PLC0415
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration  # noqa: PLC0415

    model_dir = Path(model_dir)
    t0 = time.time()
    raw = json.loads((model_dir / "config.json").read_text())
    raw.pop("quantization_config", None)
    cfg = AutoConfig.for_model(**raw) if hasattr(AutoConfig, "for_model") else AutoConfig.from_dict(raw)
    cfg._attn_implementation = attn_implementation
    for c in (cfg, getattr(cfg, "text_config", None)):
        if c is not None and hasattr(c, "tie_word_embeddings"):
            c.tie_word_embeddings = False          # the checkpoint ships its own lm_head.weight
    tc = cfg.text_config
    with torch.device("meta"):
        model = Qwen4ExpForConditionalGeneration(cfg)
    # drop the vision tower entirely (text-only training)
    model.model.visual = None
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    ple_scale_name = next(k for k in index if k.endswith("ple.ple_embedding.ngram_embedding.weight_scale"))

    # swap experts + PLE table on the meta model, then materialise the rest as empty bf16 on `device`
    for layer in model.model.language_model.layers:
        layer.mlp.experts = NVFP4Experts(tc.num_experts, tc.hidden_size, tc.moe_intermediate_size, layer.mlp.experts.act_fn, device=experts_device)
        if layer.ple is not None:
            emb = layer.ple.ple_embedding.ngram_embedding
            layer.ple.ple_embedding.ngram_embedding = CPUFP8Embedding(emb.num_embeddings, emb.embedding_dim, dtype)
    model.to_empty(device=device)
    model = model.to(dtype)
    # non-persistent buffers are garbage after a meta construction + to_empty: rebuild the rotary embedding
    # (inv_freq / original_inv_freq are the only ones in the text model; verified in test_build_model.py)
    lm = model.model.language_model
    lm.rotary_emb = type(lm.rotary_emb)(config=tc, device=device)
    _sd = set(model.state_dict().keys())
    _stale = [n for n, _ in model.named_buffers() if n not in _sd and not n.startswith("model.visual") and not n.startswith("model.language_model.rotary_emb.")]
    assert not _stale, f"non-persistent buffers left uninitialised: {_stale}"
    log(f"[load] skeleton on {device} in {time.time() - t0:.0f}s")

    # bf16 shards by name
    params = dict(model.named_parameters()); buffers = dict(model.named_buffers())
    loaded = 0; skipped = 0; unexpected = []
    bf16_shards = sorted({v for k, v in index.items() if v.startswith("model-bf16")})
    for shard in bf16_shards:
        for name, t in _iter_shard_tensors(model_dir / shard):
            if name.startswith(SKIP_PREFIXES) or EXPERT_RE.match(name):
                skipped += 1; continue
            if name == ple_scale_name:
                continue
            target = params.get(name)
            if target is None:
                target = buffers.get(name)
            if target is None:
                unexpected.append(name); continue
            with torch.no_grad():
                target.copy_(t.to(target.dtype) if target.is_floating_point() else t)
            loaded += 1
        log(f"[load] {shard}: loaded so far {loaded}, skipped {skipped}, unexpected {len(unexpected)}")
    # PLE fp8 table + scale
    ple_layers = [l for l in model.model.language_model.layers if l.ple is not None]
    assert len(ple_layers) == 1, len(ple_layers)
    table = ple_layers[0].ple.ple_embedding.ngram_embedding
    ple_shards = sorted({v for k, v in index.items() if "plefp8" in v})
    row = 0; shard_rows = {}
    for shard in ple_shards:
        for name, t in _iter_shard_tensors(model_dir / shard):
            m = PLE_SHARD_RE.match(name)
            if m:
                shard_rows[int(m.group(2))] = t
            elif name == ple_scale_name:
                table.scale = t.reshape(()).float()
    for k in sorted(shard_rows):
        table.fill(row, shard_rows[k]); row += shard_rows[k].shape[0]
    shard_rows.clear()
    log(f"[load] PLE table rows {row} of {table.weight.shape[0]}, scale {float(table.scale):.4g}")
    # experts
    expert_shards = sorted({v for k, v in index.items() if v.startswith("layer-")})
    t1 = time.time(); n_exp = 0
    for shard in expert_shards:
        pending: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        for name, t in _iter_shard_tensors(model_dir / shard):
            m = EXPERT_RE.match(name)
            if not m:
                continue
            li, ei, proj, part = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
            pending.setdefault((li, ei), {})[f"{proj}.{part}"] = t
        for (li, ei), tensors in pending.items():
            model.model.language_model.layers[li].mlp.experts.load_expert(ei, tensors); n_exp += 1
        if n_exp % (128 * 8) == 0:
            log(f"[load] experts {n_exp} ({time.time() - t1:.0f}s)")
    for layer in model.model.language_model.layers:
        layer.mlp.experts.finalize()                                     # stack into per-group tensors (grouped forward)
    log(f"[load] experts {n_exp} loaded + grouped in {time.time() - t1:.0f}s; total {time.time() - t0:.0f}s; unexpected keys: {unexpected[:5]}")
    from .indexer import install_fast_indexer  # noqa: PLC0415
    log(f"[load] fast QSA indexer installed on {install_fast_indexer(model)} layers")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def lora_targets() -> list[str]:
    """Attention + linear-attention projections (all bf16 in the served checkpoint; nothing else is touched)."""
    return ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]
