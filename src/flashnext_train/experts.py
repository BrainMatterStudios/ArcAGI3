"""Frozen NVFP4 experts with on-the-fly dequantisation, drop-in for transformers' Qwen4ExpTextExperts.

Forward matches Qwen4ExpTextExperts.forward (transformers 5.17): per hit expert, gate/up -> act(gate)*up ->
down, weighted by the router's top-k weights, index_add into the output. Weights are never materialised as
bf16 parameters: each hit expert is dequantised for the duration of its matmul (and again in backward under
gradient checkpointing), so the resident footprint is the packed storage only (2.76 MB per expert).

Storage placement (`device`): 'cuda' keeps the packed tensors resident on the GPU (68 GB for 48x512 experts,
the v0 layout); 'cpu' keeps them in pinned host memory and copies each hit expert on demand (the streaming
layout, v1). Gradients flow to the hidden states (needed by LoRA layers upstream); expert weights get none.
"""
from __future__ import annotations

import torch
from torch import nn

from .nvfp4 import dequant_nvfp4


class NVFP4Experts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, intermediate: int, act_fn, device: str = "cuda") -> None:
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = num_experts, hidden, intermediate
        self.act_fn = act_fn
        self.storage_device = device
        # filled by load_expert(): per expert dicts of packed/scale tensors (kept as plain attrs -> no Parameters)
        self.packed: list[dict[str, torch.Tensor] | None] = [None] * num_experts
        self.loaded = 0

    def load_expert(self, idx: int, tensors: dict[str, torch.Tensor]) -> None:
        """tensors: {gate_proj.weight, gate_proj.weight_scale, gate_proj.weight_scale_2, up_proj.*, down_proj.*}"""
        dev = torch.device(self.storage_device if self.storage_device == "cuda" else "cpu")
        d = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for part in ("weight", "weight_scale", "weight_scale_2"):
                t = tensors[f"{proj}.{part}"].detach()
                if dev.type == "cuda":
                    t = t.to(dev)
                else:
                    t = t.contiguous()
                    if torch.cuda.is_available():          # pinned host memory only where a CUDA device exists
                        t = t.pin_memory()
                d[f"{proj}.{part}"] = t
        self.packed[idx] = d
        self.loaded += 1

    def _weights(self, idx: int, device: torch.device, dtype: torch.dtype):
        d = self.packed[idx]
        assert d is not None, f"expert {idx} not loaded"
        g = lambda k: d[k].to(device, non_blocking=True)  # noqa: E731
        gate = dequant_nvfp4(g("gate_proj.weight"), g("gate_proj.weight_scale"), g("gate_proj.weight_scale_2"), dtype)
        up = dequant_nvfp4(g("up_proj.weight"), g("up_proj.weight_scale"), g("up_proj.weight_scale_2"), dtype)
        down = dequant_nvfp4(g("down_proj.weight"), g("down_proj.weight_scale"), g("down_proj.weight_scale_2"), dtype)
        return gate, up, down

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = nn.functional.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            top_k_pos, token_idx = torch.where(mask[e])
            x = hidden_states[token_idx]
            gate_w, up_w, down_w = self._weights(e, x.device, x.dtype)
            h = self.act_fn(nn.functional.linear(x, gate_w)) * nn.functional.linear(x, up_w)
            h = nn.functional.linear(h, down_w)
            h = h * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, h.to(final.dtype))
        return final
