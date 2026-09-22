"""Frozen NVFP4 experts with on-the-fly dequantisation, drop-in for transformers' Qwen4ExpTextExperts.

Semantics match Qwen4ExpTextExperts.forward (transformers 5.17): per hit expert, gate/up -> act(gate)*up ->
down, weighted by the router's top-k weights, summed per token. Weights are never materialised as bf16
parameters: they are dequantised for the duration of their matmul, so the resident footprint is the packed
storage only (2.76 MB per expert; 68 GB for 48 x 512).

Two forwards:
  * `forward_loop`  — one expert at a time (the reference; ~25k dequant + matmul iterations per forward on
                      a 5k-token record => 24 s forward-only / 81 s per training record on 2026-09-22).
  * `forward`       — GROUPED: experts are stacked in groups of `group` at `finalize()`; per group one batched
                      dequant [G, out, in] and three `bmm`s over tokens sorted by expert and padded to the
                      group's max count. Each group runs under activation checkpointing so the dequantised
                      group weights are not kept for backward (they are rebuilt), keeping the peak flat.
Gradients flow to the hidden states (needed by LoRA layers upstream); expert weights get none.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .nvfp4 import dequant_nvfp4

PARTS = ("weight", "weight_scale", "weight_scale_2")
PROJS = ("gate_proj", "up_proj", "down_proj")


class NVFP4Experts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, intermediate: int, act_fn, device: str = "cuda", group: int = 64) -> None:
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = num_experts, hidden, intermediate
        self.act_fn = act_fn
        self.storage_device = device
        self.group = group
        # filled by load_expert(): per expert dicts of packed/scale tensors (plain attrs -> no Parameters)
        self.packed: list[dict[str, torch.Tensor] | None] = [None] * num_experts
        self.groups: list[dict[str, torch.Tensor]] | None = None     # built by finalize()
        self.loaded = 0

    # ---------------------------------------------------------------- storage
    def _place(self, t: torch.Tensor) -> torch.Tensor:
        dev = torch.device(self.storage_device if self.storage_device == "cuda" else "cpu")
        if dev.type == "cuda":
            return t.to(dev)
        t = t.contiguous()
        return t.pin_memory() if torch.cuda.is_available() else t

    def load_expert(self, idx: int, tensors: dict[str, torch.Tensor]) -> None:
        """tensors: {gate_proj.weight, gate_proj.weight_scale, gate_proj.weight_scale_2, up_proj.*, down_proj.*}"""
        self.packed[idx] = {f"{proj}.{part}": self._place(tensors[f"{proj}.{part}"].detach()) for proj in PROJS for part in PARTS}
        self.groups = None
        self.loaded += 1

    def finalize(self) -> None:
        """Stack the per-expert tensors into contiguous per-group tensors (frees the per-expert copies)."""
        assert self.loaded == self.num_experts, (self.loaded, self.num_experts)
        groups = []
        for g0 in range(0, self.num_experts, self.group):
            members = [self.packed[i] for i in range(g0, min(g0 + self.group, self.num_experts))]
            d = {}
            for proj in PROJS:
                for part in PARTS:
                    k = f"{proj}.{part}"
                    d[k] = self._place(torch.stack([m[k] for m in members]).contiguous())
            groups.append(d)
            for i in range(g0, min(g0 + self.group, self.num_experts)):
                self.packed[i] = None
        self.groups = groups

    # ---------------------------------------------------------------- reference (per expert)
    def _weights(self, idx: int, device: torch.device, dtype: torch.dtype):
        d = self.packed[idx]
        if d is None:                                            # after finalize(): slice the group
            g, j = divmod(idx, self.group)
            d = {k: v[j] for k, v in self.groups[g].items()}
        g = lambda k: d[k].to(device, non_blocking=True)  # noqa: E731
        gate = dequant_nvfp4(g("gate_proj.weight"), g("gate_proj.weight_scale"), g("gate_proj.weight_scale_2"), dtype)
        up = dequant_nvfp4(g("up_proj.weight"), g("up_proj.weight_scale"), g("up_proj.weight_scale_2"), dtype)
        down = dequant_nvfp4(g("down_proj.weight"), g("down_proj.weight_scale"), g("down_proj.weight_scale_2"), dtype)
        return gate, up, down

    def forward_loop(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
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

    # ---------------------------------------------------------------- grouped
    def _group_weights(self, g: int, device: torch.device, dtype: torch.dtype):
        d = self.groups[g]
        get = lambda k: d[k].to(device, non_blocking=True)  # noqa: E731
        with torch.no_grad():
            gate = dequant_nvfp4(get("gate_proj.weight"), get("gate_proj.weight_scale"), get("gate_proj.weight_scale_2"), dtype)   # [G, I, H]
            up = dequant_nvfp4(get("up_proj.weight"), get("up_proj.weight_scale"), get("up_proj.weight_scale_2"), dtype)           # [G, I, H]
            down = dequant_nvfp4(get("down_proj.weight"), get("down_proj.weight_scale"), get("down_proj.weight_scale_2"), dtype)   # [G, H, I]
        return gate, up, down

    def _group_compute(self, x_pad: torch.Tensor, g_idx: torch.Tensor) -> torch.Tensor:
        """x_pad [G, Tmax, H] -> [G, Tmax, H] through this group's experts (weights rebuilt in backward)."""
        g = int(g_idx)
        gate, up, down = self._group_weights(g, x_pad.device, x_pad.dtype)
        h = self.act_fn(torch.bmm(x_pad, gate.transpose(1, 2))) * torch.bmm(x_pad, up.transpose(1, 2))   # [G, Tmax, I]
        return torch.bmm(h, down.transpose(1, 2))                                                          # [G, Tmax, H]

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if self.groups is None:
            return self.forward_loop(hidden_states, top_k_index, top_k_weights)
        T, H = hidden_states.shape
        k = top_k_index.shape[1]
        with torch.no_grad():
            e_flat = top_k_index.reshape(-1)
            order = torch.argsort(e_flat, stable=True)
            e_sorted = e_flat[order]
            t_sorted = order // k                                        # token id of each sorted assignment
            counts = torch.bincount(e_sorted, minlength=self.num_experts)
            starts = torch.cumsum(counts, 0) - counts
            counts_l = counts.tolist()                                   # one host sync per layer
        w_sorted = top_k_weights.reshape(-1)[order]
        final = torch.zeros_like(hidden_states)
        n_assign = e_flat.numel()
        for g, g0 in enumerate(range(0, self.num_experts, self.group)):
            G = min(self.group, self.num_experts - g0)
            cnt = counts_l[g0:g0 + G]
            tmax = max(cnt)
            if tmax == 0:
                continue
            ar = torch.arange(tmax, device=hidden_states.device)
            idx = starts[g0:g0 + G, None] + ar[None, :]                  # [G, Tmax] positions in the sorted order
            valid = ar[None, :] < counts[g0:g0 + G, None]
            idx = torch.where(valid, idx, torch.zeros_like(idx)).clamp_(max=n_assign - 1)
            tok = t_sorted[idx]                                          # [G, Tmax]
            x_pad = hidden_states[tok]                                   # [G, Tmax, H]
            y = checkpoint(self._group_compute, x_pad, torch.tensor(g), use_reentrant=False)
            y = y * (w_sorted[idx] * valid.to(w_sorted.dtype))[..., None]
            final.index_add_(0, tok.reshape(-1), y.reshape(-1, H).to(final.dtype))
        return final
