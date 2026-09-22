"""Vectorised QSA indexer for training (batch 1, no cache, causal).

transformers 5.17 `Qwen4ExpTextQSAIndexer.forward` loops over every query position in Python (5k iterations
per layer, 12 layers: 14.4 s of a 21 s forward at 5.2k tokens on 2026-09-22). The pooled block keys it builds
per query are a prefix of ONE global block list (blocks of `compress_ratio` tokens, pooled, layer-normed,
rotated at the block start), so they are computed once; scores for all queries are one einsum; the per-query
top-k over complete blocks is one batched top-k with future/incomplete blocks masked to -inf; the tail
(the query's own incomplete block) is a closed-form condition. The returned mask is identical to the
reference's `selected_token_mask` (bool [1, 1, L, L]) up to top-k tie order at the k-th score.
"""
from __future__ import annotations

import math

import torch


def fast_indexer_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb  # noqa: PLC0415
    if past_key_values is not None or hidden_states.shape[0] != 1 or attention_mask.dtype != torch.bool \
            or attention_mask.shape[-1] != hidden_states.shape[1]:
        return self._reference_forward(hidden_states, position_embeddings, attention_mask, past_key_values)
    _, L, _ = hidden_states.shape
    D, R, nH = self.index_head_dim, self.compress_ratio, self.index_n_heads
    full_cos, full_sin = position_embeddings
    cos, sin = full_cos[:, -L:, :], full_sin[:, -L:, :]
    qk = self.index_qk_proj(hidden_states)
    q, token_k = torch.split(qk, [nH * D, self.index_kv_heads * D], dim=-1)
    q = self.q_layernorm(q.reshape(1, L, nH, D))
    q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)[0]              # [L, nH, D]
    raw_keys = token_k.reshape(1, L, D)[0]                                            # [L, D]
    dev = hidden_states.device
    nB = L // R
    ar = torch.arange(L, device=dev)
    n_complete = (ar + 1) // R                                                        # per query: complete blocks visible
    tail = (ar[None, :] >= (n_complete * R)[:, None]) & (ar[None, :] <= ar[:, None])  # [L, L] the query's own partial block
    if nB == 0:
        return tail[None, None]
    pooled = raw_keys[: nB * R].view(nB, R, D).float().mean(dim=1).to(raw_keys.dtype)
    pooled = self.k_layernorm(pooled)
    starts = torch.arange(nB, device=dev) * R
    block_k = apply_rotary_pos_emb(pooled.unsqueeze(1), cos=full_cos[0].index_select(0, starts),
                                   sin=full_sin[0].index_select(0, starts)).squeeze(1)  # [nB, D]
    k_sel = min(self.block_topk, nB)
    sel_block = torch.zeros(L, nB, dtype=torch.bool, device=dev)
    bkf = block_k.float()
    for s in range(0, L, 2048):                                                       # bound the [chunk, nH, nB] fp32 scores
        qc = q[s:s + 2048].float()
        scores = torch.relu(torch.einsum("lhd,bd->lhb", qc, bkf)).sum(dim=1) / math.sqrt(D)   # [chunk, nB]
        valid = torch.arange(nB, device=dev)[None, :] < n_complete[s:s + 2048, None]
        scores = scores.masked_fill(~valid, float("-inf"))
        top = scores.topk(k_sel, dim=1)
        keep = torch.isfinite(top.values)                                             # rows with < k complete blocks
        sel_block[s:s + 2048].scatter_(1, top.indices, keep)
    sel_tok = sel_block.repeat_interleave(R, dim=1)                                   # [L, nB*R]
    mask = tail.clone()
    mask[:, : nB * R] |= sel_tok
    return mask[None, None]


def install_fast_indexer(model) -> int:
    """Rebind every QSA indexer's forward in memory (the module's own forward is kept as `_reference_forward`)."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer  # noqa: PLC0415
    n = 0
    for m in model.modules():
        if isinstance(m, Qwen4ExpTextQSAIndexer) and not hasattr(m, "_reference_forward"):
            m._reference_forward = m.forward
            m.forward = fast_indexer_forward.__get__(m, type(m))
            n += 1
    return n
