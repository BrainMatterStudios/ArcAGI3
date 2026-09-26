"""Outcome-contrastive objective (2026-09-26), computed with ONE sequence graph alive at a time.

Per pair (chosen c = a turn from a life that cleared the level, rejected r = the fatal turn at the same
game/level), with per-token mean NLLs n_c, n_r (so mean log-prob m = -n):
    L = n_c + beta * softplus(gamma - (m_c - m_r)) = n_c + beta * softplus(gamma - n_r + n_c)
(SimPO-style length-normalised margin, no reference model; plus the SFT term on the chosen side, as ORPO.)
Backpropagating L needs both graphs at once (two 8k-token records: over the 95 GiB budget). Instead:
    dL/dtheta = w_c * dn_c/dtheta + w_r * dn_r/dtheta,   s = sigmoid(gamma - n_r + n_c)
    w_c = 1 + beta * s,   w_r = -beta * s
so the trainer does: n_r without grad (one forward), then chosen forward+backward scaled by w_c, then
rejected forward+backward scaled by w_r (each backward through its own graph only). Exact — test_pref.py
checks it against autograd on the joint loss. When the margin is met (s -> 0) the rejected side stops
being pushed down, which bounds the unlikelihood pressure on long reasoning turns.
"""
from __future__ import annotations

import math


def pref_weights(n_c: float, n_r: float, beta: float, gamma: float) -> tuple[float, float, float, float]:
    """Returns (w_c, w_r, pref_term, s) for detached scalar NLLs."""
    z = gamma - n_r + n_c
    s = 1.0 / (1.0 + math.exp(-z))
    pref = math.log1p(math.exp(z)) if z < 30 else z            # softplus
    return 1.0 + beta * s, -beta * s, pref, s
