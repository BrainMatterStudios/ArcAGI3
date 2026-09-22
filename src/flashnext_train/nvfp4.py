"""NVFP4 (ModelOpt) storage -> bf16, in pure PyTorch.

Storage per Linear (RadixArk/Qwen3.8-Flash-Next-NVFP4, verified from safetensors headers 2026-09-22):
  weight         U8  [out, in/2]   two E2M1 values per byte: LOW nibble = even column, HIGH nibble = odd
  weight_scale   F8_E4M3 [out, in/16]   per-16-block scale along the input dim
  weight_scale_2 F32 []               global scale
  input_scale    F32 []               activation scale (dynamic NVFP4 activations at serving; NOT used here:
                                      training runs bf16 activations against dequantised weights)
Dequantisation (modelopt/torch/quantization/qtensor/nvfp4_tensor.py::dequantize, non-fast path):
  w = e2m1[nibble] * (weight_scale.float() * weight_scale_2), block-wise along the last dim.
"""
from __future__ import annotations

import torch

E2M1_VALUES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
E2M1_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], dtype=torch.float32)
BLOCK = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0


def _e2m1_from_nibble(n: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """uint8 nibble (0..15) -> E2M1 value in `dtype`, arithmetically (no LUT gather, no int64):
    magnitude code m = n & 7 -> [0, .5, 1, 1.5, 2, 3, 4, 6]; bit 3 = sign."""
    m = (n & 7).to(dtype)
    v = torch.where(m < 4, m * 0.5, torch.where(m < 6, m - 2, (m - 4) * 2))
    return torch.where((n & 8).bool(), -v, v)


def unpack_e2m1(packed: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """U8 [..., in/2] -> `dtype` [..., in] of E2M1 values (low nibble first). E2M1 values are exact in
    bf16/fp16/fp32, so `dtype` only sets the memory footprint of the intermediate."""
    out = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=dtype, device=packed.device)
    out[..., 0::2] = _e2m1_from_nibble(packed & 0x0F, dtype)
    out[..., 1::2] = _e2m1_from_nibble(packed >> 4, dtype)
    return out


def dequant_nvfp4(packed: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """[..., out, in/2] U8 + [..., out, in/16] F8 + scale2 [] or [...] F32 -> [..., out, in] dtype.
    Leading dims are experts (the grouped forward stacks G experts); scale2 is then [G].
    fp32 target: exact ModelOpt arithmetic (e2m1 * (scale_f8 * scale2) in fp32). bf16 target: the block scale
    is rounded to bf16 first and the product taken in bf16 (one extra rounding, <= 1 bf16 ulp; the
    intermediates are then bf16-sized — the fp32/int64 path cost ~2.5 GiB transient per 64-expert group)."""
    s2 = scale2.to(torch.float32)
    if s2.dim() > 0:
        s2 = s2.view(*s2.shape, 1, 1)                            # [G, 1, 1] broadcast over out, in/16
    blk = scale.to(torch.float32) * s2                           # [..., out, in/16] fp32
    work = torch.float32 if dtype == torch.float32 else dtype
    vals = unpack_e2m1(packed, work)                             # [..., out, in]
    lead = vals.shape[:-1]
    vals = vals.view(*lead, -1, BLOCK).mul_(blk.to(work).unsqueeze(-1))
    return vals.reshape(*lead, -1).to(dtype)


def quant_nvfp4(w: torch.Tensor):
    """Reference quantiser (for tests): bf16/f32 [out, in] -> (packed U8, scale F8, scale2 F32) in the
    ModelOpt static layout. scale2 = amax / (E2M1_MAX * E4M3_MAX); per-block scale = block_amax / E2M1_MAX / scale2."""
    w = w.float()
    out_dim, in_dim = w.shape
    assert in_dim % BLOCK == 0
    amax = w.abs().max()
    scale2 = (amax / (E2M1_MAX * E4M3_MAX)).clamp(min=1e-12)
    blocks = w.view(out_dim, -1, BLOCK)
    block_amax = blocks.abs().amax(dim=-1)                       # [out, in/16]
    per_block = (block_amax / E2M1_MAX) / scale2
    per_block[per_block == 0] = 1.0
    scale_f8 = per_block.clamp(min=2 ** -9, max=E4M3_MAX).to(torch.float8_e4m3fn)
    eff = scale_f8.float() * scale2
    q = blocks / eff.unsqueeze(-1)                               # values in [-6, 6]
    mag = q.abs()
    idx = torch.bucketize(mag, E2M1_BOUNDS.to(w.device))         # 0..7
    code = idx + (q < 0).long() * 8
    code = code.view(out_dim, in_dim)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    return packed, scale_f8, scale2.reshape(())
