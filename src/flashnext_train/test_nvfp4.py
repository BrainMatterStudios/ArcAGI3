"""Local tests (CPU): dequant/quant round trip, packing convention, experts module vs a bf16 reference."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch
from flashnext_train.nvfp4 import quant_nvfp4, dequant_nvfp4, unpack_e2m1, E2M1_VALUES
from flashnext_train.experts import NVFP4Experts


def test_unpack_nibble_order():
    packed = torch.tensor([[0x21, 0xF0]], dtype=torch.uint8)     # bytes: (lo=1, hi=2), (lo=0, hi=15)
    vals = unpack_e2m1(packed)
    assert vals.tolist() == [[0.5, 1.0, 0.0, -6.0]], vals.tolist()


def test_round_trip_error_bound():
    torch.manual_seed(0)
    w = torch.randn(64, 256) * 0.02
    packed, scale, scale2 = quant_nvfp4(w)
    assert packed.dtype == torch.uint8 and packed.shape == (64, 128) and scale.dtype == torch.float8_e4m3fn and scale.shape == (64, 16)
    deq = dequant_nvfp4(packed, scale, scale2, torch.float32)
    rel = (deq - w).abs().mean() / w.abs().mean()
    assert rel < 0.12, float(rel)        # 4-bit block quantisation: ~5-10 % mean relative error
    assert torch.allclose(deq.abs().max(), w.abs().max(), rtol=0.05)


def test_experts_match_bf16_reference():
    torch.manual_seed(1)
    E, H, I, T, K = 8, 32, 48, 10, 3
    exp = NVFP4Experts(E, H, I, torch.nn.functional.silu, device="cpu")
    ref = {}
    for e in range(E):
        g, u, d = torch.randn(I, H) * 0.05, torch.randn(I, H) * 0.05, torch.randn(H, I) * 0.05
        ref[e] = (g, u, d)
        t = {}
        for name, w in (("gate_proj", g), ("up_proj", u), ("down_proj", d)):
            p, s, s2 = quant_nvfp4(w)
            t[f"{name}.weight"], t[f"{name}.weight_scale"], t[f"{name}.weight_scale_2"] = p, s, s2
        exp.load_expert(e, t)
    x = torch.randn(T, H, requires_grad=True)
    idx = torch.randint(0, E, (T, K)); wts = torch.softmax(torch.randn(T, K), -1)
    out = exp(x, idx, wts)
    # reference with the dequantised weights
    out_ref = torch.zeros_like(x)
    for t in range(T):
        for k in range(K):
            e = int(idx[t, k]); g, u, d = ref[e]
            pg, sg, s2g = quant_nvfp4(g); pu, su, s2u = quant_nvfp4(u); pd, sd, s2d = quant_nvfp4(d)
            gq, uq, dq = dequant_nvfp4(pg, sg, s2g, torch.float32), dequant_nvfp4(pu, su, s2u, torch.float32), dequant_nvfp4(pd, sd, s2d, torch.float32)
            h = torch.nn.functional.silu(x[t] @ gq.T) * (x[t] @ uq.T)
            out_ref[t] += wts[t, k] * (h @ dq.T)
    assert torch.allclose(out, out_ref, atol=1e-4, rtol=1e-3), float((out - out_ref).abs().max())
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()   # gradients reach the input


if __name__ == "__main__":
    test_unpack_nibble_order(); test_round_trip_error_bound(); test_experts_match_bf16_reference(); print("flashnext_train tests OK")


def test_grouped_forward_matches_loop():
    """Grouped (stacked, padded bmm, checkpointed) forward == per-expert loop, incl. gradients to the input."""
    import torch
    from torch import nn
    from flashnext_train.experts import NVFP4Experts
    from flashnext_train.nvfp4 import quant_nvfp4
    torch.manual_seed(0)
    E, H, I, T, k = 12, 32, 48, 37, 3
    m = NVFP4Experts(E, H, I, nn.functional.silu, device="cpu", group=5)
    for e in range(E):
        t = {}
        for proj, shape in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
            pk, sc, sc2 = quant_nvfp4(torch.randn(*shape))
            t[f"{proj}.weight"], t[f"{proj}.weight_scale"], t[f"{proj}.weight_scale_2"] = pk, sc, sc2
        m.load_expert(e, t)
    x = torch.randn(T, H, dtype=torch.float32, requires_grad=True)
    idx = torch.stack([torch.randperm(E)[:k] for _ in range(T)])
    idx[:5] = 0                                              # skewed counts: one expert gets many tokens, some get none
    w = torch.softmax(torch.randn(T, k), dim=-1)
    m.finalize()
    assert len(m.groups) == 3 and m.groups[0]["gate_proj.weight"].shape[0] == 5 and m.groups[2]["gate_proj.weight"].shape[0] == 2
    ref = m.forward_loop(x, idx, w); (ref.sum()).backward(); g_ref = x.grad.clone(); x.grad = None
    out = m(x, idx, w); (out.sum()).backward(); g_out = x.grad.clone()
    assert torch.allclose(ref, out, atol=1e-4, rtol=1e-4), (ref - out).abs().max()
    assert torch.allclose(g_ref, g_out, atol=1e-4, rtol=1e-4), (g_ref - g_out).abs().max()
    # bf16 path: lean unpack + bf16 block product vs the exact fp32 dequant, <= 1 bf16 ulp-ish
    from flashnext_train.nvfp4 import dequant_nvfp4
    d = m.groups[0]
    exact = dequant_nvfp4(d["gate_proj.weight"], d["gate_proj.weight_scale"], d["gate_proj.weight_scale_2"], torch.float32).to(torch.bfloat16)
    lean = dequant_nvfp4(d["gate_proj.weight"], d["gate_proj.weight_scale"], d["gate_proj.weight_scale_2"], torch.bfloat16)
    rel = ((exact.float() - lean.float()).abs() / exact.float().abs().clamp(min=1e-6))
    assert rel.max() < 2 ** -7, float(rel.max())
    assert (rel > 0).float().mean() < 0.2, float((rel > 0).float().mean())   # most weights identical
