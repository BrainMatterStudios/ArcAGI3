"""End-to-end loader test on a synthetic checkpoint in the REAL RadixArk layout (tiny config, CPU).

Builds a tiny Qwen4Exp with transformers>=5.17, writes it as `model-bf16-*` / `layer-*-experts-*` (NVFP4
packed) / `model-plefp8-*` (F8 rows + scalar scale) shards + index + config exactly as the served snapshot
names them, then `build_model()` on CPU and compares logits with the HF reference whose expert / PLE weights
were replaced by their dequantised values. Run:  /path/to/venv/python -m pytest src/flashnext_train/test_build_model.py
(needs torch + transformers>=5.17 + safetensors; skipped otherwise).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

from flashnext_train.load import build_model  # noqa: E402
from flashnext_train.nvfp4 import dequant_nvfp4, quant_nvfp4  # noqa: E402

REAL_CONFIG = Path(__file__).resolve().parents[2] / "scratchpad/flashnext_meta/config.json"
E4M3_MAX = 448.0


def _tiny_config():
    from transformers import AutoConfig
    if REAL_CONFIG.is_file():
        raw = json.loads(REAL_CONFIG.read_text())
    else:  # minimal stand-in: the real file carries the full key set, this covers what the test touches
        pytest.skip("scratchpad/flashnext_meta/config.json missing (curl it from HF RadixArk/Qwen3.8-Flash-Next-NVFP4)")
    quant = raw.pop("quantization_config")
    tc = dict(raw["text_config"], hidden_size=64, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
              num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
              num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_value_heads=4, linear_num_key_heads=2,
              linear_key_head_dim=16, linear_value_head_dim=16, vocab_size=512, max_position_embeddings=256,
              ngram_vocab_size_base=2000, heads_per_ngram=2, ple_embed_dim=64, split_ngram_parts=4, ple_layer_ids=[1],
              indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, mtp_num_hidden_layers=0)
    raw = dict(raw, text_config=tc)
    return raw, quant


def _write_snapshot(ref, raw_cfg, quant_cfg, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    weight_map = {}
    bf16 = {}
    n_shard = 0
    for layer_i, layer in enumerate(ref.model.language_model.layers):
        E = layer.mlp.experts.gate_up_proj.shape[0]
        I = layer.mlp.experts.down_proj.shape[2]
        tensors = {}
        for e in range(E):
            gate = layer.mlp.experts.gate_up_proj.data[e][:I]
            up = layer.mlp.experts.gate_up_proj.data[e][I:]
            down = layer.mlp.experts.down_proj.data[e]
            for proj, w in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
                packed, scale, scale2 = quant_nvfp4(w)
                base = f"model.language_model.layers.{layer_i}.mlp.experts.{e}.{proj}"
                tensors[f"{base}.weight"] = packed.contiguous(); tensors[f"{base}.weight_scale"] = scale.contiguous()
                tensors[f"{base}.weight_scale_2"] = scale2.clone(); tensors[f"{base}.input_scale"] = torch.tensor(1.0)
                w.copy_(dequant_nvfp4(packed, scale, scale2, torch.bfloat16))       # reference now carries the dequantised values
        fname = f"layer-{layer_i:05d}-experts-0000-{E - 1:04d}.safetensors"
        save_file(tensors, str(out / fname)); weight_map.update({k: fname for k in tensors})
        if layer.ple is not None:
            emb = layer.ple.ple_embedding.ngram_embedding
            w = emb.weight.data.float()
            scale = (w.abs().max() / E4M3_MAX).clamp(min=1e-12)
            f8 = (w / scale).to(torch.float8_e4m3fn)
            emb.weight.data.copy_((f8.float() * scale).to(torch.bfloat16))
            parts = raw_cfg["text_config"]["split_ngram_parts"]
            rows = w.shape[0]; per = -(-rows // parts)
            base = f"model.language_model.layers.{layer_i}.ple.ple_embedding.ngram_embedding"
            for s in range(parts):
                blk = f8[s * per:(s + 1) * per].contiguous()
                if blk.shape[0] == 0: break
                fname = f"model-plefp8-{s:05d}.safetensors"
                save_file({f"{base}.shard_{s}.weight": blk}, str(out / fname)); weight_map[f"{base}.shard_{s}.weight"] = fname
            fname = f"model-plefp8-{parts:05d}.safetensors"
            save_file({f"{base}.weight_scale": scale.reshape(()).float().contiguous()}, str(out / fname)); weight_map[f"{base}.weight_scale"] = fname
            sd.pop(f"{base}.weight")
    for k, v in sd.items():
        if ".mlp.experts." in k or k.startswith("model.visual."): continue   # visual is skipped by the loader (and is 300 MB even here)
        bf16[k] = v.contiguous()
    # split the bf16 tensors over two shards like the real snapshot (4 of them), plus a fake mtp tensor to test the skip
    keys = sorted(bf16); half = len(keys) // 2
    for i, chunk in enumerate((keys[:half], keys[half:]), start=1):
        fname = f"model-bf16-{i:05d}.safetensors"; d = {k: bf16[k] for k in chunk}
        if i == 2: d["mtp.layers.0.mlp.gate.weight"] = torch.zeros(8, 64, dtype=torch.bfloat16)
        save_file(d, str(out / fname)); weight_map.update({k: fname for k in d})
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (out / "config.json").write_text(json.dumps(dict(raw_cfg, quantization_config=quant_cfg)))
    return weight_map


def test_build_model_matches_reference(tmp_path):
    from transformers import AutoConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
    raw, quant = _tiny_config()
    cfg = AutoConfig.for_model(**raw); cfg._attn_implementation = "sdpa"
    cfg.tie_word_embeddings = False; cfg.text_config.tie_word_embeddings = False
    torch.manual_seed(0)
    ref = Qwen4ExpForConditionalGeneration(cfg).to(torch.bfloat16).eval()
    with torch.no_grad():
        for p in ref.parameters():                                   # non-degenerate weights (HF init leaves norms at 1 etc.)
            if p.dim() >= 2: p.mul_(3.0)
    snap = tmp_path / "snap"
    wm = _write_snapshot(ref, raw, quant, snap)
    assert any(v.startswith("layer-") for v in wm.values()) and any("plefp8" in v for v in wm.values())
    logs = []
    ours = build_model(snap, experts_device="cpu", device="cpu", log=logs.append)
    assert any("unexpected keys: []" in l for l in logs), logs[-3:]
    n_layers = len(ours.model.language_model.layers)
    assert all(l.mlp.experts.loaded == 8 for l in ours.model.language_model.layers)
    ple = [l for l in ours.model.language_model.layers if l.ple is not None][0].ple.ple_embedding.ngram_embedding
    assert ple.filled_rows == ple.weight.shape[0], (ple.filled_rows, ple.weight.shape)
    torch.manual_seed(1)
    ids = torch.randint(0, 512, (1, 24))
    with torch.no_grad():
        lr = ref(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float()
        lo = ours(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float()
    diff = (lr - lo).abs()
    agree = (lr.argmax(-1) == lo.argmax(-1)).float().mean().item()
    print(f"max|Δ| {diff.max():.4f} mean|Δ| {diff.mean():.5f} logit scale {lr.abs().mean():.3f} top1 agree {agree:.3f} layers {n_layers}")
    assert diff.max() < 1e-2, diff.max()          # bf16: bit-identical on 2026-09-22 (the rotary-buffer bug gave 0.066)
    assert agree >= 0.99
    # named parameters that lora_targets() will hit exist and are bf16
    from flashnext_train.load import lora_targets
    names = [n for n, _ in ours.named_modules() if n.split(".")[-1] in lora_targets()]
    assert len(names) == 3 * 5 + 1 * 4, names
