import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("safetensors")


def test_merge_matches_peft(tmp_path):
    from safetensors.torch import load_file, save_file
    from peft import LoraConfig, get_peft_model
    from torch import nn
    from flashnext_train.merge import merge_into_snapshot, sha256_file

    class Blk(nn.Module):
        def __init__(s): super().__init__(); s.q_proj = nn.Linear(8, 8, bias=False); s.in_proj_qkv = nn.Linear(8, 16, bias=False); s.gate = nn.Linear(8, 4, bias=False)
    class M(nn.Module):
        def __init__(s):
            super().__init__(); s.model = nn.Module(); s.model.language_model = nn.Module(); s.model.language_model.layers = nn.ModuleList([Blk(), Blk()])
        def forward(s, x): return x
    torch.manual_seed(0)
    base = M().to(torch.bfloat16)
    sd = {k: v.clone() for k, v in base.state_dict().items()}
    # snapshot in the served naming: two bf16 shards + index + manifest
    snap = tmp_path / "snap"; snap.mkdir()
    keys = sorted(sd); half = len(keys) // 2; wm = {}; rows = []
    for i, chunk in enumerate((keys[:half], keys[half:]), start=1):
        fn = f"model-bf16-{i:05d}.safetensors"; save_file({k: sd[k] for k in chunk}, str(snap / fn), metadata={"format": "pt"})
        wm.update({k: fn for k in chunk}); rows.append({"path": fn, "size": (snap / fn).stat().st_size, "sha256": sha256_file(snap / fn)})
    (snap / "other.bin").write_bytes(b"x" * 10); rows.append({"path": "other.bin", "size": 10, "sha256": sha256_file(snap / "other.bin")})
    (snap / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (snap / "MODEL_MANIFEST.json").write_text(json.dumps({"repo": "x", "revision": "y", "files": rows, "total_bytes": sum(r["size"] for r in rows)}))
    # adapter with non-trivial weights
    import copy
    pm = get_peft_model(copy.deepcopy(base), LoraConfig(r=2, lora_alpha=8, target_modules=["q_proj", "in_proj_qkv"], bias="none"))
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_" in n: p.copy_(torch.randn_like(p) * 0.3)
    ad = tmp_path / "adapter"; pm.save_pretrained(str(ad))
    expected = pm.merge_and_unload().state_dict()
    out = tmp_path / "out"
    attest = merge_into_snapshot(snap, ad, out, log=lambda s: None)
    merged = {}
    for fn in sorted(out.glob("model-bf16-*.safetensors")): merged.update(load_file(str(fn)))
    assert set(merged) == set(sd)
    for k in sd:
        assert torch.equal(merged[k], expected[k]), k
    assert not torch.equal(merged["model.language_model.layers.0.q_proj.weight"], sd["model.language_model.layers.0.q_proj.weight"])
    assert torch.equal(merged["model.language_model.layers.0.gate.weight"], sd["model.language_model.layers.0.gate.weight"])
    man = json.loads((out / "MODEL_MANIFEST.json").read_text())
    assert [r["path"] for r in man["files"]] == [r["path"] for r in rows]
    assert man["files"][2]["sha256"] == rows[2]["sha256"] and man["files"][0]["sha256"] == sha256_file(out / rows[0]["path"])
    assert man["total_bytes"] == sum(r["size"] for r in man["files"]) == attest["total_bytes"]
    assert attest["manifest_sha256"] == sha256_file(out / "MODEL_MANIFEST.json") and attest["lora_targets"] == 4 and attest["scaling"] == 4.0
