#!/usr/bin/env python3
"""franzen_variant_kernel.py — read/compose variants of the attested Franzen M2 copy (2026-10-03).

Base: submission/_absorb_arc3-absorb-franzen/push (byte copy, code-cell sha in ATTEST.json). Variants change
ONLY the non-submission branch of the customization cell (and, for --model-dir, the MODEL_DIR constant), so
the scored path of the copy is never touched by a read kernel.
  --pub25            play all 25 public games with the scored regime's stream-time per game:
                     demo_excluded_games = [] and max_runtime_s_per_game = 532*60 * concurrency // 110
                     (his own commented formula) -> ~121 min of play with 10 active streams.
  --model-dir PATH   point MODEL_DIR at an assembled checkpoint (LoRA-merged attention shards overlay);
                     an assemble cell is inserted before the launcher (see --overlay-kernel).
Usage: python3 offkaggle/franzen_variant_kernel.py --slug arc3-franzen-pub25 --pub25
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "submission/_absorb_arc3-absorb-franzen/push"

DEMO_OLD = "demo_excluded_games = [] if TRUE_SUBMISSION else ['bp35', 'cd82', 'cn04', 'dc22', 'g50t', 'ka59', 'lf52', 'ls20', 'm0r0', 's5i5', 'sk48', 'sp80', 'su15', 'tn36', 'wa30']"
DEMO_NEW = "demo_excluded_games = []   # pub25 read: all 25 public games (franzen_variant_kernel.py)"
RT_OLD = "        bm.solver.max_runtime_s_per_game = 25*60 #532*60 * bm.solver.concurrency // 110"
RT_NEW = "        bm.solver.max_runtime_s_per_game = 532*60 * bm.solver.concurrency // 110   # pub25 read: the scored regime's stream-time per game"


ASSEMBLE_CELL = r'''
# ---- LoRA-merged target checkpoint, assembled on local disk (franzen_variant_kernel.py --adapter-dataset)
# The Intel AutoRound checkpoint keeps self_attn / linear_attn projections as plain float tensors (".weight");
# our adapter touches exactly those. Shards holding a target are rewritten with W + (alpha/r) B A; every other
# file is symlinked from the mount. The launcher checks the quantization config + tokenizer only.
import glob as _g, json as _j, os as _o, re as _re, time as _t
from pathlib import Path as _P
import torch as _torch
from safetensors import safe_open as _safe_open
from safetensors.torch import load_file as _load_file, save_file as _save_file
_ad = [_P(c) for pat in ("/kaggle/input/*/adapter", "/kaggle/input/*/*/adapter", "/kaggle/input/*/*/*/adapter") for c in sorted(_g.glob(pat))]
assert _ad, "adapter dataset not mounted: " + repr(sorted(_g.glob("/kaggle/input/*/*")))
_ADAPTER = _ad[0]; _cfg = _j.loads((_ADAPTER / "adapter_config.json").read_text()); _scale = float(_cfg["lora_alpha"]) / float(_cfg["r"])
_raw = _load_file(str(_ADAPTER / "adapter_model.safetensors")); _pairs = {}
for _k, _v in _raw.items():
    _m = _re.match(r"^base_model\.model\.(.+)\.lora_(A|B)\.weight$", _k); assert _m, _k
    _pairs.setdefault(_m.group(1) + ".weight", {})[_m.group(2)] = _v.float()
_SRC = _P(MODEL_DIR); _DST = _P("/kaggle/tmp/model_tuned"); _DST.mkdir(parents=True, exist_ok=True)
_index = _j.loads((_SRC / "model.safetensors.index.json").read_text())["weight_map"]
_missing = [n for n in _pairs if n not in _index]; assert not _missing, (len(_missing), _missing[:3])
_shards = sorted({_index[n] for n in _pairs}); _t0 = _t.time(); _n = 0; _maxrel = 0.0
for _f in sorted(_o.listdir(_SRC)):
    if _f in _shards: continue
    _d = _DST / _f
    if not _d.exists(): _o.symlink(_SRC / _f, _d)
for _sh in _shards:
    with _safe_open(str(_SRC / _sh), framework="pt", device="cpu") as _fh:
        _meta = _fh.metadata(); _tens = {k: _fh.get_tensor(k) for k in _fh.keys()}
    for _name in [n for n in _pairs if _index[n] == _sh]:
        _w = _tens[_name]; assert _w.is_floating_point(), (_name, _w.dtype)
        _delta = _scale * (_pairs[_name]["B"] @ _pairs[_name]["A"]); assert _delta.shape == _w.shape, (_name, tuple(_delta.shape), tuple(_w.shape))
        _maxrel = max(_maxrel, float(_delta.abs().max() / (_w.float().abs().max() + 1e-12)))
        _tens[_name] = (_w.float() + _delta).to(_w.dtype).contiguous(); _n += 1
    _save_file(_tens, str(_DST / _sh), metadata=_meta); del _tens
    print(f"TUNED shard {_sh} rewritten ({_t.time()-_t0:.0f}s)", flush=True)
assert _n == len(_pairs), (_n, len(_pairs))
_state = _j.loads((_ADAPTER.parent / "state.json").read_text()) if (_ADAPTER.parent / "state.json").is_file() else {}
print(f"TUNED_MODEL {_DST}: {_n} tensors merged in {len(_shards)} shards (scale {_scale}, max delta/weight {_maxrel:.4f}), adapter step {_state.get('step')} from {_ADAPTER} in {_t.time()-_t0:.0f}s", flush=True)
MODEL_DIR = str(_DST)
'''


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--pub25", action="store_true")
    ap.add_argument("--adapter-dataset", default=None, help="owner/slug of a dataset holding adapter/ (+ state.json): merge it into the target checkpoint at kernel start")
    a = ap.parse_args(argv)
    out = REPO / f"submission/_absorb_arc3-absorb-franzen/push_{a.slug}"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SRC, out)
    nb_path = next(out.glob("*.ipynb")); nb = json.loads(nb_path.read_text()); changes = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if a.pub25 and DEMO_OLD in s:
            assert RT_OLD in s, "runtime line not found"
            s = s.replace(DEMO_OLD, DEMO_NEW).replace(RT_OLD, RT_NEW); changes += ["demo_excluded_games", "max_runtime_s_per_game"]
            c["source"] = s.splitlines(keepends=True)
    assert not a.pub25 or len(changes) == 2, changes
    if a.adapter_dataset:
        code_idx = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
        launcher_i = code_idx[5]
        assert "Paste this entire file into the launcher cell" in "".join(nb["cells"][launcher_i]["source"])[:200], "launcher cell not where expected"
        nb["cells"].insert(launcher_i, {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": ASSEMBLE_CELL.splitlines(keepends=True)})
        changes.append(f"assemble cell before the launcher (adapter {a.adapter_dataset})")
    new_path = out / f"{a.slug}.ipynb"; nb_path.unlink(); new_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    meta = json.loads((out / "kernel-metadata.json").read_text())
    meta.update({"id": f"ahmedmobasher86/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "is_private": True})
    if a.adapter_dataset:
        meta["dataset_sources"] = list(meta.get("dataset_sources", [])) + [a.adapter_dataset]
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    attest = {"base": "dfranzen/arc-agi-3-milestone-2-solution", "base_code_cell_sha256": json.loads((SRC.parent / "ATTEST.json").read_text()).get("code_cell_sha256"),
              "changes": changes, "file_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(), "purpose": "public-25 read, not for submission"}
    (out.parent / f"VARIANT_{a.slug}.json").write_text(json.dumps(attest, indent=1) + "\n")
    print(json.dumps(attest, indent=1)); print("staged", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
