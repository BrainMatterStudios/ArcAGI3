#!/usr/bin/env python3
"""fn_parity_kernel.py — G1/G2 of the single-card model axis (2026-09-22): stage a Kaggle training kernel.

Cells (in order):
  0-2  the flown kernel's own boot cells (profile env, bundle discovery, setup commands) -> keith's vLLM
       serves the pinned NVFP4 checkpoint exactly as live (the `arc-agi` wheel install cell is dropped).
  R    reference capture: for N held-out corpus prompts (embedded), greedy 96-token continuations with
       per-token logprobs from vLLM (temperature 0), plus the prompt token count from /tokenize.
  T    teardown (the bundle's own teardown command) and a free-memory check.
  P    put the OFFLINE deps bundle (kernel arc3-fn-deps: transformers==5.17.0 peft fla) on sys.path; unpack our
       src/flashnext_train; build the PyTorch model from the SAME mounted checkpoint (experts packed on
       the GPU, PLE table in host RAM); teacher-force prompt+continuation; compare logprobs -> PARITY line.
  G2   PEFT LoRA r=8 on the attention targets, one training step at seq 4096 then 8192 with gradient
       checkpointing; PEAK memory and step time -> MEMORY line. Never saves weights (20 GB output cap).
Kernel: internet OFF + competition attached (the only way Kaggle grants the RTX PRO 6000; v1 on 09-22 got 2x T4
with internet on and no competition), keith's two datasets + model mounted, 12 h cap, private.
Push with:  python3 -m kaggle kernels push -p submission/_fn_parity/push --accelerator NvidiaRtxPro6000
Usage:  python3 offkaggle/fn_parity_kernel.py   # stages submission/_fn_parity/push (push needs Ahmed's go)
"""
from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC_NB = REPO / "submission/_keith_copy/push/arc3-keith-copy.ipynb"
OUT = REPO / "submission/_fn_parity/push"
SLUG = "arc3-fn-parity"
DEPS_KERNEL = "ahmedmobasher86/arc3-fn-deps"   # CPU kernel, internet on: submission/_fn_deps
N_PROMPTS = 5
MAX_NEW = 96

PIP_CELL = r"""
import sys, glob, os, time
# OFFLINE: the RTX PRO 6000 only comes with the competition attached, and competition data => no internet
# (July recipe, memory arcagi3-kaggle-27b-lora-works). transformers 5.17 + peft + fla come from the CPU
# deps kernel ahmedmobasher86/arc3-fn-deps (kernel_sources), built with internet on.
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
cands = [c for pat in ("/kaggle/input/*/deps", "/kaggle/input/*/*/deps", "/kaggle/input/*/*/*/deps", "/kaggle/usr/lib/*/*/deps", "/kaggle/usr/lib/*/*/*/deps") for c in sorted(glob.glob(pat))]
if not cands:
    raise RuntimeError("deps bundle not mounted: " + repr(sorted(glob.glob("/kaggle/input/*")) + sorted(glob.glob("/kaggle/usr/lib/*"))))
sys.path.insert(0, cands[0]); print("DEPS on path:", cands[0], flush=True)
import transformers, peft, torch
print(f"PIP transformers={transformers.__version__} peft={peft.__version__} torch={torch.__version__}", flush=True)
"""

REF_CELL = r'''
import json, time, base64, urllib.request
SETUP = json.loads(SETUP_ENV_PATH.read_text())
BASE_URL = SETUP["LOCAL_ANALYZER_BASE_URL"].rstrip("/")
MODEL_ID = SETUP["LOCAL_ANALYZER_MODEL_ID"]
PROMPTS = json.loads(base64.b64decode("__PROMPTS_B64__").decode("utf-8"))
print(f"REF base_url={BASE_URL} model={MODEL_ID} prompts={len(PROMPTS)}", flush=True)

def post(path, payload, timeout=600):
    req = urllib.request.Request(f"{BASE_URL}{path}", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

ref = []
for i, rec in enumerate(PROMPTS):
    msgs = [m for m in rec["messages"] if m["role"] != "assistant"]
    t0 = time.time()
    out = post("/chat/completions", {"model": MODEL_ID, "messages": msgs, "tools": rec["tools"], "temperature": 0.0, "top_p": 1.0,
                                     "max_tokens": __MAX_NEW__, "logprobs": True, "top_logprobs": 1,
                                     "return_tokens_as_token_ids": True, "chat_template_kwargs": {"enable_thinking": True}})
    ch = out["choices"][0]
    content = ch["logprobs"]["content"] or []
    toks = []
    for c in content:
        t = c["token"]
        tid = int(t.split(":", 1)[1]) if isinstance(t, str) and t.startswith("token_id:") else None
        toks.append({"id": tid, "token": t, "logprob": c["logprob"]})
    try:
        tk = post("/tokenize", {"model": MODEL_ID, "messages": msgs, "tools": rec["tools"], "add_generation_prompt": True})
        prompt_tokens = tk.get("count"); prompt_ids = tk.get("tokens")
    except Exception as exc:
        prompt_tokens, prompt_ids = out.get("usage", {}).get("prompt_tokens"), None
        print(f"REF tokenize endpoint unavailable ({exc!r}); using usage.prompt_tokens", flush=True)
    ref.append({"id": rec["id"], "game": rec["game"], "prompt_tokens": prompt_tokens, "prompt_ids": prompt_ids,
                "finish_reason": ch.get("finish_reason"), "continuation": toks, "reasoning_chars": len(ch["message"].get("reasoning") or ch["message"].get("reasoning_content") or ""),
                "usage": out.get("usage"), "seconds": round(time.time() - t0, 1)})
    print(f"REF {i} {rec['game']} prompt_tokens={prompt_tokens} cont={len(toks)} ids={sum(t['id'] is not None for t in toks)} {time.time()-t0:.0f}s", flush=True)
(WORKING_DIR / "vllm_ref.json").write_text(json.dumps(ref))
print("REF saved", flush=True)
'''

TEARDOWN_CELL = r'''
import subprocess, json, time
env = _command_env()
for command in json.loads((BUNDLE_DIR / "teardown_commands.json").read_text()):
    print(f"teardown: {command}", flush=True)
    subprocess.run(command, shell=True, check=False, cwd=WORKING_DIR, env=env)
time.sleep(10)
print(subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
'''

PARITY_CELL = r'''
import base64, io, tarfile, json, time, math, sys, os, gc
import torch
SRC_DIR = WORKING_DIR / "fnsrc"; SRC_DIR.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("__SRC_TAR_B64__")), mode="r:gz") as tf:
    tf.extractall(SRC_DIR)
sys.path.insert(0, str(SRC_DIR))
from flashnext_train.load import build_model, lora_targets
MODEL_DIR = Path("/kaggle/input/models/keithtyser/qwen3-8-flash-next-nvfp4/pytorch/radixark-modelopt-fp4/1")
assert (MODEL_DIR / "config.json").is_file(), MODEL_DIR
t0 = time.time()
model = build_model(MODEL_DIR, experts_device="cuda", device="cuda", log=lambda s: print(s, flush=True))
torch.cuda.synchronize()
print(f"LOAD done in {time.time()-t0:.0f}s | gpu alloc {torch.cuda.memory_allocated()/2**30:.1f} GiB reserved {torch.cuda.memory_reserved()/2**30:.1f} GiB", flush=True)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
ref = json.loads((WORKING_DIR / "vllm_ref.json").read_text())
PROMPTS = {r["id"]: r for r in json.loads(base64.b64decode("__PROMPTS_B64__").decode("utf-8"))}
agree = total = 0; abs_dlp = []; nll_ours = []; rows = []
for r in ref:
    rec = PROMPTS[r["id"]]
    msgs = [m for m in rec["messages"] if m["role"] != "assistant"]
    ids = tok.apply_chat_template(msgs, tools=rec["tools"], add_generation_prompt=True, tokenize=True, return_dict=False)
    if isinstance(ids, dict): ids = ids["input_ids"]
    ids = list(ids)
    cont = [t["id"] for t in r["continuation"] if t["id"] is not None]
    if not cont:
        print(f"PARITY {r['game']}: no token ids in reference; skipping", flush=True); continue
    tok_match = (r["prompt_tokens"] == len(ids))
    full = torch.tensor([ids + cont], device="cuda")
    with torch.no_grad():
        logits = model(input_ids=full, attention_mask=torch.ones_like(full)).logits[0].float()
    lp = torch.log_softmax(logits[len(ids) - 1: len(ids) - 1 + len(cont)], dim=-1)
    ours = lp[torch.arange(len(cont)), torch.tensor(cont, device="cuda")]
    top1 = lp.argmax(-1).tolist()
    a = sum(int(p == c) for p, c in zip(top1, cont)); agree += a; total += len(cont)
    d = [abs(float(o) - t["logprob"]) for o, t in zip(ours.tolist(), [x for x in r["continuation"] if x["id"] is not None])]
    abs_dlp += d; nll_ours += (-ours).tolist()
    rows.append({"game": r["game"], "prompt_len_ours": len(ids), "prompt_len_vllm": r["prompt_tokens"], "tok_match": tok_match, "n": len(cont), "top1_agree": a / len(cont), "mean_abs_dlp": sum(d) / len(d)})
    print(f"PARITY {r['game']} prompt {len(ids)} vs {r['prompt_tokens']} | top1 {a}/{len(cont)} | mean|dlp| {sum(d)/len(d):.3f} | our NLL {sum((-ours).tolist())/len(cont):.3f}", flush=True)
    del logits, lp; gc.collect(); torch.cuda.empty_cache()
summary = {"top1_agreement": agree / max(1, total), "mean_abs_dlp": sum(abs_dlp) / max(1, len(abs_dlp)), "tokens": total, "rows": rows,
           "gpu_alloc_gib": torch.cuda.memory_allocated() / 2**30, "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30}
(WORKING_DIR / "parity.json").write_text(json.dumps(summary, indent=1))
print("PARITY SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
'''

G2_CELL = r'''
import time, json, torch, gc
from peft import LoraConfig, get_peft_model
from flashnext_train.load import lora_targets
model.train()
model.gradient_checkpointing_enable()
cfg = LoraConfig(r=8, lora_alpha=32, lora_dropout=0.0, target_modules=lora_targets(), bias="none")
pm = get_peft_model(model, cfg)
n_tr = sum(p.numel() for p in pm.parameters() if p.requires_grad); print(f"G2 trainable params {n_tr/1e6:.1f}M", flush=True)
opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-4)
results = {}
for seq in (4096, 8192):
    try:
        torch.cuda.reset_peak_memory_stats(); gc.collect(); torch.cuda.empty_cache()
        ids = torch.randint(1000, 200000, (1, seq), device="cuda")
        t0 = time.time()
        out = pm(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)
        out.loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize()
        results[seq] = {"ok": True, "loss": float(out.loss), "step_s": round(time.time() - t0, 1), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    except Exception as exc:  # noqa: BLE001
        results[seq] = {"ok": False, "error": repr(exc)[:300]}
    print(f"MEMORY seq={seq} {json.dumps(results[seq])}", flush=True)
    del ids; gc.collect(); torch.cuda.empty_cache()
(WORKING_DIR / "g2.json").write_text(json.dumps(results, indent=1))
print("G2 DONE", flush=True)
'''


def _cell(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": src.splitlines(keepends=True)}


def main() -> int:
    nb = json.loads(SRC_NB.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    boot = [code[0], code[2], code[3]]                  # profile env, bundle discovery, setup commands (vLLM boots)
    # prompts: held-out records, one per game, shortest first (parity speed)
    recs = [json.loads(l) for l in (REPO / "scratchpad/turn_corpus/swift_heldout.jsonl").open()]
    by_game: dict[str, list] = {}
    for r in recs:
        by_game.setdefault(r["game"], []).append(r)
    picks = [sorted(v, key=lambda r: len(json.dumps(r)))[0] for _, v in sorted(by_game.items())][:N_PROMPTS]
    prompts_b64 = base64.b64encode(json.dumps(picks).encode()).decode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(REPO / "src/flashnext_train", arcname="flashnext_train", filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith("test_nvfp4.py") else ti)
    src_b64 = base64.b64encode(buf.getvalue()).decode()
    cells = boot + [_cell(REF_CELL.replace("__PROMPTS_B64__", prompts_b64).replace("__MAX_NEW__", str(MAX_NEW))),
                    _cell(TEARDOWN_CELL), _cell(PIP_CELL),
                    _cell(PARITY_CELL.replace("__SRC_TAR_B64__", src_b64).replace("__PROMPTS_B64__", prompts_b64)),
                    _cell(G2_CELL)]
    nb["cells"] = cells
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{SLUG}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    meta = json.loads((SRC_NB.parent / "kernel-metadata.json").read_text())
    owner = meta["id"].split("/")[0]
    meta.update({"id": f"{owner}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "enable_internet": False,
                 "competition_sources": ["arc-prize-2026-arc-agi-3"], "kernel_sources": [DEPS_KERNEL], "is_private": True})
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"staged": str(OUT), "prompts": [(p["game"], len(json.dumps(p))) for p in picks], "src_tar_kb": len(src_b64) // 1024,
                      "cells": len(cells), "metadata": meta}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
