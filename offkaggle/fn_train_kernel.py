#!/usr/bin/env python3
"""fn_train_kernel.py — G3 of the single-card model axis (2026-09-22): stage the OFFLINE LoRA training kernel.

One Kaggle session (≤ 12 h, RTX PRO 6000) = one training leg. Cells:
  D   deps bundle (kernel arc3-fn-deps: transformers 5.17 / peft / fla) on sys.path, offline env.
  B   unpack src/flashnext_train, build the PyTorch model from the mounted NVFP4 checkpoint
      (experts packed on the GPU, PLE table in host RAM), tokenizer.
  T   corpus: swift_train.jsonl from dataset arc3-flashnext-sft-corpus; every record = prompt
      (chat template of system+user history with tools, add_generation_prompt) + the assistant turn
      verbatim (<think>…</think> + text + <tool_call>) + <|im_end|>; loss on the assistant tokens only;
      records longer than SEQ_LEN dropped; fixed-seed shuffle; resume skips consumed records.
  R   PEFT LoRA r=8 on the attention + GDN projections; AdamW 1e-4, cosine, warmup 20, micro-batch 1,
      grad-accum 8, gradient checkpointing; adapter + optimizer + state.json saved every SAVE_EVERY
      optimizer steps and at the wall-clock guard; held-out NLL on N_EVAL records at each save.
      Resume: if a mounted dataset carries adapter/ + state.json (--resume <owner/slug>), continue.
Kernel: internet OFF + competition attached (RTX PRO 6000 rule), keith's datasets + model, corpus
dataset, deps kernel; private. Push:  python3 -m kaggle kernels push -p submission/_fn_train/push --accelerator NvidiaRtxPro6000
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "submission/_fn_train/push"
SLUG_DEFAULT = "arc3-fn-train"
OWNER = "ahmedmobasher86"
DEPS_KERNEL = f"{OWNER}/arc3-fn-deps"
CORPUS_DATASET = f"{OWNER}/arc3-flashnext-sft-corpus"
KEITH_DATASETS = ["keithtyser/duck-qwen38-nvfp4-mtp-vllm-smoke-v1", "keithtyser/qwen38-flash-next-vllm-nvfp4-runtime-v1"]
MODEL_SOURCE = "keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1"
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:57e612b484cf3df5026ee4dcc3cb176974b22b2bc0937fb1e16132a8be4cb13c"

DEPS_CELL = r'''
import sys, glob, os, time, json
from pathlib import Path
WORKING_DIR = Path("/kaggle/working")
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"; os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
cands = [c for pat in ("/kaggle/input/*/deps", "/kaggle/input/*/*/deps", "/kaggle/input/*/*/*/deps", "/kaggle/usr/lib/*/*/deps", "/kaggle/usr/lib/*/*/*/deps") for c in sorted(glob.glob(pat))]
if not cands:
    raise RuntimeError("deps bundle not mounted: " + repr(sorted(glob.glob("/kaggle/input/*")) + sorted(glob.glob("/kaggle/usr/lib/*"))))
sys.path.insert(0, cands[0]); print("DEPS on path:", cands[0], flush=True)
import transformers, peft, torch
print(f"DEPS transformers={transformers.__version__} peft={peft.__version__} torch={torch.__version__} cuda={torch.cuda.get_device_name(0)} {torch.cuda.get_device_properties(0).total_memory/2**30:.0f} GiB", flush=True)
CFG = json.loads("""__CFG_JSON__""")
print("CFG", CFG, flush=True)
'''

BUILD_CELL = r'''
import base64, io, tarfile, time, torch
SRC_DIR = WORKING_DIR / "fnsrc"; SRC_DIR.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("__SRC_TAR_B64__")), mode="r:gz") as tf:
    tf.extractall(SRC_DIR)
sys.path.insert(0, str(SRC_DIR))
from flashnext_train.load import build_model, lora_targets
MODEL_DIR = Path("/kaggle/input/models/keithtyser/qwen3-8-flash-next-nvfp4/pytorch/radixark-modelopt-fp4/1")
assert (MODEL_DIR / "config.json").is_file(), MODEL_DIR
t0 = time.time()
model = build_model(MODEL_DIR, experts_device=CFG["experts_device"], device="cuda", log=lambda s: print(s, flush=True))
torch.cuda.synchronize()
print(f"LOAD done in {time.time()-t0:.0f}s | gpu alloc {torch.cuda.memory_allocated()/2**30:.1f} GiB reserved {torch.cuda.memory_reserved()/2**30:.1f} GiB", flush=True)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
IM_END = tok.convert_tokens_to_ids("<|im_end|>"); assert isinstance(IM_END, int) and IM_END >= 0, IM_END
print("TOK im_end", IM_END, "vocab", len(tok), flush=True)
'''

DATA_CELL = r'''
import glob, json, random, time
def _find(name):
    for pat in (f"/kaggle/input/*/{name}", f"/kaggle/input/*/*/{name}", f"/kaggle/input/*/*/*/{name}"):
        hits = sorted(glob.glob(pat))
        if hits: return Path(hits[0])
    raise RuntimeError(f"{name} not mounted under /kaggle/input")
TRAIN_PATH = _find("swift_train.jsonl"); HELD_PATH = _find("swift_heldout.jsonl")
print("DATA", TRAIN_PATH, HELD_PATH, flush=True)

def encode(rec):
    msgs = rec["messages"]; assert msgs[-1]["role"] == "assistant", rec.get("id")
    prompt = tok.apply_chat_template(msgs[:-1], tools=rec.get("tools"), add_generation_prompt=True, tokenize=True, return_dict=False)
    if isinstance(prompt, dict): prompt = prompt["input_ids"]
    prompt = list(prompt)
    answer = tok(msgs[-1]["content"], add_special_tokens=False)["input_ids"] + [IM_END]
    ids = prompt + answer
    return {"ids": ids, "n_prompt": len(prompt), "n_answer": len(answer), "game": rec.get("game"), "id": rec.get("id")}

t0 = time.time()
PREF = CFG.get("objective") == "pref"
CHAT = CFG.get("corpus") == "fr"
if CHAT:
    TRAIN_PATH = _find("fr_train.jsonl"); HELD_PATH = _find("fr_heldout.jsonl"); print("DATA chat corpus", TRAIN_PATH, HELD_PATH, flush=True)
_TK = dict(preserve_thinking=True)
def _ntok(m):
    t = (m.get("content") or "") + (m.get("reasoning_content") or "") + "".join(json.dumps(c["function"]["arguments"]) for c in (m.get("tool_calls") or []))
    return len(tok(t, add_special_tokens=False)["input_ids"]) + 8
def encode_chat(rec):
    """OpenAI-format record (system, user/assistant/tool history, final assistant = target) -> ids, left-truncated:
    system message + the longest suffix of the history that starts at a user message and fits CFG['seq_len']."""
    msgs = rec["messages"]; assert msgs[-1]["role"] == "assistant" and msgs[0]["role"] == "system", rec.get("id")
    sizes = [_ntok(m) for m in msgs]; tools = rec.get("tools")
    budget = CFG["seq_len"] - sizes[0] - sizes[-1] - 1400            # tool schema + template overhead
    start = len(msgs) - 1; acc = 0
    for i in range(len(msgs) - 2, 0, -1):
        if acc + sizes[i] > budget: break
        acc += sizes[i]
        if msgs[i]["role"] == "user": start = i
    if start == len(msgs) - 1: return None                           # not even the current user turn fits
    kept = [msgs[0]] + msgs[start:]
    prompt = tok.apply_chat_template(kept[:-1], tools=tools, add_generation_prompt=True, tokenize=True, return_dict=False, **_TK)
    full = tok.apply_chat_template(kept, tools=tools, add_generation_prompt=False, tokenize=True, return_dict=False, **_TK)
    if isinstance(prompt, dict): prompt = prompt["input_ids"]
    if isinstance(full, dict): full = full["input_ids"]
    prompt, full = list(prompt), list(full)
    if full[:len(prompt)] != prompt:
        STATS["prefix_mismatch"] = STATS.get("prefix_mismatch", 0) + 1; return None
    answer = full[len(prompt):]
    if IM_END in answer: answer = answer[:answer.index(IM_END) + 1]
    else: answer = answer + [IM_END]
    ids = prompt + answer
    return {"ids": ids, "n_prompt": len(prompt), "n_answer": len(answer), "game": rec.get("game"), "id": rec.get("id"), "kept_msgs": len(kept), "of_msgs": len(msgs)}
STATS = {}
if PREF:
    TRAIN_PATH = _find("pref_train.jsonl"); HELD_PATH = _find("pref_heldout.jsonl"); print("DATA pref", TRAIN_PATH, HELD_PATH, flush=True)
train_raw = [json.loads(l) for l in TRAIN_PATH.open()]
held_raw = [json.loads(l) for l in HELD_PATH.open()]
rng = random.Random(CFG["seed"]); order = list(range(len(train_raw))); rng.shuffle(order)
if CHAT:                                                             # weighted order without replacement (Efraimidis-Spirakis): deeper levels + clearing turns first
    order = sorted(range(len(train_raw)), key=lambda i: -(rng.random() ** (1.0 / float(train_raw[i].get("weight", 1.0)))))
    order = order[: CFG.get("max_records") or len(order)]            # a leg only consumes a few hundred long records: do not tokenise 100k-token contexts we will never reach
SEQ_LEN = CFG["seq_len"]
def encode_any(rec, i):
    """SFT record -> example; pref record -> {"c": example, "r": example} (None if either side is too long)."""
    if PREF:
        c, r = encode(rec["chosen"]), encode(rec["rejected"])
        if len(c["ids"]) > SEQ_LEN or len(r["ids"]) > SEQ_LEN: return None
        return {"c": c, "r": r, "ids": c["ids"], "n_prompt": c["n_prompt"], "n_answer": c["n_answer"], "game": rec.get("game"), "idx": i}
    e = encode_chat(rec) if CHAT else encode(rec)
    if e is None or len(e["ids"]) > SEQ_LEN: return None
    e["idx"] = i; return e
train, dropped = [], 0
for i in order:
    e = encode_any(train_raw[i], i)
    if e is None: dropped += 1; continue
    train.append(e)
held = []
hrng = random.Random(CFG["seed"] + 1); hidx = list(range(len(held_raw))); hrng.shuffle(hidx)
for i in hidx:
    e = encode_any(held_raw[i], i)
    if e is not None: held.append(e)
    if len(held) >= CFG["n_eval"]: break
lens = sorted(len(e["ids"]) for e in train)
print(f"DATA train {len(train)} kept / {dropped} dropped (> {SEQ_LEN}) | held {len(held)} | len p50 {lens[len(lens)//2]} p90 {lens[int(len(lens)*0.9)]} max {lens[-1]} | answer p50 {sorted(e['n_answer'] for e in train)[len(train)//2]} | objective {CFG.get('objective', 'sft')} | {time.time()-t0:.0f}s", flush=True)
if CHAT: print("DATA chat stats", STATS, "| kept msgs p50", sorted(e["kept_msgs"] for e in train)[len(train)//2], "of", sorted(e["of_msgs"] for e in train)[len(train)//2], flush=True)
ex = train[0]; print("DATA example tail:", repr(tok.decode(ex["ids"][ex["n_prompt"]:][:80])), "...", repr(tok.decode(ex["ids"][-12:])), flush=True)
if PREF:
    rl = sorted(len(e["r"]["ids"]) for e in train); print(f"DATA rejected len p50 {rl[len(rl)//2]} max {rl[-1]} | rejected answer p50 {sorted(e['r']['n_answer'] for e in train)[len(train)//2]}", flush=True)
'''

TRAIN_CELL = r'''
import glob, json, math, time, gc, shutil, torch
from peft import LoraConfig, get_peft_model, PeftModel
from safetensors.torch import load_file
OUT_DIR = WORKING_DIR / "adapter"; STATE_PATH = WORKING_DIR / "state.json"; OPT_PATH = WORKING_DIR / "optimizer.pt"
T_START = time.time(); WALL_BUDGET = CFG["wall_budget_s"]
# ---- resume?
resume_dir = None
for pat in ("/kaggle/input/*/state.json", "/kaggle/input/*/*/state.json", "/kaggle/input/*/*/*/state.json"):
    hits = [h for h in sorted(glob.glob(pat)) if (Path(h).parent / "adapter" / "adapter_model.safetensors").is_file()]
    if hits: resume_dir = Path(hits[0]).parent; break
state = {"step": 0, "consumed": 0, "elapsed_s": 0.0, "legs": [], "log": []}
model.train(); model.enable_input_require_grads()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
lcfg = LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=0.0, target_modules=lora_targets(), bias="none")
if resume_dir is not None and (resume_dir / "adapter").is_dir():
    state = json.loads((resume_dir / "state.json").read_text())
    pm = PeftModel.from_pretrained(model, str(resume_dir / "adapter"), is_trainable=True)
    print(f"RESUME from {resume_dir}: step {state['step']} consumed {state['consumed']} elapsed {state['elapsed_s']:.0f}s legs {len(state['legs'])}", flush=True)
else:
    pm = get_peft_model(model, lcfg)
    print("FRESH adapter", flush=True)
for n, p in pm.named_parameters():
    if p.requires_grad: p.data = p.data.float()          # LoRA params in fp32 (master weights), base stays bf16
trainable = [p for p in pm.parameters() if p.requires_grad]
LEG_BASE_ELAPSED = float(state.get("elapsed_s", 0.0))
print(f"TRAINABLE {sum(p.numel() for p in trainable)/1e6:.1f}M params in {len(trainable)} tensors", flush=True)
GA = CFG["grad_accum"]; TOTAL_STEPS = math.ceil(len(train) / GA) * CFG["epochs"]
opt = torch.optim.AdamW(trainable, lr=CFG["lr"], weight_decay=0.0, betas=(0.9, 0.95))
if resume_dir is not None and (resume_dir / "optimizer.pt").is_file():
    opt.load_state_dict(torch.load(resume_dir / "optimizer.pt", map_location="cuda")); print("RESUME optimizer state", flush=True)
def lr_at(step):
    if step < CFG["warmup"]: return CFG["lr"] * (step + 1) / CFG["warmup"]
    prog = min(1.0, (step - CFG["warmup"]) / max(1, TOTAL_STEPS - CFG["warmup"]))
    return CFG["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

from torch.utils.checkpoint import checkpoint as _ckpt
_LM_HEAD = pm.base_model.model.lm_head if hasattr(pm, "base_model") else model.lm_head
_INNER = pm.base_model.model.model if hasattr(pm, "base_model") else model.model      # Qwen4ExpModel (text + visual=None)
def _head_ce_chunk(h, tg):
    return torch.nn.functional.cross_entropy(_LM_HEAD(h).float(), tg, reduction="sum")
def loss_of(e, chunk=1024):
    """Mean NLL over the answer tokens. The base model returns hidden states; the LM head + fp32 cross-entropy run
    per 1,024-row checkpointed chunk so only hidden states [n_answer, 2560] are saved for backward — never the
    [n_answer, 248k] logits (v1 OOMed on the full-length fp32 logits; leg 1 crept to 93.7 GiB and OOMed on a long-answer
    record even with answer-only logits, because those logits + their fp32 grad still scaled with n_answer)."""
    ids = torch.tensor([e["ids"]], device="cuda"); n = e["n_answer"]
    out = _INNER(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    hs = out.last_hidden_state[0, -(n + 1):-1]        # rows predict ids[n_prompt:]
    targets = ids[0, -n:]
    assert hs.shape[0] == n, (hs.shape, n)
    tot = 0.0
    for i in range(0, n, chunk):
        tot = tot + _ckpt(_head_ce_chunk, hs[i:i + chunk], targets[i:i + chunk], use_reentrant=False)
    return tot / n

from flashnext_train.pref import pref_weights
BETA, GAMMA = float(CFG.get("beta", 1.0)), float(CFG.get("gamma", 0.3))
@torch.no_grad()
def evaluate():
    """SFT: token-weighted held-out NLL. pref: chosen NLL + pair accuracy (nll_c < nll_r) + mean margin."""
    pm.eval(); tot = 0.0; n = 0; acc = 0; margin = 0.0
    for e in held:
        if PREF:
            nc, nr = float(loss_of(e["c"])), float(loss_of(e["r"]))
            tot += nc * e["n_answer"]; n += e["n_answer"]; acc += int(nc < nr); margin += (nr - nc)
        else:
            tot += float(loss_of(e)) * e["n_answer"]; n += e["n_answer"]
    pm.train()
    if PREF:
        print(f"EVALPREF pair_acc {acc / max(1, len(held)):.3f} margin {margin / max(1, len(held)):.4f} chosen_nll {tot / max(1, n):.4f}", flush=True)
    return tot / max(1, n)

def save(tag):
    t = time.time()
    if OUT_DIR.exists(): shutil.rmtree(OUT_DIR)
    pm.save_pretrained(str(OUT_DIR)); torch.save(opt.state_dict(), OPT_PATH)
    state["elapsed_s"] = LEG_BASE_ELAPSED + (time.time() - T_START)
    STATE_PATH.write_text(json.dumps(state))
    print(f"SAVE {tag} step {state['step']} consumed {state['consumed']} in {time.time()-t:.0f}s", flush=True)

print(f"TRAIN total_steps {TOTAL_STEPS} ga {GA} start_step {state['step']} records {len(train)}", flush=True)
# ---- PROFILE: forward-only time per module class on the median-length record (synchronised hooks), two
# passes: the first pays triton/fla kernel compiles, the second is the steady state that sets the epoch cost.
if CFG.get("profile"):
    import collections
    _median = sorted([e["c"] for e in train] if PREF else train, key=lambda e: len(e["ids"]))[len(train) // 2]
    _classes = ("NVFP4Experts", "Qwen4ExpTextAttention", "Qwen4ExpTextQSAIndexer", "Qwen4ExpTextGatedDeltaNet", "Qwen4ExpTextMLP",
                "Qwen4ExpTextPLELayer", "Qwen4ExpTextSparseMoeBlock", "Qwen4ExpTextGatedResidual", "Qwen4ExpTextTopKRouter")
    for _pass in ("cold", "warm"):
        _acc = collections.defaultdict(float); _st = {}; _hooks = []
        for _n, _m in pm.named_modules():
            _c = type(_m).__name__
            if _c in _classes or _n.endswith("lm_head") or _n.endswith("embed_tokens"):
                _key = _c if _c in _classes else _n.split(".")[-1]
                def _pre(mod, inp, key=_key): torch.cuda.synchronize(); _st[id(mod)] = time.time()
                def _post(mod, inp, out, key=_key): torch.cuda.synchronize(); _acc[key] += time.time() - _st.pop(id(mod))
                _hooks += [_m.register_forward_pre_hook(_pre), _m.register_forward_hook(_post)]
        pm.eval(); torch.cuda.synchronize(); _t = time.time()
        with torch.no_grad(): _l = loss_of(_median)
        torch.cuda.synchronize(); _tot = time.time() - _t
        for _h in _hooks: _h.remove()
        pm.train(); gc.collect(); torch.cuda.empty_cache()
        print(f"PROFILE {_pass} seq={len(_median['ids'])} total_s={_tot:.1f} " + " ".join(f"{k}={v:.1f}" for k, v in sorted(_acc.items(), key=lambda kv: -kv[1])), flush=True)
# ---- G2 memory probe: one forward+backward on the LONGEST kept record (the training peak), no optimizer step
_longest = max(train, key=lambda e: len(e["ids"]))
if PREF: _longest = max([e["c"] for e in train] + [e["r"] for e in train], key=lambda e: len(e["ids"]))
torch.cuda.reset_peak_memory_stats(); gc.collect(); torch.cuda.empty_cache(); _t = time.time()
try:
    _loss = loss_of(_longest); _loss.backward(); torch.cuda.synchronize()
    print(f"MEMORY seq={len(_longest['ids'])} ok=True loss={float(_loss):.4f} step_s={time.time()-_t:.1f} peak_gib={torch.cuda.max_memory_allocated()/2**30:.1f} reserved_gib={torch.cuda.memory_reserved()/2**30:.1f} total_gib={torch.cuda.get_device_properties(0).total_memory/2**30:.1f}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"MEMORY seq={len(_longest['ids'])} ok=False error={repr(exc)[:300]} peak_gib={torch.cuda.max_memory_allocated()/2**30:.1f}", flush=True); raise
finally:
    opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
if CFG.get("max_steps"):
    TOTAL_STEPS = min(TOTAL_STEPS, state["step"] + CFG["max_steps"]); print(f"SMOKE max_steps -> total_steps {TOTAL_STEPS}", flush=True)
ev = evaluate(); state["log"].append({"step": state["step"], "held_nll": ev}); print(f"EVAL step {state['step']} held_nll {ev:.4f}", flush=True)
state["legs"].append({"start_step": state["step"], "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
opt.zero_grad(set_to_none=True); micro = 0; run_loss = 0.0; run_tok = 0; run_pref = 0.0; run_margin = 0.0; run_acc = 0; t_log = time.time(); stop = False
pos = state["consumed"] % len(train)
while state["step"] < TOTAL_STEPS and not stop:
    e = train[pos]; pos = (pos + 1) % len(train); state["consumed"] += 1
    try:
        if PREF:
            with torch.no_grad(): n_r0 = float(loss_of(e["r"]))
            loss = loss_of(e["c"]); n_c0 = float(loss)
            w_c, w_r, pref_term, s_pref = pref_weights(n_c0, n_r0, BETA, GAMMA)
            (w_c * loss / GA).backward(); del loss
            loss_r = loss_of(e["r"]); (w_r * loss_r / GA).backward(); del loss_r
            loss = torch.tensor(n_c0 + BETA * pref_term)
            run_pref += pref_term; run_margin += (n_r0 - n_c0); run_acc += int(n_c0 < n_r0)
        else:
            loss = loss_of(e)
            (loss / GA).backward()
    except torch.cuda.OutOfMemoryError:
        state.setdefault("oom_skipped", []).append({"idx": e["idx"], "len": len(e["ids"]), "n_answer": e["n_answer"], "step": state["step"]})
        loss = None
        for _ in range(2):
            torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache()
        print(f"OOM record idx={e['idx']} len={len(e['ids'])} n_answer={e['n_answer']} at step {state['step']} -> skipped (total skipped {len(state['oom_skipped'])}) | after cleanup alloc {torch.cuda.memory_allocated()/2**30:.1f} GiB reserved {torch.cuda.memory_reserved()/2**30:.1f} GiB", flush=True)
        if torch.cuda.memory_allocated() / 2**30 > 80:            # leg 1 of the pref lane: 21 consecutive OOMs at 93.7 GiB allocated = a leaked graph, not a long record
            opt.zero_grad(set_to_none=True); micro = 0; run_loss = 0.0; run_tok = 0; run_pref = 0.0; run_margin = 0.0; run_acc = 0
            for _ in range(2):
                torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache()
            print(f"OOM cleanup: dropped the partial accumulation; alloc now {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
        if len(state["oom_skipped"]) > 20:
            raise
        continue
    run_loss += float(loss); run_tok += e["n_answer"]; micro += 1
    if micro % GA == 0:
        for g in opt.param_groups: g["lr"] = lr_at(state["step"])
        torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step(); opt.zero_grad(set_to_none=True); state["step"] += 1
        if state["step"] % CFG["log_every"] == 0:
            dt = time.time() - t_log
            _n = GA * CFG["log_every"]
            extra = f" pref {run_pref/_n:.4f} margin {run_margin/_n:.4f} pair_acc {run_acc/_n:.2f}" if PREF else ""
            print(f"STEP {state['step']}/{TOTAL_STEPS} loss {run_loss/_n:.4f}{extra} lr {lr_at(state['step']):.2e} ans_tok/s {run_tok/dt:.0f} peak {torch.cuda.max_memory_allocated()/2**30:.1f} alloc {torch.cuda.memory_allocated()/2**30:.1f} GiB elapsed {time.time()-T_START:.0f}s", flush=True)
            gc.collect(); torch.cuda.empty_cache()
            state["log"].append({"step": state["step"], "loss": run_loss / _n, **({"pref": run_pref / _n, "margin": run_margin / _n, "pair_acc": run_acc / _n} if PREF else {})}); run_loss = 0.0; run_tok = 0; run_pref = 0.0; run_margin = 0.0; run_acc = 0; t_log = time.time()
        if state["step"] % CFG["save_every"] == 0:
            ev = evaluate(); state["log"].append({"step": state["step"], "held_nll": ev}); print(f"EVAL step {state['step']} held_nll {ev:.4f}", flush=True); save("periodic")
    if time.time() - T_START > WALL_BUDGET: stop = True
if micro % GA != 0:
    print(f"partial accumulation of {micro % GA} micro-batches discarded at stop", flush=True); opt.zero_grad(set_to_none=True)
ev = evaluate(); state["log"].append({"step": state["step"], "held_nll": ev}); print(f"EVAL step {state['step']} held_nll {ev:.4f}", flush=True)
state["legs"][-1].update({"end_step": state["step"], "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stopped_by": "wall" if stop else "done"})
save("final")
print(f"LEG DONE step {state['step']}/{TOTAL_STEPS} stopped_by {'wall' if stop else 'done'} elapsed {time.time()-T_START:.0f}s", flush=True)
'''


def _cell(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": src.splitlines(keepends=True)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default=None, help="previous leg: 'kernel:owner/slug' (its output via kernel_sources) or a dataset owner/slug holding adapter/ + state.json + optimizer.pt")
    ap.add_argument("--slug", default=SLUG_DEFAULT, help="kernel slug for this leg (one slug per leg; a kernel cannot consume its own output)")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--experts-device", default="cuda")
    ap.add_argument("--wall-budget-s", type=int, default=int(10.5 * 3600))
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke mode: stop after this many optimizer steps this leg (0 = no cap)")
    ap.add_argument("--profile", action="store_true", help="forward-only per-module timing on the median record before training")
    ap.add_argument("--objective", choices=("sft", "pref"), default="sft", help="pref = outcome-contrastive pairs (pref_train.jsonl), see flashnext_train/pref.py")
    ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--gamma", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--corpus", choices=("swift", "fr"), default="swift", help="fr = chat-format records harvested from our Franzen-stack runs (fr_train.jsonl), left-truncated to seq_len")
    ap.add_argument("--corpus-dataset", default=None, help="extra dataset owner/slug holding the corpus files")
    ap.add_argument("--grad-accum", type=int, default=8); ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--max-records", type=int, default=0); ap.add_argument("--n-eval", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = {"seed": 20260922, "seq_len": a.seq_len, "experts_device": a.experts_device, "wall_budget_s": a.wall_budget_s,
           "lora_r": 8, "lora_alpha": 32, "lr": a.lr, "warmup": a.warmup, "grad_accum": a.grad_accum, "epochs": a.epochs, "corpus": a.corpus, "max_records": a.max_records,
           "log_every": 1 if a.grad_accum <= 2 else 5, "save_every": a.save_every, "n_eval": a.n_eval or (16 if a.max_steps else 64), "max_steps": a.max_steps, "profile": bool(a.profile), "objective": a.objective, "beta": a.beta, "gamma": a.gamma}
    SLUG = a.slug; OUT = REPO / f"submission/_fn_train/push_{SLUG}" if SLUG != SLUG_DEFAULT else REPO / "submission/_fn_train/push"
    resume_kernel = a.resume[len("kernel:"):] if a.resume and a.resume.startswith("kernel:") else None
    datasets = KEITH_DATASETS + [CORPUS_DATASET] + ([a.corpus_dataset] if a.corpus_dataset else []) + ([a.resume] if a.resume and not resume_kernel else [])
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(REPO / "src/flashnext_train", arcname="flashnext_train", filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith("test_nvfp4.py") else ti)
    src_b64 = base64.b64encode(buf.getvalue()).decode()
    cells = [_cell(DEPS_CELL.replace("__CFG_JSON__", json.dumps(cfg))), _cell(BUILD_CELL.replace("__SRC_TAR_B64__", src_b64)), _cell(DATA_CELL), _cell(TRAIN_CELL)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{SLUG}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    meta = {"id": f"{OWNER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": datasets, "kernel_sources": [DEPS_KERNEL] + ([resume_kernel] if resume_kernel else []), "competition_sources": ["arc-prize-2026-arc-agi-3"],
            "model_sources": [MODEL_SOURCE], "docker_image": DOCKER, "machine_shape": "NvidiaRtxPro6000"}
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"staged": str(OUT), "cfg": cfg, "src_tar_kb": len(src_b64) // 1024, "metadata": meta}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
