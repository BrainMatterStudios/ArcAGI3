#!/usr/bin/env python3
"""build_pref_corpus.py — outcome-contrastive pairs from our own Flash-Next trajectories (2026-09-26).

Signal the SFT recipe lacked: what NOT to do. For every (game, level):
  rejected = a FATAL turn — the executed turn immediately before a GAME_OVER in the same life (the action
             that killed the life; for timer games the last action before the timer ran out);
  chosen   = a turn from a life that went on to CLEAR that level (turns that produced the clear weighted 3x).
Pairs are matched by game + level (same task, same brain, different prompts — an outcome-contrastive
objective, not same-prompt DPO). Fatal turns per key capped (sp80/tn36 timer deaths would otherwise be 28 %
of all pairs). Held-out games (the SFT split) -> pref_heldout.jsonl for pair accuracy. Same message format
as swift_train.jsonl (export_sft_swift.SYSTEM / TOOLS, assistant = <think>…</think> + text + tool_call markup).
Usage: python3 scripts/build_pref_corpus.py   -> scratchpad/turn_corpus/pref_{train,heldout}.jsonl + pref_manifest.json
"""
from __future__ import annotations
import collections, json, os, random, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from export_sft_swift import SYSTEM, TOOLS, MAX_CHARS  # noqa: E402

BRAIN = "Qwen/Qwen3.8-Flash-Next-NVFP4"
HELDOUT = {"tu93", "sb26", "cn04", "ka59", "re86"}
CAP_FATAL_PER_KEY = 40
CHOSEN_PER_FATAL = 2      # each fatal turn is paired with two different cleared-life turns
SEED = 20260926


def usable(t):
    return t["brain"] == BRAIN and t["step_executed"] and not t["yielded"] and len(t["thinking"].strip()) >= 40 and bool(t["code"])


def to_record(t):
    assistant = f"<think>\n{t['thinking'].strip()}\n</think>\n" + (t["assistant"].strip() + "\n" if t["assistant"].strip() else "") + t["code"][-1]
    if len(t["user"]) + len(assistant) > MAX_CHARS:
        return None
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["user"]}, {"role": "assistant", "content": assistant}],
            "tools": TOOLS, "id": t["id"], "turn_progress": t["turn_progress"], "life_outcome": t["life_outcome"]}


def main():
    turns = [json.loads(l) for l in open(os.path.join(REPO, "scratchpad/turn_corpus/turns.jsonl"))]
    by_src = collections.defaultdict(list)
    for t in turns:
        if t["brain"] == BRAIN:
            by_src[t["source"]].append(t)
    fatal = collections.defaultdict(list); chosen_pool = collections.defaultdict(list); stats = collections.Counter()
    for ts in by_src.values():
        ts.sort(key=lambda t: t["step"])
        for i, t in enumerate(ts):
            key = (t["game"], t["level"])
            if i + 1 < len(ts) and ts[i + 1]["game_over"] and usable(t):
                fatal[key].append(t)
            if t["life_outcome"] == "cleared" and usable(t):
                chosen_pool[key].append(t)
    rng = random.Random(SEED)
    out = {"train": [], "heldout": []}
    for key in sorted(fatal):
        if key not in chosen_pool:
            stats["keys_without_clearing"] += 1; continue
        rej = fatal[key]; rng.shuffle(rej); rej = rej[:CAP_FATAL_PER_KEY]
        stats["fatal_capped_away"] += max(0, len(fatal[key]) - CAP_FATAL_PER_KEY)
        pool = chosen_pool[key]; weights = [3.0 if t["turn_progress"] else 1.0 for t in pool]
        for r in rej:
            rr = to_record(r)
            if rr is None:
                stats["dropped_too_long"] += 1; continue
            seen = set()
            for c in rng.choices(pool, weights=weights, k=CHOSEN_PER_FATAL):
                if c["id"] in seen: continue
                seen.add(c["id"]); rc = to_record(c)
                if rc is None:
                    stats["dropped_too_long"] += 1; continue
                split = "heldout" if key[0] in HELDOUT else "train"
                out[split].append({"chosen": rc, "rejected": rr, "game": key[0], "level": key[1]})
    rng.shuffle(out["train"])
    for split, rows in out.items():
        with open(os.path.join(REPO, f"scratchpad/turn_corpus/pref_{split}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    keys_train = collections.Counter((r["game"], r["level"]) for r in out["train"])
    man = {"brain": BRAIN, "seed": SEED, "cap_fatal_per_key": CAP_FATAL_PER_KEY, "chosen_per_fatal": CHOSEN_PER_FATAL, "heldout_games": sorted(HELDOUT),
           "train_pairs": len(out["train"]), "heldout_pairs": len(out["heldout"]), "train_keys": len(keys_train),
           "top_train_keys": [(f"{g}/{l}", n) for (g, l), n in keys_train.most_common(10)],
           "chosen_turn_progress_share": round(sum(r["chosen"]["turn_progress"] for r in out["train"]) / max(1, len(out["train"])), 3),
           "rejected_all_fatal": True, **stats}
    json.dump(man, open(os.path.join(REPO, "scratchpad/turn_corpus/pref_manifest.json"), "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
