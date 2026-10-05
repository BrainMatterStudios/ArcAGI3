#!/usr/bin/env python3
"""build_franzen_corpus.py — in-regime SFT corpus from OUR runs of the Franzen stack (2026-10-05).

Source: `<run>/<game>_p0_requests.jsonl` (request + response events with the full OpenAI-format message list:
system, user (text + image parts), assistant (reasoning_content + tool_calls), tool). One record per model
response: the messages the model saw + the assistant message it produced. Rejection sampling by outcome:
keep turns played on a level that this run went on to CLEAR; weight turns on levels >= 2 and the turn that
produced the clear. Images are dropped (the training rig is text-only; recorded mismatch). Tool-call
arguments are parsed to dicts so the chat template renders them the way the server did.
Held-out games (never trained on): cn04, ka59, re86, sb26, tu93.
Usage: python3 scripts/build_franzen_corpus.py <run_dir> [<run_dir> ...]  -> scratchpad/turn_corpus/fr_{train,heldout}.jsonl
"""
from __future__ import annotations
import collections, glob, json, os, random, re, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELDOUT = {"tu93", "sb26", "cn04", "ka59", "re86"}
SEED = 20261005
LEVEL_RE = re.compile(r"Current state: step (\d+), level (\d+)")


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")


def clean(msg: dict) -> dict:
    role = msg["role"]
    if role == "assistant":
        out = {"role": "assistant", "content": text_of(msg.get("content") or "")}
        if msg.get("reasoning_content"):
            out["reasoning_content"] = msg["reasoning_content"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {}); args = fn.get("arguments")
            if isinstance(args, str):
                try: args = json.loads(args)
                except Exception: args = {"code": args}
            calls.append({"type": "function", "function": {"name": fn.get("name"), "arguments": args}})
        if calls:
            out["tool_calls"] = calls
        return out
    return {"role": role, "content": text_of(msg.get("content") or "")}


def level_of(messages) -> int | None:
    for m in reversed(messages):
        if m["role"] == "user":
            mm = LEVEL_RE.search(text_of(m.get("content") or ""))
            if mm: return int(mm.group(2))
    return None


def main(run_dirs):
    rng = random.Random(SEED); out = {"train": [], "heldout": []}; stats = collections.Counter()
    for rd in run_dirs:
        for f in sorted(glob.glob(os.path.join(rd, "*_requests.jsonl"))):
            game = os.path.basename(f)[:4]
            rows = [json.loads(l) for l in open(f)]
            reqs = [r for r in rows if r.get("event") == "request"]
            usage = {(r["analysis_step"], r["request_index_within_turn"]): (r.get("usage") or {}) for r in rows if r.get("event") == "response"}
            levels = [level_of(r["messages"]) for r in reqs]
            max_level = max([l for l in levels if l] or [1])
            for i, r in enumerate(reqs):
                msgs = r["messages"]
                # the response event does not carry the completion: the NEXT request holds it right after this
                # request's last message (same position, or shifted when the history was trimmed in between)
                reply = None
                if i + 1 < len(reqs):
                    nxt = reqs[i + 1]["messages"]; last = msgs[-1]
                    if len(nxt) > len(msgs) and nxt[len(msgs) - 1] == last and nxt[len(msgs)].get("role") == "assistant":
                        reply = nxt[len(msgs)]
                    else:
                        for j in range(len(nxt) - 2, -1, -1):
                            if nxt[j] == last and nxt[j + 1].get("role") == "assistant":
                                reply = nxt[j + 1]; stats["reply_found_after_trim"] += 1; break
                if reply is None:
                    stats["drop_no_reply"] += 1; continue
                if not reply.get("tool_calls"):
                    stats["drop_no_toolcall"] += 1; continue
                L = levels[i]
                if L is None: stats["drop_no_level"] += 1; continue
                if L >= max_level:            # the level this run ended on (not cleared)
                    stats["drop_uncleared_level"] += 1; continue
                clearing = (levels[i + 1] or 0) > L
                u = usage.get((r["analysis_step"], r["request_index_within_turn"]), {})
                rec = {"messages": [clean(m) for m in msgs] + [clean(reply)], "tools": r.get("tools"), "game": game, "level": L, "clearing": bool(clearing),
                       "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                       "run": os.path.basename(rd.rstrip("/")), "id": f"{os.path.basename(rd.rstrip('/'))}:{game}:{i}"}
                rec["weight"] = (2.0 if L >= 2 else 1.0) * (2.0 if clearing else 1.0)
                out["heldout" if game in HELDOUT else "train"].append(rec); stats["kept"] += 1
    rng.shuffle(out["train"]); rng.shuffle(out["heldout"])
    for split, rows in out.items():
        with open(os.path.join(REPO, f"scratchpad/turn_corpus/fr_{split}.jsonl"), "w") as fh:
            for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    lv = collections.Counter(r["level"] for r in out["train"]); pt = sorted(r["prompt_tokens"] or 0 for r in out["train"])
    man = {"runs": [os.path.basename(r.rstrip("/")) for r in run_dirs], "train": len(out["train"]), "heldout": len(out["heldout"]), "heldout_games": sorted(HELDOUT),
           "train_by_level": dict(sorted(lv.items())), "clearing_turns": sum(r["clearing"] for r in out["train"]),
           "prompt_tokens_p50_p90_max": [pt[len(pt)//2], pt[int(len(pt)*0.9)], pt[-1]] if pt else None,
           "completion_tokens_mean": round(sum(r["completion_tokens"] or 0 for r in out["train"]) / max(1, len(out["train"]))), **stats,
           "selection": "turns on levels this run cleared; weight 2x level>=2, 2x clearing turn; images dropped"}
    json.dump(man, open(os.path.join(REPO, "scratchpad/turn_corpus/fr_manifest.json"), "w"), indent=1); print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or [os.path.join(REPO, "offkaggle/results/20261003-kaggle-franzen-pub25-v1")])
