#!/usr/bin/env python3
"""export_sft_swift.py — M1 data prep (2026-09-22): the selected turns in the model's LIVE format.

ms-swift `messages` records: system = the stock harness system prompt (june_stock `_build_system_prompt`,
1024 tool-output tokens — the flown value) with the python tool rendered the way the served chat template
renders it; user = the transcript's user prompt; assistant = `<think>\n{reasoning}\n</think>\n` +
assistant text + the verbatim `<tool_call>` markup the model emitted. History before the current turn is
NOT replayed (seq 8192 budget): each record is one (system, user) -> (reasoning, tool call) pair, which is
the shape of the model's own emission; the trimmed-history mismatch vs live is a recorded M1 risk.
Long records are dropped rather than truncated (keeps every example well-formed); the drop count is reported.
"""
from __future__ import annotations
import json, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'scratchpad/bundles/june_stock/src/ARC3-Inference'))
os.environ.setdefault('MULTIMODAL_CONTEXT', 'current_grid')
os.environ.setdefault('LOCAL_ANALYZER_BASE_URL', 'http://127.0.0.1:9/v1'); os.environ.setdefault('LOCAL_ANALYZER_MODEL_ID', 'x')
from inference.agent import tool_agent as ta  # noqa: E402

SYSTEM = ta._build_system_prompt(tool_output_tokens=1024)
TOOLS = [{"type": "function", "function": {"name": "python", "description": ta._PYTHON_TOOL_DESCRIPTION,
          "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code to run. The snippet is ephemeral and is not saved across tool calls."}}, "required": ["code"]}}}]
MAX_CHARS = 7000 * 3.6   # ~7k tokens of user+assistant leaves room for the ~1.1k-token system prompt at seq 8192

def convert(split: str) -> dict:
    src = os.path.join(REPO, f'scratchpad/turn_corpus/sft_{split}.jsonl')
    dst = os.path.join(REPO, f'scratchpad/turn_corpus/swift_{split}.jsonl')
    n = kept = dropped = 0; chars = []
    with open(src) as f, open(dst, 'w') as out:
        for line in f:
            r = json.loads(line); n += 1
            user = r['messages'][0]['content']; a = r['messages'][1]
            code = json.loads(a['tool_calls'][0]['function']['arguments'])['code']
            markup = "<tool_call>\n<function=python>\n<parameter=code>\n" + code + "\n</parameter>\n</function>\n</tool_call>"
            assistant = f"<think>\n{a['reasoning'].strip()}\n</think>\n" + (a['content'].strip() + "\n" if a['content'].strip() else "") + markup
            total = len(user) + len(assistant)
            if total > MAX_CHARS:
                dropped += 1; continue
            chars.append(total); kept += 1
            out.write(json.dumps({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                                               {"role": "assistant", "content": assistant}],
                                  "tools": TOOLS, "game": r['game'], "level": r['level'], "id": r['id']}, ensure_ascii=False) + "\n")
    return {"split": split, "in": n, "kept": kept, "dropped_too_long": dropped,
            "approx_tokens": int(sum(chars) / 3.6) + kept * 1100, "mean_chars": int(sum(chars) / max(1, kept))}

if __name__ == '__main__':
    rep = [convert('train'), convert('heldout')]
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(REPO, 'scratchpad/turn_corpus/swift_manifest.json'), 'w'), indent=1)
