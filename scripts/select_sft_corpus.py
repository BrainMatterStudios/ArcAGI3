#!/usr/bin/env python3
"""select_sft_corpus.py — M0 of the model axis (2026-09-22): rejection-sampling selection + held-out split.

From scratchpad/turn_corpus/turns.jsonl (built by build_turn_corpus.py): keep Flash-Next turns made on a
level the life went on to CLEAR (life_outcome == 'cleared'), that executed at least one tool call, were
not yield re-entries, and carry reasoning. Split by GAME: 5 held-out games (never trained on), 20 train.
Held-out chosen to span the wall/non-wall mix: tu93 (deep), sb26 (wall L2), cn04 (L1 game), ka59 (mouse),
re86 (progressive). Writes sft_train.jsonl / sft_heldout.jsonl in chat-message form and a manifest.
"""
from __future__ import annotations
import json, os, collections, hashlib
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, 'scratchpad/turn_corpus/turns.jsonl')
OUT = os.path.join(REPO, 'scratchpad/turn_corpus')
HELDOUT = {'tu93', 'sb26', 'cn04', 'ka59', 're86'}
BRAIN = 'Qwen/Qwen3.8-Flash-Next-NVFP4'

def record(r):
    # one training example = the last model call of the turn: (user prompt) -> (reasoning + tool code)
    code = r['code'][-1] if r['code'] else ''
    return {'id': r['id'], 'game': r['game'], 'level': r['level'], 'source': r['source'],
            'turn_progress': r['turn_progress'], 'steps_to_clear': r['steps_to_clear'],
            'messages': [{'role': 'user', 'content': r['user']},
                         {'role': 'assistant', 'reasoning': r['thinking'], 'content': r['assistant'],
                          'tool_calls': [{'type': 'function', 'function': {'name': 'python', 'arguments': json.dumps({'code': code.replace('<tool_call>\n<function=python>\n<parameter=code>\n','').replace('\n</parameter>\n</function>\n</tool_call>','')})}}]}]}

def main():
    keep = {'train': [], 'heldout': []}; stats = collections.Counter(); chars = 0
    with open(SRC) as f:
        for line in f:
            r = json.loads(line)
            stats['all'] += 1
            if r['brain'] != BRAIN: continue
            stats['flash'] += 1
            if r['life_outcome'] != 'cleared': stats['drop_not_cleared'] += 1; continue
            if not r['code'] or not r['step_executed']: stats['drop_no_action'] += 1; continue
            if r['user'].startswith('Continuing analysis step'): stats['drop_reentry'] += 1; continue
            if len(r['thinking']) < 40: stats['drop_no_reasoning'] += 1; continue
            rec = record(r); split = 'heldout' if r['game'] in HELDOUT else 'train'
            keep[split].append(rec); chars += len(json.dumps(rec)); stats[split] += 1
            stats[('game', r['game'])] += 1
    for split, recs in keep.items():
        with open(os.path.join(OUT, f'sft_{split}.jsonl'), 'w') as f:
            for rec in recs: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    man = {'brain': BRAIN, 'heldout_games': sorted(HELDOUT), 'train': stats['train'], 'heldout': stats['heldout'],
           'approx_tokens': int(chars / 3.6), 'drops': {k: v for k, v in stats.items() if isinstance(k, str) and k.startswith('drop')},
           'per_game': {k[1]: v for k, v in stats.items() if isinstance(k, tuple)},
           'selection': 'life_outcome==cleared & executed tool call & not re-entry & reasoning>=40 chars',
           'sha256_train': hashlib.sha256(open(os.path.join(OUT, 'sft_train.jsonl'), 'rb').read()).hexdigest()[:16]}
    json.dump(man, open(os.path.join(OUT, 'sft_manifest.json'), 'w'), indent=1)
    print(json.dumps(man, indent=1))

if __name__ == '__main__':
    main()
