#!/usr/bin/env python3
"""build_turn_corpus.py — turn-level training corpus from every harness transcript on disk (2026-09-22).

One record per analyzer turn: the game, brain (provenance from the ANALYZER STATUS `model:` line — never
assumed), level, turn index, the user prompt, the model's reasoning + assistant text + tool code, the
tool results, the actions executed, and OUTCOME LABELS computed from what happened AFTER the turn:
  life_outcome   : 'cleared' (this life went on to clear the level), 'died' (GAME_OVER before clearing),
                   'clock' (the run ended on this level without either)
  turn_progress  : the turn itself produced the level clear
  steps_to_clear : actions between this turn and the clear (None if never)
Provenance and dedup: sha1 of (game, brain, turn text). Output: scratchpad/turn_corpus/turns.jsonl + stats.
"""
from __future__ import annotations
import glob, hashlib, json, os, re, sys, collections
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'scratchpad/turn_corpus')
os.makedirs(OUT, exist_ok=True)
SECTION = re.compile(r'^\[(SYSTEM PROMPT|USER PROMPT|MODEL RESPONSE META|THINKING|ASSISTANT|TOOL CALL: python|TOOL RESULT: python|ANALYZER STATUS|HARNESS [A-Z ]+)\]\n', re.M)

def parse_turn(text):
    parts = SECTION.split(text)
    hdr = parts[0]
    secs = collections.defaultdict(list)
    for i in range(1, len(parts), 2):
        secs[parts[i]].append(parts[i + 1].rstrip('\n'))
    return hdr, secs

def main():
    files = sorted(set(glob.glob(os.path.join(REPO, 'offkaggle/results/**/transcripts/*.txt'), recursive=True)
                       + glob.glob(os.path.join(REPO, 'scratchpad/**/transcripts/*.txt'), recursive=True)))
    seen = set(); n_runs = 0; recs = []
    stats = collections.Counter()
    for path in files:
        try:
            text = open(path, errors='replace').read()
        except OSError:
            continue
        chunks = text.split('\n--- analysis_step=')[1:]
        if len(chunks) < 5:
            continue
        n_runs += 1
        game = os.path.basename(path)[:4]
        turns = []
        for ch in chunks:
            hdr, secs = parse_turn(ch)
            m = re.match(r'(\d+) \| action=(\d+)', hdr)
            step = int(m.group(1)) if m else None; action = int(m.group(2)) if m else None
            status = '\n'.join(secs.get('ANALYZER STATUS', []))
            mm = re.search(r'^model: (.+)$', status, re.M)
            brain = mm.group(1).strip() if mm else 'unknown'
            user = '\n'.join(secs.get('USER PROMPT', []))
            lv = re.search(r'Current state: step (\d+), level (\d+)', user)
            level = int(lv.group(2)) if lv else None
            executed = re.findall(r'Executed actions(?: \(first 10\))?: (.+?)\.', user)
            turns.append(dict(step=step, action=action, brain=brain, level=level, user=user,
                              thinking='\n'.join(secs.get('THINKING', [])), assistant='\n'.join(secs.get('ASSISTANT', [])),
                              code=secs.get('TOOL CALL: python', []), results=secs.get('TOOL RESULT: python', []),
                              new_level='You have progressed to a new level!' in user, game_over='\nThe game is over.' in user,
                              yielded='turn_time_budget' in status, step_executed='step_executed: True' in status,
                              executed_prev=executed[0] if executed else ''))
        # outcome labels: walk forward; a life = span between game_over/new_level markers on the same level
        for i, t in enumerate(turns):
            if t['level'] is None:
                continue
            outcome = 'clock'; steps = None
            for j in range(i + 1, len(turns)):
                u = turns[j]
                if u['level'] is not None and u['level'] > t['level'] or u['new_level']:
                    outcome = 'cleared'; steps = (u['action'] or 0) - (t['action'] or 0); break
                if u['game_over']:
                    outcome = 'died'; break
            t['life_outcome'] = outcome; t['steps_to_clear'] = steps
            t['turn_progress'] = bool(i + 1 < len(turns) and turns[i + 1]['new_level'])
            key = hashlib.sha1((game + t['brain'] + t['user'][:2000] + t['thinking'][:2000] + ''.join(t['code'])[:2000]).encode()).hexdigest()
            if key in seen:
                stats['dups'] += 1; continue
            seen.add(key)
            rec = dict(id=key, game=game, source=os.path.relpath(path, REPO), **t)
            recs.append(rec)
            stats[('brain', t['brain'])] += 1; stats[('outcome', outcome)] += 1
            if t['turn_progress']: stats['progress_turns'] += 1
    with open(os.path.join(OUT, 'turns.jsonl'), 'w') as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    summary = {'runs': n_runs, 'turns': len(recs), 'dups': stats['dups'], 'progress_turns': stats['progress_turns'],
               'by_brain': {k[1]: v for k, v in stats.items() if isinstance(k, tuple) and k[0] == 'brain'},
               'by_outcome': {k[1]: v for k, v in stats.items() if isinstance(k, tuple) and k[0] == 'outcome'}}
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))

if __name__ == '__main__':
    main()
