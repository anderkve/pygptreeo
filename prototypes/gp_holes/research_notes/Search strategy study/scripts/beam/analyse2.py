"""The models refined on the path to the result, within their own function around the expression."""
import json
import re
import sys
from collections import Counter

import numpy as np

logs = json.load(open(sys.argv[1]))
form = lambda key: re.sub(r'(?<![\w.])-?\d+(\.\d+)?', '#', key)
rows = []
for run, r in logs.items():
    log = r['log']
    steps = {s['step']: s for s in log['steps']}
    line, key = set(), log['final'][0]['key']
    while key is not None and key not in line:
        line.add(key)
        key = log['parents'].get(key)
    for key, e in log['expanded'].items():
        top = steps[e['step']]['top']
        fam = [m for m in top if m['warp'] == e['warp']]
        forms = list(dict.fromkeys(form(m['key']) for m in fam))                # the forms of its function, best first
        best = {}
        for m in fam:
            best.setdefault(form(m['key']), m)
        if form(key) not in forms:
            continue
        open_forms = [f for f in forms if not best[f]['expanded']]
        rows.append(dict(run=run, key=key, on=key in line, step=e['step'], own=e['own'], gap=e['gap'], holes=e['holes'],
                         fam_gap=fam[0]['score'] - e['score'], fam_rank=forms.index(form(key)),
                         open_rank=open_forms.index(form(key)) if form(key) in open_forms else -1,
                         open_gap=(best[open_forms[0]]['score'] - e['score']) if open_forms else 0.0,
                         n_steps=len(log['steps'])))
on = [r for r in rows if r['on']]
print(len(rows), 'refinements,', len(on), 'on the path to the result, in', len(logs), 'runs')
print('\ngap to the best model of the same function around the expression, on the path / all:')
for lo, hi in ((-1, 1e-9), (1e-9, 3), (3, 10), (10, 30), (30, 1e9)):
    a = [r for r in rows if lo <= r['fam_gap'] < hi]
    print(f"  {max(lo, 0):3.0f} to {hi:6.0f}: {len(a):4d} refined, {sum(r['on'] for r in a):4d} on the path ({100 * sum(r['on'] for r in a) / max(len(a), 1):.0f}%)")
print('\nrank among the forms of its function that were not refined yet (0: the best open one), on the path / all:')
for k in range(6):
    a = [r for r in rows if r['open_rank'] == k]
    print(f"  {k}: {len(a):4d} refined, {sum(r['on'] for r in a):4d} on the path ({100 * sum(r['on'] for r in a) / max(len(a), 1):.0f}%)")
a = [r for r in rows if r['open_rank'] >= 6 or r['open_rank'] < 0]
print(f"  other: {len(a):4d} refined, {sum(r['on'] for r in a):4d} on the path")
print('\ngap to the best open form of its function, on the path / all:')
for lo, hi in ((-1e9, 1e-9), (1e-9, 3), (3, 10), (10, 30), (30, 1e9)):
    a = [r for r in rows if lo <= r['open_gap'] < hi]
    print(f"  {max(lo, 0):3.0f} to {hi:6.0f}: {len(a):4d} refined, {sum(r['on'] for r in a):4d} on the path ({100 * sum(r['on'] for r in a) / max(len(a), 1):.0f}%)")
deep = [r for r in on if r['fam_gap'] > 3]
print('\non the path and more than 3 below the best of its function:', len(deep), 'refinements in', len({r['run'] for r in deep}), 'runs; by step:',
      dict(sorted(Counter(r['step'] for r in deep).items())))
print('  of these, the best open form of its function:', sum(r['open_rank'] == 0 for r in deep), '| second:', sum(r['open_rank'] == 1 for r in deep), '| third or later:', sum(r['open_rank'] >= 2 for r in deep))
for r in sorted(deep, key=lambda r: -r['fam_gap'])[:45]:
    print(f"  {r['run']:22s} step {r['step']:2d}/{r['n_steps']:2d} gap in function {r['fam_gap']:6.1f} open rank {r['open_rank']} open gap {r['open_gap']:5.1f} holes {r['holes']} {'own ' if r['own'] else '    '}{r['key'][:80]}")
