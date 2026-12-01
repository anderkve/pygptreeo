"""What the logged searches say about the beam: python analyse.py LOGS.json"""
import json
import re
import sys
from collections import Counter

import numpy as np

logs = json.load(open(sys.argv[1]))
form = lambda key: re.sub(r'(?<![\w.])-?\d+(\.\d+)?', '#', key)
net = lambda m: m['score'] + 4.8 * m['holes'] + 3.6 * m['ls']        # the score without the price of the holes over a term


def distinct(models):
    out, seen = [], set()
    for m in models:
        if form(m['key']) not in seen:
            seen.add(form(m['key']))
            out.append(m)
    return out


anc, allexp, dup, sizes, ends = [], [], [], [], []
for run, r in logs.items():
    log = r['log']
    steps = {s['step']: s for s in log['steps']}
    # the lineage of the result
    line, key = set(), log['final'][0]['key']
    while key is not None and key not in line:
        line.add(key)
        key = log['parents'].get(key)
    for key, e in log['expanded'].items():
        top = steps[e['step']]['top']
        me = next((m for m in top if m['key'] == key), None)
        rec = dict(run=run, key=key, on=key in line, **e)
        if me is not None and not e['own']:
            byn = sorted(top, key=lambda m: -net(m))
            rec['gap_net'] = net(byn[0]) - net(me)
            d = distinct(top)
            rec['rank_distinct'] = next(i for i, m in enumerate(d) if form(m['key']) == form(key))
            und = [m for m in distinct(top) if not m['expanded']]
            rec['rank_open'] = next((i for i, m in enumerate(und) if form(m['key']) == form(key)), None)
            undn = [m for m in distinct(byn) if not m['expanded']]
            rec['rank_open_net'] = next((i for i, m in enumerate(undn) if form(m['key']) == form(key)), None)
        allexp.append(rec)
    for s in log['steps']:
        top = s['top']
        dup.append(4 - len({form(m['key']) for m in top[:4]}))
        und = [m for m in distinct(top) if not m['expanded']]
        byn = sorted(top, key=lambda m: -net(m))
        undn = [m for m in distinct(byn) if not m['expanded']]
        sizes.append(dict(run=run, step=s['step'], todo=len(s['todo']),
                          **{f'w{d}': sum(m['score'] > top[0]['score'] - d for m in und) for d in (3, 5, 10)},
                          **{f'n{d}': sum(net(m) > net(byn[0]) - d for m in undn) for d in (3, 5, 10)}))
    fin = log['final']
    und = [m for m in distinct(fin) if not m['expanded'] and m['score'] > fin[0]['score'] - 3]
    ends.append(dict(run=run, open3=len(und), open3_holes=sum(m['holes'] > 0 for m in und),
                     open3_net=sum(net(m) > net(fin[0]) - 3 and not m['expanded'] for m in distinct(fin))))

beam = [e for e in allexp if not e['own']]
on = [e for e in beam if e['on']]
print(len(logs), 'runs,', len(allexp), 'expansions:', len(beam), 'by the beam and', len(allexp) - len(beam), 'as the best of a function;',
      len(on), 'of the beam on the path to the result')
print('\nrank in the beam of the models that were refined (0 is the best), on the path / off it:')
for rk in range(4):
    a = [e for e in beam if e['rank'] == rk]
    print(f"  rank {rk}: {len(a):4d} refined, {sum(e['on'] for e in a):4d} on the path")
print('\ngap to the best score when refined, on the path / all:')
for lo, hi in ((0, 1e-9), (1e-9, 3), (3, 10), (10, 30), (30, 1e9)):
    a = [e for e in beam if lo <= e['gap'] < hi]
    print(f"  gap {lo:5.0f} to {hi:8.0f}: {len(a):4d} refined, {sum(e['on'] for e in a):4d} on the path")
print('\nthe same without the price of the holes:')
for lo, hi in ((-1e9, 1e-9), (1e-9, 3), (3, 10), (10, 30), (30, 1e9)):
    a = [e for e in beam if 'gap_net' in e and lo <= e['gap_net'] < hi]
    print(f"  gap {max(lo, 0):5.0f} to {hi:8.0f}: {len(a):4d} refined, {sum(e['on'] for e in a):4d} on the path")
print('\non the path with a gap above 3:')
for e in sorted(on, key=lambda e: -e['gap']):
    if e['gap'] > 3:
        print(f"  {e['run']:24s} step {e['step']:2d} rank {e['rank']} gap {e['gap']:6.1f} net {e.get('gap_net', float('nan')):6.1f} holes {e['holes']} {e['key'][:90]}")
print('\nduplicates of a form among the 4 best, over the steps:', dict(sorted(Counter(dup).items())))
print('steps:', len(sizes), '| models refined per step by the beam, mean:', round(np.mean([s['todo'] for s in sizes]), 2))
for k in ('w3', 'w5', 'w10', 'n3', 'n5', 'n10'):
    v = [s[k] for s in sizes]
    print(f"  open models within {k[1:]:>2s} of the best ({'net' if k[0] == 'n' else 'score'}): mean {np.mean(v):5.2f}, median {np.median(v):.0f}, max {max(v)}, none in {sum(x == 0 for x in v)} steps")
print('\nat the end: runs with an unrefined model within 3 of the result:', sum(e['open3'] > 0 for e in ends), 'of', len(ends),
      '| such models:', sum(e['open3'] for e in ends), 'of them with a hole:', sum(e['open3_holes'] for e in ends))
for e in ends:
    if e['open3_holes']:
        print('  ', e)
