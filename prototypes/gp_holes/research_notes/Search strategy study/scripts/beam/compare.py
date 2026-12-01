"""A variant against the code as it is, on the check runs and the hard targets: python compare.py NAME [-v]"""
import json
import sys

R = '/home/user/pygptreeo/prototypes/gp_holes/results/'
W = '/tmp/claude-0/-home-user-pygptreeo/294dc08b-dfbe-5010-91b0-c0c1f9fec9f9/scratchpad/beam/w/results/'
name, verbose = sys.argv[1], '-v' in sys.argv
old = {}
for f in ('baseline_join_check', 'baseline_join_runs', 'baseline_tmp_hard'):
    old.update(json.load(open(R + f + '.json')))
new = {}
for part in ('check', 'hard'):
    try:
        new.update(json.load(open(W + f'baseline_{name}_{part}.json')))
    except FileNotFoundError:
        pass
new = {k: v for k, v in new.items() if k in old and 'truth' in v}
o = {k: old[k] for k in new}
kept = lambda x: bool(x['right'] or any(a[3] for a in x['alternatives']))
gap = lambda x: x['truth']['score'] - x['score'] if x.get('truth') else float('nan')
tot = lambda d, f: sum(f(x) for x in d.values())
print(f"{name}: {len(new)} runs of {len(old)}")
for label, f in (('right', lambda x: x['right'] is True), ('right, with alternatives', kept), ('with a hole', lambda x: x['holes'] > 0),
                 ('formula > result + 1', lambda x: gap(x) > 1), ('fits', lambda x: x['fits']), ('steps', lambda x: x['steps']),
                 ('processor seconds', lambda x: x['cpu']), ('alternatives', lambda x: len(x['alternatives']))):
    print(f"  {label:26s} {tot(o, f):9.0f} -> {tot(new, f):9.0f}" + (f"  ({100 * (tot(new, f) / tot(o, f) - 1):+.0f}%)" if label in ('fits', 'steps', 'processor seconds') else ''))
up = [k for k in new if new[k]['score'] > o[k]['score'] + 1]; down = [k for k in new if new[k]['score'] < o[k]['score'] - 1]
print(f"  score higher by more than 1 in {len(up)}, lower in {len(down)}, same result text in {sum(new[k]['result'] == o[k]['result'] for k in new)}")
for label, ks in (('higher', up), ('lower', down)):
    for k in ks:
        n, b = new[k], o[k]
        print(f"   {label} {k:22s} {b['score']:8.1f} -> {n['score']:8.1f}  formula above by {gap(b):6.1f} -> {gap(n):6.1f}  right {b['right']} -> {n['right']}  holes {b['holes']} -> {n['holes']}  fits {b['fits']} -> {n['fits']}")
        if verbose:
            print('        old:', b['result'][:140]); print('        new:', n['result'][:140])
