"""Table of the runs of run3.py against the stored results."""
import json, sys, collections
R = '/home/user/pygptreeo/prototypes/gp_holes/results/'
B = json.load(open(R + 'baseline_default.json')); B.update(json.load(open(R + 'baseline_srsd4_default.json')))
new = [json.loads(l) for l in open(sys.argv[1])]
tot = [0, 0, 0, 0]
print(f"{'run':24s} {'stored':>8s} {'new':>8s} {'formula':>8s} {'right':>11s} {'fits':>13s}  handed: models, short, full; own")
for r in new:
    b = B[r['run']]; t = (b.get('truth') or {}).get('score', float('nan'))
    h = r['handed'] or []
    late = [x for x in h if x[0] > 1]                       # after the first step: what the change adds
    parents = {x[1] for x in late}
    full = sum(x[5] is not None for x in late)
    tot[0] += b['fits']; tot[1] += r['fits']; tot[2] += len(late); tot[3] += full
    print(f"{r['run']:24s} {b['score']:8.1f} {r['score']:8.1f} {t:8.1f} {str(b['right']):>5s}>{str(r['right']):5s} {b['fits']:6d}>{r['fits']:6d}  "
          f"{len(parents):2d} {len(late):3d} {full:3d}; {r['own']}  {r['seconds']:.0f}s")
print('fits stored', tot[0], 'new', tot[1], f"({100 * (tot[1] / tot[0] - 1):+.1f}%)", 'handed short', tot[2], 'full', tot[3])
if len(sys.argv) > 2:
    for r in new:
        if sys.argv[2] in r['run']:
            print('\n', r['run'], r['result'])
            print('  path', r['path'])
            for s, k, rule in r['trace']:
                print(f"   {s:8.1f} {rule:28s} {k}")
            print('  handed (step, from, function, model, short, full):')
            for x in r['handed']:
                if x[0] > 1:
                    print(f"   {x[0]:2d} {x[1][:44]:44s} -> {x[3][:52]:52s} {x[4]:8.1f} {'' if x[5] is None else round(x[5], 1)}")
            print('  own_log (step, function, best model not refined, score, why):')
            for x in r['own_log']:
                print(f"   {x[0]:2d} {x[1]:7s} {x[3]:8.1f} {x[4]:9s} {x[2][:70]}")
