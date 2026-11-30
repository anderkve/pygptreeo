"""The runs of phase 3 beside the stored ones."""
import json, sys
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
tot = dict(fits=0, stored=0, open=[0, 0], inner=[0, 0])
print(f"{'run':24s} {'stored':>8s} {'new':>8s} {'formula':>8s} {'right':>11s} {'fits':>13s}  path")
for r in rows:
    if 'crashed' in r:
        print(r['key'], 'crashed', r['crashed']); continue
    t = r['truth']
    print(f"{r['key']:24s} {r['stored_score']:8.1f} {r['score']:8.1f} {t if t is None else round(t, 1)!s:>8s} "
          f"{str(r['stored_right'])[:1]}>{str(r['right'])[:1]} h{r['holes']} alt{sum(bool(a[3]) for a in r['alternatives'])}/{len(r['alternatives'])} "
          f"{r['stored_fits']:6d}>{r['fits']:6d}  {' / '.join(r['path'])}")
    tot['fits'] += r['fits']; tot['stored'] += r['stored_fits']
    for name, k in (('open', 'open'), ('drop inner', 'inner')):
        q = r['rules'].get(name, [0, 0])
        tot[k][0] += q[0]; tot[k][1] += q[1]
print(f"fits {tot['stored']} > {tot['fits']} ({100 * (tot['fits'] / tot['stored'] - 1):+.0f}%); "
      f"open: {tot['open'][0]} short, {tot['open'][1]} full; drop inner: {tot['inner'][0]} short, {tot['inner'][1]} full")
for r in rows:
    if 'result' in r:
        print(f"{r['key']}: {r['result']}")
