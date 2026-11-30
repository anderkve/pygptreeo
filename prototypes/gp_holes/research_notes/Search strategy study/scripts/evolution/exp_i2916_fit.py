"""i.29.16 under the square: the candidates of the first step as the search
fits them (parameters of the parent, short fit, full fit), against the same
candidates with the noise started low."""
import copy
import sys
import time

import numpy as np

import gpholes as G
from exp_common import build, data, fit, transforms
from gpholes import Model, Term, var

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
X, y, ystd, tests, inputs = data('srsd4', 'i.29.16', seed)
targets, outer = transforms(y, ystd)
d = X.shape[1]
rng = np.random.default_rng(seed)
root = Model([Term(feats=[var(j) for j in range(d)])])
root.y_scale = ystd
root.fit(X, *targets[None], restarts=6, rng=rng)
print(f"root, no function {root.score:.1f}")
name, offset, args = next(o for o in outer if o[0] == 'square')
m = copy.deepcopy(root)
m.warp, m.offset, m.warp_args, m.fresh = name, offset, args, True
sq = G._full((G._quick((m, X, targets['square'])), X, targets['square']))
print(f"root under the square {sq.score:.1f}, noise: same size {np.exp(sq.hyp[1]):.3g}, outside {np.exp(sq.hyp[2]):.3g}, "
      f"relative {np.exp(sq.hyp[3]):.3g}")

cands = [(rule, c) for rule, c in G.moves(sq, X, outer) + G.inside(sq, X, *targets['square'])]
print(len(cands), 'candidates')
t0 = time.time()
rows = []
for rule, c in cands:
    low = copy.deepcopy(c)
    q = G._quick((c, X, targets['square']))
    low.hyp[1:] = -4.6                      # noise of 1%: of the same size, outside, relative
    low.fine = False
    low.before = None
    low.hyp[0] = max(low.hyp[0], -1.0)
    low.rescale(X, *targets["square"]).fit(X, *targets["square"], maxiter=G.QUICK)
    rows.append((rule, q, low))
print(f"{2 * len(cands)} short fits in {time.time() - t0:.0f} s")
by_q = sorted(rows, key=lambda r: -r[1].score0)
by_low = sorted(rows, key=lambda r: -max(r[1].score0, r[2].score0))
right = next(r[1].key() for r in rows if r[0] == 'merge' and '(x3 + ?*x4)' in r[1].key())
print('right merge:', right)
for label, order, pick in (('as the search', by_q, lambda r: r[1].score0),
                           ('best of the two starts', by_low, lambda r: max(r[1].score0, r[2].score0))):
    keys = list(dict.fromkeys(r[1].key() for r in order))
    print(f"\n{label}: the right merge is structure {keys.index(right) + 1} of {len(keys)}")
    seen = set()
    for r in order:
        if r[1].key() not in seen and len(seen) < 6:
            seen.add(r[1].key())
            print(f"   {pick(r):8.1f}  {r[0]:14s} {r[1].key()}")
    print('   ...', ', '.join(f"{pick(r):.1f}" for r in order if r[1].key() == right))

# Full fits of the right merge: from the short fit of the search, and from the low start.
for label, k in (('search start', 1), ('low-noise start', 2)):
    best = max((r for r in rows if r[1].key() == right), key=lambda r: r[k].score0)
    f = G._full((copy.deepcopy(best[k]), X, targets['square']))
    print(f"full fit of the right merge, {label}: {f.score:.1f}, relative noise {np.exp(f.hyp[3]):.3g}")
