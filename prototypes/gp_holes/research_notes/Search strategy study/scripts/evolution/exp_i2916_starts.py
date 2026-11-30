"""i.29.16 under the square: the right merge from several starts of its fit,
and the step after it."""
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
T = targets['square']
d = X.shape[1]
root = Model([Term(feats=[var(j) for j in range(d)])])
root.y_scale = ystd
root.fit(X, *targets[None], restarts=6, rng=np.random.default_rng(seed))
name, offset, args = next(o for o in outer if o[0] == 'square')
m = copy.deepcopy(root)
m.warp, m.offset, m.warp_args, m.fresh = name, offset, args, True
sq = G._full((G._quick((m, X, T)), X, T))
print(f"root under the square {sq.score:.1f}; log length scales {np.round(sq.terms[0].ls, 2)}, log amplitude "
      f"{sq.terms[0].amp[0]:.2f}, log const {sq.hyp[0]:.2f}")


def fresh(c):
    """The candidate with the variances and length scales of a new model."""
    c = copy.deepcopy(c)
    for t in c.terms:
        t.amp[0] = -0.5
        t.ls[:] = 0.0
    c.hyp[:] = [-1.0, -2.0, -2.0, -3.0]
    return c


def quick(c, X, T):
    c.fine = False
    c.before = None
    return c.rescale(X, *T).fit(X, *T, maxiter=G.QUICK)


def step(parent, label, n_full=6):
    cands = G.moves(parent, X, outer) + G.inside(parent, X, *T) + G.resolve(parent, X, *T)
    t0 = time.time()
    rows = []
    for rule, c in cands:
        f = quick(fresh(c), X, T)
        rows.append((rule, G._quick((c, X, T)), f))
    print(f"\n{label}: {len(cands)} candidates, {2 * len(cands)} short fits in {time.time() - t0:.0f} s")
    out = {}
    for tag, pick in (('as the search', lambda r: r[1]), ('new start', lambda r: r[2]),
                      ('better of the two', lambda r: max(r[1:], key=lambda q: q.score0))):
        best = {}
        for r in rows:
            q = pick(r)
            if q.key() not in best or q.score0 > best[q.key()][1].score0:
                best[q.key()] = (r[0], q)
        order = sorted(best.values(), key=lambda rq: -rq[1].score0)
        print(f"  {tag}:")
        for rule, q in order[:5]:
            print(f"     {q.score0:8.1f}  {rule:14s} {q.key()}")
        out[tag] = order
    fulls = [(rule, G._full((copy.deepcopy(q), X, T))) for rule, q in out['better of the two'][:n_full]]
    fulls.sort(key=lambda rq: -rq[1].score)
    print('  full fits of the first', n_full, 'of the better of the two:')
    for rule, f in fulls:
        print(f"     {f.score:8.1f}  {rule:14s} {f.key()}   relative noise {np.exp(f.hyp[3]):.3f}")
    return out, fulls


out, fulls = step(sq, 'step 1, from the root under the square')
right = next(f for rule, f in fulls if '(x3 - x4)' in f.key() or '(x3 + ?*x4)' in f.key())
print(f"right merge, full fit: {right.score:.1f}  {right.key()}")
out2, fulls2 = step(right, 'step 2, from the right merge', n_full=8)
best2 = fulls2[0][1]
out3, fulls3 = step(best2, 'step 3, from the best of step 2', n_full=8)
