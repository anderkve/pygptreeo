"""i.29.16 under the square, first step: every candidate from a second start,
'smooth and with little noise', beside the start of the search."""
import copy, sys, time
import numpy as np
import gpholes as G
from exp_common import data, transforms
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
cands = G.moves(sq, X, outer) + G.inside(sq, X, *T)
for amp, ls in ((1.5, 1.5), (1.0, 1.0), (0.5, 0.5), (1.5, 0.5)):
    best, t0 = {}, time.time()
    for rule, c in cands:
        c = copy.deepcopy(c)
        for t in c.terms:
            t.amp[0] = amp
            t.ls[:] = ls
        c.hyp[:] = [0.0, -6.0, -6.0, -4.6]
        c.fine, c.before = False, None
        c.rescale(X, *T).fit(X, *T, maxiter=G.QUICK)
        if c.key() not in best or c.score0 > best[c.key()][1].score0:
            best[c.key()] = (rule, c)
    order = sorted(best.values(), key=lambda rq: -rq[1].score0)
    keys = [q.key() for _, q in order]
    right = next(k for k in keys if '(x3 + ?*x4), x1, x2' in k)
    print(f"start amp {amp}, ls {ls}: the right merge is structure {keys.index(right) + 1} of {len(keys)} "
          f"at {best[right][1].score0:.1f}; top: " + '; '.join(f"{q.score0:.1f} {q.key()}" for _, q in order[:4]),
          f"[{time.time() - t0:.0f} s]")
