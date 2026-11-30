"""The first hole under each function around the expression, as the search
fits it: its log length scales and its relative noise."""
import copy, sys
import numpy as np
import gpholes as G
from exp_common import data, transforms
from gpholes import Model, Term, var

which, name = sys.argv[1], sys.argv[2]
for seed in map(int, sys.argv[3:]):
    X, y, ystd, tests, inputs = data(which, name, seed)
    targets, outer = transforms(y, ystd)
    d = X.shape[1]
    root = Model([Term(feats=[var(j) for j in range(d)])])
    root.y_scale = ystd
    root.fit(X, *targets[None], restarts=6, rng=np.random.default_rng(seed))
    print(f"{name}/{seed} none    {root.score:8.1f}  ls {np.round(root.terms[0].ls, 2)}  relative noise {np.exp(root.hyp[3]):.3f}")
    for nm, offset, args in outer:
        m = copy.deepcopy(root)
        m.warp, m.offset, m.warp_args, m.fresh = nm, offset, args, True
        m = G._full((G._quick((m, X, targets[nm])), X, targets[nm]))
        print(f"{name}/{seed} {nm:7s} {m.score:8.1f}  ls {np.round(m.terms[0].ls, 2)}  relative noise {np.exp(m.hyp[3]):.3f}")
