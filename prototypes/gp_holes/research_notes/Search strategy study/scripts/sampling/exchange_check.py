"""The outer-function rule applied to the fitted model H(x3 - x4, x1, x2) of
the search without a function, as `moves` would with merged inputs allowed:
the candidate keeps that model's parameters, is `fresh`, and goes through
_quick and _full. Scratch copy of gpholes."""
import sys, os, copy, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gp'))
import numpy as np
import run_baseline
from gpholes import Model, Term, var, transforms, moves, snap, _quick, _full

t0 = time.time()
for nm, _, sd, X, y, ystd, tests, inputs in run_baseline.problems('srsd4'):
    if nm != 'i.29.16':
        continue
    targets, outer = transforms(y, ystd, None)
    root = Model([Term(feats=[var(j) for j in range(X.shape[1])])])
    root.y_scale = ystd
    root.fit(X, *targets[None], restarts=6, rng=np.random.default_rng(sd))
    root.path = ()
    # the merge of the angles as the search makes and fits it without a function
    best = None
    for rule, c in moves(root, X, outer):
        nd = c.terms[0].feats[-1] if rule == 'merge' and c.warp is None else None
        if nd is not None and nd.kind == 'lin' and [k.j for k in nd.kids] == [2, 3]:
            c.path = ()
            q = _quick((c, X, targets[None]))
            if best is None or q.score0 > best.score0:
                best = q
    merged = _full((best, X, targets[None]))
    print(f"seed {sd}: without a function {root.score:.1f} -> {merged.score:.1f} {merged.key()}")
    for name, offset, args in outer:
        m = copy.deepcopy(merged)
        m.warp, m.offset, m.warp_args, m.fresh = name, offset, args, True
        f = _full((_quick((m, X, targets[name])), X, targets[name]))
        r = copy.deepcopy(root)
        r.warp, r.offset, r.warp_args, r.fresh = name, offset, args, True
        r = _full((_quick((r, X, targets[name])), X, targets[name]))
        print(f"     {f.key():36s} {f.score:8.1f}  (hole of four inputs under it {r.score:8.1f})  relative noise {np.exp(f.hyp[3]):.3g}")
print(f"{time.time() - t0:.0f} s")
