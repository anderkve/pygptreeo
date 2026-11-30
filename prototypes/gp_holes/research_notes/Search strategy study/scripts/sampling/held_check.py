"""Scores under the square root of the hole of four inputs and of the hole
with the two angles merged, with the coefficient of the merge held at -1 or
fitted from -1. Scratch copy of gpholes."""
import sys, os, copy, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gp'))
import numpy as np
from threadpoolctl import threadpool_limits
import run_baseline
from gpholes import Model, transforms, nice
from truth import Build

with threadpool_limits(1):
    t0 = time.time()
    for nm, _, sd, X, y, ystd, tests, inputs in run_baseline.problems('srsd4'):
        if nm != 'i.29.16':
            continue
        targets, outer = transforms(y, ystd, None)
        args = {o[0]: o[1:] for o in outer}
        for warp in (None, 'square'):
            for text, hold in (("H(x1, x2, x3, x4)", True), ("H(add(x3,x4,-1), x1, x2)", True),
                               ("H(add(x3,x4,-1), x1, x2)", False), ("H(add(x1,x2,-1), x3, x4)", True)):
                terms = eval(text, {'__builtins__': {}}, Build(X, inputs).names)
                m = Model([copy.deepcopy(terms)])
                m.y_scale = ystd
                if warp:
                    m.warp, (m.offset, m.warp_args) = warp, args[warp]
                if hold:
                    for node in (n for t in m.terms for n in t.nodes()):
                        for k in np.flatnonzero(node.free):
                            values = nice(node, k)
                            node.free[k] = values is None or not np.isclose(values, node.th[k]).any()
                m.fit(X, *targets[warp], maxiter=300, restarts=3, rng=np.random.default_rng(0))
                coef = [f"{n.th[0] / n.scale:.3g}" for t in m.terms for n in t.nodes() if n.kind == 'lin']
                print(f"seed {sd} {str(warp):7s} {'held ' if hold else 'free '} {m.score:8.1f}  logml {m.logml + m.offset:8.1f}  {m.key():28s} coefficient {coef}  "
                      f"noise: same size {np.exp(m.hyp[1]):.3g}, outside {np.exp(m.hyp[2]):.3g}, relative {np.exp(m.hyp[3]):.3g}")
    print(f"{time.time() - t0:.0f} s")
