"""i.29.16 under the square: which starts of the fit of the right merge reach
the optimum with low noise, and after how many iterations."""
import copy, sys, time
import numpy as np
import gpholes as G
from exp_common import build, data, transforms

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
X, y, ystd, tests, inputs = data('srsd4', 'i.29.16', seed)
targets, outer = transforms(y, ystd)
T = targets['square']
rng = np.random.default_rng(0)
for label, text, hold in (('H(x3 - x4, x1, x2), c held', "H(add(x3, x4, -1), x1, x2)", True),
                          ('H(x3 + c*x4, x1, x2), c free', "H(add(x3, x4, -1), x1, x2)", False),
                          ('H(x1 - x2, x3, x4), c held', "H(add(x1, x2, -1), x3, x4)", True),
                          ('H(x1, x2, x3, x4)', "H(x1, x2, x3, x4)", True)):
    base = build(text, X, 'square', targets, outer, ystd, hold=hold)
    res = []
    for k in range(13):
        m = copy.deepcopy(base)
        if k:                           # as the restarts of Model.fit
            for t in m.terms:
                t.amp[0] = rng.uniform(-1.5, 1.5)
                t.ls[:] = rng.uniform(-1.5, 1.5, len(t.ls))
            m.hyp[0] = rng.uniform(-1.5, 1.5)
            m.hyp[1:] = rng.uniform(-3, -1, 3)
        row = []
        for it in (20, 60, 300):
            q = copy.deepcopy(m)
            q.fine = it == 300
            q.rescale(X, *T).fit(X, *T, maxiter=it)
            row.append(q.score0 if it < 300 else q.score)
        res.append(row)
    res = np.array(res)
    print(f"{label:30s} default start: {np.round(res[0], 1)};  12 random starts, score after 300: "
          f"{np.round(np.sort(res[1:, 2])[::-1], 0)}")
    print(f"{'':30s} after 20 iterations: {np.round(np.sort(res[1:, 0])[::-1], 0)}")
