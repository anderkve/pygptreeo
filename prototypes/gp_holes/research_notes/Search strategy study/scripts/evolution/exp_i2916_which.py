"""Which starts of the fit of the right merge reach the optimum with low noise."""
import copy, sys
import numpy as np
import gpholes as G
from exp_common import build, data, transforms

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
X, y, ystd, tests, inputs = data('srsd4', 'i.29.16', seed)
targets, outer = transforms(y, ystd)
T = targets['square']
rng = np.random.default_rng(1)
base = build("H(add(x3, x4, -1), x1, x2)", X, 'square', targets, outer, ystd, hold=False)
rows = []
for k in range(40):
    m = copy.deepcopy(base)
    t = m.terms[0]
    t.amp[0] = rng.uniform(-1.5, 1.5)
    t.ls[:] = rng.uniform(-1.5, 1.5, 3)
    m.hyp[0] = rng.uniform(-1.5, 1.5)
    m.hyp[1:] = rng.uniform(-3, -1, 3)
    start = np.concatenate([t.amp, t.ls, m.hyp])
    m.fine = False
    m.rescale(X, *T).fit(X, *T, maxiter=20)
    rows.append((m.score0, start, np.concatenate([t.amp, t.ls, m.hyp])))
rows.sort(key=lambda r: -r[0])
print('score0   start: amp, ls(u, x1, x2), const, noise x3      ->  end')
for s, a, b in rows:
    print(f"{s:7.1f}  {np.round(a, 1)}  ->  {np.round(b, 1)}")
