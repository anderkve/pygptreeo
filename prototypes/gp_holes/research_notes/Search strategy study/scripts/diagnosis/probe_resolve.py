"""Diagnosis: what resolve proposes for x2*x3*H(x1) of i.39.11, seed 1."""
import numpy as np
from threadpoolctl import threadpool_limits

import run_baseline
import gpholes
from gpholes import Model, transforms, resolve
from truth import Build

with threadpool_limits(limits=1):
    for nm, text, sd, X, y, ystd, tests, inputs in run_baseline.problems('srsd'):
        if nm == 'i.39.11' and sd == 1:
            break
    targets, outer = transforms(y, ystd, None)
    print('x1 from', X[:, 0].min(), 'to', X[:, 0].max(), ' sorted lowest:', np.sort(X[:, 0])[:4])
    B = Build(X, inputs).names
    m = Model([eval("H(x1, factors=[x2, x3])", {'__builtins__': {}}, B)])
    m.y_scale = ystd
    for node in (n for t in m.terms for n in t.nodes()):
        for k in np.flatnonzero(node.free):
            values = gpholes.nice(node, k)
            node.free[k] = values is None or not np.isclose(values, node.th[k]).any()
    data = (X, *targets[None])
    m.fit(*data, maxiter=300, restarts=6, rng=np.random.default_rng(0))
    print('hole model', m.score, np.exp(m.hyp))
    for rule, c in resolve(m, *data):
        c.fine = True
        c = gpholes.snap(c.fit(*data, maxiter=300), *data).condition(*data)
        print(f"   {c.score:9.2f}  {rule:20s} {c.key()}   {c.text(ystd)}")
