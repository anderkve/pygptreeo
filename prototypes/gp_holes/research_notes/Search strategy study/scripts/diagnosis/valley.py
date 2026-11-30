"""Diagnosis: the score of hand-written models along a path to the right formula,
each fitted as truth.py fits a formula (simple values held, 6 restarts)."""
import sys

import numpy as np
from threadpoolctl import threadpool_limits

import run_baseline
from gpholes import Model, nice, transforms
from truth import Build

SPECS = {
    'srsd4/i.29.16/1': [
        (None, "H(x1, x2, x3, x4)"),
        (None, "H(x1, x2, add(x3, x4, -1))"),
        ('square', "H(x1, x2, x3, x4)"),
        ('square', "H(x1, x2, add(x3, x4, -1))"),
        ('square', "H(x3, x4, add(x1, x2, -1))"),
        ('square', "H(x1, x2), H(x1, x2, factors=[cos(add(x3, x4, -1), 1)])"),
        ('square', "H(x1), H(x2), H(x1, x2, factors=[cos(add(x3, x4, -1), 1)])"),
        ('square', "T(pw(x1, 2)), T(pw(x2, 2)), H(x1, x2, factors=[cos(add(x3, x4, -1), 1)])"),
        ('square', "H(x1, x2), H(x2, factors=[x1, cos(add(x3, x4, -1), 1)])"),
        ('square', "H(x1, x2), T(x1, x2, cos(add(x3, x4, -1), 1))"),
        ('square', "T(pw(x1, 2)), T(pw(x2, 2)), H(x2, factors=[x1, cos(add(x3, x4, -1), 1)])"),
        ('square', "T(pw(x1, 2)), T(pw(x2, 2)), H(add(x3, x4, -1), factors=[x1, x2])"),
        ('square', "T(pw(x1, 2)), T(pw(x2, 2)), T(x1, x2, cos(add(x3, x4, -1), 1))"),
    ],
    'srsd3/i.15.3x/0': [
        (None, "H(x1, x2, x3)"),
        (None, "H(x1, x2, mul(x2, x3))"),
        (None, "H(x1, mul(x2, x3))"),
        (None, "H(add(x1, mul(x2, x3), -1), x2)"),
        (None, "H(add(x1, mul(x2, x3), -1))"),
        (None, "T(add(x1, mul(x2, x3), -1))"),
        (None, "H(add(x1, mul(x2, x3), -1), factors=[aff(x2, -1/C**2, -0.5, 2)])"),
        (None, "T(x1), T(x2, x3, aff(x2, -1/C**2, -0.5, 2))"),
        (None, "T(x1, aff(x2, -1/C**2, -0.5, 2)), T(x2, x3, aff(x2, -1/C**2, -0.5, 2))"),
        (None, "T(add(x1, mul(x2, x3), -1), aff(x2, -1/C**2, -0.5, 2))"),
    ],
    'srsd2/bonus.20/1': [
        (None, "H(x1, x2, x3)"),
        (None, "H(mul(x1, x2, -1), x3)"),
        (None, "H(mul(x1, x2, -1)), H(mul(x1, x2, -1), factors=[sin(x3, 1, 0, 2)])"),
        (None, "H(mul(x1, x2, -1)), T(pw(mul(x1, x2, -1), 2), sin(x3, 1, 0, 2))"),
        (None, "T(pw(mul(x1, x2, -1), 3)), T(mul(x1, x2, -1)), T(pw(mul(x1, x2, -1), 2), sin(x3, 1, 0, 2))"),
        ('log', "H(x1, x2, x3)"),
        ('log', "H(mul(x1, x2, -1), x3)"),
        ('log', "H(log(mul(x1, x2, -1)), x3)"),
    ],
    'srsd2/bonus.14/0': [
        (None, "H(x1, x2, x3, x4, x5)"),
        (None, "H(x3, x4, x5, factors=[x1, cos(x2, 1)])"),
        (None, "H(x3, x4, factors=[x1, cos(x2, 1), log(x5)]), H(x3, x4, factors=[x1, cos(x2, 1)])"),
        (None, "H(x3, x4, factors=[x1, cos(x2, 1), aff(x5, 0.5, -1)]), H(x3, x4, factors=[x1, cos(x2, 1)])"),
        (None, "H(x3, x5, factors=[x1, cos(x2, 1), pw(x4, 3)]), H(x3, x5, factors=[x1, cos(x2, 1)])"),
        (None, "H(x5, factors=[x1, cos(x2, 1), pw(x4, 3), pw(x3, -2)]), H(x3, x5, factors=[x1, cos(x2, 1)])"),
        (None, "H(x4, factors=[x1, cos(x2, 1), pw(x3, -2), aff(x5, 0.5, -1)]), H(x3, x4, factors=[x1, cos(x2, 1)])"),
        (None, "H(x5, factors=[x1, cos(x2, 1), pw(x4, 3), pw(x3, -2)]), T(x1, cos(x2, 1), x3)"),
        (None, "T(x1, cos(x2, 1), pw(x4, 3), pw(x3, -2), log(x5)), T(x1, cos(x2, 1), x3)"),
        (None, "T(x1, cos(x2, 1), x3), T(x1, cos(x2, 1), pw(x4, 3), pw(x3, -2)), T(x1, cos(x2, 1), pw(x4, 3), pw(x3, -2), aff(x5, 0.5, -1))"),
    ],
    'srsd3/i.16.6/0': [
        (None, "H(x1, x2)"),
        (None, "H(add(x1, x2), mul(x1, x2))"),
        (None, "H(mul(x1, x2), factors=[add(x1, x2)])"),
        (None, "H(x1, x2, factors=[add(x1, x2)])"),
        (None, "T(add(x1, x2))"),
        (None, "T(add(x1, x2), aff(mul(x1, x2), 1/C**2, -1))"),
    ],
    'srsd/i.39.11/1': [
        (None, "H(x1, x2, x3)"),
        (None, "H(x1, factors=[x2, x3])"),
        (None, "T(x2, x3, pw(x1, -1), aff(x1, -1, -1, -1))"),
        (None, "T(x2, x3, aff(x1, -1, -1))"),
    ],
}


@threadpool_limits.wrap(limits=1)
def main(key):
    which, name, seed = key.split('/')
    for nm, text, sd, X, y, ystd, tests, inputs in run_baseline.problems(which):
        if nm == name and sd == int(seed):
            break
    targets, outer = transforms(y, ystd, None)
    outer = {o[0]: o[1:] for o in outer}
    print(key, text)
    for name_outer, form in SPECS[key]:
        try:
            terms = eval(form, {'__builtins__': {}}, Build(X, inputs).names)
        except (LookupError, StopIteration) as e:
            print(f"   cannot be written: {name_outer} {form}")
            continue
        m = Model(list(terms) if isinstance(terms, tuple) else [terms])
        m.y_scale = ystd
        if name_outer:
            m.warp, (m.offset, m.warp_args) = name_outer, outer[name_outer]
        for node in (n for t in m.terms for n in t.nodes()):
            for k in np.flatnonzero(node.free):
                values = nice(node, k)
                node.free[k] = values is None or not np.isclose(values, node.th[k]).any()
        data = (X, *targets[name_outer])
        m.fit(*data, maxiter=300, restarts=6, rng=np.random.default_rng(0))
        h = np.exp(m.hyp)
        print(f"   {m.score:9.2f}  noise {h[1]:.1e} outside {h[2]:.1e} relative {h[3]:.3f}  {m.key()}", flush=True)


for key in sys.argv[1:] or SPECS:
    main(key)
