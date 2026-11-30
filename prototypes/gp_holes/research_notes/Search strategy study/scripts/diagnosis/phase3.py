"""Diagnosis, phase 3: the search as it is on harder targets. Every candidate is logged.

    python phase3.py OUT RUN [RUN ...]

A run is NAME/SEED or NAME/SEED/noouter (no function around the expression) or NAME/SEED/steps=K.
NAME is a target built here (TARGETS) or SET:TARGET of run_baseline.problems.
"""
import os
import pickle
import sys
import time

import numpy as np

import gpholes
import run_baseline
import run_benchmark
import run_held_out
from gpholes import Model, nice, transforms
from truth import Build

OUTER = gpholes.CFG['outer']
G = "(x[{0}] - 1) / (x[{0}] + 2)"
LOG1 = dict(kind='default', positive=True, negative=False)
# Built for phase 3. 'two': bonus.14 without its first two factors and with a second function of the
# kind that the search gets wrong there. 'dist3', 'dist4': I.8.14 in 3 and 4 dimensions.
SRSD = {
    'two': dict(name='two', formula='-r + d^3/r^2 * (a - 1)/(a + 2) * (b - 1)/(b + 2)',
                expression=f"-x[0] + x[1] ** 3 / x[0] ** 2 * {G.format(2)} * {G.format(3)}",
                samplers=[dict(LOG1, low=0.01, high=1.0), dict(LOG1, low=0.01, high=1.0),
                          dict(LOG1, low=0.1, high=10.0), dict(LOG1, low=0.1, high=10.0)]),
    # bonus.7 with the power 1.5 in place of the root, which no function around the expression undoes.
    'pow15': dict(name='pow15', formula='1e45*(8*pi*G*rho/3 - alpha*c^2/d^2)^1.5',
                  expression="1e45 * (8 * np.pi * 6.6743e-11 * x[0] / 3 - x[1] * 299792458.0 ** 2 / x[2] ** 2) ** 1.5",
                  samplers=[dict(LOG1, low=1e-28, high=1e-26),
                            dict(kind='integer', low=-1.0, high=2.0, positive=True, negative=True),
                            dict(LOG1, low=1e25, high=1e27)]),
}
BENCH = {
    'dist3': ('dist3', 'sqrt((x2 - x1)^2 + (x4 - x3)^2 + (x6 - x5)^2)',
              lambda X: np.sqrt(((X[:, 1::2] - X[:, ::2]) ** 2).sum(1)), [(1.0, 5.0)] * 6),
    'dist4': ('dist4', 'sqrt((x2 - x1)^2 + (x4 - x3)^2 + (x6 - x5)^2 + (x8 - x7)^2)',
              lambda X: np.sqrt(((X[:, 1::2] - X[:, ::2]) ** 2).sum(1)), [(1.0, 5.0)] * 8),
}
C7 = -3 * 299792458.0 ** 2 / (8 * np.pi * 6.6743e-11)
TRUTH = {
    'pow15': [(None, f"T(pw(add(x1, mul(x2, x3, -2), {C7!r}), 1.5))")],
    'two': [(None, "T(x1), T(pw(x2, 3), pw(x1, -2)), T(pw(x2, 3), pw(x1, -2), aff(x3, 0.5, -1)), "
                   "T(pw(x2, 3), pw(x1, -2), aff(x4, 0.5, -1)), "
                   "T(pw(x2, 3), pw(x1, -2), aff(x3, 0.5, -1), aff(x4, 0.5, -1))")],
    'dist3': [('square', "T(pw(add(x1, x2, -1), 2)), T(pw(add(x3, x4, -1), 2)), T(pw(add(x5, x6, -1), 2))")],
    'dist4': [('square', "T(pw(add(x1, x2, -1), 2)), T(pw(add(x3, x4, -1), 2)), T(pw(add(x5, x6, -1), 2)), "
                         "T(pw(add(x7, x8, -1), 2))")],
}


def problem(name, seed):
    """(which, X, y, ystd, tests, inputs) of a run."""
    if name in SRSD:
        X, y, tests = run_held_out.srsd_data(SRSD[name], {}, seed)
        ystd = np.std(y)
        return 'srsd', X, y / ystd, ystd, {k: (Xs, fs / ystd) for k, (Xs, fs) in tests.items()}, None
    if name in BENCH:
        return ('benchmark',) + run_benchmark.data(BENCH[name], 100, 0.01, seed) + (None,)
    which, target = name.split(':')
    for nm, text, sd, X, y, ystd, tests, inputs in run_baseline.problems(which):
        if nm == target and sd == seed:
            return which, X, y, ystd, tests, inputs


def fitted(form, X, y, ystd, inputs=None, restarts=6):
    """A hand-written model (outer function, terms as in truth.py), fitted as truth.py fits a formula."""
    targets, outer = transforms(y, ystd, None)
    outer = {o[0]: o[1:] for o in outer}
    name_outer, text = form
    terms = eval(text, {'__builtins__': {}}, Build(X, inputs).names)
    m = Model(list(terms) if isinstance(terms, tuple) else [terms])
    m.y_scale = ystd
    if name_outer:
        m.warp, (m.offset, m.warp_args) = name_outer, outer[name_outer]
    for node in (n for t in m.terms for n in t.nodes()):
        for k in np.flatnonzero(node.free):
            values = nice(node, k)
            node.free[k] = values is None or not np.isclose(values, node.th[k]).any()
    data = (X, *targets[name_outer])
    return m.fit(*data, maxiter=300, restarts=restarts, rng=np.random.default_rng(0)).condition(*data)


if __name__ == '__main__':
    out = sys.argv[1]
    for run in sys.argv[2:]:
        name, seed, *opts = run.split('/')
        which, X, y, ystd, tests, inputs = problem(name, int(seed))
        cfg = dict(outer=() if 'noouter' in opts else OUTER)
        cfg.update({'max_steps': int(o[6:]) for o in opts if o.startswith('steps=')})
        gpholes.LOG = []
        t0, c0 = time.time(), sum(os.times()[:4])
        model, trace, info = gpholes.search(X, y, y_scale=ystd, seed=int(seed), verbose=False, workers=2, **cfg)
        err = run_baseline.errors(model.predict, tests)
        right = run_baseline.is_right(which, model.n_holes(), err)
        truth = None
        if name in TRUTH:
            truth = max(fitted(f, X, y, ystd, inputs).score for f in TRUTH[name])
        print(f"{run}: score {model.score:.1f}, formula {truth and round(truth, 1)}, holes {model.n_holes()}, "
              f"right {right}, out {err['out']}, {info['n_fits']} fits, {time.time() - t0:.0f} s, "
              f"cpu {sum(os.times()[:4]) - c0:.0f}: {model.text(ystd)}", flush=True)
        pickle.dump(dict(log=gpholes.LOG, trace=trace, seconds=time.time() - t0, fits=info['n_fits'], X=X, y=y,
                         ystd=ystd, inputs=inputs, result=model.key(), score=model.score, truth=truth, right=right,
                         err=err, text=model.text(ystd), rules=info['rules'], tests=tests),
                    open(f"{out}/{run.replace('/', '_').replace(':', '_')}.pkl", 'wb'))
