"""Helpers for the small experiments of the agent `evolution` (scratch only)."""
import copy
import itertools
import time

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import threadpool_limits

import gpholes as G
from gpholes import Model, Node, Term, nice, transforms, var
from truth import Build

threadpool_limits(1)
FITS = [0]


def data(which, name, seed):
    from run_baseline import problems
    for nm, text, sd, X, y, ystd, tests, inputs in problems(which):
        if nm == name and sd == seed:
            return X, y, ystd, tests, inputs
    raise KeyError(name)


def build(text, X, outer_name, targets, outer, y_scale, hold=True):
    """A model from a formula in the notation of truth.py."""
    terms = eval(text, {'__builtins__': {}}, Build(X).names)
    terms = [copy.deepcopy(t) for t in (terms if isinstance(terms, tuple) else [terms])]
    m = Model(terms)
    m.y_scale = y_scale
    if outer_name:
        o = {o[0]: o[1:] for o in outer}[outer_name]
        m.warp, (m.offset, m.warp_args) = outer_name, o
    if hold:
        for node in (n for t in m.terms for n in t.nodes()):
            for k in np.flatnonzero(node.free):
                values = nice(node, k)
                node.free[k] = values is None or not np.isclose(values, node.th[k]).any()
    return m


def fit(m, X, targets, restarts=3, maxiter=300):
    t0 = time.time()
    d = (X, *targets[m.warp])
    m.fit(*d, maxiter=maxiter, restarts=restarts, rng=np.random.default_rng(0))
    FITS[0] += 1 + restarts
    m.seconds = time.time() - t0
    return m


def gains(m, X, targets, cands):
    """The closed-form gain in log evidence of a weighted term beside the fitted
    model m, the model's own parameters held: {name: gain} for {name: values}."""
    y, w = targets[m.warp]
    cache = [dict(free_a=True, free_u=True) for _ in m.terms]
    m.solve(X, y, w, cache)
    n = len(y)
    K = m.covariance(sum(c['K'] for c in cache) + np.exp(2 * m.hyp[0]) + np.zeros((n, n)), w)
    L = cholesky(K, lower=True)
    Ly = solve_triangular(L, y, lower=True)
    out = {}
    for name, v in cands.items():
        if not np.isfinite(v).all() or not v.std() > 0:
            continue
        x = solve_triangular(L, v / np.sqrt(np.mean(v ** 2)), lower=True)
        rho = (x @ Ly) ** 2 / (x @ x)
        out[name] = 0.5 * (rho - 1 - np.log(rho)) if rho > 1 else 0.0
    return out


def monomials(X, powers=(1, 2, -1), most=2):
    """Products of powers of up to `most` inputs, as {text: values}."""
    d = X.shape[1]
    out = {}
    with np.errstate(all='ignore'):
        for size in range(1, most + 1):
            for js in itertools.combinations(range(d), size):
                for ps in itertools.product(powers, repeat=size):
                    if any(p < 0 and not (X[:, j] > 0).all() for j, p in zip(js, ps)):
                        continue
                    name = '*'.join(f"x{j + 1}" + ('' if p == 1 else f"^{p}") for j, p in zip(js, ps))
                    out[name] = np.prod([X[:, j] ** p for j, p in zip(js, ps)], 0)
    return out


def greedy(m, X, T, outer, ystd, steps=6, top=12, say=print):
    """Greedy steps with the rules as they are, from the fitted model m: the
    best full fit of each step, while it gains. Returns the model and the fits."""
    n_fits, tried = 0, {m.key()}
    for s in range(1, steps + 1):
        cands = [(r, c) for r, c in G.moves(m, X, outer) + G.inside(m, X, *T) + G.resolve(m, X, *T)
                 if c.key() not in tried]
        best = {}
        for rule, c in cands:
            floor = getattr(c, 'floor', -np.inf)
            q = G._quick((c, X, T))
            q.__dict__.pop('floor', None)
            if q.score > floor and (q.key() not in best or q.score0 > best[q.key()][1].score0):
                best[q.key()] = (rule, q)
        order = sorted(best.values(), key=lambda rq: -rq[1].score0)
        short = order[:top] + [rq for rq in order[top:] if rq[0].startswith('resolve')]
        fulls = sorted(((rule, G._full((q, X, T))) for rule, q in short), key=lambda rq: -rq[1].score)
        n_fits += len(cands) + len(short)
        tried.update(q.key() for _, q in short)
        for rule, f in fulls[:2]:
            say(f"   step {s}: {f.score:8.1f}  {rule:18s} {f.key()}")
        if not fulls or fulls[0][1].score <= m.score:
            break
        m = fulls[0][1]
    return m, n_fits
