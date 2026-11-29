"""A probe for the proposal "one mechanism for a hole of one input" (NOTES.md).

    python run_one_input.py [CASE ...]

For a fitted model with a hole of one input u, the hole is replaced by one or
two terms from families of functions of u, each with at most two parameters.
A term w*v, with a Gaussian weight w, changes the covariance of the targets by
a matrix of rank one, so with C the covariance without the hole and the other
parameters held, its log evidence gain at the best variance of the weight is

    0.5*(rho - 1 - log(rho)),   rho = (v'C^-1 y)^2 / (v'C^-1 v),

and the parameters of a family are fitted to that. Printed for each case: the
gain of the hole itself, the best single terms, the best pairs of functions
without a parameter, and the best pairs of one such function and one family.
The probe is not part of the search.
"""
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

import run_baseline
import truth
from gpholes import Model, nice, transforms

# name: (set, target, seed, function around the expression, model with a hole, what the hole is)
CASES = {
    'I.6.2': ('benchmark', 'I.6.2', 0, None, "H(mul(x1,x2,-1), factors=[pw(x2,-1)])", 'exp(-u^2/2)'),
    'I.37.4': ('benchmark', 'I.37.4', 0, None, "T(add(x1,x2)), H(x3, factors=[pw(mul(x1,x2),0.5)])", 'cos(u)'),
    'bonus.1': ('srsd2', 'bonus.1', 0, 'inv', "H(x4, factors=[pw(x3,2), pw(x1,-2), pw(x2,-2)])", 'sin(u/2)^4'),
    'i.32.17': ('srsd3', 'i.32.17', 0, 'log', "T(log(x1)), T(log(x2)), H(mul(x4,x3,-1))", '-2 log|1 - u^2|'),
    'bonus.14': ('srsd2', 'bonus.14', 0, None,
                 "T(x1, cos(x2,1), x3), H(x5, factors=[x1, cos(x2,1), pw(x4,3), pw(x3,-2)])", '1 - 3/(u + 2)'),
    'bonus.20': ('srsd2', 'bonus.20', 0, None,
                 "T(pw(mul(x1,x2,-1),2), cos(x3,2)), T(pw(mul(x1,x2,-1),3)), H(mul(x1,x2,-1))", 'u - u^2/2'),
    'II.11.28': ('benchmark', 'II.11.28', 0, None, "H(mul(x1,x2))", '3/(1 - u/3) - 2'),
    'I.30.5': ('benchmark', 'I.30.5', 0, None, "H(mul(mul(x1,x2,-1),x3,-1))", 'arcsin(u), which no family has'),
    'planck': ('empirical', 'planck', 0, None, "T(log(x1)), T(mul(x1,x2,-1)), H(mul(x1,x2,-1))",
               '-log(1 - exp(-c*u))'),
}


def families(u):
    """The families of functions of the values u of one input, as (name,
    function of the parameters, starting values): powers and the logarithm,
    exp(r*v) for v one of u, u^2 and 1/u, sin(b*u) and cos(b*u); a power or
    the logarithm of 1 + c*f for each of these f; and powers and the
    logarithm of a sine or a cosine."""
    span = u.max() - u.min()
    powers = (1, 2, 3, -1, -2) + ((0.5, -0.5, 1.5) if (u > 0).all() else ())
    out = [(f"u^{p:g}", (lambda th, p=p: u ** p), [()]) for p in powers]
    out.append(('log|u|', lambda th: np.log(np.abs(u)), [()]))
    inner = [('u', lambda r: u, [()]), ('u^2', lambda r: u ** 2, [()]), ('1/u', lambda r: 1 / u, [()])]
    for name, v in (('u', u), ('u^2', u ** 2), ('1/u', 1 / u)):
        rates = [(c / np.abs(v).max(),) for c in (-8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8)]
        inner.append((f"exp(r*{name})", (lambda r, v=v: np.exp(r[0] * v)), rates))
    freqs = [(2 * np.pi * k / span,) for k in (0.4, 0.5, 0.75, 1, 1.5, 2, 3, 4)]
    waves = [('sin(b*u)', lambda b: np.sin(b[0] * u), freqs), ('cos(b*u)', lambda b: np.cos(b[0] * u), freqs)]
    inner += waves
    out += inner[3:]
    for name, f, starts in inner:
        for st in starts[::3]:
            v = f(st)
            cs = [c / np.abs(v).max() for c in (-0.95, -0.5, 0.5, 2, 10)]
            if not len(st):         # ... and a zero of 1 + c*v between neighbouring points
                vs = np.sort(v)
                cs += list(-1 / (0.5 * (vs[1:] + vs[:-1]))[::4])
            at = [(c,) + tuple(st) for c in cs]
            for p in (-2, -1, -0.5, 0.5):
                out.append((f"(1 + c*{name})^{p:g}", (lambda th, f=f, p=p: np.abs(1 + th[0] * f(th[1:])) ** p
                                                        if p % 1 == 0 else (1 + th[0] * f(th[1:])) ** p), at))
            out.append((f"log|1 + c*{name}|", (lambda th, f=f: np.log(np.abs(1 + th[0] * f(th[1:])))), at))
    for name, f, starts in waves:
        out += [(f"{name}^{p}", (lambda th, f=f, p=p: f(th) ** p), starts) for p in (2, 3, 4)]
        out.append((f"log|{name}|", (lambda th, f=f: np.log(np.abs(f(th)))), starts))
    merged = {}
    for name, f, starts in out:
        merged.setdefault(name, [f, []])[1] += starts
    return [(name, f, starts) for name, (f, starts) in merged.items()]


def fitted(case):
    """The model of a case, fitted, and its data."""
    which, name, seed, outer_name, text, _ = CASES[case]
    X, y, ystd, inputs = next(p[3:6] + p[7:] for p in run_baseline.problems(which) if p[0] == name and p[2] == seed)
    targets, outer = transforms(y, ystd)
    terms = eval(text, {'__builtins__': {}}, truth.Build(X, inputs).names)
    m = Model(list(terms) if isinstance(terms, tuple) else [terms])
    m.y_scale = ystd
    if outer_name:
        m.warp, (m.offset, m.warp_args) = outer_name, {o[0]: o[1:] for o in outer}[outer_name]
    for node in (n for t in m.terms for n in t.nodes()):
        for k in np.flatnonzero(node.free):
            values = nice(node, k)
            node.free[k] = values is None or not np.isclose(values, node.th[k]).any()
    z, w = targets[outer_name]
    return m.fit(X, z, w, maxiter=300, restarts=3, rng=np.random.default_rng(0)), X, z, w


def probe(case):
    m, X, z, w = fitted(case)
    i = next(k for k, t in enumerate(m.terms) if t.feats is not None)
    t, n = m.terms[i], len(z)
    cache = [dict(free_a=True, free_u=True) for _ in m.terms]
    m.solve(X, z, w, cache)
    K = m.covariance(sum(c['K'] for c in cache) + np.exp(2 * m.hyp[0]) + np.zeros((n, n)), w)
    a = cache[i]['a']
    t0 = time.time()
    # Without the hole the constant has to be free: the widest for which C has a Cholesky factor.
    for wide in (4.0, 0.0, -2.0, -50.0):
        C = K - cache[i]['K'] + max(0.0, np.exp(wide) - np.exp(2 * m.hyp[0]))
        try:
            chol = cho_factor(C, lower=True)
            break
        except np.linalg.LinAlgError:
            pass
    Cy = cho_solve(chol, z)
    base = -0.5 * z @ Cy - np.log(np.diag(chol[0])).sum() - 0.5 * n * np.log(2 * np.pi)
    count = [0]

    def column(v):
        """The term a*v, with unit mean square, and C^-1 of it. None if it cannot be a term."""
        count[0] += 1
        v = a * v
        if not np.isfinite(v).all() or not v.std() > 0:
            return None
        v = v / np.sqrt(np.mean(v ** 2))
        return v, cho_solve(chol, v)

    def gain(v):
        """The evidence gain of one term."""
        c = column(v)
        if c is None:
            return 0.0
        rho = (c[0] @ Cy) ** 2 / (c[0] @ c[1])
        return 0.5 * (rho - 1 - np.log(rho)) if rho > 1 else 0.0

    def fit2(v, first):
        """y'C^-1 V (V'C^-1 V)^-1 V'C^-1 y for the two terms `first` (its C^-1 v, q and g) and a*v."""
        c = column(v)
        Cv1, q1, g1 = first
        if c is None:
            return q1 * q1 / g1
        q2, g2, g12 = c[0] @ Cy, c[0] @ c[1], c[0] @ Cv1
        det = g1 * g2 - g12 ** 2
        return (q1 * q1 * g2 - 2 * q1 * q2 * g12 + q2 * q2 * g1) / det if det > 1e-9 * g1 * g2 else q1 * q1 / g1

    def gain2(v1, v2):
        """The evidence gain of two terms, with the best variances of their weights."""
        V = np.column_stack([column(v1)[0], column(v2)[0]])
        b, G = V.T @ Cy, V.T @ cho_solve(chol, V)

        def loss(ls):
            S = np.diag(np.exp(ls))
            return -(0.5 * b @ np.linalg.solve(np.linalg.inv(S) + G, b)
                     - 0.5 * np.linalg.slogdet(np.eye(2) + S @ G)[1])
        return -minimize(loss, [5.0, 5.0], method='Nelder-Mead').fun

    def best(value, starts):
        """The best parameters of a family for `value`, from its two best starts."""
        if not len(starts[0]):
            return value(()), ()
        tried = sorted(((value(st), st) for st in starts), key=lambda r: -r[0])[:2]
        out = tried[0]
        for _, st in tried:
            r = minimize(lambda th: -value(th), st, method='Nelder-Mead',
                         options=dict(maxiter=120, xatol=1e-6, fatol=1e-4))
            if -r.fun > out[0]:
                out = (-r.fun, tuple(r.x))
        return out

    fams = families(t.feats[0](X)) + ([('1', lambda th: np.ones(n), [()])] if t.factors else [])
    one = sorted(((*best(lambda th, f=f: gain(f(th)), starts), name) for name, f, starts in fams),
                 key=lambda r: -r[0])
    t1 = time.time() - t0
    plain = [(name, f) for name, f, starts in fams if not len(starts[0])]
    both = sorted(((gain2(f1(()), f2(())), f"{n1}  +  {n2}") for k, (n1, f1) in enumerate(plain)
                   for n2, f2 in plain[k + 1:]), key=lambda r: -r[0])
    mixed = []
    for name1, f1 in plain:
        v1, Cv1 = column(f1(()))
        first = (Cv1, v1 @ Cy, v1 @ Cv1)
        for name, f, starts in fams:
            if len(starts[0]):
                g, th = best(lambda th, f=f: fit2(f(th), first), starts)
                mixed.append((g, name1, name, f1, f, th))
    mixed = sorted(mixed, key=lambda r: -r[0])[:8]
    mixed = sorted(((gain2(f1(()), f(th)), f"{name1}  +  {name} {np.round(th, 4).tolist()}")
                    for _, name1, name, f1, f, th in mixed), key=lambda r: -r[0])
    print(f"\n{case}: the hole is {CASES[case][5]}, with u = {t.feats[0].text()}")
    print(f"   {len(fams)} families; {t1:.1f} s for single terms, {time.time() - t0:.1f} s with the pairs; "
          f"{count[0]} evaluations; variance of the constant exp({wide:g})")
    print(f"   the hole itself            {m.logml - base:11.1f}")
    for g, th, name in one[:5]:
        print(f"   one term                   {g:11.1f}   {name} {np.round(th, 4).tolist()}")
    for g, text in both[:3]:
        print(f"   two without a parameter    {g:11.1f}   {text}")
    for g, text in mixed[:3]:
        print(f"   one without, one with      {g:11.1f}   {text}")


if __name__ == '__main__':
    for case in sys.argv[1:] or CASES:
        with np.errstate(all='ignore'):
            probe(case)
