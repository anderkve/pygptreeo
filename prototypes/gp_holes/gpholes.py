"""Symbolic regression with GP holes (prototype).

A model is a sum of terms a(x) * H(u(x)) + w * b(x) + const, where a, b and u
are symbolic and each H ("hole") is an unknown function with a GP prior. Such a
model is itself a GP, so its evidence is closed-form. The search starts from a
single hole H(x1, ..., xd) and applies rewrite rules that replace holes with
more specific structure, keeping the models with the highest evidence.
"""
import copy
import itertools
import re
import time
from multiprocessing import Pool

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.lapack import dpotrf, dpotri, dpotrs, dtrtrs
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

CFG = dict(
    kernel='matern52',  # kernel of the holes: 'rbf' or 'matern52'
    node_cost=3.0,      # cost in log evidence of each symbolic function in a model
    power_cost=10.0,    # ... and, with costs='bic', of each exponent that is not a simple number
    within=3.0,         # a model that scores less than this below the best is an alternative to it
    costs='curvature',  # the cost of a fitted parameter: 'curvature' (see Model.cost) or 'bic'
    simple_odds=100.0,  # with 'curvature': the prior odds that an exponent is a simple number
    max_power=4,        # the largest integer power counted as simple; an exponent is within 2 more
    # Functions of one input; 'sin2' is the square of a sine. Also 'poly'.
    library=('pow', 'log', 'logabs', 'exp', 'aff', 'sin', 'sin2'),
    # Rules that are left out: regular expressions for their names (see search). The rule 'resolve'
    # is in the place of the other rules for a hole of one input, which '^resolve' in the place
    # of the first two entries brings back.
    off=('one input', '^peel$', 'log of sum$', ', beside$'),
    outer=('log', 'exp', 'expneg', 'inv', 'square'),    # functions around the expression; also 'sqrt'
    # The rule 'symmetry': 'off'; 'add'; 'replace', for it in place of the rules that it stands
    # in for (see moves); or 'first', where the best models get those rules once it has nothing new.
    symmetry='off',
)
# Values a fitted parameter is rounded to if the evidence allows (see nice).
NICE = {
    'mono': [np.array([-4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4])],
    'lin': [np.array([-2, -1, -0.5, 0.5, 1, 2])],
    'sin': [np.array([0, np.pi / 2]), None],
    'aff': [np.array([-2, -1, -0.5, 0.5, 1, 2]), np.array([-2, -1, -0.5, 0.5, 2])],
}
BOUNDS = {
    'mono': [(-6, 6)], 'lin': [(-50, 50)], 'exp': [(-50, 50)],
    'aff': [(-50, 50), (-6, 6)], 'sin': [(-2, 2), (1e-3, 100)], 'log': [],
    'poly': [(-50, 50)] * 8,
}
EXPONENT = {'pow': 0, 'mono': 0, 'aff': 1}      # which parameter of a node is an exponent
SCALED = {'lin': 0, 'exp': 0, 'aff': 0, 'sin': 1}   # ... and which multiplies the argument, as th/scale
OUTER_TEXT = {'log': 'exp({m})', 'exp': 'log({m}) + {c}', 'expneg': '{c} - log({m})', 'inv': '1/({m})',
              'sqrt': '({m})^2', 'square': 'sqrt({m})'}
QUICK = 20      # iterations of the short fit of a candidate
# The relative noise is at most 30%: with more, a constant explains any data as noise.
JITTER = 1e-8       # without a floor on the noise: added to the diagonal of the covariance, as a fraction of it
LOG_BOUNDS = {'amp': (-7, 4), 'ls': (-3, 5), 'const': (-7, 4), 'noise': (-9, 1), 'outside': (-9, 1),
              'relative': (-9, np.log(0.3)), 'factor': (-1, 1)}


def nice(node, k):
    """The simple values of parameter k of a node, or None."""
    if node.kind == 'pow':
        ints = np.arange(1, CFG['max_power'] + 1)
        return np.concatenate([-ints, ints, [-1.5, -0.5, 0.5, 1.5]])
    values = NICE[node.kind][k] if node.kind in NICE else None
    return values * node.scale if values is not None and SCALED.get(node.kind) == k else values


def warp(name, y):
    """The target z of a model with the function `name` around it, log|dz/dy|
    at each point and the constant of the function. None if it does not apply."""
    with np.errstate(all='ignore'):
        c = 0.0
        if name == 'log':                   # y = exp(m)
            ok, z, jac = (y > 0).all(), np.log(y), -np.log(y)
        elif name == 'exp':                 # y = log(m) + c
            c = y.max()
            ok, z, jac = True, np.exp(y - c), y - c
        elif name == 'expneg':              # y = c - log(m)
            c = y.min()
            ok, z, jac = True, np.exp(c - y), c - y
        elif name == 'inv':                 # y = 1/m, also for targets of both signs: a pole of y is a zero of m
            ok, z, jac = (y != 0).all(), 1 / y, -2 * np.log(np.abs(y))
        elif name == 'sqrt':                # y = m^2
            ok, z, jac = (y > 0).all(), np.sqrt(y), -np.log(2) - 0.5 * np.log(y)
        elif name == 'square':              # y = sqrt(m)
            ok, z, jac = (y > 0).all(), y ** 2, np.log(2) + np.log(y)
    if not ok or not (np.isfinite(z).all() and np.isfinite(jac).all()) or z.std() == 0:
        return None
    return z, jac, c


def unwarp(name, z, c):
    """y from the value z of the expression inside the function `name`."""
    with np.errstate(all='ignore'):
        return {'log': lambda: np.exp(z), 'exp': lambda: c + np.log(z), 'expneg': lambda: c - np.log(z),
                'inv': lambda: 1 / z, 'sqrt': lambda: z ** 2, 'square': lambda: np.sqrt(z)}[name]()


def num(v):
    return f"{v:.3g}"


def enclosed(s):
    """Whether s starts with a parenthesis that closes at its end."""
    depth = 0
    for i, c in enumerate(s):
        depth += (c == '(') - (c == ')')
        if depth == 0:
            return i == len(s) - 1 and c == ')'
    return False


def unit(s):
    """Whether s has no operation outside of parentheses."""
    return (enclosed(s) or not any(c in s for c in '+-*/^ ')
            or s[:3] in ('exp', 'sin', 'cos', 'log') and enclosed(s[3:]))


def wrap(s, base=False):
    """Parentheses around s if it is a sum, product or power. A power of a
    unit gets them only as the base of another power."""
    u, _, p = s.rpartition('^')
    if unit(s) or (not base and u and unit(u) and not any(c in p for c in '()*/ ')):
        return s
    return f"({s})"


class Node:
    """A symbolic function of the inputs, with parameters th. A parameter that
    multiplies the argument is kept as th*scale, with scale the size of the
    argument, so that the fitted values are of order one."""

    def __init__(self, kind, kids=(), th=(), free=None, j=None, bounds=None, scale=1.0):
        self.kind, self.kids, self.j, self.scale = kind, list(kids), j, scale
        self.th = np.array(th, float)
        self.free = np.ones(len(self.th), bool) if free is None else np.array(free, bool)
        if kind == 'pow':
            bounds = [(-CFG['max_power'] - 2, CFG['max_power'] + 2)]
        self.bounds = bounds or BOUNDS.get(kind, [])

    def __call__(self, X):
        k, th = self.kind, self.th
        if k == 'var':
            return X[:, self.j]
        u = self.kids[0](X)
        if k == 'mono':
            return u * self.kids[1](X) ** th[0]
        if k == 'lin':
            return u + th[0] / self.scale * self.kids[1](X)
        if k == 'pow':
            return u ** th[0]
        if k == 'exp':
            return np.exp(th[0] / self.scale * u)
        if k == 'aff':
            return (1 + th[0] / self.scale * u) ** th[1]
        if k == 'sin':
            return np.sin(th[0] + th[1] / self.scale * u)
        if k == 'log':
            return np.log(u)
        if k == 'logabs':
            return np.log(np.abs(u))
        if k == 'poly':                 # 1 + th[0]*v + th[1]*v^2 + ..., v = u/scale
            v = u / self.scale
            return 1 + sum(c * v ** (i + 1) for i, c in enumerate(th))

    def walk(self):
        yield self
        for kid in self.kids:
            yield from kid.walk()

    def text(self, key=False):
        """The expression as a string. With key=True free parameters are shown
        as '?', so that models with the same structure get the same string."""
        k = self.kind
        raw = [v / self.scale if SCALED.get(k) == i else v for i, v in enumerate(self.th)]
        p = ['?' if (key and f) else num(v) for v, f in zip(raw, self.free)]
        if k == 'var':
            return f"x{self.j + 1}"
        u = self.kids[0].text(key)
        if k == 'mono':
            v = self.kids[1].text(key)
            if p[0] == '1':
                return f"{wrap(u)}*{wrap(v)}"
            if p[0] == '-1':
                return f"{wrap(u)}/{wrap(v)}"
            if p[0].startswith('-'):
                return f"{wrap(u)}/{wrap(v, True)}^{p[0][1:]}"
            return f"{wrap(u)}*{wrap(v, True)}^{p[0]}"
        if k == 'lin':
            v = self.kids[1].text(key)
            if p[0] == '1':
                return f"({u} + {v})"
            if p[0] == '-1':
                return f"({u} - {wrap(v)})"
            return f"({u} + {p[0]}*{wrap(v)})"
        if k == 'pow':
            if p[0] == '1':
                return u
            if p[0] == '-1':
                return f"1/{wrap(u)}"
            if p[0].startswith('-'):
                return f"1/{wrap(u, True)}^{p[0][1:]}"
            return f"{wrap(u, True)}^{p[0]}"
        # c*u, written c/v if u is 1/v
        times = lambda c: f"{c}/{u[2:]}" if u.startswith('1/') else f"{c}*{wrap(u)}"
        if k == 'exp':
            return f"exp({times(p[0])})"
        if k == 'aff':
            return f"(1 + {times(p[0])})" + ('' if p[1] == '1' else f"^{p[1]}")
        if k == 'sin':
            if p[0] == '0':
                return f"sin({times(p[1])})"
            if p[0] == num(np.pi / 2):
                return f"cos({times(p[1])})"
            return f"sin({p[0]} + {times(p[1])})"
        if k == 'log':
            return f"log({u})"
        if k == 'logabs':
            return f"log|{u}|"
        if k == 'poly':
            c = ['?' if (key and f) else num(v / self.scale ** (i + 1))
                 for i, (v, f) in enumerate(zip(self.th, self.free))]
            terms = [f"{c[0]}*{wrap(u)}"] + [f"{ci}*{wrap(u, True)}^{i + 2}" for i, ci in enumerate(c[1:])]
            return '(' + ' + '.join(['1'] + terms).replace('+ -', '- ') + ')'


def var(j):
    return Node('var', j=j)


def free(roots):
    """Whether a node below the roots has a free parameter."""
    return any(n.free.any() for root in roots for n in root.walk())


def kernel(r2):
    """The kernel of the holes at squared distances r2, and g = -2 dk/d(r2)."""
    if CFG['kernel'] == 'rbf':
        k = np.exp(-0.5 * r2)
        return k, k
    r = np.sqrt(5 * r2)
    e = np.exp(-r)
    return (1 + r + r * r / 3) * e, 5 / 3 * (1 + r) * e


def kernel2(r2):
    """The second derivative of the kernel of the holes with respect to r2."""
    return np.exp(-0.5 * r2) / 4 if CFG['kernel'] == 'rbf' else 25 / 12 * np.exp(-np.sqrt(5 * r2))


class Term:
    """a(x) * H(u(x)) if feats is a list of nodes, w * a(x) if feats is None.
    a(x) is the product of the factors."""

    def __init__(self, factors=(), feats=None, amp=-0.5, ls=None):
        self.factors = list(factors)
        self.feats = None if feats is None else list(feats)
        self.amp = np.array([amp])                      # log amplitude
        n = 0 if feats is None else len(self.feats)
        self.ls = np.zeros(n) if ls is None else np.array(ls, float)   # log length scales

    def nodes(self):
        for root in self.factors + (self.feats or []):
            yield from root.walk()

    def factor_key(self):
        return '*'.join(sorted(f.text(True) for f in self.factors))

    def feat_keys(self):
        return None if self.feats is None else frozenset(f.text(True) for f in self.feats)

    def key(self):
        fk = self.feat_keys()
        hole = '' if fk is None else 'H(' + ', '.join(sorted(fk)) + ')'
        return '*'.join(s for s in (self.factor_key(), hole) if s) or '1'

    def scale(self, X):
        """a(x), unnormalised."""
        a = np.ones(len(X))
        for f in self.factors:
            a = a * f(X)
        return a

    def factor(self, X, ref):
        """a(x) in units of its rms over ref."""
        a = self.scale(X)
        return a / np.sqrt(np.mean((a if ref is X else self.scale(ref)) ** 2))

    def inputs(self, X, ref):
        """The hole inputs, standardised over ref. None without a hole."""
        if self.feats is None:
            return None
        U = np.column_stack([f(X) for f in self.feats])
        R = U if ref is X else np.column_stack([f(ref) for f in self.feats])
        return (U - R.mean(0)) / R.std(0)

    def K(self, Xa, Xb, ref):
        """The term's kernel matrix."""
        aa, Va = self.factor(Xa, ref), self.inputs(Xa, ref)
        ab, Vb = (aa, Va) if Xb is Xa else (self.factor(Xb, ref), self.inputs(Xb, ref))
        K = np.exp(2 * self.amp[0]) * np.outer(aa, ab)
        if Va is None:
            return K
        return K * kernel((Va[:, None] - Vb[None]) ** 2 @ np.exp(-2 * self.ls))[0]

    def train(self, X, c):
        """The term's kernel matrix K on the training inputs X and its pieces,
        into c: a(x) and its outer product P, the standardised hole inputs V
        and the squared differences E of each, and k and g of the hole (see
        kernel). What depends on no free parameter of a node is kept from the
        last call."""
        if 'P' not in c or c['free_a']:
            c['a'] = self.factor(X, X)
            c['P'] = np.outer(c['a'], c['a'])
        c['K'] = np.exp(2 * self.amp[0]) * c['P']
        if self.feats is None:
            return
        if 'E' not in c or c['free_u']:
            c['V'] = self.inputs(X, X)
            c['E'] = (c['V'][:, None] - c['V'][None]) ** 2
        w = np.exp(-2 * self.ls)
        c['k'], c['g'] = kernel(c['E'][:, :, 0] * w[0] if len(w) == 1 else c['E'] @ w)
        c['K'] *= c['k']

    def grad(self, W, c):
        """The derivatives of the negative log evidence with respect to the
        log amplitude, the log length scales, a(x) at each point and the
        standardised hole inputs at each point, from the pieces in c and
        W = K^-1 - alpha alpha^T of the whole model. The last two are None
        where c says that no parameter is free there."""
        A2 = np.exp(2 * self.amp[0])
        d_amp = np.sum(W * c['K'])
        if self.feats is None:
            return d_amp, None, A2 * (W @ c['a']) if c.get('free_a', True) else None, None
        w = np.exp(-2 * self.ls)
        A2W = A2 * W
        Q = A2W * c['P'] * c['g']
        d_ls = 0.5 * w * (Q.ravel() @ c['E'].reshape(-1, len(w)))
        d_a = (A2W * c['k']) @ c['a'] if c.get('free_a', True) else None
        d_V = (Q @ c['V'] - Q.sum(1)[:, None] * c['V']) * w if c.get('free_u', True) else None
        return d_amp, d_ls, d_a, d_V


def hole_values(t, c, alpha, sigma):
    """The posterior mean of the hole of term t at the points of the pieces c
    of Term.train, from alpha = K^-1 y there; the noise sigma in units of the
    hole; and the first and second derivatives of the mean with respect to
    the standardised inputs of the hole."""
    b, wl, A2 = c['a'] * alpha, np.exp(-2 * t.ls), np.exp(2 * t.amp[0])
    D = -A2 * wl * (c['V'] * (c['g'] @ b)[:, None] - c['g'] @ (b[:, None] * c['V']))
    k2 = kernel2(c['E'] @ wl)
    D2 = A2 * np.column_stack([(4 * k2 * w_j ** 2 * c['E'][:, :, j] - c['g'] * w_j) @ b for j, w_j in enumerate(wl)])
    return c['K'] @ alpha / c['a'], sigma / np.abs(c['a']), D, D2


class Model:
    """A sum of terms and a constant, with noise of the same size at every
    point and noise in proportion to the size of the target. With warp set,
    the sum is the expression inside that function (see warp), fitted to the
    transformed target: offset is then the term that makes its score one of the
    target itself, warp_args the scale of the transformed target and the
    constant of the function. The noise of the same size is then the noise
    inside the function, and there is noise of the same size outside it as
    well. The noise outside the function is carried through the transform.
    Where the noise of each target is given (see search), it takes the place
    of these, times one fitted factor. `fine` tells a full fit from a short
    one (see _quick): a short fit has a floor on the noise of the same size
    and a simpler score."""

    def __init__(self, terms, const=-1.0, noise=-2.0):
        self.terms = terms
        # log const amplitude, log noise: of the same size inside, outside, relative
        self.hyp = np.array([const, noise, -2.0, -3.0])
        self.score = -np.inf
        self.fine = True
        self.warp, self.offset, self.warp_args, self.y_scale = None, 0.0, None, 1.0

    def key(self):
        inner = ' + '.join(sorted(t.key() for t in self.terms)) or '0'
        return OUTER_TEXT[self.warp].format(m=inner, c='?') if self.warp else inner

    def n_holes(self):
        return sum(t.feats is not None for t in self.terms)

    def n_nodes(self):
        """The number of symbolic functions (the inputs themselves do not count)."""
        return sum(node.kind != 'var' for t in self.terms for node in t.nodes())

    def n_free_powers(self):
        return sum(node.free[EXPONENT[node.kind]] for t in self.terms for node in t.nodes()
                   if node.kind in EXPONENT)

    def low(self):
        """Whether the noise of the same size has no floor."""
        return self.fine

    def log_bounds(self, name):
        """The bounds of a log variance. With a floor, the noise of the same
        size is at least exp(-9) of the spread of the targets. Without one,
        the jitter of covariance() still leaves 1e-4 of the spread of the
        constant, which is at least exp(-7)."""
        return (-25, 1) if self.low() and name in ('noise', 'outside') else LOG_BOUNDS[name]

    def slots(self, given=False):
        """One (array, index, bounds, tag, term index, length scale index) per
        free parameter. For a parameter of a node the last entry tells whether
        the node is in a(x) and whether it is in the hole inputs. With given
        noise the only parameter of the noise is its factor."""
        out = []
        for i, t in enumerate(self.terms):
            out.append((t.amp, 0, LOG_BOUNDS['amp'], 'amp', i, None))
            out += [(t.ls, j, LOG_BOUNDS['ls'], 'ls', i, j) for j in range(len(t.ls))]
            in_a = [n for f in t.factors for n in f.walk()]
            in_u = [n for f in t.feats or [] for n in f.walk()]
            for node in in_a + in_u:
                where = any(n is node for n in in_a), any(n is node for n in in_u)
                out += [(node.th, k, node.bounds[k], 'th', i, where)
                        for k in range(len(node.th)) if node.free[k]]
        out.append((self.hyp, 0, LOG_BOUNDS['const'], 'const', None, None))
        if given:
            return out + [(self.hyp, 1, LOG_BOUNDS['factor'], 'factor', None, None)]
        out.append((self.hyp, 1, self.log_bounds('noise'), 'noise', None, None))
        if self.warp:
            out.append((self.hyp, 2, self.log_bounds('outside'), 'outside', None, None))
        out.append((self.hyp, 3, LOG_BOUNDS['relative'], 'relative', None, None))
        return out

    def noise(self, n, w):
        """The noise variance of each of n points. w has the variance at each
        point of noise outside the function, of relative noise and, if it is
        given, of the noise itself (see transforms). With a floor, the noise
        has a jitter of 1e-8."""
        s2 = np.exp(2 * self.hyp[1:])
        if w[2] is not None:
            return s2[0] * w[2]
        var = s2[0] + 1e-8 * (not self.low()) + s2[2] * w[1] * np.ones(n)
        return var + s2[1] * w[0] if self.warp else var

    def covariance(self, K, w):
        """K with the noise added to its diagonal, in place. Noise that is
        given or has no floor can be far below the variance of the model at a
        point, so K then has a jitter in proportion to that variance."""
        d = self.noise(len(K), w)
        K.flat[::len(K) + 1] += d + JITTER * np.diag(K) if self.low() or w[2] is not None else d
        return K

    def solve(self, X, y, w, cache):
        """The Cholesky factor of the covariance matrix of the targets and
        alpha = K^-1 y, or None if there is no factor. cache has a dict for
        each term (see Term.train)."""
        for t, c in zip(self.terms, cache):
            t.train(X, c)
        K = np.zeros((len(y), len(y)))
        for c in cache:
            K += c['K']
        K += np.exp(2 * self.hyp[0])
        if not np.isfinite(self.covariance(K, w)).all():
            return None
        U, info = dpotrf(K, lower=False)    # LAPACK called directly: scipy's wrappers take as long again
        if info:
            return None
        return U.T, dpotrs(U, y, lower=False)[0]

    def holes(self, X, y, w):
        """What the fit says of each hole at the data: for each term None or
        (see hole_values) the posterior mean of its hole, the noise in units
        of the hole, and the first and second derivatives of the mean with
        respect to the standardised inputs of the hole. Also the posterior
        mean of the constant. (None, None) if the fit fails."""
        cache = [dict(free_a=True, free_u=True) for _ in self.terms]
        solved = self.solve(X, y, w, cache)
        if solved is None:
            return None, None
        sigma = np.sqrt(self.noise(len(y), w))
        return ([None if t.feats is None else hole_values(t, c, solved[1], sigma)
                 for t, c in zip(self.terms, cache)], np.exp(2 * self.hyp[0]) * solved[1].sum())

    def rescale(self, X, y, w):
        """Multiply all variances by the factor that maximises the evidence,
        within their bounds. Not with given noise, which stays as it is."""
        if w[2] is not None:
            return self
        with np.errstate(all='ignore'):
            solved = self.solve(X, y, w, [dict(free_a=True, free_u=True) for _ in self.terms])
        if solved is not None and y @ solved[1] > 0:
            shift = 0.5 * np.log(y @ solved[1] / len(y))
            for t in self.terms:
                t.amp[0] = np.clip(t.amp[0] + shift, *LOG_BOUNDS['amp'])
            for i, name in enumerate(('const', 'noise', 'outside', 'relative')):
                self.hyp[i] = np.clip(self.hyp[i] + shift, *self.log_bounds(name))
        return self

    def nll_grad(self, p, X, y, slots, w, cache):
        """Negative log evidence and its gradient at the parameters p. cache
        has a dict for each term (see Term.train)."""
        for v, s in zip(p, slots):
            s[0][s[1]] = v
        n = len(y)
        with np.errstate(all='ignore'):
            solved = self.solve(X, y, w, cache)
            if solved is None:
                return 1e10, np.zeros(len(p))
            L, alpha = solved
            c2 = np.exp(2 * self.hyp[0])
            inv = dpotri(L, lower=True)[0]      # the lower triangle of the inverse, zeros above it
            W = inv + inv.T
            W.flat[::n + 1] *= 0.5
            W -= np.outer(alpha, alpha)
            nll = 0.5 * y @ alpha + np.log(np.diag(L)).sum() + 0.5 * n * np.log(2 * np.pi)
            diag = np.diag(W)
            if self.low() or w[2] is not None:  # the jitter of covariance() changes with the terms and the constant
                W = W + JITTER * np.diag(diag)
            d = [t.grad(W, c) for t, c in zip(self.terms, cache)]
            grad = np.zeros(len(p))
            for q, (arr, idx, _, tag, i, j) in enumerate(slots):
                if tag == 'amp':
                    grad[q] = d[i][0]
                elif tag == 'ls':
                    grad[q] = d[i][1][j]
                elif tag == 'const':
                    grad[q] = c2 * W.sum()
                elif tag == 'noise':
                    grad[q] = np.exp(2 * self.hyp[1]) * diag.sum()
                elif tag == 'outside':
                    grad[q] = np.exp(2 * self.hyp[2]) * (diag @ w[0])
                elif tag == 'relative':
                    grad[q] = np.exp(2 * self.hyp[3]) * (diag @ w[1])
                elif tag == 'factor':
                    grad[q] = np.exp(2 * self.hyp[1]) * (diag @ w[2])
                else:           # a parameter of a symbolic node, from differences of a(x) and the hole inputs
                    t, v, eps = self.terms[i], arr[idx], 1e-6 * max(1.0, abs(arr[idx]))
                    arr[idx] = v + eps
                    ap, Vp = j[0] and t.factor(X, X), j[1] and t.inputs(X, X)
                    arr[idx] = v - eps
                    am, Vm = j[0] and t.factor(X, X), j[1] and t.inputs(X, X)
                    arr[idx] = v
                    if j[0]:
                        grad[q] += (ap - am) @ d[i][2] / (2 * eps)
                    if j[1]:
                        grad[q] += np.sum((Vp - Vm) * d[i][3]) / (2 * eps)
            if not (np.isfinite(nll) and np.isfinite(grad).all()):
                return 1e10, np.zeros(len(p))
        return nll, grad

    def cost(self, X, y, slots, w, cache):
        """The cost of the fitted parameters from the curvature of the
        evidence. A parameter with a range (a log variance or length scale,
        an exponent, a phase) costs the logarithm of that range over
        sqrt(2 pi / H), the width that the data leave it, with H the second
        derivative of the negative log evidence. A rate, a frequency or a
        coefficient inside a symbolic function costs log(|value| /
        sqrt(12 / H)) + log 2 (Bartlett et al., arXiv:2211.11461)."""
        p = np.array([s[0][s[1]] for s in slots])
        kind = {id(n.th): n.kind for t in self.terms for n in t.nodes()}
        total = 0.0
        for q, (arr, idx, (lo, hi), tag, _, _) in enumerate(slots):
            h = 1e-4 * max(1.0, abs(p[q]))
            ends, grads = (max(p[q] - h, lo), min(p[q] + h, hi)), []
            for v in ends:
                at = p.copy()
                at[q] = v
                nll, grad = self.nll_grad(at, X, y, slots, w, cache)
                grads.append(grad[q] if nll < 1e10 else np.nan)
            H = (grads[1] - grads[0]) / (ends[1] - ends[0])
            if not H > 0:               # the evidence does not narrow this parameter
                continue
            if tag != 'th' or EXPONENT.get(kind[id(arr)]) == idx or (kind[id(arr)], idx) == ('sin', 0):
                lo, hi = LOG_BOUNDS.get(tag, (lo, hi))
                total += max(0.0, np.log((hi - lo) * np.sqrt(H / (2 * np.pi))))
            else:
                total += np.log(2) + max(0.0, np.log(abs(p[q]) * np.sqrt(H / 12)))
        for v, s in zip(p, slots):
            s[0][s[1]] = v
        return total

    def fit(self, X, y, w=None, maxiter=200, restarts=0, rng=None):
        """Maximise the evidence over the free parameters. The score is the log
        evidence less a cost for each parameter (see cost), each symbolic
        function, each term, each hole and each free exponent; with
        CFG['costs'] = 'bic' it has BIC for the parameters and no cost for a
        term or a hole. score0 has BIC and leaves out the cost of the
        exponents, for models that have not been through snap; a short fit
        has BIC in its score as well. Without w the relative noise follows y
        (see search)."""
        w = w or (None, y ** 2, None)
        slots = self.slots(w[2] is not None)
        cache = [dict(free_a=free(t.factors), free_u=free(t.feats or [])) for t in self.terms]
        bounds = [s[2] for s in slots]
        p0 = np.clip([s[0][s[1]] for s in slots], [b[0] for b in bounds], [b[1] for b in bounds])
        starts = [p0]
        for _ in range(restarts):
            p = p0.copy()
            for q, s in enumerate(slots):
                if s[3] not in ('th', 'factor'):
                    p[q] = (rng.uniform(-3, -1) if s[3] in ('noise', 'outside', 'relative')
                            else rng.uniform(-1.5, 1.5))
            starts.append(np.clip(p, [b[0] for b in bounds], [b[1] for b in bounds]))
        best = None
        for p in starts:
            r = minimize(self.nll_grad, p, args=(X, y, slots, w, cache), jac=True, method='L-BFGS-B',
                         bounds=bounds, options={'maxiter': maxiter})
            if best is None or r.fun < best.fun:
                best = r
        for v, s in zip(best.x, slots):
            s[0][s[1]] = v
        self.logml, self.n_par = -best.fun, len(slots)
        base = self.logml - CFG['node_cost'] * self.n_nodes() + self.offset
        self.score0 = base - 0.5 * self.n_par * np.log(len(y))
        self.score = self.score0 - CFG['power_cost'] * self.n_free_powers()
        if CFG['costs'] == 'curvature' and self.fine:
            # A parameter that the data do not narrow costs nothing, so each term and each hole has the
            # cost of a function.
            self.score = (base - self.cost(X, y, slots, w, cache)
                          - CFG['node_cost'] * (len(self.terms) + self.n_holes())
                          - np.log(CFG['simple_odds']) * self.n_free_powers())
        return self

    def condition(self, X, y, w=None):
        """Store what predict and text need."""
        w = w or (None, y ** 2, None)
        self.X = X
        K = sum((t.K(X, X, X) for t in self.terms), np.full((len(X), len(X)), np.exp(2 * self.hyp[0])))
        self.alpha = np.linalg.solve(self.covariance(K, w), y)
        return self

    def predict(self, Xs):
        """The target at Xs, in the units the search was given it in."""
        with np.errstate(all='ignore'):
            Ks = sum((t.K(Xs, self.X, self.X) for t in self.terms),
                     np.full((len(Xs), len(self.X)), np.exp(2 * self.hyp[0])))
        z = Ks @ self.alpha
        if self.warp is None:
            return z
        return unwarp(self.warp, z * self.warp_args[0], self.warp_args[1]) / self.y_scale

    def text(self, ystd=1.0):
        """The model as a string, with the posterior mean of the weights."""
        if self.warp:
            return OUTER_TEXT[self.warp].format(m=self.inner_text(self.warp_args[0]),
                                                c=num(self.warp_args[1]))
        return self.inner_text(ystd)

    def inner_text(self, ystd):
        out = []
        for t in self.terms:
            a = '*'.join(wrap(f.text()) for f in t.factors)
            if t.feats is None:
                an = t.scale(self.X)
                rms = np.sqrt(np.mean(an ** 2))
                w = np.exp(2 * t.amp[0]) * (an / rms) @ self.alpha / rms * ystd
                out.append(f"{num(w)}*{a}")
            else:
                hole = 'H(' + ', '.join(f.text() for f in t.feats) + ')'
                out.append(f"{a}*{hole}" if a else hole)
        out.append(num(np.exp(2 * self.hyp[0]) * self.alpha.sum() * ystd))
        return ' + '.join(out).replace('+ -', '- ')


def tidy(model):
    """Remove holes that another hole with the same factors contains, and
    repeated symbolic terms."""
    keep = []
    for i, t in enumerate(model.terms):
        fk = t.feat_keys()
        absorbed = False
        for j, o in enumerate(model.terms):
            if i == j or o.factor_key() != t.factor_key():
                continue
            ok = o.feat_keys()
            if fk is None:
                absorbed |= ok is None and j < i
            elif ok is not None:
                absorbed |= fk < ok or (fk == ok and j < i)
        if not absorbed:
            keep.append(t)
    model.terms = keep
    return model


def size_of(v):
    """The typical size of the values v."""
    return np.median(np.abs(v)) or np.abs(v).max()


def sine(f, X, k, phase=0.0):
    """A sine of the feature f with k periods over the data. It has to show
    at least 0.4 of a period over the data, and at most 60: half a period for
    an angle from 0 to pi, whose points do not reach the ends."""
    u = f(X)
    size, span = size_of(u), np.ptp(u)
    return Node('sin', [f], [phase, 2 * np.pi * k * size / span], scale=size,
                bounds=[(-2, 2), (0.8 * np.pi * size / span, 120 * np.pi * size / span)])


def library(f, X):
    """Candidate functions of the feature f: nodes with starting values."""
    u = f(X)
    inner = [f, Node('pow', [f], [2.0], [False])]
    if (u > 0).all():
        inner.append(Node('pow', [f], [-1.0], [False]))
        out = [Node('pow', [f], [p]) for p in (1.0, -1.0)] + [Node('log', [f])]
    else:               # a fitted exponent needs a positive argument
        out = [Node('pow', [f], [p], [False]) for p in (1.0, 2.0, 3.0, -1.0, -2.0)] + [Node('logabs', [f])]
    for g in inner:
        v = g(X)
        size, top = size_of(v), np.abs(v).max()
        out += [Node('exp', [g], [c * size / v.std()], scale=size) for c in (-1, 1)]
        # In units of the largest |v|, 1 + th*v/scale stays positive for |th| < 1.
        out += [Node('aff', [g], [c, -1.0], scale=top) for c in (-0.5, 0.5)]
        # Polynomials of degree 2 to 4 with constant term 1.
        out += [Node('poly', [g], [c] + [0.0] * (deg - 1), scale=top)
                for deg in (2, 3, 4) for c in (-0.5, 0.5)]
    out += [sine(f, X, k) for k in (0.5, 1, 2, 4)]
    out = [n for n in out if n.kind in CFG['library']]
    if 'sin2' in CFG['library']:        # squared sines; other powers come by the rule 'power' (see powers)
        out += [Node('pow', [sine(f, X, k)], [2.0], [False]) for k in (0.5, 1, 2)]
    return out


def powers(f, X):
    """Other powers of a factor that is a sine or a logarithm, or a power of
    one: the integer powers next to its own and, where the function is
    positive over the data, a fitted exponent."""
    base, p = (f.kids[0], f.th[0]) if f.kind == 'pow' else (f, 1.0)
    if base.kind not in ('sin', 'log', 'logabs') or (f.kind == 'pow' and f.free[0]):
        return []
    out = [base if q == 1 else Node('pow', [base], [q], [False])
           for q in (p - 2, p - 1, p + 1, p + 2) if q != 0 and abs(q) <= CFG['max_power'] + 2]
    with np.errstate(all='ignore'):
        if (base(X) > 0).all():
            out.append(Node('pow', [base], [2.0 if p == 1 else p]))
    return out


def pairings(a, b, X):
    """Candidate combinations of two features into one: a + c*b and a*b^p."""
    with np.errstate(all='ignore'):
        size = size_of(b(X)) / size_of(a(X))
    out = [Node('lin', [a, b], [c], scale=size) for c in (1.0, -1.0)]
    if not (b(X) > 0).all():
        a, b = b, a
    if (b(X) > 0).all():
        out += [Node('mono', [a, b], [p]) for p in (1.0, -1.0)]
    else:
        out += [Node('mono', [a, b], [p], [False]) for p in (1.0, -1.0)]
    return out


def moves(model, X, outer=(), every=True):
    """All one-step refinements of a model, as (rule, new model). outer has
    the functions that can go around a model without symbolic functions, as
    (name, offset, warp_args). Without `every`, the rules that the rule
    'symmetry' stands in for are left out: the merges, the factors but the
    logarithm, and the functions that a hole is linear in."""
    out = []
    if model.warp is None and model.n_nodes() == 0:
        for name, offset, args in outer:
            m = copy.deepcopy(model)
            m.warp, m.offset, m.warp_args, m.fresh = name, offset, args, True
            out.append((f"outer function: {OUTER_TEXT[name].format(m='m', c='c')}", m))

    # A model with no hole left gets a new one beside its terms, in one input or
    # in all of them. It is kept only if it scores above this model (see search).
    d = X.shape[1]
    if not model.n_holes():
        for js in [[j] for j in range(d)] + [list(range(d))] * (d > 1):
            m = copy.deepcopy(model)
            m.terms.append(Term(feats=[var(j) for j in js]))
            m.floor = model.score
            out.append(('add hole', tidy(m)))

    def emit(rule, i, new_terms):
        m = copy.deepcopy(model)
        m.terms[i:i + 1] = [copy.deepcopy(s) for s in new_terms]      # each term with nodes of its own
        out.append((rule, tidy(m)))

    for i, t in enumerate(model.terms):
        emit('drop term', i, [])
        if len(t.factors) > 1 or (t.factors and t.feats):
            for j in range(len(t.factors)):
                new = copy.deepcopy(t)
                del new.factors[j]
                emit('drop factor', i, [new])
        for j, f in enumerate(t.factors):
            for g in powers(f, X):
                new = copy.deepcopy(t)
                new.factors[j] = g
                emit('power', i, [new])
        if t.feats is None:
            continue
        q = len(t.feats)

        def without(*drop, amp=t.amp[0]):
            """The term with some of the hole's inputs removed."""
            feats = [f for k, f in enumerate(t.feats) if k not in drop]
            ls = [l for k, l in enumerate(t.ls) if k not in drop]
            return Term(t.factors, feats or None, amp, ls)

        for j in range(q):
            lower = without(j)
            # The hole does not depend on input j.
            if q > 1 or t.factors:
                emit('drop input', i, [lower])
            # The hole is simpler in the logarithm of input j.
            if t.feats[j].kind != 'log' and (t.feats[j](X) > 0).all():
                new = copy.deepcopy(t)
                new.feats[j] = Node('log', [t.feats[j]])
                emit('change input', i, [new])
            # The hole is a known function of input j times a smaller hole.
            lib = library(t.feats[j], X)
            one = ', one input' if q == 1 else ''       # in the name of a rule that leaves no hole
            for f in lib:
                new = copy.deepcopy(lower)
                new.factors.append(f)
                if every or f.kind in ('log', 'logabs', 'poly'):
                    emit('factor' + one, i, [new])
                if q == 1 and f.kind != 'pow' and every:    # ... or that function times a power
                    for p in (n for n in lib if n.kind == 'pow' and n.kids[0] is t.feats[j]):
                        both = copy.deepcopy(new)
                        both.factors.append(p)
                        emit('factor' + one, i, [both])
                # ... plus a smaller hole (the hole is linear in that function).
                if (q > 1 or t.factors) and (every or f.kind == 'poly'):
                    emit('linear' + one, i, [new, lower])
                if q == 1:                              # ... plus the hole itself
                    emit('peel', i, [new, t])
        for j, k in itertools.combinations(range(q), 2):
            # Inputs j and k do not interact.
            emit('no interaction', i, [without(j, amp=t.amp[0] - 0.35),
                                       without(k, amp=t.amp[0] - 0.35)])
            # The hole depends on inputs j and k through one combination.
            for pair in pairings(t.feats[j], t.feats[k], X) if every else ():
                new = without(j, k)
                new.feats = (new.feats or []) + [pair]
                new.ls = np.append(new.ls, 0.5 * (t.ls[j] + t.ls[k]))
                emit('merge', i, [new])
                # ... and, beside it, through one of the two.
                for keep in (j, k):
                    new = copy.deepcopy(t)
                    new.feats[k if keep == j else j] = pair
                    emit('change input', i, [new])
    return out


def simple(f, X):
    """Functions of the feature f for the sums of a look inside, as (node,
    values): powers and the logarithm, and sines and exponentials at a few
    values of their parameter, which the fit of a candidate adjusts."""
    u = f(X)
    if (u > 0).all():
        nodes = [Node('pow', [f], [p], [False]) for p in (1.0, 2.0, 3.0, 0.5, -1.0, -2.0)] + [Node('log', [f])]
    else:
        nodes = [Node('pow', [f], [p], [False]) for p in (1.0, 2.0, 3.0, -1.0, -2.0)] + [Node('logabs', [f])]
    nodes += [sine(f, X, k, phase) for k in (0.5, 0.75, 1, 1.5, 2, 3, 4) for phase in (0.0, np.pi / 2)]
    nodes += [Node('exp', [f], [c * size_of(u) / u.std()], scale=size_of(u)) for c in (-2, -1, 1, 2)]
    with np.errstate(all='ignore'):
        return [(node, v) for node, v in ((node, node(X)) for node in nodes if node.kind in CFG['library'])
                if np.isfinite(v).all()]


def sums(groups, t, s, const, start=None, limit=2000):
    """Weighted least squares of the target t, with errors s, on one column of
    each group and, with const, a constant. For each choice of columns that
    is tried: the chi^2 with log n added per coefficient, the choice and the
    coefficients. All choices are tried if they are at most `limit`. With
    more, the column of one group at a time is chosen with the others kept,
    in turn until none changes, from the choice `start` or from the column
    of each group that is closest to the target."""
    cols = np.column_stack(groups + [np.ones(len(t))] * const) / s[:, None]
    norm = np.sqrt((cols ** 2).sum(0))
    cols, y = cols / norm, t / s
    gram, rhs = cols.T @ cols, cols.T @ y
    sizes = [g.shape[1] for g in groups]
    first = np.cumsum([0] + sizes)

    def fit(pick):
        if const:
            pick = np.column_stack([pick, np.full(len(pick), first[-1])])
        A = gram[pick[:, :, None], pick[:, None, :]] + 1e-9 * np.eye(pick.shape[1])
        coef = np.linalg.solve(A, rhs[pick][:, :, None])[:, :, 0]
        return y @ y - (rhs[pick] * coef).sum(1) + pick.shape[1] * np.log(len(t)), pick, coef

    if np.prod(sizes, dtype=float) <= limit:
        chi2, pick, coef = fit(np.array(list(itertools.product(*[range(a, b) for a, b in zip(first, first[1:])]))))
    else:
        if start is None:
            near = np.abs(rhs[:-1] - gram[:-1, -1] * rhs[-1]) / np.sqrt(1 - gram[:-1, -1] ** 2 + 1e-12) if const else np.abs(rhs)
            start = [np.argmax(near[a:b]) for a, b in zip(first, first[1:])]
        choice = first[:-1] + np.array(start)
        tried = []
        for _ in range(5):
            before = choice.copy()
            for j, size in enumerate(sizes):
                trial = np.tile(choice, (size, 1))
                trial[:, j] = first[j] + np.arange(size)
                choice[j] = trial[np.argmin(fit(trial)[0]), j]
                tried.append(trial)
            if (choice == before).all():
                break
        chi2, pick, coef = fit(np.unique(np.vstack(tried), axis=0))
    return chi2, pick - first[:pick.shape[1]], coef / norm[pick]


def total(nodes, coef, X, const, p, free):
    """The node of (sum)^p, or with const of (1 + c*sum)^p, for the sum of
    the nodes with the coefficients coef, the last of which is the constant.
    The exponent is fitted if free. None for a sum that cannot be written so."""
    nodes = [nd.kids[0] if nd.kind == 'pow' and nd.th[0] == 1 else nd for nd in nodes]
    order = sorted(range(len(nodes)), key=lambda k: -abs(coef[k]) * size_of(nodes[k](X)))
    if free and not const:      # the first function of a sum with a fitted exponent has to count positive
        order = sorted(order, key=lambda k: coef[k] <= 0)
    lead = coef[order[0]]
    if free and (coef[-1] if const else lead) <= 0:
        return None
    node = nodes[order[0]]
    for k in order[1:]:
        scale = size_of(nodes[k](X)) / size_of(node(X))
        node = Node('lin', [node, nodes[k]], [coef[k] / lead * scale], scale=scale)
    if const:
        top = np.abs(node(X)).max()
        return Node('aff', [node], [lead / coef[-1] * top, p], [True, free], scale=top)
    return Node('pow', [node], [p]) if free else node


def beside(model, i):
    """The numbers of the symbolic terms beside the hole of term i: those with
    the factors of that term and, for the rest, functions of the inputs of
    the hole only."""
    t, out = model.terms[i], []
    feats = {f.text() for f in t.feats}
    for k, s in enumerate(model.terms):
        rest = [f.text() for f in s.factors]
        if k == i or s.feats is not None or not all(f.text() in rest and not rest.remove(f.text()) for f in t.factors):
            continue
        more = [f for f in s.factors if f.text() in rest and not rest.remove(f.text())]
        for j, f in enumerate(more):        # the input that each of these is a function of
            while f.kind not in ('var', 'mono', 'lin'):
                f = f.kids[0]
            more[j] = f.text()
        if (more or t.factors) and feats.issuperset(more):
            out.append(k)
    return out


def inside(model, X, y, w, n_best=2):
    """Candidates from a look inside the holes of a fitted model, as (rule, new
    model). The fit gives the values of a hole at the data. Least squares
    finds the sum of functions of the inputs of the hole that is closest to
    them (see simple), and the hole is replaced by the terms of that sum, or
    by the sum as a factor. A hole of one input is also replaced by a sum of
    two functions of it. For a hole of one sign the same is done with
    powers of its values, and the hole is replaced by a power of the sum.
    With exponentials of its values, it is replaced by the logarithm of the
    sum, and for a hole of one input also by log|sum| of a sum that changes
    sign. For a hole of one input the power and the logarithm only where the
    library does not have the result already. All of this is done for the hole alone and
    for the hole together with the terms beside it (see beside), which the
    result then replaces as well."""
    out = []
    with np.errstate(all='ignore'):
        cache = [dict(free_a=True, free_u=True) for _ in model.terms]
        solved = model.solve(X, y, w, cache)
        for i, (t, values) in enumerate(zip(model.terms, model.holes(X, y, w)[0] or [])):
            if values is None or not np.isfinite(values[0]).all():
                continue
            alone, err = values[:2]
            near = beside(model, i) if 'K' in cache[i] else []
            both = alone + sum(cache[k]['K'] @ solved[1] for k in near) / cache[i]['a'] if near else None
            menu = [simple(f, X) for f in t.feats]
            groups = [np.column_stack([v for _, v in m]) for m in menu]

            def emit(what, new_terms):
                m = copy.deepcopy(model)
                m.terms = [c for k, term in enumerate(m.terms) if k not in gone
                           for c in ([copy.deepcopy(s) for s in new_terms] if k == i else [term])]
                out.append((f"look inside: {what}{', beside' if gone else ''}"
                            f"{', one input' if len(t.feats) == 1 else ''}", tidy(m)))

            def best(target, s, least=0.1, pair=None):
                """The sums closest to the target, without a constant and with
                one that is not small beside the sum (at least `least` of its
                rms), the closest first: (chi^2, nodes, coefficients, const).
                With `pair`, functions of one input, the sums of two of them."""
                found, start = [], None
                men = [pair, pair] if pair else menu
                grp = [np.column_stack([v for _, v in m]) for m in men] if pair else groups
                for const in (True, False):         # the choice without a constant starts from that with one
                    chi2, pick, coef = sums(grp, target, s, const, start)
                    start = pick[np.argmin(chi2), :len(men)]
                    order = [k for k in np.argsort(chi2) if not pair or pick[k, 0] < pick[k, 1]]
                    for k in order[:n_best]:
                        nodes = [men[j][f][0] for j, f in enumerate(pick[k, :len(men)])]
                        part = sum(cf * nd(X) for cf, nd in zip(coef[k], nodes))
                        if not const or abs(coef[k, -1]) > least * np.sqrt(np.mean(part ** 2)):
                            found.append((chi2[k], nodes, coef[k], const))
                return sorted(found, key=lambda f: f[0])

            def flat(value, coef, const):
                """Whether a sum stays so close to its constant that a power or
                a logarithm of it is close to the sum itself."""
                return const and np.abs(value / coef[-1] - 1).max() < 0.3

            for h, gone in [(alone, [])] + ([(both, near)] if near and np.isfinite(both).all() else []):
                # The hole as a sum. Without factors, its constant is that of the model.
                least = 0.1 if t.factors else 0.0
                one, nodes, coef, const = best(h, err, least)[0]
                emit('sum', [Term(t.factors + [nd], None, t.amp[0]) for nd in nodes]
                     + [Term(t.factors, None, t.amp[0])] * (const and bool(t.factors)))
                if t.factors and (const or len(nodes) > 1):
                    emit('sum', [Term(t.factors + [total(nodes, coef, X, const, 1.0, False)], None, t.amp[0])])
                # ... and, for a hole of one input, as a sum of two functions of it where that is closer:
                # the closest two, and the closest two without a parameter.
                for pair in (menu[0], [f for f in menu[0] if not any(f[0].free)]) if len(t.feats) == 1 else ():
                    chi2, nodes, coef, const = best(h, err, least, pair)[0]
                    if chi2 < one:
                        emit('two functions', [Term(t.factors + [nd], None, t.amp[0]) for nd in nodes]
                             + [Term(t.factors, None, t.amp[0])] * (const and bool(t.factors)))
                # The hole as a power of a sum: the sum from |hole|^(1/p).
                found = []
                for p in (0.5, -0.5, -1.0, -2.0, 2.0) if (h > 0).all() or (h < 0).all() else ():
                    target = np.abs(h) ** (1 / p)
                    if np.isfinite(target).all():
                        found += [f + (p,) for f in best(target, np.abs(target / (p * h)) * err)]
                done = set()
                for _, nodes, coef, const, p in sorted(found, key=lambda f: f[0]):
                    key = (tuple(nd.text() for nd in nodes), const)
                    value = sum(cf * nd(X) for cf, nd in zip(coef, nodes)) + (coef[-1] if const else 0)
                    node = total(nodes, coef, X, const, p, True)
                    # For one input the library has (1 + c*v)^p of a power v already.
                    if (key not in done and len(done) < n_best and (value > 0).all() and node is not None
                            and (len(nodes) > 1 or (const and nodes[0].kind != 'pow')) and not flat(value, coef, const)):
                        done.add(key)
                        emit('power of sum', [Term(t.factors + [node], None, t.amp[0])])
                # The hole as the logarithm of a sum: the sum from exp(hole/v), for some sizes of v.
                found = []
                for v in h.std() * np.array([0.5, 1.0, 2.0, -0.5, -1.0, -2.0]) if 'log' in CFG['library'] else ():
                    target = np.exp(h / v)
                    if np.isfinite(target).all():
                        found += best(target, np.abs(target / v) * err)
                for _, nodes, coef, const in sorted(found, key=lambda f: f[0]):
                    value = sum(cf * nd(X) for cf, nd in zip(coef, nodes)) + (coef[-1] if const else 0)
                    node = total(nodes, coef, X, const, 1.0, True)
                    # For one input the logarithm of a power or of an exponential is in the library.
                    if ((value > 0).all() and node is not None and not flat(value, coef, const)
                            and (len(nodes) > 1 or nodes[0].kind == 'sin' or (const and nodes[0].kind != 'pow'))):
                        if const:       # (1 + c*sum)^1, with c kept away from 0, where the logarithm is a line
                            node.free[1] = False
                            node.bounds = [(0.3, 50.0) if node.th[0] > 0 else (-50.0, -0.3), node.bounds[1]]
                        emit('log of sum', [Term(t.factors + [Node('log', [node if const else node.kids[0]])],
                                                 None, t.amp[0])]
                             + [Term(t.factors, None, t.amp[0])] * bool(t.factors))
                        break
                # ... and, for a hole of one input, of a sum that changes sign: log|sum|. The sum is taken to
                # change sign where one of its functions passes the value it has at the smallest exp(hole/v).
                # A term of an expression inside exp() is p*log|sum| for a factor |sum|^p, so there v is known.
                sizes = h.std() * np.array([0.5, 1.0, 2.0, -0.5, -1.0, -2.0])
                if model.warp == 'log' and not t.factors:
                    sizes = np.append(sizes, np.array([0.5, 1.0, 2.0, -0.5, -1.0, -2.0]) / model.warp_args[0])
                found = []
                for v in sizes if len(t.feats) == 1 else ():
                    target = np.exp(h / v)
                    for column in groups[0].T if 'logabs' in CFG['library'] and np.isfinite(target).all() else ():
                        sign = np.where(column > column[np.argmin(target)], 1.0, -1.0)
                        # The constant sets where the sum changes sign, however small it is beside the sum.
                        found += best(sign * target, np.abs(target / v) * err, least=0.0)
                for _, nodes, coef, const in sorted(found, key=lambda f: f[0]):
                    value = sum(cf * nd(X) for cf, nd in zip(coef, nodes)) + (coef[-1] if const else 0)
                    if (value > 0).all() or (value < 0).all():
                        continue
                    if (coef[-1] if const else coef.max()) <= 0:        # log|sum| is that of the sum with the other sign
                        coef = -coef
                    node = total(nodes, coef, X, const, 1.0, True)
                    if node is None or flat(value, coef, const):
                        continue
                    if const:       # (1 + c*sum)^1, whose zero can lie anywhere in the data
                        node.free[1] = False
                        reach = max(50.0, 4 * abs(node.th[0]))
                        node.bounds = [(0.3, reach) if node.th[0] > 0 else (-reach, -0.3), node.bounds[1]]
                    emit('log|sum|', [Term(t.factors + [Node('logabs', [node if const else node.kids[0]])],
                                          None, t.amp[0])]
                         + [Term(t.factors, None, t.amp[0])] * bool(t.factors))
                    break
    return out


def families(f, X):
    """Families of functions of the feature f, for the rule 'resolve', as
    (values, node, starts, bounds): the values at X and the node for given
    parameters, starting values of the parameters, and their bounds. Powers
    and the logarithm; a fitted power, exp(r*v) with v one of f, f^2 and 1/f,
    a sine and a cosine; (1 + c*g)^p and log|1 + c*g| for g one of f, f^2,
    1/f, the exponentials and the sines; and powers and the logarithm of a
    sine. A family has at most two parameters."""
    u = f(X)
    pos, span, kinds = (u > 0).all(), np.ptp(u), CFG['library']
    out = []
    for p in ((1.0, 2.0, 3.0, -1.0, -2.0) + ((0.5, -0.5, 1.5) if pos else ())) if 'pow' in kinds else ():
        out.append((lambda th, p=p: u ** p, lambda th, p=p: Node('pow', [f], [p], [False]), [()], None))
    log = 'log' if pos else 'logabs'
    if log in kinds:
        out.append((lambda th: np.log(np.abs(u)), lambda th: Node(log, [f]), [()], None))
    if pos and 'pow' in kinds:
        reach = CFG['max_power'] + 2
        out.append((lambda th: u ** th[0], lambda th: Node('pow', [f], [th[0]]),
                    [(p,) for p in (-1.5, 1.5, 2.5, -2.5)], [(-reach, reach)]))
    # The functions that go inside 1 + c*g: (values, node, starts, bounds) as above.
    inner = [(lambda th: u, lambda th: f, [()], []),
             (lambda th: u ** 2, lambda th: Node('pow', [f], [2.0], [False]), [()], [])]
    if pos or (u < 0).all():
        inner.append((lambda th: 1 / u, lambda th: Node('pow', [f], [-1.0], [False]), [()], []))
    for values, node, _, _ in inner[:] if 'exp' in kinds else ():
        v = values(())
        size, top = size_of(v), np.abs(v).max()
        inner.append((lambda th, v=v: np.exp(th[0] * v),
                      lambda th, node=node, size=size: Node('exp', [node(())], [th[0] * size], scale=size),
                      [(c / top,) for c in (-8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8)], [(-50 / size, 50 / size)]))
    waves = []
    for phase in (0.0, np.pi / 2) if 'sin' in kinds else ():
        waves.append((lambda th, phase=phase: np.sin(phase + th[0] * u),
                      lambda th, phase=phase: sine(f, X, th[0] * span / (2 * np.pi), phase),
                      [(2 * np.pi * k / span,) for k in (0.4, 0.5, 0.75, 1, 1.5, 2, 3, 4)],
                      [(0.8 * np.pi / span, 120 * np.pi / span)]))
    out += inner[3 if len(inner) > 2 and not len(inner[2][2][0]) else 2:] + waves

    def aff(node, th, p):
        """(1 + c*g)^p with the node of g, c in units of the largest |g|."""
        g = node(th[1:])
        top = np.abs(g(X)).max()
        c = th[0] * top
        return Node('aff', [g], [c, p], [True, False], scale=top,
                    bounds=[(-max(50.0, 4 * abs(c)), max(50.0, 4 * abs(c))), BOUNDS['aff'][1]])

    for values, node, starts, bounds in (inner + waves) if 'aff' in kinds else ():
        at = []
        for st in starts[::3]:
            v = values(st)
            cs = [c / np.abs(v).max() for c in (-0.95, -0.5, 0.5, 2, 10)]
            if not len(st):         # ... and a zero of 1 + c*g between neighbouring points
                vs = np.sort(v)
                cs += list(-1 / (0.5 * (vs[1:] + vs[:-1]))[::4])
            at += [(c,) + tuple(st) for c in cs if np.isfinite(c)]
        for p in (-2.0, -1.0, -0.5, 0.5):
            out.append((lambda th, values=values, p=p: (1 + th[0] * values(th[1:])) ** p,
                        lambda th, node=node, p=p: aff(node, th, p), at, [(None, None)] + bounds))
        if 'logabs' in kinds:
            out.append((lambda th, values=values: np.log(np.abs(1 + th[0] * values(th[1:]))),
                        lambda th, node=node: Node('logabs', [aff(node, th, 1.0)]), at, [(None, None)] + bounds))
    for values, node, starts, bounds in waves:
        for p in (2.0, 3.0, 4.0):
            out.append((lambda th, values=values, p=p: values(th) ** p,
                        lambda th, node=node, p=p: Node('pow', [node(th)], [p], [False]), starts, bounds))
        if 'logabs' in kinds:
            out.append((lambda th, values=values: np.log(np.abs(values(th))),
                        lambda th, node=node: Node('logabs', [node(th)]), starts, bounds))
    return out


def resolve(model, X, y, w, n_one=3, n_two=2):
    """Candidates for the holes of one input of a fitted model, as (rule, new
    model): the hole replaced by one term or by two, each a function of its
    input from a family (see families). A term with a weight changes the
    covariance of the targets by a matrix of rank one, so with C the
    covariance without the hole, and the other parameters held, its gain in
    log evidence at the best variance of the weight is

        0.5*(rho - 1 - log(rho)),   rho = (v'C^-1 y)^2 / (v'C^-1 v).

    The parameters of a family are fitted to that gain. Two terms are fitted
    by least squares with C and scored as the one term that they add up to.
    They are two functions without a parameter, or one of these and one
    family; without factors a constant is left to the constant of the model.
    The candidates are the n_one best single terms and the n_two best pairs,
    by the gain less the costs of their functions and parameters."""
    out = []
    holes = [i for i, t in enumerate(model.terms) if t.feats is not None and len(t.feats) == 1]
    if not holes:
        return out
    n = len(y)
    with np.errstate(all='ignore'):
        cache = [dict(free_a=True, free_u=True) for _ in model.terms]
        if model.solve(X, y, w, cache) is None:
            return out
        K = model.covariance(sum(c['K'] for c in cache) + np.exp(2 * model.hyp[0]) + np.zeros((n, n)), w)
        for i in holes:
            t, a = model.terms[i], cache[i]['a']
            # Without the hole the constant has to be free: as wide as C has a Cholesky factor for.
            for wide in (4.0, 0.0, -2.0, -np.inf):
                try:
                    L = cholesky(K - cache[i]['K'] + max(0.0, np.exp(wide) - np.exp(2 * model.hyp[0])), lower=True)
                    break
                except np.linalg.LinAlgError:
                    L = None
            if L is None:
                continue
            Ly, LT = solve_triangular(L, y, lower=True, check_finite=False), L.T

            def white(v):
                """L^-1 of the term a*v, scaled to unit mean square; None if it cannot be a term."""
                v = a * v
                if not np.isfinite(v).all() or not v.std() > 0:
                    return None
                return dtrtrs(LT, v / np.sqrt(np.mean(v ** 2)), lower=0, trans=1)[0]

            def gain(x):
                rho = (x @ Ly) ** 2 / (x @ x) if x is not None else 1.0
                return 0.5 * (rho - 1 - np.log(rho)) if rho > 1 else 0.0

            def weights(x1, x2):
                """Least squares for two terms: their weights and y'C^-1 V (V'C^-1 V)^-1 V'C^-1 y."""
                q1, q2, g1, g2, g12 = x1 @ Ly, x2 @ Ly, x1 @ x1, x2 @ x2, x1 @ x2
                det = g1 * g2 - g12 ** 2
                if not det > 1e-9 * g1 * g2:
                    return (q1 / g1, 0.0), q1 * q1 / g1
                w1, w2 = (q1 * g2 - q2 * g12) / det, (q2 * g1 - q1 * g12) / det
                return (w1, w2), w1 * q1 + w2 * q2

            def fit(value, fam):
                """The parameters of a family that are best for value(values), from its best start."""
                values, _, starts, bounds = fam
                if not len(starts[0]):
                    return value(values(())), ()
                st = max(starts, key=lambda st: value(values(st)))
                r = minimize(lambda th: -value(values(th)), st, method='Nelder-Mead', bounds=bounds,
                             options=dict(maxiter=40 * len(st), xatol=1e-6, fatol=1e-3))
                return -r.fun, tuple(r.x)

            fams = families(t.feats[0], X)
            base = sum(nd.kind != 'var' for nd in t.feats[0].walk())

            def cost(parts):
                """The cost in the score of the terms `parts`, as (family, parameters) or None for a constant."""
                nodes = sum(sum(nd.kind != 'var' for nd in fam[1](th).walk()) - base for fam, th in parts if fam)
                return CFG['node_cost'] * (nodes + len(parts)) + 6.0 * sum(len(th) for fam, th in parts if fam)

            found = []                  # (gain less cost, L^-1 of the fitted sum, terms)
            single = []
            for fam in fams:
                g, th = fit(lambda v: gain(white(v)), fam)
                if g > 0:
                    single.append((g, fam, th))
                    found.append((g - cost([(fam, th)]), white(fam[0](th)), [(fam, th)]))
            single.sort(key=lambda r: -r[0])
            plain = [(fam, white(fam[0](()))) for fam in fams if not len(fam[2][0])]
            plain = [(fam, x) for fam, x in plain if x is not None]
            if t.factors:
                plain.append((None, white(np.ones(n))))
            for k, (fam1, x1) in enumerate(plain):
                for fam2, x2 in plain[k + 1:]:
                    (w1, w2), _ = weights(x1, x2)
                    parts = [(fam1, ()), (fam2, ())]
                    found.append((gain(w1 * x1 + w2 * x2) - cost(parts), w1 * x1 + w2 * x2, parts))
            # One function without a parameter beside a family, if nothing so far gains what the hole
            # does: the families that are best as single terms, or all of them beside a constant.
            hole = model.logml + 0.5 * Ly @ Ly + np.log(np.diag(L)).sum() + 0.5 * n * np.log(2 * np.pi)
            for fam1, x1 in plain if max((gain(x) for _, x, _ in found), default=0.0) < hole else ():
                for fam2 in [fam for fam in fams if len(fam[2][0])] if fam1 is None else [r[1] for r in single[:6]]:
                    if not len(fam2[2][0]):
                        continue

                    def value(v, x1=x1):
                        x2 = white(v)
                        return weights(x1, x2)[1] if x2 is not None else -np.inf

                    _, th = fit(value, fam2)
                    x2 = white(fam2[0](th))
                    if x2 is None:
                        continue
                    (w1, w2), _ = weights(x1, x2)
                    parts = [(fam1, ()), (fam2, th)]
                    found.append((gain(w1 * x1 + w2 * x2) - cost(parts), w1 * x1 + w2 * x2, parts))
            # The best single terms and the best pairs. Of single terms that agree to a part in a thousand
            # only the first is kept, and so for pairs: the same function written in another way.
            kept = []
            for value, x, parts in sorted(found, key=lambda r: -r[0]):
                alike = [o for _, o, p in kept if len(p) == len(parts)]
                same = any(abs(x @ o) > (1 - 1e-6) * np.sqrt((x @ x) * (o @ o)) for o in alike)
                if not same and len(alike) < (n_one if len(parts) == 1 else n_two):
                    kept.append((value, x, parts))
            for _, _, parts in kept:
                m = copy.deepcopy(model)
                m.terms[i:i + 1] = [copy.deepcopy(Term(t.factors + ([fam[1](th)] if fam else []), None, t.amp[0]))
                                    for fam, th in parts]
                out.append((f"resolve: {'one term' if len(parts) == 1 else 'two terms'}", tidy(m)))
    return out


# The coordinates s(u) of an input in which a symmetry of a hole is a shift: s, ds/du and d2s/du2.
COORDS = {'lin': (lambda u: u, lambda u: np.ones_like(u), lambda u: np.zeros_like(u)),
          'log': (lambda u: np.log(np.abs(u)), lambda u: 1 / u, lambda u: -1 / u ** 2),
          'sq': (lambda u: u ** 2, lambda u: 2 * u, lambda u: 2 * np.ones_like(u)),
          'inv': (lambda u: 1 / u, lambda u: -1 / u ** 2, lambda u: 2 / u ** 3)}


def coord(f, kind, X):
    """The node of the coordinate `kind` of the feature f."""
    if kind == 'log':
        return Node('log' if (f(X) > 0).all() else 'logabs', [f])
    return Node('pow', [f], [{'lin': 1.0, 'sq': 2.0, 'inv': -1.0}[kind]], [False])


def shift(f, kind, g, X):
    """The node of exp(g*s) for the coordinate s of the feature f: f^g for the logarithm."""
    if kind == 'log':
        if (f(X) > 0).all():
            return Node('pow', [f], [g])
        powers = np.array([1.0, 2.0, 3.0, -1.0, -2.0])
        return Node('pow', [f], [powers[np.argmin(np.abs(powers - g))]], [False])
    inner = f if kind == 'lin' else coord(f, kind, X)
    size = size_of(inner(X))
    return Node('exp', [inner], [g * size], scale=size)


def null(*cols):
    """The combination of the columns that is closest to zero: its residual,
    the smallest singular value of the columns scaled to unit length, and its
    coefficients. The residual is infinite if a column takes no part."""
    norm = np.array([np.linalg.norm(c) for c in cols])
    if not (np.isfinite(norm).all() and norm.all()):
        return np.inf, None
    A = np.column_stack(cols) / norm
    lam, vec = np.linalg.eigh(A.T @ A)
    v = vec[:, 0]
    return (np.sqrt(max(lam[0], 0.0)) if np.abs(v).min() > 0.2 * np.abs(v).max() else np.inf), v / norm


def single(h, D, D2, feats, X, most=0.3, margin=1.5):
    """Relations between the values h of a hole at the data and its first and
    second derivatives D and D2 with respect to one input u, for each input
    and each coordinate s of it:

        (1 + c*s) dH/ds = p*c*H             a factor (1 + c*s)^p
        u dH/du = (p + c*u*ds/du)*H         factors u^p and exp(c*s)
        d2H/du2 = -b^2*H                    a factor sin(a + b*u)
        d2H/ds2 = g*dH/ds                   linear in exp(g*s), or in s for g = 0
        (1 + c*s) d2H/ds2 = (p - 1)*c*dH/ds     linear in (1 + c*s)^p
        d2H/du2 = -b^2*(H - d)              linear in sin(a + b*u)

    Returns (residual, number of the input, nodes of the functions, whether
    the hole is linear in their product and not the product times a smaller
    hole). Kept are those with a residual below `most`: of each kind the best
    coordinate of an input, of the fourth the two best, and the last only if
    it does not hold as well, within `margin`, without d. The residual of
    the fourth is that of the second derivative, in units of the first times
    the spread of s."""
    out = []
    with np.errstate(all='ignore'):
        for j, f in enumerate(feats):
            u, du, d2u = f(X), D[:, j], D2[:, j]
            # The sine, with its phase up to pi: its weight can have either sign.
            for cols, beside in (((d2u, h), False), ((d2u, h, np.ones(len(u))), True)):
                res, v = null(*cols)
                k = np.sqrt(max(v[1] / v[0], 0.0)) * np.ptp(u) / (2 * np.pi) if res < most else 0
                if 0.5 <= k <= 60 and (not beside or res * margin < null(d2u, h)[0]):
                    b = 2 * np.pi * k / np.ptp(u)
                    a = 0.5 * np.angle(np.exp(2j * (np.arctan2(b * (h + (v[2] / v[1] if beside else 0)), du) - b * u)).mean())
                    out.append((res, j, [sine(f, X, k, a)], beside))
            lines, three = [], {}
            for kind, (s, ds, d2s) in COORDS.items():
                sv, hs = s(u), du / ds(u)
                hss = (d2u - du * d2s(u) / ds(u)) / ds(u) ** 2
                if not (np.isfinite(sv).all() and np.isfinite(hs).all() and np.isfinite(hss).all() and hs.any()):
                    continue
                g = hss @ hs / (hs @ hs)
                unit = sv.std() / np.linalg.norm(hs)
                flat, bent = unit * np.linalg.norm(hss), unit * np.linalg.norm(hss - g * hs)
                lines.append((flat, j, [coord(f, kind, X)], True) if flat < most else
                             (bent, j, [shift(f, kind, g, X)], True))
                if kind == 'log':
                    continue
                inner = f if kind == 'lin' else coord(f, kind, X)
                top = np.abs(sv).max()
                found = []
                res, v = null(hs, sv * hs, h)
                if np.isfinite(res) and (1 + v[1] / v[0] * sv > 0).all():
                    found.append(('aff', res, [Node('aff', [inner], [v[1] / v[0] * top, -v[2] / v[1]], scale=top)], False))
                res, v = null(hss, sv * hss, hs)
                if np.isfinite(res) and (1 + v[1] / v[0] * sv > 0).all():
                    found.append(('linear', res, [Node('aff', [inner], [v[1] / v[0] * top, 1 - v[2] / v[1]], scale=top)], True))
                res, v = null(du * u, h, sv * h)
                if np.isfinite(res) and (u > 0).all():
                    rate = -v[2] / v[0] / {'lin': 1, 'sq': 2, 'inv': -1}[kind]
                    found.append(('both', res, [Node('pow', [f], [-v[1] / v[0]]), shift(f, kind, rate, X)], False))
                for name, res, nodes, beside in found:
                    if res < min(most, three.get(name, (most,))[0]):
                        three[name] = (res, j, nodes, beside)
            out += list(three.values()) + [r for r in sorted(lines, key=lambda r: r[0])[:2] if r[0] < most]
    return out


def relations(h, D, U, n_best=6, most=0.3, margin=1.5):
    """Linear relations between the values h of a hole at the data and its
    derivatives D with respect to its inputs U:

        sum_j c_j dH/ds_j = gamma*H + delta

    for up to three inputs j, all in the same coordinate s of COORDS, and with
    at most one of gamma and delta. The residual of a relation is the smallest
    singular value of its columns, scaled to unit length. Kept are the
    `n_best` relations with the smallest residuals below `most`: for each set
    of inputs and right-hand side those of the best coordinate and of the
    next, if it is within `margin` of the best, and not those that hold as
    well, within `margin`, with fewer inputs or without the right-hand side.
    Returns (residual, inputs, coordinate, c, right-hand side: None, 'H' or
    '1', gamma or delta), the best first."""
    n, q = U.shape
    cols = {'H': h, '1': np.ones(n)}
    with np.errstate(all='ignore'):
        for j in range(q):
            for kind, (_, ds, _) in COORDS.items():
                if kind != 'inv' or (U[:, j] > 0).all() or (U[:, j] < 0).all():
                    cols[j, kind] = D[:, j] / ds(U[:, j])
    norm = {k: np.linalg.norm(v) for k, v in cols.items() if np.isfinite(v).all()}
    names = [k for k in norm if norm[k] > 0]
    if 'H' not in names:
        return []
    A = np.column_stack([cols[k] / norm[k] for k in names])
    gram, at = A.T @ A, {k: i for i, k in enumerate(names)}
    best = {}                                   # (inputs, right-hand side) -> the best relation
    for size in range(1, min(q, 3) + 1):
        for J in itertools.combinations(range(q), size):
            for rhs in (None, 'H', '1')[size == 1:]:
                found = []
                for kind in [k for k in COORDS if all((j, k) in at for j in J)]:
                    keys = [(j, kind) for j in J] + [rhs] * (rhs is not None)
                    idx = [at[k] for k in keys]
                    lam, vec = np.linalg.eigh(gram[np.ix_(idx, idx)])
                    v = vec[:, 0]
                    if np.abs(v).min() > 0.2 * np.abs(v).max():     # every column has to take part
                        c = v / [norm[k] for k in keys]
                        found.append((np.sqrt(max(lam[0], 0.0)), J, kind, c[:size], rhs, -c[-1] if rhs else 0.0))
                if found:
                    best[J, rhs] = sorted(found, key=lambda r: r[0])
    keep = []
    for (J, rhs), found in best.items():
        less = [b[0][0] for (J2, rhs2), b in best.items()
                if (J2, rhs2) != (J, rhs) and set(J2) <= set(J) and rhs2 in (rhs, None)]
        if found[0][0] < most and all(found[0][0] * margin < b for b in less):
            keep += [r for r in found[:2] if r[0] < min(most, margin * found[0][0])]
    return sorted(keep, key=lambda r: r[0])[:n_best]


def unlog(f):
    """The feature u of a hole input log(u), or the input itself."""
    return f.kids[0] if f.kind in ('log', 'logabs') else f


def reduce(t, rel, pivot, X):
    """What replaces the hole term t for a relation of `relations`, whose
    inputs are given as nodes: the hole of one input less, with the other
    inputs of the relation replaced by their invariants, times exp(gamma*s)
    or with a term delta*s beside it, where s is the coordinate of the input
    `pivot`. Returns that term, or None if nothing is left of it, and the
    list of terms beside it; None if the nodes cannot write the relation."""
    _, J, kind, c, rhs, g = rel
    p, sp = J[pivot], coord(J[pivot], kind, X)
    pos = lambda f: (f(X) > 0).all()
    at = lambda f: next((k for k, node in enumerate(J) if node is unlog(f)), None)
    l_p = next(l for f, l in zip(t.feats, t.ls) if at(f) == pivot)
    feats, ls = [], []
    for f, l in zip(t.feats, t.ls):
        k = at(f)
        if k is None:
            feats.append(f), ls.append(l)
        elif k != pivot:
            u, r = J[k], -c[k] / c[pivot]       # the invariant is s_k + r*s_p
            if kind == 'log':
                if pos(p):
                    new = Node('mono', [u, p], [r])
                elif pos(u):
                    new = Node('mono', [p, u], [1 / r])
                elif 0.5 < abs(r) < 2:
                    new = Node('mono', [u, p], [np.sign(r)], [False])
                else:
                    return None
            else:
                a, b = (u, p) if kind == 'lin' else (coord(u, kind, X), sp)
                with np.errstate(all='ignore'):
                    scale = size_of(b(X)) / size_of(a(X))
                new = Node('lin', [a, b], [r * scale], scale=scale)
            with np.errstate(all='ignore'):
                v = new(X)
            if not (np.isfinite(v).all() and v.std() > 0):
                return None
            # The hole keeps the logarithm of an input that it had.
            feats.append(Node('log', [new]) if f is not u and (v > 0).all() else new)
            ls.append(0.5 * (l + l_p))
    factors, extra = list(t.factors), []
    if rhs == 'H':
        factors.append(shift(p, kind, g / c[pivot], X))
    elif rhs == '1':
        extra = [Term(t.factors + [sp], None, t.amp[0])]
    if not feats and rhs == '1' and not t.factors:      # what is left is the constant of the model
        return None, extra
    return Term(factors, feats or None, t.amp[0], ls), extra


def symmetries(model, X, y, w):
    """Candidates from the symmetries of the holes of a fitted model, as (rule,
    new model). The fit gives the values of a hole at the data and their
    derivatives with respect to its inputs. A linear relation between them
    (see relations) says that the hole is a hole of fewer inputs, times a
    function or with a term beside it (see reduce). There is a candidate for
    each relation and each of its inputs as the pivot, and one with all the
    relations that share no input. The relations of one input (see single)
    give a candidate each."""
    out = []
    with np.errstate(all='ignore'):
        found, const = model.holes(X, y, w)
        for i, (t, values) in enumerate(zip(model.terms, found or [])):
            if values is None:
                continue
            h, _, D, D2 = values
            if not t.factors:                   # a hole with no factor takes the constant of the model with it
                h = h + const
            std = np.column_stack([f(X) for f in t.feats]).std(0)
            D, D2 = D / std, D2 / std ** 2
            # A hole in log(u) is looked at as one in u.
            base = [unlog(f) for f in t.feats]
            U = np.column_stack([f(X) for f in base])
            logs = [f is not u for f, u in zip(t.feats, base)]
            D, D2 = np.where(logs, D / U, D), np.where(logs, (D2 - D) / U ** 2, D2)
            if not (np.isfinite(h).all() and np.isfinite(D).all() and np.isfinite(D2).all()):
                continue
            rels = [r[:1] + ([base[j] for j in r[1]],) + r[2:] for r in relations(h, D, U)]

            def emit(main, extra):
                m = copy.deepcopy(model)
                m.terms[i:i + 1] = [copy.deepcopy(s) for s in [main] * (main is not None) + extra]
                out.append(('symmetry', tidy(m)))

            for _, j, nodes, beside in single(h, D, D2, base, X):
                rest = Term(t.factors, [f for k, f in enumerate(t.feats) if k != j] or None, t.amp[0],
                            [l for k, l in enumerate(t.ls) if k != j])
                # The second term of a hole that is linear in the functions; without
                # inputs and factors it is the constant of the model.
                emit(Term(t.factors + nodes, rest.feats, t.amp[0], rest.ls),
                     [rest] * (beside and bool(rest.feats or t.factors)))
            for rel in rels:
                for pivot in range(len(rel[1])):
                    new = reduce(t, rel, pivot, X)
                    if new is not None:
                        emit(*new)
            # All the relations that share no input, the best first.
            hole, beside, used, count = t, [], [], 0
            for rel in rels:
                if hole is None or hole.feats is None or any(f is u for f in rel[1] for u in used):
                    continue
                new = reduce(hole, rel, 0, X)
                if new is not None:
                    hole, beside, used, count = new[0], beside + new[1], used + rel[1], count + 1
            if count > 1:
                emit(hole, beside)
    return out


def snap(model, X, y, w=None):
    """Round parameters to simple values where that raises the score: one at
    a time, each time the parameter whose rounding gives the best score."""
    while True:
        best = model
        nodes = [n for t in model.terms for n in t.nodes()]
        for a, node in enumerate(nodes):
            for k in np.flatnonzero(node.free):
                values = nice(node, k)
                if values is None:
                    continue
                trial = copy.deepcopy(model)
                tn = [n for t in trial.terms for n in t.nodes()][a]
                # A phase of -pi/2 is one of pi/2 with the sign of the weight changed.
                v = abs(node.th[k]) if node.kind == 'sin' else node.th[k]
                tn.th[k] = values[np.argmin(np.abs(values - v))]
                tn.free[k] = False
                trial.fit(X, y, w, maxiter=100)
                if trial.score > best.score:
                    best = trial
        if best is model:
            return model
        model = best


def roundings(model, line=None):
    """The model with one parameter moved to the next simple value on either
    side and held there, for each parameter that has simple values, as (new
    model, line): the node, its parameter and the side. With `line`, only
    that parameter to that side."""
    out = []
    nodes = [n for t in model.terms for n in t.nodes()]
    for a, node in enumerate(nodes):
        for k in range(len(node.th)):
            values = nice(node, k)
            if values is None:
                continue
            values = np.sort(values)
            v = abs(node.th[k]) if node.kind == 'sin' else node.th[k]
            tol = 1e-6 * max(1.0, abs(v))
            for side, new in ((-1, values[values < v - tol][-1:]), (1, values[values > v + tol][:1])):
                if len(new) and line in (None, (a, k, side)):
                    trial = copy.deepcopy(model)
                    tn = [n for t in trial.terms for n in t.nodes()][a]
                    tn.th[k], tn.free[k] = new[0], False
                    out.append((trial, (a, k, side)))
    return out


def distinct(models, X, y, tol=1e-3):
    """The models, the best first, without those whose predictions at the data
    are those of a better one, to within tol of its residuals: the same
    function written in another way."""
    out, preds = [], []
    for m in models:
        p = m.predict(X)
        if not preds:
            limit = tol * np.sqrt(np.mean((p - y) ** 2))
        if all(np.sqrt(np.mean((p - q) ** 2)) > limit for q in preds):
            out.append(m)
            preds.append(p)
    return out


def _init_worker(cfg):
    # The matrices are small, so BLAS threads in each worker only compete.
    global _limit
    _limit = threadpool_limits(1)
    CFG.update(cfg)


def _quick(args):
    """The short fit of a candidate, with a floor on its noise. A candidate
    with a new target has its parameters redrawn too. One with a score to
    beat (`floor`) is fitted as in a full fit, to be compared with one. The
    constant starts no smaller than in a new model: in the model that the
    candidate was made from, a hole can have taken its place. `before` keeps
    the constant and the noise levels of that model for the full fit."""
    model, X, (y, w) = args
    fresh = model.__dict__.pop('fresh', False)
    model.fine = hasattr(model, 'floor')
    model.before = None if fresh else model.hyp.copy()
    model.hyp[0] = max(model.hyp[0], -1.0)
    return model.rescale(X, y, w).fit(X, y, w, maxiter=QUICK, restarts=3 if fresh else 0,
                                      rng=np.random.default_rng(0))


def _resolve(args):
    model, X, (y, w) = args
    return resolve(model, X, y, w)


def _full(args):
    """The full fit of a candidate, with its parameters rounded: from its
    short fit and, a second time, with the constant and the noise levels of
    the model it was made from, whichever ends higher. The short fit has a
    floor on the noise, and a full fit that starts there can stay there."""
    model, X, (y, w) = args
    model.fine = True
    before = model.__dict__.pop('before', None)
    fits = [model]
    if before is not None:
        fits.append(copy.deepcopy(model))
        fits[1].hyp[:] = before
    return snap(max((m.fit(X, y, w, maxiter=300) for m in fits), key=lambda m: m.score), X, y, w)


def transforms(y, y_scale, noise=None):
    """The target of each function around the expression (None: no function),
    in units of its spread, with the variance there of noise outside the
    function (with mean 1), of noise of 100% of the target, so that the
    relative noise is in units of the target, and of the noise that is given
    for each target, or None. Also the functions that apply, as (name,
    offset, warp_args)."""
    targets, outer = {None: (y, (None, y ** 2, None if noise is None else noise ** 2 * np.ones(len(y))))}, []
    for name in CFG['outer']:
        warped = warp(name, y * y_scale)
        if warped is not None:
            z, jac, c = warped
            w = np.exp(2 * (jac - jac.max()))
            with np.errstate(divide='ignore'):
                rel = np.exp(2 * (np.log(np.abs(y * y_scale)) + jac)) / z.var()
                given = None if noise is None else np.exp(2 * (np.log(noise * y_scale) + jac)) / z.var()
            targets[name] = (z / z.std(), (w / w.mean(), rel, given))
            outer.append((name, jac.sum() + len(y) * np.log(y_scale / z.std()) - CFG['node_cost'],
                          (z.std(), c)))
    return targets, outer


@threadpool_limits.wrap(limits=1)       # so that a result does not depend on the number of cores
def search(X, y, y_scale=1.0, beam=4, top_k=12, patience=3, own_steps=6, own_best=3, own_gap=10.0,
           max_steps=40, workers=4, seed=0, verbose=True, keep=5, model=None, noise=None, **cfg):
    """Beam search from a single hole. Each step refines the `beam` best
    models and the best model of each function around the expression, until
    all of these have been refined or none of them has improved for `patience`
    steps. A function has its best model refined in at most `own_steps` steps:
    once, and then while it is among the `own_best` best functions, and not
    if its score is more than `own_gap` per point below the best. Returns the
    model with the best score, the trace of the best score and some counts,
    among them the `keep` best models and the alternatives: the models that
    score less than CFG['within'] below the best, which the evidence does not
    tell from it, the best first and each function once (see distinct). At
    the end the models near the best are also tried with each rounded
    parameter at its other simple values (see roundings). y should be scaled to unit variance, with
    y_scale the factor that gives it its units back. `model` is the class of
    the models, Model if not given. `noise` is the standard deviation of the
    noise of each target, in the units of y, if it is known: the models then
    have this noise times one fitted factor, in place of noise levels of
    their own. cfg replaces entries of CFG. A candidate whose rule matches
    an entry of CFG['off'] is left out. Each model has the rules it came by
    in `path`, and the counts have the fits of each rule in `rules`."""
    CFG.update(cfg)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    d = X.shape[1]
    targets, outer = transforms(y, y_scale, noise)
    root = (model or Model)([Term(feats=[var(j) for j in range(d)])])
    root.y_scale = y_scale
    if noise is not None:
        root.hyp[1] = 0.0
    root.fit(X, *targets[None], restarts=6, rng=rng)
    root.path = ()                      # the rules that a model came by, from the first hole on
    used = {}                           # for each rule its number of short and of full fits
    seen = {root.key(): root}          # structure key -> fitted model
    tried, expanded, listed, n_quick = {root.key()}, set(), set(), {}
    best_of, stale = {}, 0             # the best score of each function around the expression
    own = {w: 0 for w in targets}      # ... and how often its best model was refined
    trace, n_fits = [(root.score, root.key(), 'start')], 1
    say = print if verbose else (lambda *a: None)
    say(f"   0 {root.score:9.2f}  {root.key()}")
    with Pool(workers, initializer=_init_worker, initargs=(dict(CFG),)) as pool:
        step, done, lines = 0, set(), {}       # lines: for a rounding, the parameter that was moved and the side
        while True:
            for step in range(step + 1, max_steps + 1):
                ranked = sorted(seen.values(), key=lambda m: -m.score)
                front = ranked[:beam]
                rank = {w: r for r, w in enumerate(dict.fromkeys(m.warp for m in ranked))}
                for w in targets:
                    first = next((m for m in ranked if m.warp == w), None)
                    if (first is not None and own[w] < own_steps and first.key() not in expanded
                            and (own[w] == 0 or rank[w] < own_best)
                            and ranked[0].score - first.score <= own_gap * len(y)):
                        front.append(first)
                        own[w] += 1
                todo = list({m.key(): m for m in front if m.key() not in expanded}.values())
                every = CFG['symmetry'] in ('off', 'add')
                if CFG['symmetry'] == 'first' and (not todo or stale >= patience):
                    todo, every = [m for m in ranked[:beam] if m.key() not in listed], True
                    listed.update(m.key() for m in todo)
                if not todo:
                    break
                cands = []
                # The rule 'resolve' takes about a second for a hole, so the models share the workers.
                if any(re.search(o, 'resolve') for o in CFG['off']):
                    resolved = [[] for _ in todo]
                else:
                    resolved = pool.map(_resolve, [(m, X, targets[m.warp]) for m in todo])
                for m, more in zip(todo, resolved):
                    expanded.add(m.key())
                    found = moves(m, X, outer, every) + inside(m, X, *targets[m.warp]) + more
                    if CFG['symmetry'] != 'off':
                        found += symmetries(m, X, *targets[m.warp])
                    found = [(rule, c) for rule, c in found if c.key() not in tried
                             and not any(re.search(o, rule) for o in CFG['off'])]
                    for rule, c in found:
                        c.path = m.path + (rule,)
                    cands += found
                # A structure gets quick fits in at most two steps.
                for key in {c.key() for _, c in cands}:
                    n_quick[key] = n_quick.get(key, 0) + 1
                cands = [(rule, c) for rule, c in cands if n_quick[c.key()] <= 2]
                t1 = time.time()
                quick = pool.map(_quick, [(c, X, targets[c.warp]) for _, c in cands], chunksize=4)
                t2 = time.time()
                n_fits += len(quick)
                for rule, _ in cands:
                    used.setdefault(rule, [0, 0])[0] += 1
                best = {}                  # the best quick fit of each structure
                for (rule, _), m in zip(cands, quick):
                    if m.score <= m.__dict__.pop('floor', -np.inf):     # a hole that was added has to raise the score
                        continue
                    if m.key() not in best or m.score0 > best[m.key()][1].score0:
                        best[m.key()] = (rule, m)
                # A full fit for the best structures, and for the 3 best of each outer function.
                order = sorted(best.values(), key=lambda rm: -rm[1].score0)
                short = {id(rm[1]): rm for rm in order[:top_k]}
                for w in targets:
                    short.update({id(rm[1]): rm for rm in [rm for rm in order if rm[1].warp == w][:3]})
                # ... and for the candidates of 'resolve', which the evidence has ranked already.
                short.update({id(rm[1]): rm for rm in order if rm[0].startswith('resolve')})
                short = list(short.values())
                if verbose > 1:
                    for rule, m in short:
                        print(f"        quick {m.score0:9.2f}  {rule:14s} {m.key()}")
                full = pool.map(_full, [(m, X, targets[m.warp]) for _, m in short])
                n_fits += len(full)
                for rule, _ in short:
                    used[rule][1] += 1
                for (rule, k), m in zip(short, full):
                    tried.update((k.key(), m.key()))
                    if verbose > 1:
                        print(f"        full  {m.score:9.2f}  {rule:14s} {m.key()}")
                    if m.key() not in seen or m.score > seen[m.key()].score:
                        seen[m.key()] = m
                        m.rule = rule
                top = max(seen.values(), key=lambda m: m.score)
                now = {w: max((m.score for m in seen.values() if m.warp == w), default=-np.inf)
                       for w in targets}
                stale = 0 if any(now[w] > best_of.get(w, -np.inf) + 0.1 for w in now) else stale + 1
                best_of = now
                if top.key() != trace[-1][1]:
                    trace.append((top.score, top.key(), getattr(top, 'rule', '')))
                say(f"{step:4d} {top.score:9.2f}  {top.key()}   [{len(cands)} candidates, "
                    f"{t2 - t1:.0f} + {time.time() - t2:.0f} s]")
                if stale >= patience and CFG['symmetry'] != 'first':
                    break
            # The other roundings of the models near the best one, and of those among them that are.
            while True:
                top = max(m.score for m in seen.values())
                todo = [m for m in seen.values() if m.score > top - CFG['within'] and m.key() not in done]
                done.update(m.key() for m in todo)
                trials = {c.key(): (c, line) for m in todo for c, line in roundings(m, lines.get(m.key()))
                          if c.key() not in seen}
                if not trials or any(re.search(o, 'rounding') for o in CFG['off']):
                    break
                for c, _ in trials.values():
                    c.path += ('rounding',)
                n_fits += len(trials)
                used.setdefault('rounding', [0, 0])[1] += len(trials)
                tried.update(trials)
                if verbose > 1:
                    print(f"        {len(trials)} roundings of {len(todo)} models")
                full = pool.map(_full, [(c, X, targets[c.warp]) for c, _ in trials.values()])
                for (_, line), m in zip(trials.values(), full):
                    if m.key() not in seen or m.score > seen[m.key()].score:
                        seen[m.key()] = m
                        m.rule, lines[m.key()] = 'rounding', line
            top = max(seen.values(), key=lambda m: m.score)
            if top.key() != trace[-1][1]:
                trace.append((top.score, top.key(), 'rounding'))
            if top.key() in expanded or step >= max_steps:
                break
            stale = 0           # the best model is a rounding that has not been refined: go on from it
    ranked = sorted(seen.values(), key=lambda m: -m.score)
    # The noise is carried through the reciprocal to first order, which holds for noise that is small
    # beside each target, and a target of both signs comes as close to zero as its noise allows. There
    # a model under the reciprocal is no result if the noise is above 30% of a target: the noise that
    # is given, or the noise of the same size of the best model without a function around it, if that
    # is above 1e-3 of the spread of the targets.
    if y.min() < 0 < y.max():
        level = noise if noise is not None else np.exp(next(m for m in ranked if m.warp is None).hyp[1])
        if (np.where(level > 1e-3, level, 0.0) > 0.3 * np.abs(y)).any():
            ranked = [m for m in ranked if m.warp != 'inv']
    near = sum(m.score > ranked[0].score - CFG['within'] for m in ranked)
    best = [m.condition(X, *targets[m.warp]) for m in ranked[:max(keep, near)]]
    return best[0], trace, dict(n_fits=n_fits, n_models=len(tried), seconds=time.time() - t0, rules=used,
                                candidates=best[:keep], alternatives=distinct(best[:near], X, y))
