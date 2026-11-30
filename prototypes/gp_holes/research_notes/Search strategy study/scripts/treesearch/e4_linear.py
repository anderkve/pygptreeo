"""E4: can the rule 'linear' be scored from the short fit of its twin by 'factor', without a fit of its own?
The gain in log evidence of a second hole with kernel K beside a fitted model with covariance C, as a
function of its variance s alone:  0.5 * sum_i [ z_i^2 s l_i / (1 + s l_i) - log(1 + s l_i) ],
with l, Q the eigenvalues and vectors of L^-1 K L^-T and z = Q^T L^-1 y  (C = L L^T)."""
import sys, time
from helper import *
from helper import _quick, _full
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import spearmanr


def gain(F, lower, X, y, w):
    n = len(y)
    cache = [dict(free_a=True, free_u=True) for _ in F.terms]
    if F.solve(X, y, w, cache) is None:
        return -np.inf
    C = F.covariance(sum(c['K'] for c in cache) + np.exp(2 * F.hyp[0]) + np.zeros((n, n)), w)
    K = Term(lower.factors, lower.feats, 0.0, lower.ls).K(X, X, X)
    L = cholesky(C, lower=True)
    B = solve_triangular(L, solve_triangular(L, K, lower=True).T, lower=True)
    lam, Q = np.linalg.eigh(0.5 * (B + B.T))
    lam = np.clip(lam, 0, None)
    z2 = (Q.T @ solve_triangular(L, y, lower=True)) ** 2
    s = np.exp(np.linspace(-14, 14, 57))[:, None]
    return (0.5 * (z2 * s * lam / (1 + s * lam) - np.log1p(s * lam)).sum(1)).max()


def test(label, m, X, targets, outer, pl):
    tg = targets[m.warp]
    cands = moves(m, X, outer)
    pairs = [(cands[k][1], cands[k + 1][1]) for k in range(len(cands) - 1)
             if cands[k][0] == 'factor' and cands[k + 1][0] == 'linear']
    t0 = time.time()
    qf = pl.map(_quick, [(f, X, tg) for f, _ in pairs], chunksize=4)
    t1 = time.time()
    ql = pl.map(_quick, [(l, X, tg) for _, l in pairs], chunksize=4)
    t2 = time.time()
    pred = []
    for F, (_, lin) in zip(qf, pairs):
        # the hole of the twin has the fitted length scales; the second hole gets the same
        hole = next(t for t in F.terms if t.feats is not None and len(t.factors) == len(lin.terms[0].factors))
        lower = Term(hole.factors[:-1], hole.feats, 0.0, hole.ls)
        pred.append(F.score0 + gain(F, lower, X, *tg) - 0.5 * (1 + len(hole.ls)) * np.log(len(X)))
    t3 = time.time()
    pred, act = np.array(pred), np.array([q.score0 for q in ql])
    ok = np.isfinite(pred) & (act > -1e9)
    order_p, order_a = np.argsort(-pred), np.argsort(-act)
    print(f"\n{label}: {len(pairs)} twins; short fits of 'factor' {t1 - t0:.1f} s, of 'linear' {t2 - t1:.1f} s, "
          f"closed form {t3 - t2:.2f} s (one core)")
    print(f"  rank correlation of the closed form with the short fit of 'linear': {spearmanr(pred[ok], act[ok])[0]:.2f}")
    print(f"  the 5 best by short fit of 'linear' (score0), with their rank by the closed form:")
    for k in order_a[:5]:
        print(f"     {act[k]:8.1f}  closed form {pred[k]:8.1f}  rank {list(order_p).index(k) + 1:3d}  factor twin {qf[k].score0:8.1f}  {ql[k].key()}")
    keys = lambda order: list(dict.fromkeys(ql[k].key() for k in order))
    top = keys(order_a)[:3]
    print(f"  structures: the 3 best by short fit are at ranks {[keys(order_p).index(k) + 1 for k in top]} of {len(keys(order_p))} by the closed form")


if __name__ == '__main__':
    with pool(2) as pl:
        # 1. i.29.16, seed 1, under the root, after the merge of the angles
        X, y, ystd = data('srsd4', 'i.29.16', 1)
        targets, outer = transforms(y, ystd)
        root = Model([Term(feats=[var(j) for j in range(X.shape[1])])]); root.y_scale = ystd
        root.fit(X, *targets[None], restarts=6, rng=np.random.default_rng(1)); root.path = ()
        (rule, sq), = [(r, c) for r, c in moves(root, X, outer) if r.startswith('outer') and c.warp == 'square']
        sq = _full((_quick((sq, X, targets['square'])), X, targets['square']))
        for r, c in moves(sq, X, outer):
            if r == 'merge':
                nd = c.terms[0].feats[-1]
                if nd.kind == 'lin' and nd.th[0] < 0 and [k.j for k in nd.kids] == [2, 3]:
                    nd.th[0], nd.free[0] = -nd.scale, False
                    right = _full((_quick((c, X, targets['square'])), X, targets['square']))
        test('i.29.16/1, sqrt(H(x3 - x4, x1, x2))', right, X, targets, outer, pl)
        # 2. the first step of toy, seed 0, and of I.12.11, seed 0, which the search takes by 'linear'
        for which, name, seed in (('benchmark', 'toy', 0), ('srsd2', 'bonus.19', 0)):
            X, y, ystd = data(which, name, seed)
            targets, outer = transforms(y, ystd)
            root = Model([Term(feats=[var(j) for j in range(X.shape[1])])]); root.y_scale = ystd
            root.fit(X, *targets[None], restarts=6, rng=np.random.default_rng(seed)); root.path = ()
            test(f"{name}/{seed}, the first hole", root, X, targets, outer, pl)
