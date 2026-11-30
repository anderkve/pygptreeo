"""E1: re-open one symbolic factor of a returned model as a hole and let resolve choose again."""
import sys, time, copy, faulthandler
faulthandler.dump_traceback_later(45, repeat=True)
sys.path.insert(0, sys.argv[1])
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(1)
import gpholes as G
from gpholes import Model, Term, transforms, resolve, nice, _quick, _full
from truth import Build, truth
from run_baseline import problems

def build(text, X):
    terms = eval(text, {'__builtins__': {}}, Build(X).names)
    return [copy.deepcopy(t) for t in (terms if isinstance(terms, tuple) else [terms])]

def hold_nice(m):
    for node in (n for t in m.terms for n in t.nodes()):
        for k in np.flatnonzero(node.free):
            v = nice(node, k)
            node.free[k] = v is None or not np.isclose(v, node.th[k]).any()

def run(which, name, seed, result, reopened, stored):
    for nm, text, sd, X, y, ystd, tests, inputs in problems(which):
        if nm == name and sd == seed:
            break
    targets, outer = transforms(y, ystd)
    data = (X, *targets[None])
    print(f"\n{which}/{name}/{seed}  stored result {stored[0]:.1f}, right formula {stored[1]:.1f}")
    m = Model(build(result, X)); m.y_scale = ystd; hold_nice(m)
    m.fit(*data, maxiter=300, restarts=3, rng=np.random.default_rng(0))
    print(f"  result rebuilt:   {m.score:8.1f}  {m.key()}")
    t0 = time.time(); fits = 1
    h = Model(build(reopened, X)); h.y_scale = ystd; hold_nice(h)
    h.fit(*data, maxiter=300)
    print(f'  [hole fit {time.time()-t0:.1f} s]', flush=True)
    print(f"  factor re-opened: {h.score:8.1f}  {h.key()}   noise {np.exp(h.hyp[1]):.3g} rel {np.exp(h.hyp[3]):.3g}")
    t1 = time.time(); cands = resolve(h, *data); print(f'  [resolve {time.time()-t1:.1f} s, {len(cands)} candidates]', flush=True)
    best = h
    for rule, c in cands:
        q = _quick((c, *[data[0], (data[1], data[2])]))
        f = _full((q, data[0], (data[1], data[2])))
        fits += 2
        print(f"     {rule:18s} {f.score:8.1f}  {f.key()}", flush=True)
        if f.score > best.score:
            best = f
    best.condition(*data)
    print(f"  best after resolve: {best.score:8.1f}  {best.text(ystd)}")
    print(f"  cost: {fits} fits and one resolve, {time.time() - t0:.1f} s on one core")

log5 = "T(x1, cos(x2, 1), log(x5), pw(x3, -2), pw(x4, 3)), T(x1, cos(x2, 1), add(x3, x4, {c}))"
hole = "H(x5, factors=[x1, cos(x2, 1), pw(x3, -2), pw(x4, 3)]), T(x1, cos(x2, 1), add(x3, x4, {c}))"
run('srsd2', 'bonus.14', 0, log5.format(c=-0.0894), hole.format(c=-0.0894), (660.6, 892.9))
run('srsd2', 'bonus.14', 1, log5.format(c=-0.172), hole.format(c=-0.172), (400.9, 641.6))
