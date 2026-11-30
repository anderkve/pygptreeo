"""Probe of a reverse move: one factor of a fitted formula made a hole again
('re-open'), then the rule 'resolve' on that hole. Scratch copy of gpholes."""
import sys, os, copy, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gp'))
import numpy as np
from threadpoolctl import threadpool_limits
import run_baseline
from gpholes import Model, Term, transforms, resolve, nice, _quick, _full
from truth import Build, truth

FITS = [0]


def build(text, X, inputs):
    terms = eval(text, {'__builtins__': {}}, Build(X, inputs).names)
    return [copy.deepcopy(t) for t in (terms if isinstance(terms, tuple) else [terms])]


def fitted(terms, data, ystd, hold=True):
    m = Model(terms)
    m.y_scale = ystd
    if hold:
        for node in (n for t in m.terms for n in t.nodes()):
            for k in np.flatnonzero(node.free):
                values = nice(node, k)
                node.free[k] = values is None or not np.isclose(values, node.th[k]).any()
    FITS[0] += 4
    return m.fit(*data, maxiter=300, restarts=3, rng=np.random.default_rng(0)).condition(*data)


def reopen(model, i, j):
    """The model with factor j of term i a hole of that factor's input."""
    m = copy.deepcopy(model)
    t = m.terms[i]
    f = t.factors[j]
    while f.kind not in ('var', 'mono', 'lin'):
        f = f.kids[0]
    feats = (t.feats or []) + [f]
    m.terms[i] = Term([g for k, g in enumerate(t.factors) if k != j], feats, t.amp[0])
    return m


def main(which, name, seed, text):
    for nm, _, sd, X, y, ystd, tests, inputs in run_baseline.problems(which):
        if nm == name and sd == seed:
            break
    targets, _ = transforms(y, ystd, None)
    data = (X, *targets[None])
    t0 = time.time()
    tr = truth(name, X, y, ystd, inputs)
    print(f"{which}/{name}/{seed}: right formula {tr['score']:.1f}  {tr['text']}")
    res = fitted(build(text, X, inputs), data, ystd)
    print(f"  result as stored, fitted again: {res.score:.1f}  {res.text(ystd)}")
    best = res
    for sweep in range(2):
        start = best
        for i, t in enumerate(start.terms):
            for j in range(len(t.factors)):
                h = reopen(start, i, j)
                FITS[0] += 4
                h.fit(*data, maxiter=300, restarts=3, rng=np.random.default_rng(0)).condition(*data)
                line = f"  sweep {sweep}: re-open factor {t.factors[j].text()} of term {i}: hole model {h.score:.1f} ({h.score - start.score:+.1f})"
                cands = resolve(h, X, *targets[None])
                top = None
                for rule, c in cands:
                    c.path = ()
                    q = _quick((c, X, targets[None]))
                    f = _full((q, X, targets[None]))
                    FITS[0] += 2
                    if top is None or f.score > top.score:
                        top = f
                if top is not None:
                    line += f"; best of {len(cands)} resolved {top.score:.1f} ({top.score - start.score:+.1f})"
                    if top.score > best.score:
                        best = top.condition(*data)
                print(line, flush=True)
                if h.score > best.score:
                    best = h
        print(f"  after sweep {sweep}: {best.score:.1f}  {best.text(ystd)}   [{FITS[0]} fits, {time.time() - t0:.0f} s]")
        if best is start:
            break


if __name__ == '__main__':
    with threadpool_limits(1):
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
