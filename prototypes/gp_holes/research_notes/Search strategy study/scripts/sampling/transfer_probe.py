"""Probe: the merge that the search finds without a function around the
expression, put under the square root and refined there for a few steps
(greedy, one model per step). Scratch copy of gpholes."""
import sys, os, copy, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gp'))
import numpy as np
from threadpoolctl import threadpool_limits
import run_baseline
from gpholes import Model, transforms, moves, inside, resolve, nice, _quick, _full
from truth import Build, truth


def main(which, name, seed, warp, text, steps):
    for nm, _, sd, X, y, ystd, tests, inputs in run_baseline.problems(which):
        if nm == name and sd == seed:
            break
    targets, outer = transforms(y, ystd, None)
    args = {o[0]: o[1:] for o in outer}
    data = (X, *targets[warp])
    tr = truth(name, X, y, ystd, inputs)
    print(f"{which}/{name}/{seed}: right formula {tr['score']:.1f}")
    terms = eval(text, {'__builtins__': {}}, Build(X, inputs).names)
    m = Model([copy.deepcopy(t) for t in (terms if isinstance(terms, tuple) else [terms])])
    m.y_scale, m.warp, (m.offset, m.warp_args) = ystd, warp, args[warp]
    for node in (n for t in m.terms for n in t.nodes()):        # simple values are held, as in truth()
        for k in np.flatnonzero(node.free):
            values = nice(node, k)
            node.free[k] = values is None or not np.isclose(values, node.th[k]).any()
    m.fit(*data, maxiter=300, restarts=3, rng=np.random.default_rng(0))
    print(f"start {m.score:.1f}  {m.key()}")
    seen, fits, t0 = {m.key()}, 0, time.time()
    for step in range(steps):
        cands = moves(m, X, (), True) + inside(m, X, *targets[warp]) + resolve(m, X, *targets[warp])
        cands = [(r, c) for r, c in cands if c.key() not in seen]
        for r, c in cands:
            c.path = ()
        quick = [_quick((c, X, targets[warp])) for _, c in cands]
        fits += len(quick)
        best = {}
        for (r, _), q in zip(cands, quick):
            if q.score <= q.__dict__.pop('floor', -np.inf):
                continue
            if q.key() not in best or q.score0 > best[q.key()][1].score0:
                best[q.key()] = (r, q)
        order = sorted(best.values(), key=lambda rq: -rq[1].score0)
        up = sum(q.score0 > m.score0 for _, q in order)
        short = order[:12] + [rq for rq in order[12:] if rq[0].startswith('resolve')]
        full = [(r, q.score0, _full((q, X, targets[warp]))) for r, q in short]
        fits += len(full)
        full.sort(key=lambda f: -f[2].score)
        print(f"step {step + 1}: {len(cands)} candidates, {len(order)} structures, {up} above the model in the short fit; "
              f"[{fits} fits, {time.time() - t0:.0f} s]")
        for r, s0, f in full[:8]:
            print(f"     short {s0:8.1f}  full {f.score:8.1f}  {r:22s} {f.key()}")
        seen.update(q.key() for _, q in short)
        if not full or full[0][2].score <= m.score:
            print('   no gain: stop')
            break
        m = full[0][2]
    print(f"end {m.score:.1f}  {m.condition(*data).text(ystd)}")


if __name__ == '__main__':
    with threadpool_limits(1):
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6]))
