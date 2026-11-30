"""i.29.16 under the square: greedy steps with the rules as they are, from the
right merge at its optimum with low noise (found by restarts of the fit)."""
import copy, sys, time
import numpy as np
import gpholes as G
from exp_common import build, data, transforms

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
restart_all = len(sys.argv) > 2
X, y, ystd, tests, inputs = data('srsd4', 'i.29.16', seed)
targets, outer = transforms(y, ystd)
T = targets['square']
m = build("H(add(x3, x4, -1), x1, x2)", X, 'square', targets, outer, ystd, hold=False)
m.fit(X, *T, maxiter=300, restarts=6, rng=np.random.default_rng(0))
m = G.snap(m, X, *T)
print(f"start {m.score:8.1f}  {m.key()}  relative noise {np.exp(m.hyp[3]):.3f}")
n_fits, tried = 7, {m.key()}
for s in range(1, 8):
    t0 = time.time()
    cands = [(r, c) for r, c in G.moves(m, X, outer) + G.inside(m, X, *T) + G.resolve(m, X, *T) if c.key() not in tried]
    best = {}
    for rule, c in cands:
        if hasattr(c, 'floor'):
            continue
        q = G._quick((c, X, T))
        if q.key() not in best or q.score0 > best[q.key()][1].score0:
            best[q.key()] = (rule, q)
    order = sorted(best.values(), key=lambda rq: -rq[1].score0)
    short = order[:12] + [rq for rq in order[12:] if rq[0].startswith('resolve')]
    fulls = sorted(((rule, G._full((q, X, T))) for rule, q in short), key=lambda rq: -rq[1].score)
    n_fits += len(cands) + len(short)
    tried.update(q.key() for _, q in short)
    print(f"step {s}: {len(cands)} candidates, {time.time() - t0:.0f} s; quick top 3: "
          + '; '.join(f"{q.score0:.0f} {r}" for r, q in order[:3]))
    for rule, f in fulls[:3]:
        print(f"     {f.score:8.1f}  {rule:18s} {f.key()}")
    if fulls[0][1].score <= m.score:
        print('no gain')
        break
    m = fulls[0][1]
print('fits', n_fits, ' result', m.text(ystd) if hasattr(m, 'alpha') else m.condition(X, *T).text(ystd))
