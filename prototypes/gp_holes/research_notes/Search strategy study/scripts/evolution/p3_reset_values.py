"""i.29.16, first step under the square: the short fit of the right merge with
the length scales at their bound started at other values than 1."""
import copy, json, sys
import numpy as np
import gpholes as G
import run_held_out
from gpholes import LOG_BOUNDS, Model, Term, transforms, var
from make_srsd_sample import sample_file
from threadpoolctl import threadpool_limits

threadpool_limits(1)
sample = json.load(open(sample_file(4)))
eq = next(e for e in sample['equations'] if e['name'] == 'i.29.16')
for seed in map(int, sys.argv[1:]):
    X, y, tests = run_held_out.srsd_data(eq, sample['constants'], seed)
    ystd = np.std(y)
    y = y / ystd
    targets, outer = transforms(y, ystd)
    T = targets['square']
    root = Model([Term(feats=[var(j) for j in range(X.shape[1])])])
    root.y_scale = ystd
    root.fit(X, *targets[None], restarts=6, rng=np.random.default_rng(seed))
    name, offset, args = next(o for o in outer if o[0] == 'square')
    m = copy.deepcopy(root)
    m.warp, m.offset, m.warp_args, m.fresh = name, offset, args, True
    sq = G._full((G._quick((m, X, T)), X, T))
    right = [c for rule, c in G.moves(sq, X, outer) if rule == 'merge' and 'H((x3 + ?*x4), x1, x2)' in c.key()]
    out = []
    for v in (-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
        best = -np.inf
        for c in right:
            c = copy.deepcopy(c)
            for t in c.terms:
                t.ls[t.ls > LOG_BOUNDS['ls'][1] - 0.01] = v
            best = max(best, G._quick((c, X, T)).score0)
        out.append(f"{v:g}: {best:.1f}")
    print(f"seed {seed}: " + ', '.join(out), flush=True)
