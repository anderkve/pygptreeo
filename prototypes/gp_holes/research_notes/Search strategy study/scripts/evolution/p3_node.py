"""i.29.16, first step under the square: the place of the right merge among
the structures, by the short fit of the search and with variants of the
second start.

    python p3_node.py DATA_NOISE SEED ...
"""
import copy, json, sys, time
import numpy as np
import gpholes as G
import run_held_out
from gpholes import LOG_BOUNDS, Model, Term, transforms, var
from make_srsd_sample import sample_file
from threadpoolctl import threadpool_limits

threadpool_limits(1)
noise = float(sys.argv[1])
sample = json.load(open(sample_file(4)))
eq = next(e for e in sample['equations'] if e['name'] == 'i.29.16')


def second(c, X, T, rel):
    """The second start of _quick, with relative noise exp(rel)."""
    c = copy.deepcopy(c)
    for t in c.terms:
        t.amp[0], t.ls[:] = 1.0, 1.0
    c.hyp[:] = 0.0, -6.0, -6.0, rel
    c.fine, c.before = False, None
    return c.rescale(X, *T).fit(X, *T, maxiter=G.QUICK)


def reset(c, X, T):
    """The start of the search, with the length scales at their bound set to 1."""
    c = copy.deepcopy(c)
    for t in c.terms:
        t.ls[t.ls > LOG_BOUNDS['ls'][1] - 0.5] = 1.0
    return G._quick((c, X, T))


for seed in map(int, sys.argv[2:]):
    X, y, tests = run_held_out.srsd_data(eq, sample['constants'], seed, noise=noise)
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
    print(f"data noise {noise}, seed {seed}: root under the square {sq.score:.1f}, ls {np.round(sq.terms[0].ls, 1)}, "
          f"relative noise {np.exp(sq.hyp[3]):.3f}, stuck {G.stuck(sq)}", flush=True)
    cands = G.moves(sq, X, outer) + G.inside(sq, X, *T)
    t0 = time.time()
    fits = {'search': [G._quick((copy.deepcopy(c), X, T)) for _, c in cands],
            'ls reset': [reset(c, X, T) for _, c in cands]}
    for label, rel in (('0.1%', np.log(0.001)), ('1%', -4.6), ('10%', np.log(0.1))):
        fits['second ' + label] = [max(a, second(c, X, T, rel), key=lambda q: q.score0)
                                   for a, (_, c) in zip(fits['search'], cands)]
    for label, qs in fits.items():
        best = {}
        for q in qs:
            best[q.key()] = max(best.get(q.key(), -np.inf), q.score0)
        order = sorted(best, key=lambda k: -best[k])
        right = next(k for k in order if 'H((x3 + ?*x4), x1, x2)' in k)
        print(f"   {label:12s} right merge {order.index(right) + 1:3d} of {len(order)} at {best[right]:7.1f}; "
              f"first {best[order[0]]:7.1f} {order[0]}; best other merge or drop "
              f"{max(v for k, v in best.items() if '(x3 + ?*x4)' not in k):7.1f}", flush=True)
    print(f"   {5 * len(cands)} short fits, {time.time() - t0:.0f} s", flush=True)
