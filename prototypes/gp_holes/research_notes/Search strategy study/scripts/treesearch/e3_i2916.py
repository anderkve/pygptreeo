"""E3: i.29.16 under the root. Follow the merge of the two angles, which shows no gain, for two more steps."""
import sys, time
from helper import *
from helper import _quick, _full

if __name__ == '__main__':
    seed = int(sys.argv[1])
    X, y, ystd = data('srsd4', 'i.29.16', seed)
    targets, outer = transforms(y, ystd)
    root = Model([Term(feats=[var(j) for j in range(X.shape[1])])]); root.y_scale = ystd
    root.fit(X, *targets[None], restarts=6, rng=np.random.default_rng(seed)); root.path = ()
    print(f"root {root.score:.1f}")
    t0 = time.time(); fits = 0
    with pool(2) as pl:
        # the hole of all inputs under the root
        (rule, sq), = [(r, c) for r, c in moves(root, X, outer) if r.startswith('outer') and c.warp == 'square']
        sq = _full((_quick((sq, X, targets['square'])), X, targets['square']))
        print(f"under the root: {sq.score:.1f} {sq.key()}  [noise {np.exp(sq.hyp[1]):.2g}, rel {np.exp(sq.hyp[3]):.2g}]")
        # its merges, all with a full fit
        merges = [(r, c) for r, c in moves(sq, X, outer) if r == 'merge']
        quick = pl.map(_quick, [(c, X, targets['square']) for _, c in merges])
        best = {}
        for q in quick:
            if q.key() not in best or q.score0 > best[q.key()].score0:
                best[q.key()] = q
        full = sorted(pl.map(_full, [(q, X, targets['square']) for q in best.values()]), key=lambda m: -m.score)
        fits += len(quick) + len(full)
        print(f"merges under the root ({len(quick)} short, {len(full)} full fits):")
        for f in full:
            print(f"      {f.score:8.1f}  {f.key()}  [rel {np.exp(f.hyp[3]):.2g}]")
        # the right merge, with its coefficient held at -1 (as the search without the root finds it)
        for r, c in merges:
            nd = c.terms[0].feats[-1]
            if nd.kind == 'lin' and nd.th[0] < 0 and [k.j for k in nd.kids] == [2, 3]:
                nd.th[0], nd.free[0] = -nd.scale, False
                right = _full((_quick((c, X, targets['square'])), X, targets['square']))
        print(f"the right merge, held: {right.score:.1f} {right.key()}  [rel {np.exp(right.hyp[3]):.2g}]")
        # follow the right merge for two steps, taking the best child each time
        m = right
        for depth in (1, 2, 3):
            out, n = expand(m, X, targets, outer, pl, label=f"depth {depth}: ")
            fits += n
            if not out or out[0][1].score <= m.score - 50:
                break
            m = out[0][1]
    print(f"{fits} fits, {time.time() - t0:.0f} s with 2 workers")
