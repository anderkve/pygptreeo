"""Phase 2 check of sampling's proposal A: the merge of the angles, found without a function, is handed to
the root as `moves` hands over the first hole (rule 'outer function', redrawn starts in the short fit).
Does the fit under the root then reach the optimum with 1% noise (-21.8, 16.4, 22.1 in seeds 1, 0, 2)?"""
import sys, time, copy
from helper import *
from helper import _quick, _full

if __name__ == '__main__':
    for seed in (0, 1, 2):
        X, y, ystd = data('srsd4', 'i.29.16', seed)
        targets, outer = transforms(y, ystd)
        root = Model([Term(feats=[var(j) for j in range(X.shape[1])])]); root.y_scale = ystd
        root.fit(X, *targets[None], restarts=6, rng=np.random.default_rng(seed)); root.path = ()
        # the merge of the angles without a function, as the search fits it (both starts, the better kept)
        fits = []
        for r, c in moves(root, X, outer):
            if r == 'merge':
                nd = c.terms[0].feats[-1]
                if nd.kind == 'lin' and [k.j for k in nd.kids] == [2, 3]:
                    fits.append(_full((_quick((c, X, targets[None])), X, targets[None])))
        m = max(fits, key=lambda f: f.score)
        nd = m.terms[0].feats[-1]
        print(f"seed {seed}: first hole {root.score:.1f}; merge without a function {m.score:.1f} {m.key()} "
              f"[coefficient {nd.th[0] / nd.scale:.3g}, free {bool(nd.free[0])}, rel noise {np.exp(m.hyp[3]):.2g}]")
        name, offset, args = next(o for o in outer if o[0] == 'square')
        for hold in (True, False):
            c = copy.deepcopy(m)
            cn = c.terms[0].feats[-1]
            if hold:
                cn.th[0], cn.free[0] = -cn.scale, False
            else:
                cn.free[0] = True
            c.warp, c.offset, c.warp_args, c.fresh = name, offset, args, True
            q = _quick((c, X, targets['square']))
            qs, qrel = q.score0, np.exp(q.hyp[3])
            f = _full((q, X, targets['square']))
            fn = f.terms[0].feats[-1]
            print(f"     handed to the root, coefficient {'held at -1' if hold else 'free'}: short fit {qs:.1f} "
                  f"[rel noise {qrel:.2g}], full fit {f.score:.1f} {f.key()} "
                  f"[coefficient {fn.th[0] / fn.scale:.3g}, rel noise {np.exp(f.hyp[3]):.2g}]")
