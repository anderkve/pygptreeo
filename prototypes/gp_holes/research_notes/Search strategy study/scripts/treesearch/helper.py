"""Pieces of the search, one model at a time (scratch code of the study)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, copy
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gp'))
import numpy as np
from multiprocessing import Pool
import gpholes as G
from gpholes import Model, Term, transforms, moves, inside, resolve, _quick, _full, _init_worker, var
from run_baseline import problems


def data(which, name, seed):
    for nm, text, sd, X, y, ystd, tests, inputs in problems(which):
        if nm == name and sd == seed:
            return X, y, ystd
    raise KeyError(name)


def pool(workers=2):
    return Pool(workers, initializer=_init_worker, initargs=(dict(G.CFG),))


def expand(m, X, targets, outer, pl, top_k=12, tried=(), show=8, label=''):
    """One step of the search for one model: all its candidates, short fits, full fits of the best."""
    tg = targets[m.warp]
    cands = moves(m, X, outer) + inside(m, X, *tg) + resolve(m, X, *tg)
    cands = [(r, c) for r, c in cands if c.key() not in tried]
    quick = pl.map(_quick, [(c, X, targets[c.warp]) for _, c in cands], chunksize=4)
    best = {}
    for (rule, _), q in zip(cands, quick):
        if q.score <= q.__dict__.pop('floor', -np.inf):
            continue
        if q.key() not in best or q.score0 > best[q.key()][1].score0:
            best[q.key()] = (rule, q)
    order = sorted(best.values(), key=lambda rm: -rm[1].score0)
    short = order[:top_k] + [rm for rm in order[top_k:] if rm[0].startswith('resolve')]
    full = pl.map(_full, [(q, X, targets[q.warp]) for _, q in short])
    out = sorted(zip([r for r, _ in short], full), key=lambda rm: -rm[1].score)
    print(f"  {label}expanded {m.score:8.1f} {m.key()}: {len(cands)} short fits, {len(short)} full fits")
    for rule, f in out[:show]:
        print(f"      {f.score:8.1f}  {rule:26s} {f.key()}   [noise {np.exp(f.hyp[1]):.2g}, rel {np.exp(f.hyp[3]):.2g}]")
    return out, len(cands) + len(short)
