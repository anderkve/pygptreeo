"""Diagnosis, phase 2: the move that makes a factor a hole again, with the fits a candidate of the
search gets: the short fit (20 iterations from the parameters of the model it is made from, with the
model's score to beat, as for 'add hole'), then the full fit."""
import copy
import pickle
import sys

import numpy as np

import gpholes
from gpholes import Term, _full, _quick, transforms, var

D = '/tmp/claude-0/-home-user-pygptreeo/294dc08b-dfbe-5010-91b0-c0c1f9fec9f9/scratchpad/search_study/diagnosis'
d = pickle.load(open(f"{D}/traces/{sys.argv[1]}.pkl", 'rb'))
X, y, ystd = d['X'], d['y'], d['ystd']
seen = [r for r in d['log'] if r[0] == 'seen'][0][1]
targets, outer = transforms(y, ystd, None)
for key in sys.argv[2:]:
    m = seen[key]
    data = (X, targets[m.warp])
    print(f"{m.score:8.2f}  {key}   noise {np.exp(m.hyp[1]):.1e}, relative {np.exp(m.hyp[3]):.3f}")
    for i, t in enumerate(m.terms):
        for j, f in enumerate(t.factors):
            used = sorted({n.th for n in ()} or {int(n.text()[1:]) - 1 for n in f.walk() if n.kind == 'var'})
            for fresh in (False, True):
                c = copy.deepcopy(m)
                rest = [g for k, g in enumerate(c.terms[i].factors) if k != j]
                c.terms[i] = Term(rest, [var(k) for k in used], t.amp[0])
                c.floor = m.score
                if fresh:
                    c.fresh = True
                q = _quick((c, *data))
                s_quick, rel = q.score, float(np.exp(q.hyp[3]))
                passes = s_quick > q.__dict__.pop('floor')
                full = _full((q, *data))
                print(f"     {f.text():28s} -> hole{', new starts' if fresh else '':12s}: short fit {s_quick:8.2f} (noise {rel:.3f}) "
                      f"{'kept' if passes else 'DROPPED'};  full fit {full.score:8.2f}  {full.key()[:90]}")
