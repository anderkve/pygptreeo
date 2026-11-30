"""Diagnosis, phase 2: a hole of all inputs as a new factor of each term of a model without holes,
with the fits a candidate of the search gets (see open_quick.py)."""
import copy
import pickle
import sys

import numpy as np

from gpholes import Term, _full, _quick, transforms, var

D = '/tmp/claude-0/-home-user-pygptreeo/294dc08b-dfbe-5010-91b0-c0c1f9fec9f9/scratchpad/search_study/diagnosis'
d = pickle.load(open(f"{D}/traces/{sys.argv[1]}.pkl", 'rb'))
X, y, ystd = d['X'], d['y'], d['ystd']
seen = [r for r in d['log'] if r[0] == 'seen'][0][1]
targets, outer = transforms(y, ystd, None)
for key in sys.argv[2:]:
    m = seen[key]
    data = (X, targets[m.warp])
    print(f"{m.score:8.2f}  {key}")
    for i, t in enumerate(m.terms):
        c = copy.deepcopy(m)
        c.terms[i] = Term(c.terms[i].factors, [var(k) for k in range(X.shape[1])], t.amp[0])
        c.floor = m.score
        q = _quick((c, *data))
        s_quick, rel = q.score, float(np.exp(q.hyp[3]))
        passes = s_quick > q.__dict__.pop('floor')
        full = _full((q, *data))
        print(f"     term {i} times a hole of all inputs: short fit {s_quick:8.2f} (noise {rel:.3f}) "
              f"{'kept' if passes else 'DROPPED'};  full fit {full.score:8.2f}  {full.key()[:90]}")
