"""i.29.16 with 10% noise, under the square: is there an optimum of the right
merge above the first hole at all? Random starts of the variances."""
import copy, json, sys
import numpy as np
import gpholes as G
import run_held_out
from exp_common import build
from gpholes import transforms
from make_srsd_sample import sample_file

noise = float(sys.argv[1])
sample = json.load(open(sample_file(4)))
eq = next(e for e in sample['equations'] if e['name'] == 'i.29.16')
for seed in map(int, sys.argv[2:]):
    X, y, tests = run_held_out.srsd_data(eq, sample['constants'], seed, noise=noise)
    ystd = np.std(y)
    y = y / ystd
    targets, outer = transforms(y, ystd)
    T = targets['square']
    rng = np.random.default_rng(0)
    for label, text in (('H(x3 - x4, x1, x2)', "H(add(x3, x4, -1), x1, x2)"), ('H(x1, x2, x3, x4)', "H(x1, x2, x3, x4)"),
                        ('formula', "T(pw(x1, 2)), T(pw(x2, 2)), T(x1, x2, cos(add(x3, x4, -1), 1))")):
        base = build(text, X, 'square', targets, outer, ystd, hold=True)
        res = []
        for k in range(13):
            m = copy.deepcopy(base)
            if k:
                for t in m.terms:
                    t.amp[0] = rng.uniform(-1.5, 1.5)
                    t.ls[:] = rng.uniform(-1.5, 1.5, len(t.ls))
                m.hyp[0] = rng.uniform(-1.5, 1.5)
                m.hyp[1:] = rng.uniform(-3, -1, 3)
            m.rescale(X, *T).fit(X, *T, maxiter=300)
            res.append((m.score, np.exp(m.hyp[3])))
        res.sort(reverse=True)
        print(f"noise {noise}, seed {seed}: {label:20s} best {res[0][0]:7.1f} (relative noise {res[0][1]:.3f}); 13 starts: "
              + ' '.join(f"{s:.0f}" for s, _ in res))
