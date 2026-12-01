"""One run with settings: python one.py SET TARGET SEED [name=value ...]"""
import sys

from gpholes import search
from run_baseline import problems
from truth import truth

which, target, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = {k: (float(v) if '.' in v else int(v)) for k, v in (a.split('=') for a in sys.argv[4:])}
for name, text, s, X, y, ystd, tests, inputs in problems(which):
    if name == target and s == seed:
        model, trace, info = search(X, y, y_scale=ystd, seed=seed, verbose=1, workers=4, **cfg)
        t = truth(name, X, y, ystd, inputs, None)
        print('RESULT', round(model.score, 2), model.text(ystd), '| fits', info['n_fits'], '| formula', round(t['score'], 2) if t else None)
