"""bonus.14, seed 0, with 'open': is the formula among the fitted models, and where does it rank?"""
import sys, os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, sys.argv[1])
import run_baseline
from gpholes import search
if __name__ == '__main__':
    for nm, text, sd, X, y, ystd, tests, inputs in run_baseline.problems('srsd2'):
        if nm == 'bonus.14' and sd == 0:
            break
    model, trace, info = search(X, y, y_scale=ystd, seed=0, verbose=False, workers=2, keep=400)
    cands = info['candidates']
    print(f"result {model.score:.1f}, {info['n_fits']} fits, {len(cands)} models returned")
    for rank, m in enumerate(cands[:6]):
        print(f"  {rank + 1:3d} {m.score:8.1f} holes {m.n_holes()}  {m.key()}")
    shown = 0
    for rank, m in enumerate(cands):
        if m.n_holes() == 0 and shown < 4:
            err = run_baseline.errors(m.predict, tests)
            print(f"  without a hole: rank {rank + 1}, {m.score:.1f}, error outside {err['out']['rel']:.4f}, "
                  f"right {run_baseline.is_right('srsd2', 0, err)}: {m.text(ystd)}")
            shown += 1
