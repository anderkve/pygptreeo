"""Diagnosis, phase 3: PySR as in run_held_out.py --scaled (60 s, the settings of its documentation, each
input in units of its median size, the targets in units of their spread), on runs of phase3.py."""
import sys
import time

import numpy as np
from pysr import PySRRegressor

import phase3
import run_baseline
from run_held_out import DOCS

for run in sys.argv[1:]:
    name, seed = run.split('/')
    which, X, y, ystd, tests, inputs = phase3.problem(name, int(seed))
    unit = np.median(np.abs(X), 0)
    t0 = time.time()
    model = PySRRegressor(niterations=1000000, timeout_in_seconds=60, verbosity=0, progress=False,
                          temp_equation_file=True, **DOCS).fit(X / unit, y)
    err = run_baseline.errors(lambda Z: model.predict(Z / unit), tests)
    front = [run_baseline.errors(lambda Z, i=i: model.predict(Z / unit, index=i), tests)['out']
             for i in range(len(model.equations_))]
    key = 'rms' if which == 'benchmark' else 'rel'
    print(f"{run}: {time.time() - t0:.0f} s; chosen: {model.get_best()['equation']}\n   out {err['out']}, "
          f"right {run_baseline.is_right(which, 0, err)}; best on the front: {key} {min(f[key] for f in front):.2g}", flush=True)
    for c, e, f in zip(model.equations_['complexity'], model.equations_['equation'], front):
        print(f"      {int(c):3d} {f[key]:9.2g}  {e}", flush=True)
