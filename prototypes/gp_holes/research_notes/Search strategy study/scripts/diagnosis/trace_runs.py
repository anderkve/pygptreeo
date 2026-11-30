"""Diagnosis: the search with every candidate logged, on given runs (set/target/seed)."""
import pickle
import sys
import time

import gpholes
import run_baseline

out = sys.argv[1]
gpholes.FULL_RESTARTS = int(sys.argv[2])
gpholes.PER_OUTER = int(sys.argv[3])
tag = f'_r{sys.argv[2]}_p{sys.argv[3]}' if int(sys.argv[2]) or int(sys.argv[3]) != 3 else ''
wanted = sys.argv[4:]
for key in wanted:
    which, name, seed = key.split('/')
    for nm, text, sd, X, y, ystd, tests, inputs in run_baseline.problems(which):
        if nm == name and sd == int(seed):
            gpholes.LOG = []
            t0 = time.time()
            model, trace, info = gpholes.search(X, y, y_scale=ystd, seed=sd, verbose=False, workers=2)
            dt = time.time() - t0
            err = run_baseline.errors(model.predict, tests)
            print(f"{key}: score {model.score:.1f}, {info['n_fits']} fits, {dt:.0f} s: {model.text(ystd)}", flush=True)
            pickle.dump(dict(log=gpholes.LOG, trace=trace, seconds=dt, fits=info['n_fits'], X=X, y=y, ystd=ystd,
                             inputs=inputs, result=model.key(), score=model.score),
                        open(f"{out}/{key.replace('/', '_')}{tag}.pkl", 'wb'))
