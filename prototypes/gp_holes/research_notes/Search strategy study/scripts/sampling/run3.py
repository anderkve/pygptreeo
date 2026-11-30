"""Searches with the exchange between functions (gp3/gpholes.py), one line of
JSON per run in the file given first. Runs are given as set/target/seed."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, sys.argv[2]))
import numpy as np
import run_baseline
from gpholes import search

if __name__ == '__main__':
    out, runs = os.path.join(HERE, sys.argv[1]), sys.argv[3:]
    done = {json.loads(l)['run'] for l in open(out)} if os.path.exists(out) else set()
    data = {}
    for which in dict.fromkeys(r.split('/')[0] for r in runs):
        for name, text, seed, X, y, ystd, tests, inputs in run_baseline.problems(which):
            if f"{which}/{name}/{seed}" in runs:
                data[f"{which}/{name}/{seed}"] = (X, y, ystd, tests)
    for run in runs:
        if run in done:
            continue
        which = run.split('/')[0]
        X, y, ystd, tests = data[run]
        t0, c0 = time.time(), sum(os.times()[:4])
        model, trace, info = search(X, y, y_scale=ystd, seed=int(run.split('/')[2]), verbose=False, workers=2)
        err = run_baseline.errors(model.predict, tests)
        r = dict(run=run, result=model.text(ystd), score=float(model.score), holes=model.n_holes(), key=model.key(),
                 right=run_baseline.is_right(which, model.n_holes(), err), warp=str(model.warp),
                 alternatives=[(float(m.score), m.n_holes(), m.text(ystd),
                                run_baseline.is_right(which, m.n_holes(), run_baseline.errors(m.predict, tests)))
                               for m in info['alternatives'][1:]],
                 steps=len(trace) - 1, fits=info['n_fits'], seconds=time.time() - t0, cpu=sum(os.times()[:4]) - c0,
                 path=list(model.path), rules=info['rules'], trace=[(float(s), k, r) for s, k, r in trace],
                 own=info.get('own'), own_log=info.get('own_log'), handed=info.get('handed'), best_of=info.get('best_of'))
        open(out, 'a').write(json.dumps(r) + '\n')
        print(f"{run:26s} {r['score']:8.1f} right={r['right']} fits={r['fits']} {r['seconds']:.0f} s  {r['result']}", flush=True)
