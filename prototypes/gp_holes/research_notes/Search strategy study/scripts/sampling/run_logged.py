"""One search with every candidate of every step logged (scratch copy of gpholes)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gp'))
import numpy as np
import run_baseline
from gpholes import search

if __name__ == '__main__':
    which, name, seed, max_steps = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"log_{which}_{name}_{seed}.jsonl")
    if os.path.exists(out):
        os.remove(out)
    for nm, text, sd, X, y, ystd, tests, inputs in run_baseline.problems(which):
        if nm == name and sd == seed:
            t0 = time.time()
            model, trace, info = search(X, y, y_scale=ystd, seed=seed, verbose=True, workers=2,
                                        max_steps=max_steps, log=out)
            print('result', model.score, model.text(ystd))
            print('fits', info['n_fits'], 'seconds', time.time() - t0)
            for t in trace:
                print(t)
            break
