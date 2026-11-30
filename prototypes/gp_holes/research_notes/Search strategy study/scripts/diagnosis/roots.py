"""Diagnosis: the first hole of every run of the stored passes, fitted as the search fits it:
its score and noise levels, beside the verdict of the run."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

import run_baseline
from gpholes import Model, Term, transforms, var

R = '/home/user/pygptreeo/prototypes/gp_holes/results/'
runs = {**json.load(open(R + 'baseline_default.json')), **json.load(open(R + 'baseline_srsd4_default.json'))}
out = {}
with threadpool_limits(limits=1):
    for which in ('benchmark', 'srsd', 'srsd2', 'srsd3', 'srsd4', 'empirical', 'docs'):
        for name, text, seed, X, y, ystd, tests, inputs in run_baseline.problems(which):
            key = f"{which}/{name}/{seed}"
            r = runs[key]
            targets, outer = transforms(y, ystd, None)
            root = Model([Term(feats=[var(j) for j in range(X.shape[1])])])
            root.fit(X, *targets[None], restarts=6, rng=np.random.default_rng(seed))
            t = r.get('truth')
            out[key] = dict(root=float(root.score), noise=float(np.exp(root.hyp[1])), rel=float(np.exp(root.hyp[3])),
                            d=X.shape[1], score=r.get('score'), truth=t and t['score'], right=r.get('right'),
                            verdict=run_baseline.verdict(r), fits=r.get('fits'), decades=float(np.log10(np.abs(y).max() / np.abs(y).min())))
            print(key, out[key], flush=True)
json.dump(out, open('../roots.json', 'w'), indent=1)
