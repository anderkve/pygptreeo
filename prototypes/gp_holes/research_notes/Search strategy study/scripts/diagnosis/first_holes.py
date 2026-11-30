"""Diagnosis, phase 3: the first hole of seed 0 of every target, without a function around it and
under each function as the search fits it: which inputs have their length scale at the upper bound."""
import json
import re

import numpy as np

import run_baseline
from gpholes import LOG_BOUNDS, Model, Term, _full, _quick, moves, transforms, var

R = '/home/user/pygptreeo/prototypes/gp_holes/results/'
runs = {**json.load(open(R + 'baseline_default.json')), **json.load(open(R + 'baseline_srsd4_default.json'))}
out = {}
for which in ('benchmark', 'srsd', 'srsd2', 'srsd3', 'srsd4', 'empirical', 'docs'):
    for name, text, seed, X, y, ystd, tests, inputs in run_baseline.problems(which):
        key = f"{which}/{name}/{seed}"
        t = runs[key].get('truth')
        if seed or not t or X.shape[1] < 2:
            continue
        used = sorted({int(v) - 1 for v in re.findall(r'x(\d+)', t['key'])})
        if inputs:      # the columns of X have other numbers than in the formula
            used = [inputs.index(j + 1) for j in used if j + 1 in inputs]
        targets, outer = transforms(y, ystd, None)
        root = Model([Term(feats=[var(j) for j in range(X.shape[1])])])
        root.y_scale = ystd
        root.fit(X, *targets[None], restarts=6, rng=np.random.default_rng(seed))
        off = {None: [j for j in used if root.terms[0].ls[j] > LOG_BOUNDS['ls'][1] - 0.1]}
        noise = {None: float(np.exp(root.hyp[3]))}
        for rule, c in moves(root, X, outer):
            if rule.startswith('outer function'):
                m = _full((_quick((c, X, targets[c.warp])), X, targets[c.warp]))
                off[m.warp] = [j for j in used if m.terms[0].ls[j] > LOG_BOUNDS['ls'][1] - 0.1]
                noise[m.warp] = float(np.exp(m.hyp[3]))
        out[key] = dict(used=used, off={str(k): v for k, v in off.items()}, noise={str(k): v for k, v in noise.items()},
                        miss=t['score'] > runs[key]['score'] + 1, right=runs[key]['right'])
        print(key, out[key], flush=True)
json.dump(out, open('../phase3/first_holes.json', 'w'), indent=1)
