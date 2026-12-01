"""The search on some runs, with the log of its steps: python logruns.py OUT.json [KEY ...] [--check]"""
import copy
import json
import os
import sys

import gpholes
import run_baseline as rb

out_path, keys = sys.argv[1], [a for a in sys.argv[2:] if a != '--check']
check = '--check' in sys.argv
out = json.load(open(out_path)) if os.path.exists(out_path) else {}
sets = list(dict.fromkeys([k.split('/')[0] for k in keys] + (list(rb.CHECK) if check else [])))
for which in sets:
    for name, text, seed, X, y, ystd, tests, inputs in rb.problems(which):
        key = f"{which}/{name}/{seed}"
        if key in out or not (key in keys or (check and seed in rb.CHECK.get(which, {}).get(name, ()))):
            continue
        model, trace, info = gpholes.search(X, y, y_scale=ystd, seed=seed, verbose=False, workers=4, symmetry='off')
        out[key] = dict(result=model.text(ystd), score=model.score, key=model.key(), holes=model.n_holes(),
                        fits=info['n_fits'], steps=len(gpholes.LOG['steps']), log=copy.deepcopy(gpholes.LOG))
        json.dump(out, open(out_path, 'w'))
        print(key, round(model.score, 2), info['n_fits'], model.text(ystd)[:100], flush=True)
