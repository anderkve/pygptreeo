"""Searches with the gpholes.py of this folder, beside the stored results.

    python p3_runs.py OUT.json set/target/seed ...
"""
import json, os, sys, time

import run_baseline

REPO = '/home/user/pygptreeo/prototypes/gp_holes/results/'
stored = {**json.load(open(REPO + 'baseline_default.json')), **json.load(open(REPO + 'baseline_srsd4_default.json'))}
out = sys.argv[1]
runs = json.load(open(out)) if os.path.exists(out) else {}
for key in sys.argv[2:]:
    if key in runs:
        continue
    which, name, seed = key.split('/')
    for nm, text, sd, X, y, ystd, tests, inputs in run_baseline.problems(which):
        if nm == name and sd == int(seed):
            break
    t0 = time.time()
    r = run_baseline.run(which, X, y, ystd, tests, int(seed), 2)
    r['wall'] = time.time() - t0
    s = stored[key]
    r['stored'] = dict(score=s['score'], right=s['right'], fits=s['fits'], result=s['result'], cpu=s['cpu'])
    r['truth'] = s['truth']
    runs[key] = r
    json.dump(runs, open(out, 'w'), indent=1)
    second = r['rules'].get('second start', [0])[0]
    print(f"{key:24s} stored {s['score']:8.1f} {str(s['right']):5s} {s['fits']:5d} | new {r['score']:8.1f} "
          f"{str(r['right']):5s} {r['fits']:5d} (second starts {second}) | formula {s['truth']['score']:8.1f} | "
          f"{r['wall']:.0f} s, cpu {r['cpu']:.0f} | {r['result']}", flush=True)
