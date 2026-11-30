"""A search on i.29.16 with other noise than 1%, with the gpholes.py of this folder.

    python p3_noise_search.py NOISE SEED OUT.json
"""
import json, os, sys, time
import numpy as np
import run_baseline, run_held_out
from make_srsd_sample import sample_file
from truth import truth

noise, seed, out = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
sample = json.load(open(sample_file(4)))
eq = next(e for e in sample['equations'] if e['name'] == 'i.29.16')
X, y, tests = run_held_out.srsd_data(eq, sample['constants'], seed, noise=noise)
ystd = np.std(y)
tests = {k: (Xs, fs / ystd) for k, (Xs, fs) in tests.items()}
t0 = time.time()
r = run_baseline.run('srsd4', X, y / ystd, ystd, tests, seed, 2)
r['wall'] = time.time() - t0
r['truth'] = truth('i.29.16', X, y / ystd, ystd)
runs = json.load(open(out)) if os.path.exists(out) else {}
runs[f"i.29.16/{seed}/noise{noise}"] = r
json.dump(runs, open(out, 'w'), indent=1)
print(f"noise {noise} seed {seed}: score {r['score']:.1f}, formula {r['truth']['score']:.1f}, right {r['right']}, "
      f"relative error outside {r['err']['out']['rel']:.3f}, fits {r['fits']} (second starts "
      f"{r['rules'].get('second start', [0])[0]}), cpu {r['cpu']:.0f} | {r['result']} | path {r['path']}")
