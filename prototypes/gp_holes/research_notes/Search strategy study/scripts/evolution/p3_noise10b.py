"""i.29.16 with 10% noise: the models on the way to the formula under the
square, and the merge without a function. Fits with 6 restarts."""
import json, sys
import numpy as np
import run_held_out
from exp_common import build
from gpholes import transforms
from make_srsd_sample import sample_file

noise = float(sys.argv[1])
sample = json.load(open(sample_file(4)))
eq = next(e for e in sample['equations'] if e['name'] == 'i.29.16')
U = "add(x3, x4, -1)"
FORMS = [(None, "H(x1, x2, x3, x4)"), (None, f"H({U}, x1, x2)"),
         ('square', "H(x1, x2, x3, x4)"), ('square', f"H({U}, x1, x2)"),
         ('square', f"H(x1, x2), H(x1, x2, factors=[cos({U}, 1)])"),
         ('square', f"T(pw(x1, 2)), T(pw(x2, 2)), H(x1, x2, factors=[cos({U}, 1)])"),
         ('square', f"T(pw(x1, 2)), T(pw(x2, 2)), H(x2, factors=[cos({U}, 1), x1])"),
         ('square', f"T(pw(x1, 2)), T(pw(x2, 2)), T(x1, x2, cos({U}, 1))")]
for seed in map(int, sys.argv[2:]):
    X, y, tests = run_held_out.srsd_data(eq, sample['constants'], seed, noise=noise)
    ystd = np.std(y)
    y = y / ystd
    targets, outer = transforms(y, ystd)
    for warp, text in FORMS:
        m = build(text, X, warp, targets, outer, ystd, hold=True)
        m.fit(X, *targets[warp], maxiter=300, restarts=6, rng=np.random.default_rng(0))
        print(f"noise {noise}, seed {seed}: {m.score:7.1f}  relative noise {np.exp(m.hyp[3]):.3f}  {m.key()}", flush=True)
