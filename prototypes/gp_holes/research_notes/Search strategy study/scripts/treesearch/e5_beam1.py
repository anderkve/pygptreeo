"""E5: the search as it is with beam=1 (no change to the code), against the stored runs with beam=4."""
import sys, json, os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gp'))
from gpholes import search
from run_baseline import problems
stored = json.load(open('/home/user/pygptreeo/prototypes/gp_holes/results/baseline_default.json'))
if __name__ == '__main__':
    for which, name, seed in [a.split('/') for a in sys.argv[1:]]:
        for nm, text, sd, X, y, ystd, tests, inputs in problems(which):
            if nm == name and sd == int(seed):
                break
        model, trace, info = search(X, y, y_scale=ystd, seed=int(seed), verbose=False, workers=2, beam=1)
        r = stored[f"{which}/{name}/{seed}"]
        print(f"{which}/{name}/{seed}: beam 1: {model.score:.1f} in {info['n_fits']} fits, {model.key()}", flush=True)
        print(f"      stored, beam 4: {r['score']:.1f} in {r['fits']} fits, {r['key']}", flush=True)
