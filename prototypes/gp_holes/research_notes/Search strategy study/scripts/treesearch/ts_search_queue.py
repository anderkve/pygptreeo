"""Phase 3: searches with the changed gpholes.py of a folder, beside the stored results.
    python run3.py FOLDER OUT.jsonl [--beam N] set/target/seed ..."""
import sys, os, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
folder, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, folder)
import run_baseline
args = sys.argv[3:]
cfg = {}
if args[0] == '--beam':
    cfg['beam'], args = int(args[1]), args[2:]
R = '/home/user/pygptreeo/prototypes/gp_holes/results/'
stored = {**json.load(open(R + 'baseline_default.json')), **json.load(open(R + 'baseline_srsd4_default.json'))}
if __name__ == '__main__':
    for key in args:
        which, name, seed = key.split('/')
        for nm, text, sd, X, y, ystd, tests, inputs in run_baseline.problems(which):
            if nm == name and sd == int(seed):
                break
        t0 = time.time()
        r = run_baseline.run(which, X, y, ystd, tests, int(seed), 2, **cfg)
        s = stored[key]
        r.update(key=key, wall=time.time() - t0, stored_score=s['score'], stored_fits=s['fits'],
                 stored_right=s['right'], truth=(s.get('truth') or {}).get('score'), stored_key=s['key'],
                 stored_result=s['result'])
        open(out, 'a').write(json.dumps(r) + '\n')
        print(f"{key}: {r.get('score', float('nan')):.1f} (stored {s['score']:.1f}, formula {r['truth']}) right {r.get('right')} "
              f"(stored {s['right']}) fits {r.get('fits')} (stored {s['fits']}) holes {r.get('holes')}  {r.get('wall'):.0f} s\n"
              f"     {r.get('result', r.get('crashed'))}\n     path {r.get('path')}", flush=True)
