"""The table of the runs of p3_runs.py."""
import json, sys
runs = json.load(open(sys.argv[1]))
print(f"{'run':22s} {'stored':>7s} {'new':>7s} {'formula':>7s}  right       fits (second starts)   cpu s")
tot = [0, 0, 0, 0.0, 0.0]
for key, r in runs.items():
    s, t = r['stored'], r['truth']
    second = r['rules'].get('second start', [0])[0]
    print(f"{key:22s} {s['score']:7.1f} {r['score']:7.1f} {t['score']:7.1f}  {str(s['right']):5s}>{str(r['right']):5s} "
          f"{s['fits']:5d} > {r['fits']:5d} ({second:4d})   {s['cpu']:4.0f} > {r['cpu']:4.0f}")
    if not key.startswith('srsd4/i.29.16'):
        tot = [tot[0] + s['fits'], tot[1] + r['fits'], tot[2] + second, tot[3] + s['cpu'], tot[4] + r['cpu']]
print(f"easy runs: fits {tot[0]} > {tot[1]} ({tot[2]} second starts, {100 * (tot[1] / max(tot[0], 1) - 1):.0f}% more), cpu {tot[3]:.0f} > {tot[4]:.0f}")
for key, r in runs.items():
    if abs(r['score'] - r['stored']['score']) > 0.05:
        print(f"{key}: {r['stored']['result']}\n    -> {r['result']}  path {r['path']}")
