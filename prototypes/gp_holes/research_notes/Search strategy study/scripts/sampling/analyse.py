import json, sys, numpy as np, collections
log = [json.loads(l) for l in open(sys.argv[1])]
for st in log:
    print(f"\n=== step {st['step']}: {len(st['quick'])} quick fits, {len(st['full'])} full fits")
    parents = {t[0]: t for t in st['todo']}
    for pk, (key, warp, score, score0) in parents.items():
        q = [c for c in st['quick'] if c[1] == pk]
        if not q:
            continue
        s = np.array([c[4] for c in q])
        s = s[np.isfinite(s)]
        best = s.max()
        up = (s > score0).sum()
        def ess(T):
            w = np.exp((s - best) / T); w /= w.sum(); return 1 / (w ** 2).sum()
        nstruct = len({c[3] for c in q})
        print(f" parent [{warp}] {key[:70]}  score {score:.1f} score0 {score0:.1f}")
        print(f"   {len(q)} cands ({nstruct} structures); above parent score0: {up} ({100*up/len(q):.1f}%); "
              f"best quick {best:.1f}; within 3: {(s>best-3).sum()}, 10: {(s>best-10).sum()}, 30: {(s>best-30).sum()}; "
              f"ESS T=1 {ess(1):.1f}, T=3 {ess(3):.1f}, T=10 {ess(10):.1f}")
        f = [c for c in st['full'] if c[1] == pk]
        if f:
            d = np.array([c[6] - c[4] for c in f])
            fs = np.array([c[6] for c in f]); qs = np.array([c[4] for c in f])
            print(f"   {len(f)} full fits: full-quick median {np.median(d):.1f}, min {d.min():.1f}, max {d.max():.1f}, sd {d.std():.1f}; "
                  f"best full {fs.max():.1f} had quick rank {1 + (qs > qs[fs.argmax()]).sum()} of {len(f)} (overall quick rank {1 + (s > qs[fs.argmax()]).sum()})")
