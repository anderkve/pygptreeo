"""Diagnosis: print a logged search. show.py FILE [regex of keys to follow]"""
import pickle
import re
import sys

d = pickle.load(open(sys.argv[1], "rb"))
pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
log = d['log']
print(f"result {d['score']:.1f}  {d['result']}   fits {d['fits']}")
steps = sorted({r[1] for r in log if r[0] == 'step'})
for s in steps:
    todo = [r for r in log if r[0] == 'step' and r[1] == s][0][2]
    quick = [r for r in log if r[0] == 'quick' and r[1] == s]
    full = [r for r in log if r[0] == 'full' and r[1] == s]
    print(f"\nstep {s}: {len(quick)} quick, {len(full)} full; refined:")
    for k, sc in todo:
        print(f"      {sc:9.2f}  {k}")
    order = sorted(quick, key=lambda r: -r[5])
    rank = {id(r): i + 1 for i, r in enumerate(order)}
    print("   full fits, best first:")
    for r in sorted(full, key=lambda r: -r[6])[:int(sys.argv[3]) if len(sys.argv) > 3 else 8]:
        q = max((x for x in quick if x[4] == r[4]), key=lambda x: x[5], default=None)
        print(f"      {r[6]:9.2f}  (quick {q[5]:9.2f}, rank {rank[id(q)]:4d})  {r[2]:22s} {r[5]}" if q else f"      {r[6]:9.2f} {r[2]} {r[5]}")
    if pat:
        hits = {}
        for r in order:
            if pat.search(r[4]) and r[4] not in hits:
                hits[r[4]] = r
        for k, r in list(hits.items())[:12]:
            f = [x for x in full if x[4] == k]
            print(f"   MATCH quick {r[5]:9.2f} rank {rank[id(r)]:4d}/{len(order)} chosen={r[7]} noise={r[8]:.2g} rel={r[9]:.2g} "
                  f"full={f[0][6] if f else float('nan'):.2f}  {r[2]} <- {r[3]}\n         {k}")
seen, expanded = [r for r in log if r[0] == 'seen'][0][1:]
print(f"\n{len(seen)} models with a full fit, {len(expanded)} refined. Best:")
for m in sorted(seen.values(), key=lambda m: -m.score)[:10]:
    print(f"   {m.score:9.2f} {'R' if m.key() in expanded else ' '} {m.key()}")
