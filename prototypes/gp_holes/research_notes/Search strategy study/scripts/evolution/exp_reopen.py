"""The reverse move on two misses of the search: a factor or a term of the
result made a hole again, and the rules as they are from there."""
import sys
import numpy as np
import gpholes as G
from exp_common import build, data, fit, greedy, transforms

CASES = {
    'bonus.14': ('srsd2', None, [
        ('result of the search', "T(x1, cos(x2, 1), pw(x3, -2), pw(x4, 3), log(x5)), T(x1, cos(x2, 1), add(x3, x4, -0.0894))"),
        ('log(x5) -> H(x5)', "H(x5, factors=[x1, cos(x2, 1), pw(x3, -2), pw(x4, 3)]), T(x1, cos(x2, 1), add(x3, x4, -0.0894))"),
        ('(x3 - c*x4) -> H(x3, x4)', "T(x1, cos(x2, 1), pw(x3, -2), pw(x4, 3), log(x5)), H(x3, x4, factors=[x1, cos(x2, 1)])"),
        ('first term -> x1*cos(x2)*H(x3, x4, x5)', "H(x3, x4, x5, factors=[x1, cos(x2, 1)]), T(x1, cos(x2, 1), add(x3, x4, -0.0894))"),
    ]),
    'i.16.6': ('srsd3', None, [
        ('x1 + x2', "T(add(x1, x2))"),
        ('(x1 + x2)*H(x1, x2)', "H(x1, x2, factors=[add(x1, x2)])"),
        ('(x1 + x2) + H(x1, x2)', "T(add(x1, x2)), H(x1, x2)"),
    ]),
    'i.15.3x': ('srsd3', None, [
        ('result of the search', "T(mul(x2, x3), aff(x2, -1/C**2, -0.5, 2)), T(x1)"),
        ('x1 -> x1*H(x2)', "T(mul(x2, x3), aff(x2, -1/C**2, -0.5, 2)), H(x2, factors=[x1])"),
        ('x1 -> x1*H(x3)', "T(mul(x2, x3), aff(x2, -1/C**2, -0.5, 2)), H(x3, factors=[x1])"),
        ('x1 -> x1*H(x1, x2, x3)', "T(mul(x2, x3), aff(x2, -1/C**2, -0.5, 2)), H(x1, x2, x3, factors=[x1])"),
    ]),
}
name, seed = sys.argv[1], int(sys.argv[2])
which, warp, forms = CASES[name]
X, y, ystd, tests, inputs = data(which, name, seed)
targets, outer = transforms(y, ystd)
T = targets[warp]
total = 0
for label, text in forms[:int(sys.argv[3]) if len(sys.argv) > 3 else None]:
    m = fit(build(text, X, warp, targets, outer, ystd, hold=False), X, targets)
    m = G.snap(m, X, *T)
    print(f"{label:40s} {m.score:8.1f}  {m.key()}", flush=True)
    if m.n_holes():
        end, n = greedy(m, X, T, outer, ystd)
        total += n + 4
        print(f"   -> {end.score:8.1f} in {n} fits: {end.condition(X, *T).text(ystd)}", flush=True)
print('fits of the reverse moves and what follows:', total)
