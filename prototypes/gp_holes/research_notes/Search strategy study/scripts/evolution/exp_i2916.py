"""i.29.16 under the square (the model is fitted to y^2): which models between
the first hole and the formula have a score that a search could follow, and
what the closed-form test of a term beside a hole says."""
import sys

import numpy as np

from exp_common import FITS, build, data, fit, gains, monomials, transforms

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
X, y, ystd, tests, inputs = data('srsd4', 'i.29.16', seed)
print('ranges', [(f"{X[:, j].min():.3g}", f"{X[:, j].max():.3g}") for j in range(X.shape[1])])
targets, outer = transforms(y, ystd)
U = "add(x3, x4, -1)"
FORMS = [
    ('root            ', "H(x1, x2, x3, x4)"),
    ('merge angles    ', f"H({U}, x1, x2)"),
    ('merge lengths   ', "H(add(x1, x2, -1), x3, x4)"),
    ('log inputs      ', "H(log(x1), log(x2), x3, x4)"),
    ('x1^2 + root     ', "T(pw(x1, 2)), H(x1, x2, x3, x4)"),
    ('x1^2+x2^2+root  ', "T(pw(x1, 2)), T(pw(x2, 2)), H(x1, x2, x3, x4)"),
    ('x1^2+x2^2+H(u,.)', f"T(pw(x1, 2)), T(pw(x2, 2)), H({U}, x1, x2)"),
    ('..+x1*H(x2,x3,x4)', "T(pw(x1, 2)), T(pw(x2, 2)), H(x2, x3, x4, factors=[x1])"),
    ('..+x1*x2*H(x3,x4)', "T(pw(x1, 2)), T(pw(x2, 2)), H(x3, x4, factors=[x1, x2])"),
    ('..+x1*H(u,x2)   ', f"T(pw(x1, 2)), T(pw(x2, 2)), H({U}, x2, factors=[x1])"),
    ('..+x1*x2*H(u)   ', f"T(pw(x1, 2)), T(pw(x2, 2)), H({U}, factors=[x1, x2])"),
    ('x1*x2*H(x3,x4)+root', "H(x3, x4, factors=[x1, x2]), H(x1, x2, x3, x4)"),
    ('H(x1,x2)+x1x2H(u)', f"H(x1, x2), H({U}, factors=[x1, x2])"),
    ('H(x1,x2)+x1x2cos', f"H(x1, x2), T(x1, x2, cos({U}, 1))"),
    ('formula         ', f"T(pw(x1, 2)), T(pw(x2, 2)), T(x1, x2, cos({U}, 1))"),
]
fitted = {}
for name, text in FORMS:
    m = fit(build(text, X, 'square', targets, outer, ystd), X, targets)
    fitted[name.strip()] = m
    print(f"{name:20s} {m.score:8.1f}  logml {m.logml + m.offset:8.1f}  rel noise {np.exp(m.hyp[3]):.3f}  "
          f"{m.seconds:.1f} s  {m.key()}", flush=True)

for base in ('root', 'x1^2 + root', 'x1^2+x2^2+root'):
    g = gains(fitted[base], X, targets, monomials(X))
    top = sorted(g.items(), key=lambda kv: -kv[1])[:8]
    print(f"terms beside [{base}]: " + ', '.join(f"{k} {v:.1f}" for k, v in top))
print('fits', FITS[0])
