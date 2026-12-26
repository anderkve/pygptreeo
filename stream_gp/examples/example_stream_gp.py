"""StreamGP on a stream of points whose region moves through the input space.

The target is a 4D Rosenbrock function. The points come from a cluster that
moves along the diagonal of the unit cube, as the points of a scan do. Each
point is predicted before it is learned. Prints the error of these predictions
and the share of them within one and two sigma, over the last quarter of the
stream, and the time per point.

    OMP_NUM_THREADS=1 python examples/example_stream_gp.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from streamgp import StreamGP


def rosenbrock(X):
    """The Rosenbrock function of the rows of ``X``, with the unit cube scaled to [-5, 10]."""
    x = -5 + 15 * X
    return np.sum(100 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1 - x[:, :-1]) ** 2, axis=1)


d, N = 4, 4000
rng = np.random.RandomState(1)
centre = np.linspace(0.3, 0.7, N)[:, None]
X = np.clip(centre + 0.1 * rng.randn(N, d), 0, 1)
y = rosenbrock(X)
sigma = 1e-3 * np.abs(y) + 1e-6          # standard deviation of the noise of each point

gp = StreamGP(random_state=1)
error, std, t0 = np.empty(N), np.empty(N), time.perf_counter()
for i in range(N):
    mean, sd = gp.predict(X[i])
    error[i], std[i] = mean[0, 0] - y[i], sd[0, 0]
    gp.update(X[i], y[i], sigma[i])
ms = 1e3 * (time.perf_counter() - t0) / N

late = slice(3 * N // 4, None)
print(f"NRMSE {np.sqrt(np.mean(error[late] ** 2)) / np.ptp(y):.1e}   "
      f"within 1 sigma {np.mean(np.abs(error[late]) <= std[late]):.2f}, "
      f"2 sigma {np.mean(np.abs(error[late]) <= 2 * std[late]):.2f}   {ms:.2f} ms per point")
