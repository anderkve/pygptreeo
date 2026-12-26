"""StreamGP and the default tree on the points of a parameter scan.

The stream is every point that a differential evolution scan evaluates while it
minimises a 4D Rosenbrock function. Both learners predict each point before
they learn it. Prints the error of these predictions and the share of them
within one and two sigma, over the last quarter of the stream, and the time per
point.

    OMP_NUM_THREADS=1 python examples/example_stream_gp.py
"""
import time

import numpy as np

from pygptreeo import GPTree, StreamGP
from target_functions import Rosenbrock, make_stream

from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
simplefilter("ignore", category=ConvergenceWarning)

d, N = 4, 4000
X = make_stream('de', Rosenbrock, d, N, np.random.RandomState(1))
y = Rosenbrock(X.T)
sigma = 1e-3 * np.abs(y) + 1e-6          # observation-noise std of each point

tree, stream_gp = GPTree(Nbar=100), StreamGP(random_state=1)
learners = {'GP tree': (tree, tree.update_tree), 'StreamGP': (stream_gp, stream_gp.update)}

for name, (learner, update) in learners.items():
    err, std, t0 = np.empty(N), np.empty(N), time.perf_counter()
    for i in range(N):
        mu, sd = learner.predict(X[i:i + 1])
        err[i], std[i] = mu[0, 0] - y[i], sd[0, 0]
        update(X[i:i + 1], y[i:i + 1, None], sigma[i:i + 1, None])
    ms = 1e3 * (time.perf_counter() - t0) / N
    late = slice(3 * N // 4, None)
    print(f"{name:9s} NRMSE {np.sqrt(np.mean(err[late] ** 2)) / np.ptp(y):.1e}   within 1 sigma {np.mean(np.abs(err[late]) <= std[late]):.2f}, "
          f"2 sigma {np.mean(np.abs(err[late]) <= 2 * std[late]):.2f}   {ms:.2f} ms per point")
