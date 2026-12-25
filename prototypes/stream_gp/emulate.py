"""Emulator use: a point is evaluated, and given to the learner, only if the predicted sigma is above a tolerance.

    python emulate.py SUITE METHOD[,METHOD...] [--tolerance 0.01] [--jobs 4]

The tolerance is a fraction of the range of the target along the stream. Prints, as means over the runs, the
share of the points that were not evaluated, and of these the shares with an error above 2 and 5 tolerances.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import bench          # first: it limits numpy to one thread per process

import numpy as np


def emulate(run, method, tolerance, audit=0.0):
    X, y, y_obs, sigma, _, _ = bench.make_data(*run)
    limit = tolerance * np.ptp(y)
    np.random.seed(run[4])
    learner = bench.make(method, X.shape[1], run[4])
    rng = np.random.RandomState(run[4])
    emulated, error = np.zeros(len(y), bool), np.zeros(len(y))
    for i in range(len(y)):
        mean, sd = learner.predict(X[i])
        error[i] = abs(mean - y[i]) / limit
        emulated[i] = i >= 50 and sd <= limit and rng.rand() >= audit
        if not emulated[i]:
            learner.update(X[i], y_obs[i], sigma[i])
    late = slice(len(y) // 4, None)
    e = error[late][emulated[late]]
    return emulated[late].mean(), (e > 2).sum(), (e > 5).sum(), len(e), np.sqrt(np.mean(e ** 2)) if len(e) else 0.0


def one(a):
    """The result of one run, which is stored beside the runs of bench.py."""
    import os
    import warnings
    warnings.simplefilter('ignore')
    run, method, tolerance, audit = a
    path = bench.path_of(run, f'{method}_emulate_{tolerance:g}_{audit:g}').replace('.npz', '.npy')
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, emulate(*a))
    return np.load(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('suites'); ap.add_argument('methods')
    ap.add_argument('--tolerance', type=float, default=0.01); ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--audit', type=float, default=0.0, help='share of the points below the tolerance that are evaluated all the same')
    a = ap.parse_args()
    runs = [r for s in a.suites.split(',') for r in bench.suite(s)]
    methods = a.methods.split(',')
    with ProcessPoolExecutor(a.jobs) as pool:
        results = list(pool.map(one, [(r, m, a.tolerance, a.audit) for m in methods for r in runs]))
    print(f'{len(runs)} runs, tolerance {a.tolerance:g} of the range, after the first quarter of each stream')
    print('| | not evaluated | of these beyond 2 tolerances | beyond 5 | worst run, beyond 2 | rms error / tolerance |')
    print('|---|---:|---:|---:|---:|---:|')
    for k, m in enumerate(methods):
        R = np.array(results[k * len(runs):(k + 1) * len(runs)])
        worst = np.max(R[:, 1] / np.maximum(R[:, 3], 1))
        print(f'| {m} | {R[:, 0].mean():.1%} | {R[:, 1].sum() / R[:, 3].sum():.2%} | {R[:, 2].sum() / R[:, 3].sum():.2%} '
              f'| {worst:.1%} | {np.sqrt(np.sum(R[:, 4] ** 2 * R[:, 3]) / R[:, 3].sum()):.2f} |')


if __name__ == '__main__':
    main()
