"""Emulator use: a point is evaluated, and given to the learner, only if the predicted sigma is above a tolerance.

    python emulate.py SUITE METHOD[,METHOD...] [--tolerance 0.01] [--relative] [--audit 0.02] [--jobs 4]

The tolerance is a fraction of the range of the target along the stream, or with ``--relative`` of the value
at each point. Prints, as means over the runs, the share of the points that were not evaluated, and of these
the shares with an error above 2 and 5 tolerances.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import bench          # first: it limits numpy to one thread per process

import numpy as np


def emulate(run, method, tolerance, audit=0.0, relative=False):
    """Runs the emulator test on one stream.

    A point is evaluated, and learned, only if the predicted sigma is above the tolerance: a share
    of the range of the target, or with ``relative`` a share of the predicted value. A random
    share ``audit`` of the other points is evaluated as well. Returns, per point, whether it was
    skipped, and the error of its prediction in tolerances (with ``relative``, the tolerance of
    the true value).
    """
    X, y, y_obs, sigma, _, _ = bench.make_data(*run)
    scale = np.ptp(y)
    np.random.seed(run[4])
    learner = bench.make(method, X.shape[1], run[4], run[0])
    rng = np.random.RandomState(run[4])
    emulated, error = np.zeros(len(y), bool), np.zeros(len(y))
    for i in range(len(y)):
        mean, sd = learner.predict(X[i])
        limit = tolerance * (abs(mean) if relative else scale)
        error[i] = abs(mean - y[i]) / (tolerance * abs(y[i]) if relative else limit)
        emulated[i] = i >= 50 and sd <= limit and rng.rand() >= audit
        if not emulated[i]:
            learner.update(X[i], y_obs[i], sigma[i])
    return emulated, error


def path_of(run, method, tolerance, audit, relative=False):
    return bench.path_of(run, f"{method}_emulate_{'rel_' if relative else ''}{tolerance:g}_{audit:g}")


def one(a):
    """One run, stored beside the runs of bench.py. Returns, for the points after the first quarter:
    the share that was skipped, how many of these were wrong by more than 2 and by more than 5
    tolerances, their number, and their RMS error."""
    import os
    import warnings
    warnings.simplefilter('ignore')
    path = path_of(*a)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        emulated, error = emulate(*a)
        np.savez_compressed(path, emulated=emulated, error=error.astype(np.float32))
    f = np.load(path)
    late = slice(len(f['error']) // 4, None)
    e = f['error'][late][f['emulated'][late]]
    return f['emulated'][late].mean(), (e > 2).sum(), (e > 5).sum(), len(e), np.sqrt(np.mean(e ** 2)) if len(e) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('suites'); ap.add_argument('methods')
    ap.add_argument('--tolerance', type=float, default=0.01); ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--audit', type=float, default=0.0, help='share of the points below the tolerance that are evaluated all the same')
    ap.add_argument('--relative', action='store_true', help='the tolerance is a fraction of the value at each point')
    a = ap.parse_args()
    runs = [r for s in a.suites.split(',') for r in bench.suite(s)]
    methods = a.methods.split(',')
    with ProcessPoolExecutor(a.jobs) as pool:
        results = list(pool.map(one, [(r, m, a.tolerance, a.audit, a.relative) for m in methods for r in runs]))
    print(f"{len(runs)} runs, tolerance {a.tolerance:g} of the {'value' if a.relative else 'range'}, after the first quarter of each stream")
    print('| | not evaluated | of these beyond 2 tolerances | beyond 5 | worst run, beyond 2 | rms error / tolerance |')
    print('|---|---:|---:|---:|---:|---:|')
    for k, m in enumerate(methods):
        R = np.array(results[k * len(runs):(k + 1) * len(runs)])
        worst = np.max(R[:, 1] / np.maximum(R[:, 3], 1))
        print(f'| {m} | {R[:, 0].mean():.1%} | {R[:, 1].sum() / R[:, 3].sum():.2%} | {R[:, 2].sum() / R[:, 3].sum():.2%} '
              f'| {worst:.1%} | {np.sqrt(np.sum(R[:, 4] ** 2 * R[:, 3]) / R[:, 3].sum()):.2f} |')


if __name__ == '__main__':
    main()
