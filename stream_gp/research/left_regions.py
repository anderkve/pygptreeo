"""Regions that the stream has left (section 9 of docs/benchmarks.md).

    python left_regions.py [--points 19175] [--seeds 8] [--jobs 4]

The stream of the README's animation: a cluster of points that moves through a 2D input space. After
825 points, ``--points`` more arrive in the small region where the cluster ends, and then 3000 points
spread like the first 825. Prints, as means over the seeds, how the predictions away from the small
region change, and how many predictions are accepted wrongly when the stream comes back.
"""
import argparse
import copy
import os
from concurrent.futures import ProcessPoolExecutor

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

from streamgp import StreamGP

START, END = np.array([0.2, 0.2]), np.array([0.8, 0.7])     # where the cluster starts and ends
FIRST = 825             # points while the cluster moves
RETURN = 3000           # points on the return of the stream
TOLERANCE = 0.01        # of the emulator, relative to the value
CHECKED = 0.02          # share of the accepted points that are evaluated all the same


def target(X):
    a, b = -5 + 10 * X[..., 0], -5 + 10 * X[..., 1]
    return 10 * (np.log((a ** 2 + b - 11) ** 2 + (a + b ** 2 - 7) ** 2 + 1) + 1)


def moving_cluster(n, rng):
    """``n`` points of a cluster that moves from START to END along a bow and shrinks."""
    across = np.array([-(END - START)[1], (END - START)[0]]) / np.linalg.norm(END - START)
    X = np.empty((n, 2))
    for i in range(n):
        t = (i + 0.5) / 1500
        p = min(t / 0.55, 1.0)
        centre = START + (END - START) * p * p * (3 - 2 * p) + 0.12 * np.sin(np.pi * p) * across
        width = 0.04 + 0.16 * (1 - t) ** 1.5
        while True:
            X[i] = centre + width * rng.randn(2)
            if (X[i] >= 0).all() and (X[i] <= 1).all():
                break
    return X


def small_region(n, rng):
    X = END + 0.04 * rng.randn(3 * n + 10, 2)
    return X[((X >= 0) & (X <= 1)).all(1)][:n]


def feed(learner, X, rng, emulate, store_only=False):
    """Passes the points to the learner. With ``emulate`` a point is learned only if sigma is above
    the tolerance, or as a check; with ``store_only`` a check that passes is stored without training.
    Returns, per point, whether it was accepted without evaluation, and its relative error."""
    accepted, error = np.zeros(len(X), bool), np.zeros(len(X))
    for i, x in enumerate(X):
        y = target(x)
        mean, sigma = (a[0, 0] for a in learner.predict(x))
        error[i] = abs(mean - y) / y
        asked = not emulate or sigma > TOLERANCE * abs(mean)
        accepted[i] = not asked and rng.rand() >= CHECKED
        if not accepted[i]:
            learner.update(x, y, 1e-4 * y, train=asked or not store_only or error[i] > TOLERANCE)
    return accepted, error


def one(args):
    seed, n = args
    rng = np.random.RandomState(seed)
    first, later = moving_cluster(FIRST, rng), small_region(n, rng)
    back = np.vstack([moving_cluster(FIRST, rng) for _ in range(4)])[rng.permutation(4 * FIRST)[:RETURN]]
    grid = np.stack(np.meshgrid(*[np.linspace(0, 1, 70)] * 2), -1).reshape(-1, 2)
    away = np.linalg.norm(grid - END, axis=1) > 0.3
    relative = lambda learner: np.abs(learner.predict(grid)[0][:, 0] - target(grid)) / target(grid)

    start = StreamGP(random_state=seed)
    feed(start, first, rng, emulate=False)
    before = relative(start)
    accurate = away & (before < 0.01)
    out = {}
    cases = (('every point learned', False, False), ('emulator', True, False),
             ('emulator, checks that pass only stored', True, True))
    for name, emulate, store_only in cases:
        learner, case_rng = copy.deepcopy(start), np.random.RandomState(seed + 1)
        feed(learner, later, case_rng, emulate, store_only)
        after = relative(learner)
        accepted, error = feed(learner, back, case_rng, True, store_only)
        out[name] = [np.sqrt(np.mean(before[accurate] ** 2)), np.sqrt(np.mean(after[accurate] ** 2)),
                     np.mean(after[accurate] < 0.01), np.mean(before[away] < 0.01), np.mean(after[away] < 0.01),
                     np.mean(~accepted), np.sum(error[accepted] > TOLERANCE), np.sum(error[accepted] > 3 * TOLERANCE),
                     np.sum(accepted)]
    accepted, error = feed(start, back, np.random.RandomState(seed + 1), True)
    out['no points in the small region'] = [np.nan] * 5 + [
        np.mean(~accepted), np.sum(error[accepted] > TOLERANCE), np.sum(error[accepted] > 3 * TOLERANCE),
        np.sum(accepted)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', type=int, default=19175); ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool:
        results = list(pool.map(one, [(seed, a.points) for seed in range(4, 4 + a.seeds)]))
    print(f'{a.seeds} seeds, {a.points} points in the small region\n')
    print('| | rms error at the places that were accurate: before | after | still below 1% '
          '| all places away from the small region below 1%: before | after |')
    print('|---|---:|---:|---:|---:|---:|')
    for name in list(results[0])[:3]:
        r = np.mean([x[name][:5] for x in results], 0)
        print(f'| {name} | {r[0]:.2%} | {r[1]:.2%} | {r[2]:.1%} | {r[3]:.1%} | {r[4]:.1%} |')
    print('\nOn the return of the stream, in emulator use:\n')
    print('| before the return | points asked for | accepted, wrong by more than the tolerance | by more than 3 tolerances |')
    print('|---|---:|---:|---:|')
    for name in results[0]:
        r = np.array([x[name][5:] for x in results])
        print(f'| {name} | {r[:, 0].mean():.1%} | {r[:, 1].sum() / r[:, 3].sum():.2%} | {r[:, 2].sum() / r[:, 3].sum():.2%} |')


if __name__ == '__main__':
    main()
