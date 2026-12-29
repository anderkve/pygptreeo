"""Steps of the predictions along straight paths (docs/benchmarks.md, section 11).

    python steps.py [--fading 8] [--cells 64] [--paths 40] [--jobs 4]

A learner is trained on a stream of ``bench.py``. Each path leads from a
stored point to its 200th nearest stored point, in 1000 steps. Where the set
of neighbours changes between two of them, the place of the change is
narrowed down by halving, and the predictions on either side of it are
compared. ``--fading 0 --cells 16`` gives a learner whose neighbours do not
fade out and whose search looks through 16 cells only. Prints a table with
the means over the paths, and the median over the paths of the largest step
of a path.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import bench          # first: it limits numpy to one thread per process

import numpy as np

from streamgp import StreamGP, nearest_points, stream_gp

RUNS = [('himmelblau:2', 'uniform', 3000, 0.0, 1), ('eggholder:3', 'walker', 20000, 0.0, 1),
        ('resonance_xsec', 'uniform', 20000, 0.0, 1), ('relic_density', 'de', 20000, 0.0, 1),
        ('gaussian_peaks:6', 'uniform', 20000, 0.0, 1), ('gaussian_peaks:6', 'uniform', 20000, 0.2, 1),
        ('active_peaks:10', 'uniform', 20000, 0.0, 1), ('gaussian_peaks:10', 'uniform', 20000, 0.0, 1)]
COLUMNS = ('changes of the neighbours on a path', 'steps of the mean above 0.01 sigma', 'above 0.1 sigma',
           'largest step, sigma', 'steps of sigma above 1%', 'largest step of sigma',
           "the tree's measure: steps above 0.1 sigma", 'largest', 'late error', 'error at uniform test points, median')


def found(gp, x):
    return np.sort(gp._neighbours(x, None)[0])


def on_a_path(gp, rng):
    """The steps on a path from a stored point to its 200th nearest stored point.

    Returns the steps of the mean and of sigma where the neighbours change, both in units of
    sigma, and the measure of the tree's benchmarks (section 9.13) for the 1000 steps of the
    path: how far the change of the mean over a step departs from the mean of the changes over
    the steps on either side of it, in units of sigma.
    """
    Z = gp.nearest.X[:gp.n]
    start = rng.randint(gp.n)
    end = np.argpartition(((Z - Z[start]) ** 2).sum(1), 200)[200]
    path = gp.X[start] + np.linspace(0, 1, 1001)[:, None] * (gp.X[end] - gp.X[start])
    mean, sigma = (v[:, 0] for v in gp.predict(path))
    change = np.diff(mean)
    uneven = np.abs(change[1:-1] - 0.5 * (change[:-2] + change[2:])) / sigma[1:-2]
    sets = [found(gp, x) for x in path]
    steps = []
    for a, b, before, after in zip(path[:-1], path[1:], sets[:-1], sets[1:]):
        if np.array_equal(before, after):
            continue
        for _ in range(40):
            middle = 0.5 * (a + b)
            if np.array_equal(found(gp, middle), before):
                a = middle
            else:
                b = middle
        (mean_a, sigma_a), (mean_b, sigma_b) = ((v[0, 0] for v in gp.predict(x)) for x in (a, b))
        steps.append((abs(mean_b - mean_a) / sigma_a, abs(sigma_b - sigma_a) / sigma_a))
    return np.array(steps).reshape(-1, 2), uneven


def one(run, fading, cells, n_paths):
    """The number of inputs, and the numbers of a row of the table in the order of COLUMNS."""
    stream_gp.FADING, nearest_points.CELLS_MOST = fading, cells
    X, y, y_obs, sigma, T, y_test = bench.make_data(*run)
    gp = StreamGP(random_state=run[4])
    mean = np.empty(len(X))
    for i in range(len(X)):
        mean[i] = gp.predict(X[i])[0][0, 0]
        gp.update(X[i], y_obs[i], sigma[i])
    rng = np.random.RandomState(100)
    paths = [on_a_path(gp, rng) for _ in range(n_paths)]
    over_paths = lambda f: np.mean([f(*p) for p in paths])
    largest = lambda f: np.median([f(*p) for p in paths])
    late = slice(3 * len(X) // 4, None)
    return [X.shape[1], over_paths(lambda s, u: len(s)), over_paths(lambda s, u: np.sum(s[:, 0] > 0.01)), over_paths(lambda s, u: np.sum(s[:, 0] > 0.1)),
            largest(lambda s, u: s[:, 0].max(initial=0)), over_paths(lambda s, u: np.sum(s[:, 1] > 0.01)), largest(lambda s, u: s[:, 1].max(initial=0)),
            over_paths(lambda s, u: np.sum(u > 0.1)), largest(lambda s, u: u.max()),
            np.sqrt(np.mean((mean - y)[late] ** 2)) / np.ptp(y), np.median(np.abs(gp.predict(T)[0][:, 0] - y_test)) / np.ptp(y)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fading', type=int, default=stream_gp.FADING)
    ap.add_argument('--cells', type=int, default=nearest_points.CELLS_MOST)
    ap.add_argument('--paths', type=int, default=40)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    print('| target | inputs | stream | points | ' + ' | '.join(COLUMNS) + ' |\n|---|---:|---|---:' + '|---:' * len(COLUMNS) + '|')
    cells = lambda row: (f'{row[0]:.0f}', *(f'{v:.1f}' for v in row[1:3]), f'{row[3]:.2g}', f'{row[4]:.1f}', f'{row[5]:.2g}',
                         f'{row[6]:.1f}', f'{row[7]:.2g}', *(f'{v:.2e}' for v in row[8:]))
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(one, RUNS, *zip(*[(a.fading, a.cells, a.paths)] * len(RUNS))))
    for run, (inputs, *row) in zip(RUNS, rows):
        print(f"| `{run[0].partition(':')[0]}`{', noise 0.2' if run[3] else ''} | {inputs} | {run[1]} | {run[2]} | " + ' | '.join(cells(row)) + ' |')
    rows = np.array(rows)[:, 1:]
    print('| mean, and geometric mean of the errors | | | | ' + ' | '.join(cells([*rows[:, :8].mean(0), *np.exp(np.log(rows[:, 8:]).mean(0))])) + ' |')
