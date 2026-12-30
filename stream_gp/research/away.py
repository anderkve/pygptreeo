"""Sigma away from the points of the stream (section 12 of docs/benchmarks.md).

    python away.py [NAMES] [--tests edge,gap,scanner] [--details] [--jobs 4]

NAMES are 'stream' for ``StreamGP()`` and variants of variants.py. A learner gets a stream and then
predicts uniform test points, which are grouped by how far they are from the stream's points:

    edge     a uniform stream with a first input below 0.6; test points by their distance beyond 0.6
    gap      a uniform stream without points whose first input is between 0.4 and 0.6; test points
             by their depth in the gap
    scanner  a random walk, a sweeping stream, a differential evolution and a nested sampling of
             bench.py; test points by their distance from the nearest point of the stream, in units
             of the median such distance between the stream's own points

The targets of 'edge' and 'gap' are those of the suites 'dev' and 'test' (4000 points) and their
test functions with two inputs (2000 points). A run is stored like a run of bench.py. Printed per
test and learner: the share of the errors within two sigma at the late points of the stream,
their CRPS relative to the first learner, the share within two sigma at the test points near the
stream, and at those away from it as the mean over the groups of all runs; the share of these
groups with at least 90% within two sigma; and the factor on sigma with which two sigma would
cover 95% of a group's errors, as the median and the 90% quantile of the groups. ``--details``
adds the share within two sigma of every group.
"""
import bench          # first: it limits numpy to one thread per process

import argparse
import os
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

import report
import variants
from streamgp import StreamGP

TARGETS = bench.DEV + bench.HELD_OUT
TWO_INPUTS = [t.split(':')[0] + ':2' for t in TARGETS if ':' in t and not t.startswith('active_peaks')]
EDGE = 0.6
GAP = (0.4, 0.6)
DISTANCES = {'edge': (0.0, 0.025, 0.05, 0.1, 0.2, 0.4), 'gap': (0.0, 0.0125, 0.025, 0.05, 0.1),
             'scanner': (1.5, 3.0, 6.0, 12.0, np.inf)}
NEAR = 'near'           # the group of the test points inside the region of the stream


def runs_of(test):
    """The runs of a test: (target, stream, N, noise, seed), as in bench.py."""
    if test == 'scanner':
        return [(t, s, 5000, 0.0, 1 if t in bench.DEV else 11) for t in TARGETS for s in ('walker', 'sweeping', 'de', 'nested')]
    return [(t, test, 2000, 0.0, 1) for t in TWO_INPUTS] + [(t, test, 4000, 0.0, 1) for t in TARGETS]


def function_of(target):
    """The target as a function of points in rows, and its number of inputs."""
    import streaming_performance as sp
    name, _, d = target.partition(':')
    if name in sp.PHYSICS_TARGETS:
        return sp.PHYSICS_TARGETS[name], sp.PHYSICS_TARGETS[name].d
    return (lambda X: sp.ANALYTIC_TARGETS[name](X.T)), int(d)


def make_data(run):
    """The stream, its targets and their noise, the test points with their targets, and for each
    test point its distance from the stream (zero and below: inside its region)."""
    target, test, N, _, seed = run
    if test not in ('edge', 'gap'):
        X, y, y_obs, sigma, T, y_test = bench.make_data(*run, n_test=4000)
        tree = cKDTree(X)
        own = np.median(tree.query(X[np.random.RandomState(0).permutation(N)[:2000]], k=2)[0][:, 1])
        return X, y_obs, sigma, T, y_test, tree.query(T)[0] / own - DISTANCES['scanner'][0]
    f, d = function_of(target)
    rng = np.random.RandomState(seed)
    T = np.random.RandomState(seed + 1000).rand(4000, d)
    if test == 'edge':
        X = rng.rand(N, d)
        X[:, 0] *= EDGE
        distance = T[:, 0] - EDGE
    else:
        X = rng.rand(int(N / (1 - GAP[1] + GAP[0])) + 50, d)
        X = X[(X[:, 0] < GAP[0]) | (X[:, 0] > GAP[1])][:N]
        T[:2000, 0] = GAP[0] + (GAP[1] - GAP[0]) * T[:2000, 0]          # half of the test points in the gap
        distance = np.minimum(T[:, 0] - GAP[0], GAP[1] - T[:, 0])
    y = np.asarray(f(X), float)
    return X, y, np.maximum(1e-3 * np.abs(y), 1e-6), T, np.asarray(f(T), float), distance


def one(task):
    """One run, stored like a run of bench.py. The process makes this run only."""
    run, name = task
    arguments = {}
    if name != 'stream':
        _, arguments, change = variants.VARIANTS[name]
        if change is not None:
            change()
    X, y, sigma, T, y_test, distance = make_data(run)
    np.random.seed(run[4])
    learner = StreamGP(random_state=run[4], **arguments)
    mu, sd = np.empty(len(y)), np.empty(len(y))
    for i in range(len(y)):
        mu[i], sd[i] = (a[0, 0] for a in learner.predict(X[i]))
        learner.update(X[i], y[i], sigma[i])
    test_mu, test_sd = (a[:, 0] for a in learner.predict(T))
    os.makedirs(bench.RUNS, exist_ok=True)
    np.savez_compressed(bench.path_of(run, variants.method(name)), mu=mu, sd=sd, y=y, test_mu=test_mu, test_sd=test_sd,
                        y_test=y_test, distance=distance)


def groups_of(run, name):
    """Per group of test points with at least 20 points: its label, the share of the errors within
    two sigma, and the factor on sigma with which two sigma would cover 95% of them. Before these,
    the same for the late points of the stream. Also returns the CRPS of the late points."""
    f = np.load(bench.path_of(run, variants.method(name)))
    test = run[1] if run[1] in DISTANCES else 'scanner'
    edges = (-np.inf, *DISTANCES[test])
    late = slice(3 * len(f['y']) // 4, None)
    out = [('stream', np.abs(f['mu'] - f['y'])[late] / f['sd'][late])]
    crps = report.crps((f['mu'] - f['y'])[late], f['sd'][late])
    z = np.abs(f['test_mu'] - f['y_test']) / f['test_sd']
    for a, b in zip(edges[:-1], edges[1:]):
        here = (f['distance'] > a) & (f['distance'] <= b)
        label = NEAR if a == -np.inf else f'{a:g} to {b:g}' if np.isfinite(b) else f'above {a:g}'
        if here.sum() >= 20:
            out.append((label, z[here]))
    return [(label, np.mean(z <= 2), np.quantile(z, 0.95) / 2) for label, z in out], crps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='?', default='stream')
    ap.add_argument('--tests', default='edge,gap,scanner')
    ap.add_argument('--details', action='store_true')
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    names, tests = a.names.split(','), a.tests.split(',')
    todo = [(r, name) for t in tests for r in runs_of(t) for name in names
            if not os.path.exists(bench.path_of(r, variants.method(name)))]
    with Pool(a.jobs, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(one, todo, chunksize=1):
            pass
    print(f'{len(todo)} runs made\n')
    label = lambda name: '`StreamGP()`' if name == 'stream' else variants.VARIANTS[name][0]
    print('| test | | runs | late points of the stream | their CRPS | test points near it | away from it | groups with at least 90% '
          '| factor that sigma lacks: median | 90% of the groups |')
    print('|---|---|' + '---:|' * 8)
    for test in tests:
        first = np.array([groups_of(r, names[0])[1] for r in runs_of(test)])
        for name in names:
            G, crps = zip(*[groups_of(r, name) for r in runs_of(test)])
            share = lambda which: np.mean([g[1] for groups in G for g in groups if which(g[0])])
            away = np.array([g[1:] for groups in G for g in groups if g[0] not in ('stream', NEAR)])
            print(f"| {test} | {label(name)} | {len(G)} | {share(lambda g: g == 'stream'):.3f} | {variants.geometric_mean(np.array(crps) / first):.3f} "
                  f"| {share(lambda g: g == NEAR):.3f} | {away[:, 0].mean():.2f} | {np.mean(away[:, 0] >= 0.9):.0%} | {np.median(away[:, 1]):.2f} "
                  f"| {np.quantile(away[:, 1], 0.9):.1f} |")
    if a.details:
        for test in tests:
            print(f'\n{test}: share of the errors within two sigma, ' + ' / '.join(label(name) for name in names))
            for r in runs_of(test):
                G = [dict((g[0], g[1]) for g in groups_of(r, name)[0]) for name in names]
                print(f'{r[0]:24s} {r[1]:9s}' + ''.join(f"  {g}: " + ' / '.join(f'{x[g]:.2f}' for x in G) for g in G[0]))


if __name__ == '__main__':
    main()
