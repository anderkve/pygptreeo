"""An input whose spread grows (docs/benchmarks.md, section 7).

    python spread.py starts [--jobs 4]      streams whose first input starts oddly
    python spread.py growth [--jobs 4]      the growth of the spread between two looks, in the streams of bench.py
    python spread.py moving [--jobs 4]      the network's rule on random walks and sweeps
    python spread.py sweeps [--jobs 4]      the same on sweeps of twice the length

The learner looks at the spread of every input each time the number of points has grown by half.
The length scales of the kernels follow a growth beyond ``stream_gp.GROWTH``. The network keeps
its weights, and not its values, along an input that grew more than ``stream_network.GROWTH``.
"""
import bench          # first: it limits numpy to one thread per process

import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np

import variants
from streamgp import StreamGP, stream_gp, stream_network

RUNS = os.path.join(bench.RUNS, 'spread')
geometric_mean = variants.geometric_mean
rms = lambda e: np.sqrt(np.mean(e ** 2))


# -- starts: the first input starts oddly -----------------------------------------------------
START_TARGETS = ('relic_density', 'resonance_xsec', 'gaussian_peaks:4', 'oscillation_probability')
START_N, START_WINDOWS = 4000, ((300, 1000), (3000, 4000))
STARTS = {'value 0.5': 'has the value 0.5 over the first 100 points',
          'value 0.3': 'has the value 0.3 there',
          'range 10': 'varies over a tenth of its later range there',
          'range 30': 'over a thirtieth',
          'range 100': 'over a hundredth',
          'range 1000': 'over a thousandth',
          'tiny 100': 'varies by a millionth of its later spread there',
          'tiny 500': 'the same over the first 500 points',
          'units 1e6': 'has one value there, then a spread a million times that of the other inputs',
          'units 1e-6': 'has one value there, then a spread a millionth of that of the other inputs'}
# The two rules of the learner: the thresholds stream_gp.GROWTH and stream_network.GROWTH
RULES = {'without': (np.inf, np.inf), 'with': (stream_gp.GROWTH, stream_network.GROWTH),
         'network_only': (np.inf, stream_network.GROWTH), 'kernels_30': (30, stream_network.GROWTH)}
TABLES = ({'without': 'without the rules', 'with': 'with'},
          {'network_only': "the network's rule alone", 'kernels_30': 'a threshold of 30 for the kernels'})


def odd_start(kind, d, rng):
    """The points at which the target is evaluated, and the factor on the inputs as the learner gets them."""
    X, units = rng.rand(START_N, d), np.ones(d)
    what, _, value = kind.partition(' ')
    if what == 'value':
        X[:100, 0] = float(value)
    elif what == 'range':
        X[:100, 0] = 0.5 + (X[:100, 0] - 0.5) / float(value)
    elif what == 'tiny':
        X[:int(value), 0] = 0.5 + 1e-6 * rng.randn(int(value))
    elif what == 'units':
        X[:100, 0] = 0.5
        units[0] = float(value)
    return X, units


def start(task):
    """One run. Returns the errors over START_WINDOWS and on uniform test points, as shares of the range of
    the target, and the weights of the network's first layer for the first input relative to the other
    inputs, at 200 points and at the end."""
    target, kind, seed, rule = task
    path = os.path.join(RUNS, f"start_{target.replace(':', '')}_{kind.replace(' ', '')}_{seed}__{rule}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    warnings.simplefilter('ignore')
    import streaming_performance as sp
    stream_gp.GROWTH, stream_network.GROWTH = RULES[rule]       # this process makes one run only
    name, _, d = target.partition(':')
    physics = sp.PHYSICS_TARGETS.get(name)
    f, d = (physics, physics.d) if physics is not None else ((lambda X: sp.ANALYTIC_TARGETS[name](X.T)), int(d))
    X, units = odd_start(kind, d, np.random.RandomState(seed))
    y = np.asarray(f(X), float).ravel()
    learner, mean, weights = StreamGP(random_state=seed), np.empty(START_N), []
    for i in range(START_N):
        mean[i] = learner.predict(X[i] * units)[0][0, 0]
        learner.update(X[i] * units, y[i], max(1e-3 * abs(y[i]), 1e-6))
        if i + 1 in (200, START_N):
            W = learner.networks[0].W[0][:, :-1]
            weights.append(rms(W[:, 0]) / rms(W[:, 1:]))
    T = np.random.RandomState(seed + 1000).rand(1000, d)
    test = np.array([learner.predict(x * units)[0][0, 0] for x in T]) - np.asarray(f(T), float).ravel()
    scale = np.ptp(np.asarray(f(np.random.RandomState(0).rand(4000, d)), float))
    out = dict(errors=np.array([rms((mean - y)[a:b]) for a, b in START_WINDOWS] + [rms(test)]) / scale, weights=np.array(weights))
    os.makedirs(RUNS, exist_ok=True)
    np.savez(path, **out)
    return out


def starts(jobs):
    tasks = [(t, kind, seed, rule) for rule in RULES for kind in ('ordinary', *STARTS) for t in START_TARGETS for seed in (0, 1)]
    with Pool(jobs, maxtasksperchild=1) as pool:
        R = dict(zip(tasks, pool.map(start, tasks, chunksize=1)))

    def relative(kind, rule):
        """The errors relative to an ordinary start, as geometric means over the targets and seeds."""
        ratios = [R[t, kind, seed, rule]['errors'] / R[t, 'ordinary', seed, rule]['errors'] for t in START_TARGETS for seed in (0, 1)]
        return np.exp(np.log(ratios).mean(0))

    number = lambda v: f'{v:.2f}' if v < 9.95 else f'{v:.0f}'
    (a, b), (c, d) = START_WINDOWS
    for table in TABLES:
        print('| the first input | ' + ' | '.join(f'{text}: points {a}-{b} | {c}-{d} | uniform test points' for text in table.values()) + ' |')
        print('|---|' + '---:|' * 3 * len(table))
        for kind, text in STARTS.items():
            print(f'| {text} | ' + ' | '.join(number(v) for rule in table for v in relative(kind, rule)) + ' |')
        print()
    print("weights of the network's first layer for the first input, relative to those for the other inputs, "
          'at 200 and 4000 points (two targets, first seed):')
    for kind in ('ordinary', 'range 100'):
        for rule in ('without', 'with'):
            print(f"  {kind:10s} {rule:8s} " + '   '.join(' '.join(f'{w:.1f}' for w in R[t, kind, 0, rule]['weights']) for t in START_TARGETS[:2]))


# -- growth: how much the spread of an input grows between two looks ---------------------------
SUITES = ('dev,scan_dev,dev_many,test,fresh,scan_test,scan_fresh,test_noise,test_dim,test_many,test_long,'
          'physics_dev,physics_test,physics_corrected,long,long_many,long_nested')


def looks(X, first, since_last):
    """The numbers of points at which the spread is looked at, from ``first`` on, and the largest growth
    of the spread of an input at each: since the last look, or over the largest spread so far."""
    n, spread, out = first, None, []
    while n <= len(X):
        now = X[:n].std(0)
        now = np.where(now > 0, now, 1.0)
        if spread is not None:
            out.append((n, (now / spread).max()))
        spread = now if since_last or spread is None else np.maximum(spread, now)
        n = int(1.5 * n) + 1
    return out


def largest_growth(run):
    """The largest growth at a look of the kernels, and at a look of the network."""
    warnings.simplefilter('ignore')
    X = bench.make_data(*run)[0]
    return [max(g for _, g in looks(X, first, since_last))
            for first, since_last in ((stream_gp.FIRST_POINTS, False), (stream_network.START, True))]


def growth(jobs):
    runs = list(dict.fromkeys(r for s in SUITES.split(',') for r in bench.suite(s)))
    with Pool(jobs) as pool:
        G = np.array(pool.map(largest_growth, runs, chunksize=1))
    kind = np.array(['random walks' if 'walker' in r[1] else 'sweeps' if r[1] == 'sweeping' else 'other streams' for r in runs])
    print(f'{len(runs)} streams')
    print('| | streams | largest growth at a look of the kernels | their rule acts in | at a look of the network | its rule acts in |')
    print('|---|---:|---:|---:|---:|---:|')
    for k in ('random walks', 'sweeps', 'other streams'):
        g = G[kind == k]
        print(f'| {k} | {len(g)} | {g[:, 0].max():.2f} | {(g[:, 0] > stream_gp.GROWTH).sum()} | {g[:, 1].max():.2f} '
              f'| {(g[:, 1] > stream_network.GROWTH).sum()} |')


# -- moving: the network's rule on random walks and sweeps --------------------------------------
MOVING = (('random walks, development targets, two seeds', 'dev_moving', ('walker', 'walker_measured')),
          ('held-out, section 1, three seeds', 'test', ('walker',)),
          ('held-out, section 2', 'scan_test', ('walker_measured',)),
          ('fresh, section 1', 'fresh', ('walker',)),
          ('fresh, section 2', 'scan_fresh', ('walker_measured',)),
          ('sweeping streams, development targets, two seeds', 'dev_moving', ('sweeping',)),
          ('held-out, three seeds', 'test', ('sweeping',)),
          ('fresh', 'fresh', ('sweeping',)))


def last_look(run):
    """The last number of points at which the network's rule acts, or 0."""
    warnings.simplefilter('ignore')
    X = bench.make_data(*run)[0]
    return max([n for n, g in looks(X, stream_network.START, True) if g > stream_network.GROWTH], default=0)


def moving(jobs):
    """StreamGP() relative to a threshold of 4 for the network, which acts in few of these runs."""
    name, other = 'stream', 'network_growth_4'
    groups = [(text, [r for r in bench.suite(s) if r[1] in streams]) for text, s, streams in MOVING]
    variants.make_runs([name, other], [r for _, runs in groups for r in runs], jobs)
    M = {(r, n): variants.measures(r, n) for _, runs in groups for r in runs for n in (name, other)}
    ratio = lambda r, key: M[r, name][key] / M[r, other][key]
    print('| | runs | runs that differ | late error | CRPS | error on uniform test points | lower late error in | higher in |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for text, runs in groups:
        late = np.array([ratio(r, 'late') for r in runs])
        differ = sum(not variants.same_run(r, name, other) for r in runs)
        print(f'| {text} | {len(runs)} | {differ} | ' + ' | '.join(f"{geometric_mean([ratio(r, k) for r in runs]):.2f}" for k in ('late', 'crps', 'test'))
              + f' | {(late < 1).sum()} | {(late > 1).sum()} |')
    walks = [r for text, runs in groups[:5] for r in runs]
    with Pool(jobs) as pool:
        last = np.array(pool.map(last_look, walks, chunksize=1))
    late = np.array([ratio(r, 'late') for r in walks])
    print(f'\nthe {len(walks)} random walks, by the last number of points at which the rule acts:')
    for low, high in ((0, 0), (1, 1840), (2761, 2761), (4142, 4142)):
        here = (last >= low) & (last <= high)
        print(f"  {'never' if not high else f'{low} to {high}' if low < high else low}: {here.sum()} runs, late error {geometric_mean(late[here]):.2f}")


# -- sweeps: sweeping streams of twice the length ------------------------------------------------
SWEEP_N, SWEEP_WINDOWS = 10000, ((1000, 3750), (3750, 4142), (4142, 5000), (5000, 6213), (6213, 7500), (7500, 10000))


def sweep(task):
    """One run on the path of the sweeping stream of bench.py, continued to twice its length.
    Returns the errors of the predictions and the numbers of points at which the network's rule acts."""
    target, seed, threshold = task
    path = os.path.join(RUNS, f"sweep_{target.replace(':', '')}_{seed}__{threshold:g}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    warnings.simplefilter('ignore')
    import streaming_performance as sp
    stream_network.GROWTH = threshold       # this process makes one run only
    name, _, d = target.partition(':')
    physics = sp.PHYSICS_TARGETS.get(name)
    d, rng = physics.d if physics is not None else int(d), np.random.RandomState(seed)
    s = np.linspace(0, 2, SWEEP_N)
    centre = 0.5 + 0.35 * np.column_stack([np.sin(2 * np.pi * (s * 0.75 + 0.2 * j)) for j in range(d)])
    X = sp.tf._normal_in_cube(centre, 0.12, rng)
    if physics is None:
        y = sp.ANALYTIC_TARGETS[name](X.T)
        y_observed, sigma = y, np.maximum(1e-3 * np.abs(y), 1e-6)
    else:
        y_observed, sigma, y = physics.sample(X, rng)
    np.random.seed(seed)
    learner, mean = StreamGP(random_state=seed), np.empty(SWEEP_N)
    for i in range(SWEEP_N):
        mean[i] = learner.predict(X[i])[0][0, 0]
        learner.update(X[i], y_observed[i], sigma[i])
    out = dict(error=mean - y, acts=np.array([n for n, g in looks(X, stream_network.START, True) if g > threshold]))
    os.makedirs(RUNS, exist_ok=True)
    np.savez(path, **out)
    return out


def sweeps(jobs, other=4):
    tasks = [(t, seed, threshold) for seed in (1, 2) for t in bench.DEV for threshold in (stream_network.GROWTH, other)]
    with Pool(jobs, maxtasksperchild=1) as pool:
        R = dict(zip(tasks, pool.map(sweep, tasks, chunksize=1)))
    pairs = [(R[t, seed, stream_network.GROWTH], R[t, seed, other]) for seed in (1, 2) for t in bench.DEV]
    print(f'{len(pairs)} sweeps of {SWEEP_N} points: error relative to a threshold of {other}')
    for a, b in SWEEP_WINDOWS:
        print(f'  points {a} to {b}: {geometric_mean([rms(x["error"][a:b]) / rms(y["error"][a:b]) for x, y in pairs]):.2f}')
    acts = np.concatenate([x['acts'] for x, _ in pairs])
    print('  the rule acts at', ', '.join(f'{n} points in {(acts == n).sum()} runs' for n in np.unique(acts)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('test', choices=('starts', 'growth', 'moving', 'sweeps'))
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    {'starts': starts, 'growth': growth, 'moving': moving, 'sweeps': sweeps}[a.test](a.jobs)
