"""Runs learners over the streams of the pygptreeo examples and stores every prediction.

    python bench.py SUITE[,SUITE...] METHOD[,METHOD...] [--jobs 4] [--seed 11] [--redo]

Each point is predicted before the learner gets it. A run is stored in
``results/runs/`` and is not repeated if it is there; ``report.py`` makes the tables.
"""
import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, '1')

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', 'examples'), os.path.join(HERE, '..', '..')]
RUNS = os.environ.get('STREAM_GP_RUNS', os.path.join(HERE, 'results', 'runs'))

import fresh_targets

DEV = ['gaussian_peaks:6', 'rotated_rosenbrock:6', 'eggholder:3', 'chirp:4', 'step_ridge:6',
       'relic_density', 'resonance_xsec', 'branching_ratio', 'oscillation_probability']
HELD_OUT = ['ackley:6', 'michalewicz:5', 'griewank:6', 'levy:6', 'rastrigin:4', 'himmelblau:4', 'active_peaks:10',
            'dilepton_spectrum', 'jet_spectrum', 'loop_decay_width', 'neutralino_mass', 'eft_signal_strength',
            'signal_yield_mc', 'global_fit_loglike']


FRESH = [f'{name}:{d}' for name, (_, d) in fresh_targets.TARGETS.items()]


def suite(name):
    """The runs of a suite: (target, stream, N, noise, seed)."""
    if name == 'dev':          # used while the method was developed
        return [(t, 'uniform', 5000, 0.0, 1) for t in DEV] + \
               [(t, s, 5000, 0.0, 1) for t in ('gaussian_peaks:6', 'resonance_xsec', 'eggholder:3') for s in ('walker', 'sweeping')]
    if name == 'dev_noise':
        return [(t, 'uniform', 5000, 0.2, 1) for t in ('gaussian_peaks:6', 'eggholder:3', 'relic_density', 'chirp:4')]
    if name == 'dev_dim':
        return [(f'{t}:{d}', 'uniform', 5000, 0.0, 1) for t in ('gaussian_peaks', 'rotated_rosenbrock') for d in (10, 20)]
    if name == 'test':         # targets and seeds that were not looked at before the method was frozen
        return [(t, s, 5000, 0.0, seed) for seed in (11, 12, 13) for t in HELD_OUT for s in ('uniform', 'walker', 'sweeping')]
    if name == 'fresh':        # targets that were set aside before the kernels of the leaves were added
        return [(t, s, 5000, 0.0, 21) for t in FRESH for s in ('uniform', 'walker', 'sweeping')]
    # Streams of scanners: 'de', 'nested' and 'walker' minimise the target; with '_measured' they
    # minimise the squared distance of the target from the value at a hidden point
    scans_of = lambda targets, seed: [(t, s + o, 5000, 0.0, seed) for t in targets for o in ('', '_measured')
                                      for s in ('de', 'nested', 'walker') if s + o != 'walker']
    if name == 'scan_dev':
        return scans_of(DEV, 1)
    if name == 'scan_test':
        return scans_of(HELD_OUT, 11)
    if name == 'scan_fresh':
        return scans_of(FRESH, 21)
    if name == 'test_dev_targets':
        return [(t, s, 5000, 0.0, 11) for t in DEV for s in ('uniform', 'walker', 'sweeping')]
    if name == 'test_noise':
        return [(t, 'uniform', 5000, 0.2, 11) for t in HELD_OUT if t != 'signal_yield_mc']
    if name == 'time':         # for the time per point along a stream; to be run with --jobs 1 on an idle machine
        return [('ackley:6', 'uniform', 100000, 0.0, 31), ('relic_density', 'de', 100000, 0.0, 31)]
    if name == 'time_dim':
        return [(f'ackley:{d}', 'uniform', 3000, 0.0, 31) for d in (6, 10, 20, 40)]
    if name == 'dev_many':     # development targets with many inputs
        return [(f'{t}:{d}', 'uniform', 5000, 0.0, 1) for d in (20, 40)
                for t in ('gaussian_peaks', 'rotated_rosenbrock', 'step_ridge', 'chirp', 'eggholder', 'rosenbrock')]
    if name == 'test_many':    # held-out targets that had not been run with this many inputs
        return [(f'{t}:{d}', 'uniform', 5000, 0.0, 11) for d in (20, 40) for t in ('michalewicz', 'griewank', 'rastrigin')]
    if name == 'test_dim':
        return [(f'{t}:{d}', 'uniform', 5000, 0.0, 11) for t in ('active_peaks', 'levy', 'ackley', 'step_ridge') for d in (5, 10, 20, 40)]
    if name == 'test_long':
        return [(t, s, 40000, 0.0, 11) for t in ('eft_signal_strength', 'dilepton_spectrum', 'active_peaks:10', 'ackley:6') for s in ('uniform', 'walker')]
    if name == 'long':         # 100 000 points
        return [(t, s, 100000, 0.0, 11) for t in ('eft_signal_strength', 'dilepton_spectrum', 'active_peaks:10', 'ackley:6')
                for s in ('uniform', 'walker', 'de')]
    if name == 'long_many':    # 100 000 points with 20 inputs
        return [('step_ridge:20', s, 100000, 0.0, 11) for s in ('uniform', 'de')]
    if name == 'long_nested':  # a nested sampling that converges to a point
        return [('eft_signal_strength', 'nested', 100000, 0.0, 11)]
    raise ValueError(f"unknown suite '{name}'")


def make_data(target, stream, N, noise, seed, n_test=1000):
    """Stream, observations, declared sigma and true values, and uniform test points."""
    import streaming_performance as sp
    sp.ANALYTIC_TARGETS.update({name: f for name, (f, _) in fresh_targets.TARGETS.items()})
    rng = np.random.RandomState(seed)
    name, _, d = target.partition(':')
    kind, _, objective = stream.partition('_')
    physics = sp.PHYSICS_TARGETS.get(name)
    if kind in ('de', 'nested') or objective:
        if physics is None:
            f, d = sp.ANALYTIC_TARGETS[name], int(d)
        else:
            f, d = (lambda x: physics(np.asarray(x).T) if np.ndim(x) > 1 else float(physics(x)[0])), physics.d
        energy = f
        if objective == 'measured':
            observed, width = f(0.2 + 0.6 * rng.rand(d)), 0.03 * np.ptp(f(rng.rand(d, 2000)))
            energy = lambda x: 0.5 * ((f(x) - observed) / width) ** 2
        X = sp.tf.make_stream(kind, energy, d, N, rng)
        if physics is None:
            y = f(X.T); y_obs = y; sigma = np.maximum(1e-3 * np.abs(y), 1e-6)
        else:
            y_obs, sigma, y = physics.sample(X, rng)
        if noise > 0:
            extra = noise * y.std()
            y_obs = y_obs + extra * rng.randn(N); sigma = np.hypot(sigma, extra)
    else:
        a = argparse.Namespace(target=name, d=int(d or 0), stream=stream, N=N, noise=noise)
        X, y, y_obs, sigma = sp.make_data(a, rng)
    T = np.random.RandomState(seed + 1000).rand(n_test, X.shape[1])
    f = sp.PHYSICS_TARGETS.get(name)
    y_test = f(T) if f is not None else sp.ANALYTIC_TARGETS[name](T.T)
    return X, y, y_obs, sigma, T, np.asarray(y_test, float).ravel()


class Tree:
    """pygptreeo behind the interface of the benchmark: predict(x) and update(x, y, sigma)."""

    def __init__(self, seed, oblique=False, **kwargs):
        from pygptreeo import GPTree, Default_GPR
        self.t = GPTree(GPR=Default_GPR(oblique=oblique), **kwargs)

    def predict(self, x):
        m, s = self.t.predict(x[None])
        return m[0, 0], s[0, 0]

    def update(self, x, y, sigma):
        self.t.update_tree(x[None], y, sigma)


class Stream:
    """pygptreeo's StreamGP behind the interface of the benchmark."""

    def __init__(self, seed, **kwargs):
        from pygptreeo import StreamGP
        self.g = StreamGP(random_state=seed, **kwargs)

    def predict(self, x):
        m, s = self.g.predict(x)
        return m[0, 0], s[0, 0]

    def update(self, x, y, sigma):
        self.g.update(x, y, sigma)


STREAMS = {'stream': {}, 'stream_no_network': dict(network=False), 'stream_real_noise': dict(noise_is_real=True)}


def make(method, d, seed):
    if method in STREAMS:
        return Stream(seed, **STREAMS[method])
    if method == 'tree':
        return Tree(seed)
    if method == 'neighbours':
        return Tree(seed, predict_from='neighbours')
    if method == 'oblique':
        return Tree(seed, oblique=True)
    if method == 'oblique_neighbours':
        return Tree(seed, oblique=True, predict_from='neighbours')
    if method == 'hybrid':
        return Tree(seed, global_mean='net', global_mean_kwargs=dict(steps_per_update=1, random_state=seed))
    if method == 'hybrid_at_once':      # the network is trained to the end whenever it is due
        return Tree(seed, predict_from='neighbours', global_mean='net', global_mean_kwargs=dict(random_state=seed))
    if method == 'hybrid_neighbours':
        return Tree(seed, predict_from='neighbours', global_mean='net', global_mean_kwargs=dict(steps_per_update=1, random_state=seed))
    raise ValueError(f"unknown method '{method}'")


def path_of(run, method):
    target, stream, N, noise, seed = run
    return os.path.join(RUNS, f"{target.replace(':', '')}_{stream}_{N}_{noise:g}_{seed}__{method}.npz")


def one_run(run, method):
    warnings.simplefilter('ignore')
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    target, stream, N, noise, seed = run
    X, y, y_obs, sigma, T, y_test = make_data(*run)
    np.random.seed(seed)
    learner = make(method, X.shape[1], seed)
    mu, sd, tp, tu = (np.empty(N) for _ in range(4))
    clock = time.perf_counter
    for i in range(N):
        t0 = clock()
        mu[i], sd[i] = learner.predict(X[i])
        t1 = clock()
        learner.update(X[i], y_obs[i], sigma[i])
        tp[i], tu[i] = t1 - t0, clock() - t1
    test = np.array([learner.predict(x) for x in T])
    os.makedirs(RUNS, exist_ok=True)
    np.savez_compressed(path_of(run, method), mu=mu, sd=sd, tp=tp, tu=tu, y=y, sigma=sigma,
                        test_mu=test[:, 0], test_sd=test[:, 1], y_test=y_test)
    late = slice(3 * N // 4, None)
    return (f"{target:24s} {stream:9s} {method:18s} nrmse {np.sqrt(np.mean((mu - y)[late] ** 2)) / np.ptp(y):.5f} "
            f"cover {np.mean(np.abs(mu - y)[late] <= sd[late]):.2f} update {1e3 * tu.mean():.2f} ms predict {1e3 * tp.mean():.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('suites'); ap.add_argument('methods')
    ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--redo', action='store_true')
    ap.add_argument('--quiet', action='store_true'); ap.add_argument('--seed', type=int, help='only the runs with this seed')
    ap.add_argument('--streams', help='only the runs with these streams')
    a = ap.parse_args()
    todo = [(r, m) for s in a.suites.split(',') for r in suite(s) if (a.seed or r[4]) == r[4]
            and (a.streams is None or r[1] in a.streams.split(',')) for m in a.methods.split(',')]
    todo = [(r, m) for r, m in dict.fromkeys(todo) if a.redo or not os.path.exists(path_of(r, m))]
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as pool:
        for f in as_completed([pool.submit(one_run, r, m) for r, m in todo]):
            line = f.result()
            if not a.quiet:
                print(line, flush=True)
    print(f"{len(todo)} runs in {time.time() - t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
