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
    if name == 'test_dev_targets':
        return [(t, s, 5000, 0.0, 11) for t in DEV for s in ('uniform', 'walker', 'sweeping')]
    if name == 'test_noise':
        return [(t, 'uniform', 5000, 0.2, 11) for t in HELD_OUT if t != 'signal_yield_mc']
    if name == 'test_dim':
        return [(f'{t}:{d}', 'uniform', 5000, 0.0, 11) for t in ('active_peaks', 'levy', 'ackley', 'step_ridge') for d in (5, 10, 20, 40)]
    if name == 'test_long':
        return [(t, s, 40000, 0.0, 11) for t in ('eft_signal_strength', 'dilepton_spectrum', 'active_peaks:10', 'ackley:6') for s in ('uniform', 'walker')]
    raise ValueError(f"unknown suite '{name}'")


def make_data(target, stream, N, noise, seed, n_test=1000):
    """Stream, observations, declared sigma and true values, and uniform test points."""
    import streaming_performance as sp
    sp.ANALYTIC_TARGETS.update({name: f for name, (f, _) in fresh_targets.TARGETS.items()})
    rng = np.random.RandomState(seed)
    name, _, d = target.partition(':')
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


def make(method, d, seed):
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
    import variants
    return variants.make(method, d, seed)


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
    a = ap.parse_args()
    todo = [(r, m) for s in a.suites.split(',') for r in suite(s) if (a.seed or r[4]) == r[4] for m in a.methods.split(',')]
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
