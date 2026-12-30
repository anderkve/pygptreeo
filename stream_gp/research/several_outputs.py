"""Several outputs of one learner (docs/benchmarks.md, section 5).

    python several_outputs.py [--jobs 4]

Four held-out targets with the same four inputs are the outputs, on a uniform stream and on a
differential evolution and a nested sampling. The energy of the two scans is the sum of the
"measured" energies of the four targets (section 2), with the measured values of all four taken
at one true point. Prints the late error relative to ``GPTree(n_outputs=4)``, as the geometric mean
over the outputs, the share of the late errors within two sigma and the time per point. For the
times, use ``--jobs 1`` on an idle machine. A run that is stored is not made again.
"""
import bench          # first: it limits numpy to one thread per process

import argparse
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np

TARGETS = ('dilepton_spectrum', 'jet_spectrum', 'loop_decay_width', 'neutralino_mass')
STREAMS = ('uniform', 'de', 'nested')
N, SEED = 5000, 11
RUNS = os.path.join(bench.RUNS, 'several_outputs')
LEARNERS = {'tree': "`GPTree(n_outputs=4)` (`'independent'`)",
            'tree_shared': "`GPTree(n_outputs=4, output_model='shared')`",
            'four': 'four `StreamGP()`',
            'stream': '`StreamGP(n_outputs=4)`',
            'no_network': '`StreamGP(n_outputs=4, network=False)`',
            'step_per_six': '`StreamGP(n_outputs=4)`, a step of the networks per six points throughout'}


def make_data(stream):
    """The inputs of the stream, and the observed values, their sigma and the true values of the four targets."""
    import streaming_performance as sp
    targets = [sp.PHYSICS_TARGETS[name] for name in TARGETS]
    d, rng, energy = targets[0].d, np.random.RandomState(SEED), None
    if stream != 'uniform':
        fs = [(lambda x, t=t: t(np.asarray(x).T) if np.ndim(x) > 1 else float(t(x)[0])) for t in targets]
        true = 0.2 + 0.6 * rng.rand(d)
        widths = [0.03 * np.ptp(f(rng.rand(d, 2000))) for f in fs]
        observed = [f(true) for f in fs]
        energy = lambda x: sum(0.5 * ((f(x) - o) / w) ** 2 for f, o, w in zip(fs, observed, widths))
    X = sp.tf.make_stream(stream, energy, d, N, rng)
    samples = [t.sample(X, rng) for t in targets]
    return (X, *(np.column_stack([s[k] for s in samples]) for k in range(3)))


def make(learner):
    """The functions that predict the four outputs at a point, and add a point."""
    from pygptreeo import GPTree
    from streamgp import StreamGP, stream_network
    if learner.startswith('tree'):
        tree = GPTree(n_outputs=4, **(dict(output_model='shared') if learner == 'tree_shared' else {}))
        return (lambda x: [a[0] for a in tree.predict(x[None])]), lambda x, y, s: tree.update_tree(x[None], y[None], s[None])
    if learner == 'four':
        gps = [StreamGP(random_state=SEED + k) for k in range(4)]

        def predict(x):
            out = [gp.predict(x) for gp in gps]
            return [np.array([o[k][0, 0] for o in out]) for k in range(2)]

        def update(x, y, s):
            for gp, value, sigma in zip(gps, y, s):
                gp.update(x, value, sigma)

        return predict, update
    if learner == 'step_per_six':
        stream_network.SOONER = np.inf          # this process makes one run only
    gp = StreamGP(n_outputs=4, random_state=SEED, network=learner != 'no_network')
    return (lambda x: [a[0] for a in gp.predict(x)]), gp.update


def run(task):
    """One run. Returns, per output, the late error and the share of the late errors within two sigma,
    and the time per update and per prediction."""
    learner, stream = task
    path = os.path.join(RUNS, f'{stream}__{learner}.npz')
    if os.path.exists(path):
        return dict(np.load(path))
    warnings.simplefilter('ignore')
    X, Y, S, truth = make_data(stream)
    np.random.seed(SEED)
    predict, update = make(learner)
    mean, sigma = np.zeros_like(Y), np.ones_like(Y)
    t_predict = t_update = 0.0
    for i in range(N):
        t0 = time.perf_counter()
        mean[i], sigma[i] = predict(X[i])
        t1 = time.perf_counter()
        update(X[i], Y[i], S[i])
        t_predict, t_update = t_predict + t1 - t0, t_update + time.perf_counter() - t1
    late = slice(3 * N // 4, None)
    error = np.abs(mean - truth)[late]
    out = dict(late=np.sqrt(np.mean(error ** 2, 0)) / np.ptp(truth, 0), within2=np.mean(error <= 2 * sigma[late], 0),
               ms_update=1e3 * t_update / N, ms_predict=1e3 * t_predict / N)
    os.makedirs(RUNS, exist_ok=True)
    np.savez(path, **out)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    tasks = [(learner, stream) for learner in LEARNERS for stream in STREAMS]
    with Pool(a.jobs, maxtasksperchild=1) as pool:
        R = dict(zip(tasks, pool.map(run, tasks, chunksize=1)))

    def span(values, digits):
        low, high = (f'{v:.{digits}f}' for v in (min(values), max(values)))
        return low if low == high else f'{low} to {high}'

    print('| | ' + ' | '.join(STREAMS) + ' | within 2 sigma | ms per point |')
    print('|---|' + '---:|' * (len(STREAMS) + 2))
    for learner, name in LEARNERS.items():
        ratios = [np.exp(np.mean(np.log(R[learner, s]['late'] / R['tree', s]['late']))) for s in STREAMS]
        rows = [R[learner, s] for s in STREAMS]
        print(f'| {name} | ' + ' | '.join('< 0.01' if r < 0.005 else f'{r:.2f}' for r in ratios)
              + f" | {span([v for r in rows for v in r['within2']], 2)} | {span([r['ms_update'] + r['ms_predict'] for r in rows], 1)} |")
