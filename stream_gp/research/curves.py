"""Curves as outputs: StreamGP and the tree on the curve families (docs/benchmarks.md, section 8).

    python curves.py [LEARNER,LEARNER...] [--families a,b] [--n 800] [--seeds 0,1,2] [--jobs 4]

The learners are listed in `make`.

A learner gets the curves of a family one by one and predicts each from its
parameters before it learns it. The table has the NRMSE of the second half of
the predictions (the RMSE over all grid points, divided by the range of the
family), the share of the errors within sigma, and the time per update and per
prediction.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), os.path.join(HERE, '..', '..', 'examples'), os.path.join(HERE, '..', '..')]
from target_functions_curves import FAMILIES, CurveFamily, kinematic_edge

RUNS = os.path.join(os.environ.get('STREAM_GP_RUNS', os.path.join(HERE, 'results', 'runs')), 'curves')
SMOOTH = ('matern32', 'matern52', 'rbf')


def eft_many(d, width=False):
    """A distribution on 48 bins that is quadratic in ``d`` coefficients: a
    constant shape, one shape per coefficient and one per product of two
    coefficients, for each square and for about four other products per
    coefficient. With ``width`` it is divided by a total width that depends
    on the coefficients, and is no longer a polynomial."""
    def curves(U, x):
        rng = np.random.RandomState(1)
        c = 2 * U - 1

        def shape():
            return np.exp(-0.5 * ((x - rng.rand()) / (0.15 + 0.3 * rng.rand())) ** 2) * (1 + rng.randn() * x)

        out = np.tile(3 * np.exp(-3 * x), (len(U), 1))
        for i in range(d):
            out += 0.5 * c[:, i:i + 1] * shape()
        for i in range(d):
            for j in range(i, d):
                if rng.rand() < 4 / d or i == j:
                    out += 0.25 * c[:, i:i + 1] * c[:, j:j + 1] * shape()
        if width:
            out /= 1 + 0.6 * (c @ rng.rand(d) / d + np.mean(c ** 2, axis=1))[:, None]
        return out
    return CurveFamily(curves, d, np.linspace(0, 1, 48), 'scaled energy', 'events', 1e-3, 'smooth')


FAMILIES = dict(FAMILIES, kinematic_edge_128=CurveFamily(kinematic_edge, 3, np.linspace(20.0, 140.0, 128),
                                                         'mass [GeV]', 'events', 1e-4, 'transport'),
                eft_10d=eft_many(10), eft_20d=eft_many(20), eft_width_10d=eft_many(10, width=True),
                eft_width_20d=eft_many(20, width=True))
STANDARD = ['matter_power', 'eft_distribution', 'jet_spectrum', 'dust_sed', 'z_lineshape', 'zprime_spectrum',
            'kinematic_edge', 'kinematic_edge_128', 'oscillation_probability', 'cmb_peaks', 'form_factor',
            'ringdown', 'peak_counts_mc']


class GridInput:
    """A single-output StreamGP with the grid coordinate of a curve as one more
    input. The points of the first 10 curves are added in random order.
    ``together``: the argument of that name of ``batch_update`` for a curve."""

    def __init__(self, p, together):
        from streamgp import StreamGP
        self.gp, self.together = StreamGP(random_state=0), together
        self.grid, self.first, self.rng = np.linspace(0, 1, p), [], np.random.RandomState(0)

    def points(self, x):
        return np.column_stack((np.tile(x, (len(self.grid), 1)), self.grid))

    def predict(self, x):
        return [a[:, 0] for a in self.gp.predict(self.points(x))]

    def update(self, x, y, s):
        if self.first is None:
            self.gp.batch_update(self.points(x), y, s, together=self.together)
            return
        self.first.append((self.points(x), y, s))
        if len(self.first) == 10:
            X, Y, S = (np.concatenate(a) for a in zip(*self.first))
            order = self.rng.permutation(len(Y))
            self.gp.batch_update(X[order], Y[order], S[order])
            self.first = None


def make(learner, p):
    """The functions that predict at one point and add one point, for a learner by name."""
    from pygptreeo import GPTree, Default_GPR
    from streamgp import StreamGP
    if learner.startswith('grid'):
        # grid: the grid coordinate as an input; grid_together: a curve's points are added together
        gp = GridInput(p, learner == 'grid_together')
        return gp.predict, gp.update
    if learner.startswith('tree'):
        # tree_shared, tree_aligned: Matern 5/2 leaves; _default: the default leaves; _gp, _net: a global model
        parts = learner.split('_')
        nu = 1.5 if 'default' in parts else 2.5
        global_mean = 'additive_gp' if 'gp' in parts else 'net' if 'net' in parts else None
        tree = GPTree(GPR=Default_GPR(nu=nu), Nbar=100, retrain_every_n_points=25, n_outputs=p, output_model=parts[1],
                      global_mean=global_mean, global_mean_kwargs=dict(nu=nu) if global_mean == 'additive_gp' else None)
        return (lambda x: [a[0] for a in tree.predict(x[None])],
                lambda x, y, s: tree.update_tree(x[None], y[None], s[None]))
    # stream: three kernels, no networks; stream_networks: with networks; stream_default: StreamGP's own kernels
    kwargs = dict(stream=dict(kernels=SMOOTH, network=False), stream_networks=dict(kernels=SMOOTH),
                  stream_default=dict(network=False), stream_default_networks=dict())[learner]
    gp = StreamGP(n_outputs=p, random_state=0, **kwargs)
    return (lambda x: [a[0] for a in gp.predict(x)]), gp.update


def run(task):
    family, learner, N, seed, redo = task
    path = os.path.join(RUNS, f'{family}__{learner}__{N}__{seed}.npz')
    if os.path.exists(path) and not redo:
        return dict(np.load(path))
    warnings.simplefilter('ignore')
    F = FAMILIES[family]
    rng = np.random.RandomState(seed)
    U = rng.rand(N, F.d)
    Y, S, truth = F.sample(U, rng)
    np.random.seed(seed)
    predict, update = make(learner, F.n_outputs)
    mean, sigma = np.zeros_like(Y), np.ones_like(Y)
    t_predict = t_update = 0.0
    for i in range(N):
        t0 = time.perf_counter()
        if i:
            mean[i], sigma[i] = predict(U[i])
        t1 = time.perf_counter()
        update(U[i], Y[i], S[i])
        t_predict, t_update = t_predict + t1 - t0, t_update + time.perf_counter() - t1
    late = slice(N // 2, None)
    error = mean[late] - truth[late]
    out = dict(nrmse=np.sqrt(np.mean(error ** 2)) / np.ptp(truth), coverage=np.mean(np.abs(error) <= sigma[late]),
               ms_update=1e3 * t_update / N, ms_predict=1e3 * t_predict / N,
               per_curve=np.sqrt(np.mean((mean - truth) ** 2, axis=1)) / np.ptp(truth))
    os.makedirs(RUNS, exist_ok=True)
    np.savez(path, **out)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('learners', nargs='?', default='stream,stream_networks,tree_shared,tree_aligned')
    ap.add_argument('--families', default=','.join(STANDARD))
    ap.add_argument('--n', type=int, default=800)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args()
    learners, families, seeds = a.learners.split(','), a.families.split(','), [int(s) for s in a.seeds.split(',')]
    tasks = [(f, l, a.n, s, a.redo) for f in families for l in learners for s in seeds]
    with ProcessPoolExecutor(a.jobs) as pool:
        results = dict(zip(tasks, pool.map(run, tasks)))

    def mean(family, learner, key):
        values = [float(results[family, learner, a.n, s, a.redo][key]) for s in seeds]
        return np.exp(np.mean(np.log(values))) if key == 'nrmse' else np.mean(values)

    print('NRMSE, coverage, ms per update + per prediction')
    print(f"{'family':24s}" + ''.join(f'{l:>30s}' for l in learners))
    for f in families:
        print(f'{f:24s}' + ''.join(
            f"{mean(f, l, 'nrmse'):12.2e} {mean(f, l, 'coverage'):.2f} "
            f"{mean(f, l, 'ms_update'):5.1f}+{mean(f, l, 'ms_predict'):4.1f}" for l in learners))
    for l in learners[1:]:
        ratios = [mean(f, l, 'nrmse') / mean(f, learners[0], 'nrmse') for f in families]
        print(f'{l} over {learners[0]}: geometric mean {np.exp(np.mean(np.log(ratios))):.2f}, '
              f'lower on {sum(r < 1 for r in ratios)} of {len(ratios)}')
