"""Which points to drop at the memory limit (docs/benchmarks.md, section 6).

    python memory_limit.py [--learner_seed 1] [--jobs 4]

Streams of 8000 points of four development targets, for a learner with room for 2000 points. At
the limit a tenth of the points is dropped: by the rule of the learner, or by one of four others.
Prints the late error relative to the learner without a limit, as the geometric mean over the
targets, and the same for the error on uniform test points after the stream.
"""
import bench          # first: it limits numpy to one thread per process

import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np

from streamgp import StreamGP

TARGETS = ('relic_density', 'resonance_xsec', 'gaussian_peaks:6', 'step_ridge:6')
STREAMS = {'de': 'de', 'nested_measured': 'nested, measured', 'walker': 'random walk', 'uniform': 'uniform'}
RULES = {'oldest': 'the oldest', 'random': 'random', 'accurate': 'predicted most accurately on arrival',
         'accurate_old': 'the same, of all but the newest quarter', 'in_use': 'half most accurate, half random (in use)'}
N, ROOM, SEED = 8000, 2000, 1
RUNS = os.path.join(bench.RUNS, 'memory_limit')


class Dropping(StreamGP):
    """A StreamGP that drops a tenth of its points by the rule ``self.rule``."""

    def _forget(self):
        n = self.n
        accurate_first = lambda points: points[np.argsort(self.surprise[points], kind='stable')]
        if self.rule == 'oldest':
            keep = np.arange(n // 10, n)
        elif self.rule == 'random':
            keep = np.sort(self.rng.permutation(n)[n // 10:])
        elif self.rule == 'accurate':
            keep = np.sort(accurate_first(np.arange(n))[n // 10:])
        else:
            keep = np.setdiff1d(np.arange(n), accurate_first(np.arange(3 * n // 4))[:n // 10])
        for a in self._rows():
            a[:len(keep)] = a[keep]
        self.n = len(keep)
        self.nearest.rebuild(self.nearest.M, self.X[:self.n])


def run(task):
    """One run. Returns the late error, the error on the test points and the coverage of the late errors."""
    target, stream, rule, learner_seed = task
    path = os.path.join(RUNS, f"{target.replace(':', '')}_{stream}_{learner_seed}__{rule}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    warnings.simplefilter('ignore')
    X, y, y_observed, sigma, T, y_test = bench.make_data(target, stream, N, 0.0, SEED)
    np.random.seed(SEED)
    learner = (StreamGP if rule in ('none', 'in_use') else Dropping)(random_state=learner_seed)
    learner.rule = rule
    mean, sd = np.empty(N), np.empty(N)
    for i in range(N):
        mean[i], sd[i] = (a[0, 0] for a in learner.predict(X[i]))
        learner.update(X[i], y_observed[i], sigma[i])
        if i == 0 and rule != 'none':
            learner.max_points = ROOM           # max_memory_mb sets this, from megabytes
    late = slice(3 * N // 4, None)
    error = np.abs(mean - y)[late]
    out = dict(late=np.sqrt(np.mean(error ** 2)) / np.ptp(y), cover=np.mean(error <= sd[late]),
               test=np.sqrt(np.mean((learner.predict(T)[0][:, 0] - y_test) ** 2)) / np.ptp(y_test))
    os.makedirs(RUNS, exist_ok=True)
    np.savez(path, **out)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--learner_seed', type=int, default=SEED)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    tasks = [(t, s, rule, a.learner_seed) for rule in ('none', *RULES) for s in STREAMS for t in TARGETS]
    with Pool(a.jobs) as pool:
        R = dict(zip(tasks, pool.map(run, tasks, chunksize=1)))

    def relative(rule, key, streams):
        ratios = [R[t, s, rule, a.learner_seed][key] / R[t, s, 'none', a.learner_seed][key] for s in streams for t in TARGETS]
        return np.exp(np.mean(np.log(ratios)))

    print('| the points that are dropped | ' + ' | '.join(STREAMS.values()) + ' | all | error on uniform test points | coverage |')
    print('|---|' + '---:|' * (len(STREAMS) + 3))
    for rule, name in RULES.items():
        cover = np.mean([R[t, s, rule, a.learner_seed]['cover'] for s in STREAMS for t in TARGETS])
        print(f'| {name} | ' + ' | '.join(f'{relative(rule, "late", [s]):.2f}' for s in STREAMS)
              + f" | {relative(rule, 'late', STREAMS):.2f} | {relative(rule, 'test', STREAMS):.2f} | {cover:.2f} |")
    print(f"coverage without a limit: {np.mean([R[t, s, 'none', a.learner_seed]['cover'] for s in STREAMS for t in TARGETS]):.2f}")
