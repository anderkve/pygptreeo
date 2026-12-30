"""Variants of StreamGP: parts switched off, and alternatives (docs/benchmarks.md, section 7).

    python variants.py NAMES [--suites dev,scan_dev,dev_many] [--streams KIND,KIND] [--relative_to stream]
                             [--details] [--by_network_error] [--jobs 4]

NAMES are variants of the lists below, separated by commas, and 'stream' is ``StreamGP()`` itself.
A run that is missing is made, in a process of its own, and stored like a run of bench.py with the
method 'variant_NAME'. Then the late error of each variant is printed relative to
``--relative_to``, as the geometric mean over the runs of each suite. ``--details`` adds the other
measures, per suite and over all suites. The tables of section 7:

    python variants.py off                  # parts switched off
    python variants.py alternatives         # alternatives
    python variants.py stream,step_per_12,step_per_3,step_per_point,rule_15 --relative_to step_per_6
    python variants.py step_per_point --relative_to step_per_6 --by_network_error
    python variants.py stream --relative_to step_per_6 --details --suites test,scan_test,fresh,scan_fresh

``--by_network_error`` gives the late error of the first variant by the error that the network of
``--relative_to`` has on new points at the end of a run.
"""
import bench          # first: it limits numpy to one thread per process

import argparse
import os
from multiprocessing import Pool

import numpy as np

import report
from streamgp import stream_gp, stream_network
from streamgp.stream_gp import StreamGP


def matern12(r2):
    """The Matern 1/2 kernel and its derivative, as functions of the squared distance."""
    s = np.sqrt(r2)
    k = np.exp(-s)
    with np.errstate(divide='ignore', invalid='ignore'):
        return k, np.where(s > 0, -0.5 * k / s, 0.0)


# -- changes to the package, made in the process of a run -----------------------------------
def constants(module, **values):
    """A change that sets constants of a module of the package."""
    def change():
        for name, value in values.items():
            setattr(module, name, value)
    return change


def no_common_matrix():
    StreamGP._share_metric = lambda self: None


def no_start():
    constants(stream_gp, GRID_AT=(), REPLAY_UNTIL=0)()
    no_common_matrix()


def no_step_limit():
    """StreamKernel.learn without its limit on the change of a row."""
    def learn(self, metric, noise, amplitude):
        RATE = stream_gp.RATE
        S = -RATE * self.metric_step(metric, np.mean(np.diag(metric) ** 2))
        self.L = self.L + self.L @ S
        self.log_noise = np.clip(self.log_noise - 2 * RATE * self.noise_step(noise, noise ** 2),
                                 np.log(1e-10), np.log(0.5))
        self.log_amplitude -= 2 * RATE * self.amplitude_step(amplitude, amplitude ** 2 + 1e-4)

    stream_gp.StreamKernel.learn = learn


def no_separate_third():
    """The kernel on the network residual shares a point with the others, by how well it describes it."""
    train = StreamGP._train_kernels

    def train_alike(self, f, y, log_density):
        on_residual, self.on_residual = self.on_residual, np.zeros_like(self.on_residual)
        train(self, f, y, log_density)
        self.on_residual = on_residual

    StreamGP._train_kernels = train_alike


def no_kernel_sigma_scale():
    """Every point is stored as if each kernel had made the error it expected there."""
    store = StreamGP._store
    StreamGP._store = lambda self, x, y, sigma, errors, surprise: store(self, x, y, sigma, np.ones_like(errors), surprise)


def no_growth_outside():
    calibrate = StreamGP._calibrate

    def calibrate_flat(self, f, squared_error):
        calibrate(self, f, squared_error)
        self.slope = np.zeros(self.n_outputs)

    StreamGP._calibrate = calibrate_flat


def no_growth_with_age():
    StreamGP._check_old_point = lambda self: None


def outside_beyond(distance):
    """A point is outside its neighbours beyond a fixed distance from their centre, in units of their spread."""
    def change():
        calibrate = StreamGP._calibrate

        def calibrate_fixed(self, f, squared_error):
            calibrate(self, f, squared_error)
            self.outside = distance

        StreamGP._calibrate = calibrate_fixed
    return change


def scale_from_inside():
    """Sigma is scaled to the errors of the new points inside their neighbours only."""
    calibrate = StreamGP._calibrate

    def calibrate_apart(self, f, squared_error):
        if f['beyond'] > 0:
            kept, self.recent = self.recent, stream_gp.Window(self.n_outputs)
            calibrate(self, f, squared_error)
            self.recent = kept
        else:
            calibrate(self, f, squared_error)

    StreamGP._calibrate = calibrate_apart


def growth_along_the_line():
    """The growth of sigma, outside the neighbours and with their age, is the rate with which two sigma
    cover 95% of the errors, each at its own distance or age."""
    def growth(rows):
        needed = (np.sqrt(np.maximum(rows[:, 1:], 0.0)) / 2 - 1) / rows[:, :1]
        k = int(0.95 * len(rows))
        return np.maximum(np.partition(needed, k, axis=0)[k], 0.0)

    stream_gp.growth = growth


def three_steps_early():
    step = stream_network.StreamNetwork.step

    def steps(self, X, y, noise):
        for _ in range(3 if len(y) < 300 else 1):
            step(self, X, y, noise)

    stream_network.StreamNetwork.step = steps


def tanh_units():
    stream_network.silu = lambda z: (np.tanh(z), 1 - np.tanh(z) ** 2)


# Each variant: its name in the tables of the document, arguments of StreamGP, and a change to the package
OFF = {
    'no_grid': ('the factors on the length scales at the start', {}, constants(stream_gp, GRID_AT=())),
    'no_common_matrix': ('the common matrix `L` at 200 points', {}, no_common_matrix),
    'no_replay': ('the training on stored points in the first 1000', {}, constants(stream_gp, REPLAY_UNTIL=0)),
    'no_start': ('these three together', {}, no_start),
    'no_step_limit': ('the limit on a step of the kernels', {}, no_step_limit),
    'no_matern32': ('the Matern 3/2 kernel', dict(kernels=('matern52',)), None),
    'no_separate_third': ('the separate treatment of the third kernel in the training', {}, no_separate_third),
    'no_least_share': ('the least share of a point for each kernel in the training', {}, constants(stream_gp, LEAST_SHARE=0.0)),
    'no_kernel_sigma_scale': ("the scaling of each kernel's sigma at the neighbours", {}, no_kernel_sigma_scale),
    'no_growth_outside': ('the growth of sigma outside the neighbours', {}, no_growth_outside),
    'no_growth_with_age': ('the growth of sigma with the age of the neighbours', {}, no_growth_with_age),
}
ALTERNATIVES = {
    'rate_0.01': ('learning rate of the kernels 0.01, in place of 0.03', {}, constants(stream_gp, RATE=0.01)),
    'rate_0.02': ('learning rate 0.02', {}, constants(stream_gp, RATE=0.02)),
    'rate_0.05': ('learning rate 0.05', {}, constants(stream_gp, RATE=0.05)),
    'rate_0.08': ('learning rate 0.08', {}, constants(stream_gp, RATE=0.08)),
    'matern12_for_32': ('Matern 1/2 in place of 3/2', dict(kernels=(matern12, 'matern52')), None),
    'rbf_for_52': ('squared exponential in place of 5/2, for the target function', dict(kernels=('matern32', 'rbf')), None),
    'third_rbf': ('squared exponential as the third kernel', dict(residual_kernel='rbf'), None),
    'third_matern32': ('Matern 3/2 as the third kernel', dict(residual_kernel='matern32'), None),
    'plus_rbf': ('a third kernel for the target function, squared exponential', dict(kernels=('matern32', 'matern52', 'rbf')), None),
    'plus_matern12': ('a third kernel for the target function, Matern 1/2', dict(kernels=('matern32', 'matern52', matern12)), None),
    'two_matern52': ('two Matern 5/2 kernels for the target function', dict(kernels=('matern52', 'matern52')), None),
    'full_weight': ('in the training, the full weight of a point to both kernels for the target function', {},
                    constants(stream_gp, LEAST_SHARE=1.0)),
    'sharper': ('sharper mixing weights (0.2 in place of 0.05)', {}, constants(stream_gp, SHARPNESS=0.2)),
    'neighbours_100': ('100 neighbours in place of 64', dict(n_neighbours=100), None),
    'three_steps_early': ('three steps of the network at a time in the first 300 points', {}, three_steps_early),
    'tanh': ('tanh units in the network', {}, tanh_units),
    'width_64': ('64 units per layer in place of 48', {}, constants(stream_network, WIDTH=64)),
    'width_96': ('96 units per layer', {}, constants(stream_network, WIDTH=96)),
    'step_per_6': ('a step of the network per six points throughout', {}, constants(stream_network, SOONER=np.inf)),
    'step_per_point': ('a step at every point throughout', {}, constants(stream_network, EVERY=1)),
}
OTHERS = {
    # how often the network trains
    'step_per_12': ('a step per 12 points', {}, constants(stream_network, EVERY=12, SOONER=np.inf)),
    'step_per_3': ('a step per 3 points', {}, constants(stream_network, EVERY=3, SOONER=np.inf)),
    'rule_15': ('the rule with 15 in place of 30', {}, constants(stream_network, SOONER=15)),
    # the growth of the spread of an input up to which the network keeps its values, in place of 1.5
    'network_growth_4': ('the network keeps its values up to a growth of 4', {}, constants(stream_network, GROWTH=4)),
    'network_growth_2': ('the network keeps its values up to a growth of 2', {}, constants(stream_network, GROWTH=2)),
    'network_growth_1': ('the network keeps its weights after any growth', {}, constants(stream_network, GROWTH=1)),
    # sigma outside the neighbours (section 12)
    'outside_0.8': ('a point is outside its neighbours beyond what eight in ten of the last new points had, in place of nine', {},
                    constants(stream_gp, OUTSIDE=0.8)),
    'outside_beyond_0.6': ('outside beyond 0.6 spreads from the centre of the neighbours, in every stream', {}, outside_beyond(0.6)),
    'outside_beyond_1': ('outside beyond 1 spread', {}, outside_beyond(1.0)),
    'scale_from_inside': ('the scale of sigma from the new points inside their neighbours only', {}, scale_from_inside),
    'growth_along_the_line': ('the growth as the rate that covers 95% of the errors, each at its own distance or age', {}, growth_along_the_line),
}
VARIANTS = {**OFF, **ALTERNATIVES, **OTHERS}


def method(name):
    return 'stream' if name == 'stream' else 'variant_' + name


def one(task):
    """One run, stored like a run of bench.py. The process makes this run only."""
    run, name = task
    if name == 'stream':
        return bench.one_run(run, 'stream')
    _, arguments, change = VARIANTS[name]
    if change is not None:
        change()
    made = []

    def make(*_):
        made.append(bench.Stream(run[4], **arguments))
        return made[0]

    bench.make = make
    line = bench.one_run(run, method(name))
    networks = made[0].g.networks
    if networks:
        # The error of the first network on new points at the end, as a share of the spread of the targets
        path = bench.path_of(run, method(name))
        np.savez_compressed(path, **dict(np.load(path)), network_error=np.sqrt(networks[0].loss))
    return line


def make_runs(names, runs, jobs=4):
    """Makes the runs of these variants that are not stored."""
    todo = [(r, name) for r in dict.fromkeys(runs) for name in names if not os.path.exists(bench.path_of(r, method(name)))]
    with Pool(jobs, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(one, todo, chunksize=1):
            pass
    return len(todo)


def measures(run, name):
    f = np.load(bench.path_of(run, method(name)))
    return dict(report.measures(run, method(name)), test_within2=np.mean(np.abs(f['test_mu'] - f['y_test']) <= 2 * f['test_sd']))


def same_run(run, name, other):
    return np.array_equal(*(np.load(bench.path_of(run, method(n)))['mu'] for n in (name, other)))


def geometric_mean(values):
    return np.exp(np.mean(np.log(values)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names')
    ap.add_argument('--suites', default='dev,scan_dev,dev_many')
    ap.add_argument('--streams', help='only the runs with these streams')
    ap.add_argument('--relative_to', default='stream')
    ap.add_argument('--details', action='store_true')
    ap.add_argument('--by_network_error', action='store_true')
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    names = list({'off': OFF, 'alternatives': ALTERNATIVES}.get(a.names, a.names.split(',')))
    suites = {s: [r for r in dict.fromkeys(bench.suite(s)) if a.streams is None or r[1] in a.streams.split(',')]
              for s in a.suites.split(',')}
    made = make_runs(dict.fromkeys([a.relative_to, *names]), [r for runs in suites.values() for r in runs], a.jobs)
    print(f'{made} runs made\n')
    M = {(r, name): measures(r, name) for runs in suites.values() for r in runs for name in (a.relative_to, *names)}
    label = lambda name: '`StreamGP()`' if name == 'stream' else VARIANTS[name][0]
    ratios = lambda name, runs, key: np.array([M[r, name][key] / M[r, a.relative_to][key] for r in runs])

    print(f'late error relative to {label(a.relative_to)}')
    print('| | ' + ' | '.join(f'{s} ({len(runs)})' for s, runs in suites.items()) + ' |')
    print('|---|' + '---:|' * len(suites))
    for name in names:
        print(f'| {label(name)} | ' + ' | '.join(f"{geometric_mean(ratios(name, runs, 'late')):.2f}" for runs in suites.values()) + ' |')

    if a.details:
        print('\n| | suite | late error | CRPS | error, points 100-1000 | error on uniform test points | lower late error in '
              '| the same run in | within 2 sigma | beyond 5 sigma | test points within 2 sigma |')
        print('|---|---|' + '---:|' * 9)
        every = {'all': [r for runs in suites.values() for r in runs]} if len(suites) > 1 else {}
        for name in (a.relative_to, *names):
            for s, runs in {**suites, **every}.items():
                late = ratios(name, runs, 'late')
                same = np.mean([same_run(r, name, a.relative_to) for r in runs])
                mean = lambda key: np.mean([M[r, name][key] for r in runs])
                print(f'| {label(name)} | {s} | ' + ' | '.join(f"{geometric_mean(ratios(name, runs, k)):.2f}" for k in ('late', 'crps', 'early', 'test'))
                      + f" | {np.mean(late < 1):.0%} | {same:.0%} | {mean('cover2'):.1%} | {mean('far'):.2%} | {mean('test_within2'):.1%} |")

    if a.by_network_error:
        runs = [r for rs in suites.values() for r in rs]
        error = 100 * np.array([np.load(bench.path_of(r, method(a.relative_to)))['network_error'] for r in runs])
        late = ratios(names[0], runs, 'late')
        print(f'\n| error of the network on new points, in % of the spread of the target | runs | late error: {label(names[0])} |')
        print('|---|---:|---:|')
        for low, high in ((0, 1), (1, 3), (3, 10), (10, 30), (30, np.inf)):
            here = (error >= low) & (error < high)
            print(f"| {f'{low} to {high}' if low and high < np.inf else f'below {high}' if not low else f'above {low}'} "
                  f"| {here.sum()} | {geometric_mean(late[here]):.2f} |")


if __name__ == '__main__':
    main()
