"""The figures of docs/figures/: StreamGP against the tree, and a chart of the method.

    python figures.py collect     # condenses the stored runs to figure_data.npz
    python figures.py             # draws the figures from that file

``collect`` needs the runs of bench.py for the methods tree, hybrid_at_once and stream on the suites test,
fresh, test_dim, scan_test and scan_fresh, for tree and stream on the suite long, those of emulate.py on
scan_test and scan_fresh with ``--audit 0.02`` and on long with ``--audit 0.02 --relative``, and the timing
runs, made one at a time on an idle machine:

    python bench.py time tree,stream --jobs 1
    python bench.py time_dim tree,hybrid_neighbours,stream --jobs 1
"""
import os
import sys

import bench

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'figure_data.npz')
OUT = os.path.join(HERE, '..', 'docs', 'figures')

METHODS = {'stream': 'StreamGP', 'tree': 'GPTree, default', 'hybrid_at_once': 'GPTree with network and neighbours'}
COLOUR = {'stream': '#257de0', 'tree': '#f47230', 'hybrid_at_once': '#00b894'}
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
WINDOWS = 30
BATCH = 1000                 # the long streams are summarised in batches of this many points
LIMITS = (0.01, 0.001)       # relative errors that a prediction is counted as below


def edges(N, first=20):
    return np.unique(np.round(np.geomspace(first, N, WINDOWS + 1)).astype(int))


def curves(run, method):
    """Per window of the stream: RMS error, share of errors within 1% of the range, within one and two sigma,
    and the CRPS; errors and CRPS over the range of the target."""
    f = np.load(bench.path_of(run, method))
    e, sd, p = f['mu'] - f['y'], f['sd'], np.ptp(f['y'])
    z = e / np.maximum(sd, 1e-300)
    crps = sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    E = edges(len(e))
    return np.array([[np.sqrt(np.mean(e[a:b] ** 2)) / p, np.mean(np.abs(e[a:b]) <= 0.01 * p), np.mean(np.abs(z[a:b]) <= 1),
                      np.mean(np.abs(z[a:b]) <= 2), np.mean(crps[a:b]) / p] for a, b in zip(E[:-1], E[1:])], np.float32)


def batches(run, method):
    """Per batch of the stream: the shares of the predictions with a relative error below each of LIMITS."""
    f = np.load(bench.path_of(run, method))
    with np.errstate(divide='ignore'):
        relative = (np.abs(f['mu'] - f['y']) / np.abs(f['y'])).reshape(-1, BATCH)
    return np.array([(relative < limit).mean(1) for limit in LIMITS], np.float32).T


def collect():
    import emulate
    data = {}
    runs = [r for s in ('test', 'fresh', 'test_dim', 'scan_test', 'scan_fresh') for r in bench.suite(s) if r[4] in (11, 21)]
    for r in dict.fromkeys(runs):
        for m in METHODS:
            if os.path.exists(bench.path_of(r, m)):
                data['|'.join(('curve', r[0], r[1], m))] = curves(r, m)
    for r in bench.suite('scan_test') + bench.suite('scan_fresh'):
        for m in ('stream', 'tree'):
            f = np.load(emulate.path_of(r, m, 0.01, 0.02))
            E = edges(len(f['error']), 50)
            skipped, error = f['emulated'], f['error']
            data['|'.join(('emulate', r[0], r[1], m))] = np.array(
                [[skipped[a:b].mean(), (skipped[a:b] & (error[a:b] > 2)).sum(), skipped[a:b].sum()] for a, b in zip(E[:-1], E[1:])], np.float32)
    for r in bench.suite('long'):
        for m in ('stream', 'tree'):
            data['|'.join(('long', r[0], r[1], m))] = batches(r, m)
            f = np.load(emulate.path_of(r, m, 0.01, 0.02, relative=True))
            skipped, wrong = f['emulated'].reshape(-1, BATCH), (f['emulated'] & (f['error'] > 2)).reshape(-1, BATCH)
            data['|'.join(('long_emulate', r[0], r[1], m))] = np.array([skipped.mean(1), wrong.sum(1), skipped.sum(1)], np.float32).T
    for r in bench.suite('time'):
        for m in ('stream', 'tree'):
            f = np.load(bench.path_of(r, m))
            E = edges(len(f['tu']), 100)
            data['|'.join(('time', r[0], r[1], m))] = np.array(
                [[1e3 * f['tu'][a:b].mean(), 1e3 * f['tp'][a:b].mean()] for a, b in zip(E[:-1], E[1:])], np.float32)
    for r in bench.suite('time_dim'):
        for m in ('stream', 'tree', 'hybrid_neighbours'):
            f = np.load(bench.path_of(r, m))
            data['|'.join(('total', r[0], m))] = np.array([1e3 * f['tu'].mean(), 1e3 * f['tp'].mean()], np.float32)
    np.savez_compressed(DATA, **data)
    print(len(data), 'arrays in', DATA)


# -- drawing ------------------------------------------------------------------------------
def style(plt):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK, 'axes.labelcolor': MUTED, 'axes.titlesize': 9.5,
        'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.edgecolor': GRID, 'axes.linewidth': 0.8,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.major.size': 0, 'ytick.major.size': 0, 'xtick.minor.size': 0,
        'ytick.minor.size': 0, 'lines.linewidth': 1.8, 'lines.solid_capstyle': 'round', 'legend.frameon': False,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'figure.dpi': 100})


def centres(N, first=20, merge=1):
    E = edges(N, first)[::merge]
    return np.sqrt(E[:-1] * E[1:])


def merged(A, N, first=20, merge=2):
    """The means of ``merge`` windows at a time."""
    w = np.diff(edges(N, first))[:, None]
    k = len(A) // merge * merge
    return (A * w)[:k].reshape(-1, merge, A.shape[1]).sum(1) / w[:k].reshape(-1, merge, 1).sum(1)


def number(t, _=None):
    if 1e4 <= t < 1e6:
        return f'{t:,.0f}'.replace(',', ' ')
    return f'{t:g}' if 1e-3 <= t < 1e4 else f'$10^{{{int(round(np.log10(t)))}}}$'


def log_axis(ax, which, ticks=None):
    """A log axis with plain numbers, and with ticks at 1, 2 and 5 where it spans little."""
    from matplotlib.ticker import FuncFormatter
    axis = ax.xaxis if which == 'x' else ax.yaxis
    (ax.set_xscale if which == 'x' else ax.set_yscale)('log')
    ax.minorticks_off()
    lo, hi = ax.get_xlim() if which == 'x' else ax.get_ylim()
    if ticks is None and hi / lo < 300:
        ticks = [m * 10.0 ** k for k in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1) for m in (1, 2, 5)]
    if ticks is not None:
        axis.set_ticks([t for t in ticks if lo <= t <= hi])
    axis.set_major_formatter(FuncFormatter(number))
    (ax.set_xlim if which == 'x' else ax.set_ylim)(lo, hi)


def points_axis(ax, ticks=(30, 100, 300, 1000, 3000), label=True):
    log_axis(ax, 'x', ticks)
    if label:
        ax.set_xlabel('points processed')


def legend(fig, methods, y=0.985):
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=COLOUR[m], lw=2.2) for m in methods], [METHODS[m] for m in methods],
               loc='upper center', bbox_to_anchor=(0.5, y), ncol=len(methods), handlelength=1.6, columnspacing=2.2)


def caption(fig, text):
    fig.text(0.012, 0.012, text, ha='left', va='bottom', fontsize=8.5, color=MUTED)


STREAMS = {'uniform': 'uniform', 'walker': 'random walk', 'sweeping': 'sweeping', 'de': 'differential evolution',
           'nested': 'nested sampling', 'de_measured': 'differential evolution on a contour',
           'nested_measured': 'nested sampling on a contour', 'walker_measured': 'random walk on a contour'}
SCANS = ('de', 'nested', 'de_measured', 'nested_measured', 'walker_measured')


def name(target, stream, sep='\n'):
    t, _, d = target.partition(':')
    return f"{t.replace('_', ' ')}{f' ({d} inputs)' if d else ''}{sep}{STREAMS[stream]}"


def save(fig, file):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, file), dpi=150)
    print(file)


PANELS = [('ackley:6', 'uniform'), ('eft_signal_strength', 'uniform'), ('dilepton_spectrum', 'uniform'), ('hartmann:6', 'uniform'),
          ('loop_decay_width', 'de'), ('global_fit_loglike', 'nested_measured'), ('neutralino_mass', 'walker_measured'),
          ('eft_signal_strength', 'de'),
          ('step_ridge:20', 'uniform'), ('ackley:40', 'uniform'), ('rastrigin:4', 'uniform'), ('jet_spectrum', 'uniform')]
FIRST_FIT = 'With its default settings a tree makes its first fit at 100 points; until then both trees predict zero.'


def learning_curves(D, plt):
    fig, axes = plt.subplots(3, 4, figsize=(12.5, 8.8))
    for ax, (target, stream) in zip(axes.flat, PANELS):
        for m in ('hybrid_at_once', 'tree', 'stream'):
            ax.plot(centres(5000), 100 * D['|'.join(('curve', target, stream, m))][:, 0], color=COLOUR[m])
        ax.set_title(name(target, stream))
        points_axis(ax, label=ax in axes[-1])
        log_axis(ax, 'y')
    for ax in axes[:, 0]:
        ax.set_ylabel('error, % of the range')
    legend(fig, ('stream', 'tree', 'hybrid_at_once'))
    caption(fig, 'How fast a function is learned: RMS error of the predictions for new points, made before each is learned, '
                 'along the stream.\n' + FIRST_FIT)
    fig.tight_layout(rect=(0, 0.045, 1, 0.955), h_pad=1.6)
    save(fig, 'stream_gp_learning_curves.png')


def metrics(D, plt):
    panels = [('ackley:6', 'uniform'), ('eft_signal_strength', 'uniform'), ('loop_decay_width', 'de'), ('step_ridge:20', 'uniform')]
    rows = [(1, 'error below 1% of the range', None, (-0.03, 1.03)), (3, 'error within 2 sigma', 0.95, (0.55, 1.02)),
            (2, 'error within 1 sigma', 0.68, (0.3, 1.02))]
    fig, axes = plt.subplots(3, 4, figsize=(12.5, 7.4), sharex=True, sharey='row')
    for j, (target, stream) in enumerate(panels):
        for i, (column, label, reference, limits) in enumerate(rows):
            ax = axes[i, j]
            if reference:
                ax.axhline(reference, color=MUTED, lw=1.2, dashes=(6, 4), zorder=1)
            for m in ('hybrid_at_once', 'tree', 'stream'):
                ax.plot(centres(5000, merge=2), merged(D['|'.join(('curve', target, stream, m))], 5000)[:, column], color=COLOUR[m])
            ax.set_ylim(*limits)
            points_axis(ax, label=i == 2)
            if i == 0:
                ax.set_title(name(target, stream))
            if j == 0:
                ax.set_ylabel(label)
            if reference and j == 3:
                ax.annotate(f'{reference}', (1, reference), xycoords=('axes fraction', 'data'), xytext=(5, 0),
                            textcoords='offset points', color=MUTED, va='center', fontsize=8.5, annotation_clip=False)
    legend(fig, ('stream', 'tree', 'hybrid_at_once'))
    caption(fig, 'Accuracy and calibration along the stream, as the share of the predictions. '
                 'Dashed: the share that normally distributed errors give.\n' + FIRST_FIT)
    fig.tight_layout(rect=(0, 0.055, 0.98, 0.95))
    save(fig, 'stream_gp_metrics.png')


def emulator(D, plt):
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.7))
    keys = sorted({k.rsplit('|', 1)[0] for k in D if k.startswith('emulate|')})
    x = centres(5000, 50)
    for m in ('tree', 'stream'):
        A = np.array([D[f'{k}|{m}'] for k in keys])
        axes[0].plot(x, 100 * A[:, :, 0].mean(0), color=COLOUR[m])
        axes[1].plot(x, 100 * A[:, :, 1].sum(0) / np.maximum(A[:, :, 2].sum(0), 1), color=COLOUR[m])
        for ax, target, stream in ((axes[2], 'loop_decay_width', 'de'), (axes[3], 'global_fit_loglike', 'nested_measured')):
            ax.plot(x, 100 * D['|'.join(('emulate', target, stream, m))][:, 0], color=COLOUR[m])
            ax.set_title(name(target, stream))
    axes[0].set_title(f'All {len(keys)} scans\nevaluations skipped')
    axes[1].set_title(f'All {len(keys)} scans, skipped points\nwrong by more than 2 tolerances')
    for ax in axes:
        points_axis(ax, (100, 300, 1000, 3000))
    for ax in (axes[0], axes[2], axes[3]):
        ax.set_ylim(-3, 103); ax.set_ylabel('evaluations skipped, % of the points')
    axes[1].set_ylim(0, None); axes[1].set_ylabel('% of the skipped points')
    legend(fig, ('stream', 'tree'), y=1.0)
    caption(fig, 'Use as an emulator: a point is evaluated only if the predicted sigma is above a tolerance of 1% of the range '
                 'of the target. Of the other points 2% are evaluated as a check.')
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    save(fig, 'stream_gp_emulator.png')


def time(D, plt):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4))
    for i, (target, stream) in enumerate((('ackley:6', 'uniform'), ('relic_density', 'de'))):
        for j, part in enumerate(('Update', 'Prediction')):
            ax = axes[i, j]
            for m in ('tree', 'stream'):
                ax.plot(centres(100000, 100), D['|'.join(('time', target, stream, m))][:, j], color=COLOUR[m])
            ax.set_ylim(0, None)
            points_axis(ax, (100, 1000, 10000, 100000), label=i == 1)
            ax.set_title(f'{part} along a stream\n' + name(target, stream, ', '))
            ax.set_ylabel('milliseconds per point')
    dims = (6, 10, 20, 40)
    for j, part in enumerate(('Update', 'Prediction')):
        ax = axes[j, 2]
        for m, label in (('hybrid_neighbours', 'hybrid_at_once'), ('tree', 'tree'), ('stream', 'stream')):
            ax.plot(dims, [D[f'total|ackley:{d}|{m}'][j] for d in dims], color=COLOUR[label], marker='o', ms=5.5, mec='white', mew=1.2)
        log_axis(ax, 'x', dims)
        log_axis(ax, 'y', (0.1, 0.2, 0.5, 1, 2, 5, 10, 20))
        ax.set_title(f'{part} by number of inputs\nackley, uniform, mean over 3000 points')
        ax.set_ylabel('milliseconds per point')
    axes[1, 2].set_xlabel('number of inputs')
    legend(fig, ('stream', 'tree', 'hybrid_at_once'), y=0.995)
    caption(fig, 'Time per point on one core. Update: learning one point. Prediction: mean and sigma at one point. '
                 'The network of the tree is here trained by one step per update.')
    fig.tight_layout(rect=(0, 0.04, 1, 0.945), h_pad=1.6)
    save(fig, 'stream_gp_time.png')


LONG_TARGETS = ('eft_signal_strength', 'dilepton_spectrum', 'active_peaks:10', 'ackley:6')


def long_streams(D, plt, column):
    limit = f'{100 * LIMITS[column]:g}%'
    fig, axes = plt.subplots(3, 4, figsize=(12.5, 7.8), sharex=True, sharey=True)
    x = BATCH * np.arange(1, 101)
    for i, stream in enumerate(('uniform', 'walker', 'de')):
        for j, target in enumerate(LONG_TARGETS):
            ax = axes[i, j]
            for m in ('tree', 'stream'):
                ax.plot(x, 100 * D['|'.join(('long', target, stream, m))][:, column], color=COLOUR[m], lw=1.6)
            ax.set_title(name(target, stream))
            ax.set_ylim(-3, 103)
            points_axis(ax, (1000, 10000, 100000), label=i == 2)
            if j == 0:
                ax.set_ylabel('% of the predictions')
    legend(fig, ('stream', 'tree'))
    caption(fig, f'Streams of 100 000 points: the share of the predictions with a relative error below {limit}, in batches of 1000 points. '
                 'A point is predicted before it is learned.\n'
                 'A differential evolution that has converged starts again from a new random population, which gives the drops.')
    fig.tight_layout(rect=(0, 0.05, 1, 0.95), h_pad=1.6)
    save(fig, f"stream_gp_long_{limit.replace('.', '').replace('%', 'pct')}.png")


def long_emulator(D, plt):
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.7))
    keys = sorted({k.rsplit('|', 1)[0] for k in D if k.startswith('long_emulate|')})
    x = BATCH * np.arange(1, 101)
    for m in ('tree', 'stream'):
        A = np.array([D[f'{k}|{m}'] for k in keys])
        axes[0].plot(x, 100 * A[:, :, 0].mean(0), color=COLOUR[m], lw=1.6)
        axes[1].plot(x, 100 * A[:, :, 1].sum(0) / np.maximum(A[:, :, 2].sum(0), 1), color=COLOUR[m], lw=1.6)
        for ax, target, stream in ((axes[2], 'dilepton_spectrum', 'de'), (axes[3], 'ackley:6', 'de')):
            ax.plot(x, 100 * D['|'.join(('long_emulate', target, stream, m))][:, 0], color=COLOUR[m], lw=1.6)
            ax.set_title(name(target, stream))
    axes[0].set_title(f'All {len(keys)} streams\nevaluations skipped')
    axes[1].set_title(f'All {len(keys)} streams, skipped points\nwith a relative error above 2%')
    for ax in axes:
        points_axis(ax, (1000, 10000, 100000))
    for ax in (axes[0], axes[2], axes[3]):
        ax.set_ylim(-3, 103); ax.set_ylabel('evaluations skipped, % of the points')
    axes[1].set_ylim(0, None); axes[1].set_ylabel('% of the skipped points')
    legend(fig, ('stream', 'tree'), y=1.0)
    caption(fig, 'Use as an emulator over 100 000 points, in batches of 1000: a point is evaluated only if the predicted sigma is above 1% '
                 'of the predicted value. Of the other points 2% are evaluated as a check.')
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    save(fig, 'stream_gp_long_emulator.png')


def overview(D, plt):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.0))
    late = lambda key: 100 * np.sqrt(np.mean(D[key][-7:, 0] ** 2))
    keys = [k for k in D if k.startswith('curve|') and k.endswith('|stream')]
    tree = lambda k: k.replace('|stream', '|tree')

    ax, low, below = axes[0], 1e-6, []
    for scans, face in ((False, 'white'), (True, INK)):
        K = [k for k in keys if (k.split('|')[2] in SCANS) == scans]
        x, y = np.array([late(tree(k)) for k in K]), np.array([late(k) for k in K])
        ax.scatter(x[y >= low], y[y >= low], s=15, facecolor=face, edgecolor=INK, linewidth=0.7, zorder=3,
                   label=f"{'scanner streams' if scans else 'other streams'} ({len(K)} runs)")
        ax.scatter(x[y < low], np.full((y < low).sum(), 1.6 * low), s=22, marker='v', facecolor=face, edgecolor=INK, linewidth=0.7, zorder=3)
        below += list(zip(x[y < low], y[y < low]))
    if below:       # the runs below the axis, with their errors in one label
        errors = ' and '.join(number(10.0 ** np.round(np.log10(b))) for _, b in sorted(below, key=lambda p: -p[1]))
        ax.annotate('at ' + errors, (max(a for a, _ in below), 1.6 * low), xytext=(6, -2), textcoords='offset points', color=MUTED, fontsize=8)
    ax.plot((low, 40), (low, 40), color=MUTED, lw=1.2, dashes=(6, 4), zorder=1)
    ax.set_xlim(low, 40); ax.set_ylim(low, 40)
    log_axis(ax, 'x', (1e-4, 1e-2, 1)); log_axis(ax, 'y', (1e-6, 1e-4, 1e-2, 1))
    ax.set_xlabel('GPTree (default), % of the range'); ax.set_ylabel('StreamGP, % of the range')
    ax.annotate('below the line:\nStreamGP more accurate', (0.97, 0.12), xycoords='axes fraction', ha='right', color=MUTED, fontsize=8)
    ax.set_title('Error over the last quarter\nof each stream')
    ax.legend(loc='upper left', handletextpad=0.1, borderaxespad=0.2, fontsize=8)

    ax = axes[1]
    ratios = np.array([D[k][:, 0] / D[tree(k)][:, 0] for k in keys])
    q25, q50, q75 = np.percentile(ratios, [25, 50, 75], axis=0)
    ax.fill_between(centres(5000), q25, q75, color='#b6d5f8', lw=0, zorder=2)
    ax.plot(centres(5000), q50, color=COLOUR['stream'], zorder=3)
    ax.axhline(1, color=MUTED, lw=1.2, dashes=(6, 4), zorder=1)
    ax.set_ylim(0.02, 1.6)
    points_axis(ax); log_axis(ax, 'y', (0.02, 0.05, 0.1, 0.2, 0.5, 1))
    ax.set_ylabel('error of StreamGP / error of GPTree')
    ax.set_title(f'Error relative to GPTree: median\nof {len(keys)} runs and their middle half')

    for ax, limit in ((axes[2], 0.01), (axes[3], 0.001)):
        for m in ('tree', 'stream'):
            A = np.array([merged(D[k.replace('|stream', '|' + m)], 5000)[:, 0] for k in keys])
            ax.plot(centres(5000, merge=2), 100 * (A <= limit).mean(0), color=COLOUR[m])
        ax.set_ylim(-2, 100)
        points_axis(ax)
        ax.set_ylabel('% of the runs')
        ax.set_title(f'Runs with an error below\n{100 * limit:g}% of the range')
    fig.legend([Line2D([], [], color=COLOUR[m], lw=2.2) for m in ('stream', 'tree')], [METHODS[m] for m in ('stream', 'tree')],
               loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.6, columnspacing=2.2)
    caption(fig, f'All {len(keys)} runs of 5000 points on held-out and fresh targets. Errors are RMS errors of the predictions for new points. '
                 + FIRST_FIT.split(';')[0] + '.')
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    save(fig, 'stream_gp_overview.png')


def algorithm(plt):
    """A chart of what StreamGP does with one point of the stream."""
    from matplotlib.patches import FancyBboxPatch
    W, H = 141, 59
    fig = plt.figure(figsize=(12.5, 12.5 * H / W))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    plain, learned, edge, blue = '#f3f3f3', '#dcebfd', '#bdbdbd', COLOUR['stream']

    def box(x0, x1, y0, y1, title, text='', fill=plain):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=1.2', fc=fill, ec=edge, lw=0.8))
        ax.text((x0 + x1) / 2, y1 - 1.8, title, ha='center', va='top', fontweight='bold', fontsize=9.5)
        ax.text((x0 + x1) / 2, y1 - 5.4, text, ha='center', va='top', fontsize=8.5, linespacing=1.4)

    def arrow(start, end, colour=MUTED):
        ax.annotate('', end, start, arrowprops=dict(arrowstyle='-|>', color=colour, lw=1.3, shrinkA=0, shrinkB=0, mutation_scale=11))

    def line(*points):
        ax.plot(*zip(*points), color=blue, lw=1.3, solid_capstyle='butt', solid_joinstyle='miter')

    def note(x, y, text, **kw):
        ax.text(x, y, text, fontsize=8.5, color=MUTED, linespacing=1.4, va='center', **kw)

    ax.text(2, 56.3, 'StreamGP: what happens with each point of the stream', fontsize=11, fontweight='bold', va='center')
    ax.text(2, 52, '1  Predict at the point x', fontsize=9.5, fontweight='bold', va='center')
    box(2, 20, 32, 46, 'Memory', 'every point so far:\ninputs, value, noise')
    box(25, 43, 32, 46, 'Neighbours', 'the 64 stored points\nnearest to x')
    box(48, 88, 24, 50, 'Three small GPs on the neighbours', fill='white')
    for k, text in enumerate(('Matern 3/2 kernel on the values', 'Matern 5/2 kernel on the values', 'Matern 5/2 kernel on the values minus the network')):
        y = 39.6 - 6.6 * k
        ax.add_patch(FancyBboxPatch((50, y), 36, 5.2, boxstyle='round,pad=0,rounding_size=0.8', fc=learned, ec=edge, lw=0.8))
        ax.text(68, y + 2.6, text, ha='center', va='center', fontsize=8.5)
    box(93, 109, 32, 46, 'Mixture', 'each GP weighted\nby how well it fits\nthe neighbours')
    box(114, 128, 32, 46, 'Sigma', 'scaled to the\nlast errors', fill=learned)
    for x0, x1 in ((20, 25), (43, 48), (88, 93), (109, 114), (128, 131)):
        arrow((x0, 39), (x1, 39))
    ax.text(131.6, 39, 'mean,\nsigma', fontsize=9.5, fontweight='bold', va='center', linespacing=1.3)
    box(48, 88, 10, 18.5, 'Network', '3 layers of 48 units: the large-scale shape', fill=learned)
    arrow((68, 18.5), (68, 24))

    box(2, 38, 3, 19, '2  Learn, when the true value y arrives',
        'The prediction was made before y was known.\nIts error trains what all points share (blue).\nThe point goes into the memory.')
    arrow((11, 19), (11, 32), blue)
    note(12.5, 25.5, 'the point is stored')
    arrow((38, 15), (48, 15), blue)
    note(43, 11.4, 'a step per\n1 to 6 points', ha='center')
    line((38, 6), (121, 6))
    line((91, 6), (91, 28))
    arrow((91, 28), (88, 28), blue)
    note(92.5, 15.5, 'the kernels: one step per\n8 points, along the gradient\nof the log density that the\nprediction gave y')
    arrow((121, 6), (121, 32), blue)
    note(122.5, 15.5, 'the scale\nof sigma')
    save(fig, 'stream_gp_algorithm.png')


def main():
    if sys.argv[1:] == ['collect']:
        return collect()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)
    algorithm(plt)
    D = np.load(DATA)
    for draw in (overview, learning_curves, metrics, emulator, time, long_emulator):
        draw(D, plt)
    for column in range(len(LIMITS)):
        long_streams(D, plt, column)


if __name__ == '__main__':
    main()
