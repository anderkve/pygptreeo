"""Figures on the noise floor and on the short fits of the search (NOTES.md,
"Targets over many decades").

    python plot_noise_floor.py      # figures in plots/, a few minutes on 4 cores

"Lowered" is the model without the floor: no jitter on the noise variance and
a lower bound of exp(-25) for the noise of the same size, where the search has
1e-8 and exp(-9). The second step of the search on SRSD i.39.11 is rerun with
both.
"""
import copy

import numpy as np
from scipy.optimize import minimize

import gpholes
import run_baseline
from gpholes import LOG_BOUNDS, Model, free
from make_plots import AXIS, BLUE, GRAY, INK, INK2, ORANGE, RING, plt, save, title

FLOOR = np.sqrt(np.exp(-18) + 1e-8)     # the smallest noise of the same size, in units of the spread
LEADS = '(1 + ?/x1)^?*x2*H(x3) + x2*H(x3)'      # the candidate of the second step that leads to the formula


def set_floor(lowered):
    """The noise of the same size as the search has it, or without its floor."""
    low, jitter = (-25, 0.0) if lowered else (-9, 1e-8)
    LOG_BOUNDS['noise'] = LOG_BOUNDS['outside'] = (low, 1)

    def noise(self, n, w):
        s2 = np.exp(2 * self.hyp[1:])
        var = s2[0] + jitter + s2[2] * w[1] * np.ones(n)
        return var + s2[1] * w[0] if self.warp else var

    Model.noise = noise


def problem(which, name, seed=0):
    """The inputs, the targets in units of their spread, and that spread."""
    for nm, _, sd, X, y, ystd, _, _ in run_baseline.problems(which):
        if (nm, sd) == (name, seed):
            return X, y, ystd


# --- 1. The floor against the noise of the data ---------------------------------

def fig_floor():
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 1.5], hspace=0.12, wspace=0.22,
                                              left=0.08, right=0.98, top=0.83, bottom=0.09))
    for col, (name, decades) in enumerate((('bonus.20', '7.6'), ('bonus.7', '1.9'))):
        _, y, _ = problem('srsd2', name)
        size = np.sort(np.abs(y))
        rank = np.arange(1, len(y) + 1)
        data = 0.01 * size                          # the noise of the data: 1% of each target
        model = np.sqrt(FLOOR ** 2 + data ** 2)     # the smallest noise the model can give that point
        lost = np.log(model / data) - 0.5 + 0.5 * (data / model) ** 2
        ax = axes[0, col]
        ax.semilogy(rank, size, color=GRAY, lw=1.5, label='target')
        ax.semilogy(rank, model, color=ORANGE, lw=2, label='smallest noise the model can assume')
        ax.semilogy(rank, data, color=BLUE, lw=2, label='noise in the data: 1% of the target')
        ax.set_ylim(1e-10, 30)
        ax.grid(axis='y')
        ax.set_title(f"SRSD {name}: targets over {decades} decades", fontsize=9.5, loc='left', color=INK)
        below = np.mean(size < FLOOR)
        ax.text(0.98, 0.05, f"{below:.0%} of the targets are smaller\nthan the floor of the noise",
                transform=ax.transAxes, ha='right', va='bottom', color=INK2)
        if col == 0:
            ax.set_ylabel('size, in units of the spread of the targets')
            ax.annotate('floor: 1.6e-4', (8, FLOOR), (8, FLOOR * 12), color=INK, va='bottom',
                        arrowprops=dict(arrowstyle='-', color=AXIS, lw=0.75))
            ax.legend(loc='upper left', fontsize=8.5)
        ax = axes[1, col]
        ax.fill_between(rank, lost, color=ORANGE, alpha=0.35, lw=0)
        ax.plot(rank, lost, color=ORANGE, lw=1.5)
        ax.set_ylim(0, 14)
        ax.grid(axis='y')
        ax.set_xlabel('the 100 points, from the smallest target to the largest')
        ax.text(0.98, 0.9, f"lost in all: {lost.sum():.0f}", transform=ax.transAxes, ha='right', va='top',
                color=INK, fontweight='bold')
        if col == 0:
            ax.set_ylabel('log likelihood lost\nat the point')
    title(fig, 'The noise that the model can assume has a floor, and small targets lie below it',
          'For a small target the model must assume noise far larger than the 1% that the data have, so the '
          'right formula\nis not rewarded for fitting it. Each factor of e between the two curves costs 1 in the '
          'log likelihood.')
    save(fig, 'noise_floor.png')


# --- 2 to 4. One step of the search on SRSD i.39.11 -----------------------------

class Stop(Exception):
    pass


def second_step(X, y, ystd):
    """The second step of the search: for each structure its best short fit,
    whether the search gave it a full fit, and its full fit. Also the model
    before the step, the candidate LEADS as the search made it, and its data."""
    calls, found = [], {}

    class Capture:
        def __init__(self, *a, **k):
            self.pool = Pool(*a, **k)

        def __enter__(self):
            self.pool.__enter__()
            return self

        def __exit__(self, *a):
            return self.pool.__exit__(*a)

        def map(self, func, args, chunksize=None):
            args = list(args)
            out = self.pool.map(func, args, chunksize)
            calls.append((args, out))
            if len(calls) == 2:                 # the full fits of the first step
                found['before'] = max(out, key=lambda m: m.score)
            if len(calls) == 4:                 # the full fits of the second step
                best = {}
                for a, m in zip(*calls[2]):
                    if m.key() not in best or m.score0 > best[m.key()][0].score0:
                        best[m.key()] = (m, a)
                chosen = {id(a[0]) for a in args}
                full = self.pool.map(gpholes._full, [(m, a[1], a[2]) for m, a in best.values()])
                found['rows'] = [(key, m.score0, id(m) in chosen, f.score)
                                 for (key, (m, a)), f in zip(best.items(), full)]
                found['leads'] = best[LEADS][1]
                raise Stop
            return out

    Pool, gpholes.Pool = gpholes.Pool, Capture
    try:
        gpholes.search(X, y, y_scale=ystd, seed=0, verbose=False)
    except Stop:
        pass
    finally:
        gpholes.Pool = Pool
    return found


def path(model, X, y, w, short=gpholes.QUICK, full=300):
    """The log evidence and the relative noise after each iteration of the
    short fit of a candidate and of the full fit that follows it."""
    m = copy.deepcopy(model).rescale(X, y, w)
    out = []
    for maxiter in (short, full):
        slots = m.slots()
        cache = [dict(free_a=free(t.factors), free_u=free(t.feats or [])) for t in m.terms]
        lo, hi = np.array([s[2] for s in slots]).T
        steps = [np.clip([s[0][s[1]] for s in slots], lo, hi)]
        best = minimize(m.nll_grad, steps[0], args=(X, y, slots, w, cache), jac=True, method='L-BFGS-B',
                        bounds=list(zip(lo, hi)), options={'maxiter': maxiter},
                        callback=lambda p: steps.append(p.copy()))
        relative = [s[3] for s in slots].index('relative')
        out += [(-m.nll_grad(p, X, y, slots, w, cache)[0], np.exp(p[relative])) for p in steps[bool(out):]]
        for v, s in zip(best.x, slots):
            s[0][s[1]] = v
    return np.array(out)


def fig_relative(before, after, X, y):
    """What the model before the step and the candidate after a full fit make of the targets."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True,
                             gridspec_kw=dict(wspace=0.08, left=0.08, right=0.98, top=0.74, bottom=0.13))
    for ax, m, label in zip(axes, (before, after), ('The model before the step', 'The candidate, after a full fit')):
        m.condition(X, y)
        ratio, sigma = m.predict(X) / y, np.exp(m.hyp[3])
        ax.axhspan(1 - sigma, 1 + sigma, color=BLUE, alpha=0.12, lw=0)
        ax.axhline(1, color=AXIS, lw=0.75)
        ax.semilogx(np.abs(y), ratio, 'o', color=BLUE, ms=5.5, **RING)
        ax.set_ylim(0.3, 1.7)
        ax.grid(axis='y')
        ax.set_xlabel('target, in units of the spread of the targets')
        ax.set_title(f"{label}\n{m.key()}", fontsize=9, loc='left', color=INK)
        ax.text(0.98, 0.95, f"relative noise that the fit assumes: {sigma:.0%}\nscore {m.score:.0f}",
                transform=ax.transAxes, ha='right', va='top', color=INK)
    axes[0].set_ylabel('prediction of the model / target')
    title(fig, 'A model that is not yet right explains its misfit as relative noise',
          'SRSD i.39.11, each point one of the 100 targets. The band is the relative noise that the fit assumes. '
          'With the right\nfactor in place the misfit goes, and the noise can come down to the 1% of the data.')
    save(fig, 'noise_floor_relative.png')


def ordinal(n):
    return f"{n}{'th' if 10 < n % 100 < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def fig_candidates(steps):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.0), sharey=True,
                             gridspec_kw=dict(wspace=0.08, left=0.08, right=0.98, top=0.70, bottom=0.12))
    for ax, (label, rows) in zip(axes, steps.items()):
        short = np.array([r[1] for r in rows])
        chosen = np.array([r[2] for r in rows])
        full = np.array([r[3] for r in rows])
        leads = np.array([r[0] == LEADS for r in rows])
        cut = np.sort(short)[-12]
        ax.axvline(cut, color=AXIS, lw=0.75, ls=(0, (4, 3)))
        ax.plot(short[~chosen & ~leads], full[~chosen & ~leads], 'o', mfc='white', mec=GRAY, mew=1.2, ms=5.5,
                label='no full fit in the search')
        ax.plot(short[chosen & ~leads], full[chosen & ~leads], 'o', color=BLUE, ms=6.5, **RING,
                label='given a full fit by the search')
        ax.plot(short[leads], full[leads], 'o', color=ORANGE, ms=9, **RING,
                label='the candidate that leads to the formula')
        rank = int((short > short[leads][0]).sum()) + 1
        ax.annotate(f"{ordinal(rank)} best short fit of {len(rows)}:\n"
                    f"{'gets a' if chosen[leads][0] else 'no'} full fit",
                    (short[leads][0], full[leads][0]), (-12, -6), textcoords='offset points', ha='right',
                    va='top', color=INK)
        ax.set_xlim(cut - 75, short.max() + 8)
        ax.set_ylim(150, 600)
        ax.grid(axis='y')
        ax.set_xlabel('score after the short fit of 20 iterations')
        ax.set_title(label, fontsize=9.5, loc='left', color=INK)
        ax.text(cut + 1.5, 160, 'the 12 best\nshort fits', color=INK2, va='bottom', fontsize=8)
    axes[0].set_ylabel('score after a full fit')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(0.07, 0.81), ncol=3,
               fontsize=8.5, columnspacing=1.5, handletextpad=0.4)
    title(fig, 'The short fit decides which candidates get a full fit',
          'The second step of the search on SRSD i.39.11: each point is one candidate structure. The search '
          'gives a full fit to the\n12 with the best short fits, and to the 3 best of each function around the '
          'expression. A few candidates are worth 250 more\nthan the rest. With the floor lowered none of them '
          'gets a full fit.')
    save(fig, 'noise_floor_candidates.png')


def fig_path(paths):
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 6.2), sharex=True,
                             gridspec_kw=dict(hspace=0.12, left=0.11, right=0.86, top=0.80, bottom=0.09))
    for (label, p), color in zip(paths.items(), (ORANGE, BLUE)):
        p = p[:121]
        it = np.arange(len(p))
        stuck = len(p) < 3              # the first step of the fit failed
        axes[0].plot(it, p[:, 0], 'o-' if stuck else '-', color=color, lw=2, ms=8, label=label, **RING)
        axes[1].semilogy(it, 100 * p[:, 1], 'o-' if stuck else '-', color=color, lw=2, ms=8, label=label, **RING)
        axes[0].annotate(label + (':\nthe fit stops at its first step' if stuck else ''), (it[-1], p[-1, 0]),
                         (10, 62) if stuck else (7, 0), textcoords='offset points', va='center', color=INK,
                         fontsize=8.5, arrowprops=dict(arrowstyle='-', color=AXIS, lw=0.75) if stuck else None)
    for ax in axes:
        ax.axvline(gpholes.QUICK, color=AXIS, lw=0.75, ls=(0, (4, 3)))
        ax.grid(axis='y')
    axes[0].text(gpholes.QUICK + 1.5, 455, 'the short fit\nends here', color=INK2, va='bottom', fontsize=8)
    axes[0].set_ylabel('log evidence')
    axes[1].set_ylabel('relative noise that the fit assumes, %')
    axes[1].set_yticks([1, 3, 10, 30], ['1', '3', '10', '30'])
    axes[1].set_xlabel('iteration of the fit')
    axes[1].legend(loc='upper right', fontsize=8.5)
    title(fig, 'The evidence of the right candidate rises late in its fit, or not at all',
          'The fit of the candidate that leads to the formula, SRSD i.39.11. It starts at the relative noise of '
          'the model\nit was made from and has to bring it down to 1%. With the floor lowered, a trial step '
          'gives a covariance\nmatrix that cannot be factorised, and the fit gives up.')
    save(fig, 'noise_floor_path.png')


if __name__ == '__main__':
    fig_floor()
    X, y, ystd = problem('srsd', 'i.39.11')
    steps, paths = {}, {}
    for label, lowered in (('The floor as it is', False), ('The floor lowered', True)):
        set_floor(lowered)
        found = second_step(X, y, ystd)
        steps[label] = found['rows']
        model, _, (z, w) = found['leads']
        paths[label.lower().replace('the ', '')] = path(model, X, z, w)
        if not lowered:
            after = gpholes._full((gpholes._quick((copy.deepcopy(model), X, (z, w))), X, (z, w)))
            fig_relative(found['before'], after, X, z)
    fig_candidates(steps)
    fig_path(paths)
