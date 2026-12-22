"""StreamGP: online regression with one memory of points, three competing kernels and a small network.

A prediction is conditioned on the stored points nearest to the query. No
factorisation is kept, so the kernels and the network can change at any time
without refitting anything. The method is described in README.md.
"""
from collections import deque

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs, dtrtri

from nearest import NearestPoints
from network import Network

ROOT3, ROOT5 = np.sqrt(3.0), np.sqrt(5.0)

# The kernels: the smoothness of the Matern kernel, and whether it models the residual of the network
KERNELS = ((1.5, False), (2.5, False), (2.5, True))

GATE_FIT, GATE_PAST = 0.2, 0.3   # weights of the two scores that decide between the kernels
PRIOR = 0.02                     # keeps the length scales from falling far below the distance of the neighbours
BATCH = 8                        # points per step of the kernels
FIRST_POINTS = 10                # nothing is learned before this many points
WARM_UP = 200                    # up to here the kernels are trained on three stored points per new one, and
REPLAY_UNTIL = 1000              # up to here on one
GRID_AT = (15, 40, 100, 190)     # numbers of points at which the scale and the noise of the kernels are looked for on a grid
GRID_SCALES, GRID_NOISES = (0.25, 0.5, 1.0, 2.0, 4.0), (1e-6, 1e-3, 0.03, 0.3)
NETWORK_EVERY = 6                # points per step of the network
FAR_WINDOW, FAR_LEAST = 200, 20  # the growth of sigma away from the points is learned from the last predictions
                                 # made there, this many, and there is none before the second number


class RunningStep:
    """The momentum of a gradient over the root of its mean square, with one mean square for all entries."""

    def __init__(self, shape=()):
        self.g, self.v, self.t = np.zeros(shape), 0.0, 0

    def __call__(self, g, square):
        self.t += 1
        self.g = 0.9 * self.g + 0.1 * g
        self.v = 0.99 * self.v + 0.01 * square
        return (self.g / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.99 ** self.t)) + 1e-12)


class Kernel:
    """A Matern kernel of the distance ``|(x - x') L|``, with ``L`` a full matrix.

    ``L``, a noise term and the scale of the declared noise are learned from the
    predictions of new points. The amplitude has a closed form at every query.
    """

    def __init__(self, d, smoothness, on_residual, rate=0.03):
        self.root = ROOT3 if smoothness == 1.5 else ROOT5
        self.on_residual, self.rate = on_residual, rate
        self.L = np.eye(d)
        self.log_noise = np.log(1e-6)
        self.log_amplitude = 0.0         # turns the declared noise variances into units of the kernel
        self.metric_step, self.noise_step, self.amplitude_step = RunningStep((d, d)), RunningStep(), RunningStep()

    def condition(self, X, y, noise, least):
        """The GP of the points ``X``, relative to the query, and ``y``.

        Returns its prediction, the log density of the points when each is left
        out in turn, and what the gradient needs. ``least`` is the smallest
        variance that is told from a constant function.
        """
        m = len(y)
        Z = X @ self.L
        G = Z @ Z.T
        q = G.diagonal().copy()
        r2 = q[:, None] + q - 2 * G
        s, sq = self.root * np.sqrt(np.maximum(r2, 0, out=r2)), self.root * np.sqrt(q)
        e, eq = np.exp(-s), np.exp(-sq)
        if self.root == ROOT3:
            R, k = (1 + s) * e, (1 + sq) * eq
        else:
            R, k = (1 + s + s * s / 3) * e, (1 + sq + sq * sq / 3) * eq
        own_noise = np.exp(self.log_noise)
        noise = noise * np.exp(-self.log_amplitude)
        diagonal, failed = 1 + own_noise + noise, True
        while failed:
            R.flat[::m + 1] = diagonal
            C, failed = dpotrf(R, lower=1)
            diagonal = diagonal + 1e-6

        # Kriging with an unknown constant mean
        one, a, b = dpotrs(C, np.column_stack((np.ones(m), y, k)), lower=1)[0].T
        sum_one = one.sum()
        mean = a.sum() / sum_one
        a = a - mean * one
        u = (1 - k @ one) / sum_one
        b = b + u * one                                          # the weights of the prediction
        chi2 = max(y @ a, m * least)
        amplitude = chi2 / max(m - 1, 1)
        v = max(1 - k @ b + u, 1e-12) + own_noise

        Ci = dtrtri(C, lower=1)[0]
        p = np.maximum((Ci * Ci).sum(0) - one * one / sum_one, 1e-300)
        left_out = 0.5 * np.log(p / amplitude).sum() - 0.5 * (a * a / p).sum() / amplitude
        return dict(mean=mean + k @ a, var=amplitude * v, score=left_out,
                    Z=Z, s=s, e=e, sq=sq, eq=eq, a=a, b=b, v=v, chi2=chi2, noise=noise)

    def gradient(self, f, y):
        """The gradient of -log p(y) of the Student t density that ``f`` predicts, by ``S`` in the change
        ``L (1 + S)`` of the metric and by the logs of the noise and of the amplitude."""
        a, b, v, Z, m = f['a'], f['b'], f['v'], f['Z'], len(f['a'])
        error = (y - f['mean']) / v
        c = a - b * error
        w = (m + 1) / (f['chi2'] + error ** 2 * v)
        # -log p(y) changes with the correlations by W between the points and by Wq with the query
        W = (np.column_stack((b, c, a)) * (1 / v, -w, m / f['chi2'])) @ np.vstack((b, c, a))
        Wq = -b / v - c * error * w
        on_diagonal = W.diagonal()
        noise = 0.5 * np.exp(self.log_noise) * (on_diagonal.sum() + 1 / v - error ** 2 * w)
        amplitude = -0.5 * (on_diagonal @ f['noise'])
        # The derivatives of the correlations by the squared distance
        if self.root == ROOT3:
            H, Hq = -1.5 * f['e'], -1.5 * f['eq']
        else:
            H, Hq = (-5 / 6) * (1 + f['s']) * f['e'], (-5 / 6) * (1 + f['sq']) * f['eq']
        W = W * H
        metric = 2 * ((Z * (W.sum(1) + Wq * Hq + 0.5 * PRIOR / m)[:, None]).T @ Z - Z.T @ (W @ Z))
        return metric, noise, amplitude

    def learn(self, metric, noise, amplitude):
        S = -self.rate * self.metric_step(metric, np.mean(np.diag(metric) ** 2))
        S *= min(1.0, 0.3 / max(np.abs(S).sum(1).max(), 1e-12))
        self.L = self.L + self.L @ S
        self.log_noise = np.clip(self.log_noise - 2 * self.rate * self.noise_step(noise, noise ** 2), np.log(1e-10), np.log(0.5))
        self.log_amplitude -= 2 * self.rate * self.amplitude_step(amplitude, amplitude ** 2 + 1e-4)


class StreamGP:
    """Online regression of one output, one point at a time.

    Parameters
    ----------
    d : int
        Number of inputs.
    n_neighbours : int
        Number of stored points a prediction is conditioned on.
    noise_is_real : bool
        Whether the targets have the noise that is declared for them. If so, it is
        taken out of the errors that sigma is calibrated on, and sigma is that of
        the function. Otherwise sigma covers the observed values.
    """

    def __init__(self, d, n_neighbours=64, noise_is_real=False, kernels=KERNELS, seed=0):
        self.d, self.n_neighbours, self.noise_is_real = d, n_neighbours, noise_is_real
        self.rng = np.random.RandomState(seed)
        self.kernels = [Kernel(d, *k) for k in kernels]
        self.on_residual = np.array([k.on_residual for k in self.kernels])
        self.network = Network(d, self.rng) if self.on_residual.any() else None
        K = len(self.kernels)
        self.share = np.ones(K) / K        # how much each kernel has been used lately
        self.pending, self.n_pending = [], 0    # the gradients since the last step of the kernels

        self.n = 0
        self.X, self.y, self.noise = np.empty((64, d)), np.empty(64), np.empty(64)
        # How each kernel predicted each point when it arrived: the log density, less that of the
        # best kernel, and the squared error over the predicted variance
        self.scores, self.errors = np.empty((64, K)), np.empty((64, K))
        self.spread = 1.0                  # the variance of the targets
        self.low, self.high = np.inf, -np.inf      # and their range
        self.nearest, self.metric_changed = NearestPoints(d), True
        self.far, self.slope = deque(maxlen=FAR_WINDOW), 0.0     # the predictions made away from the points, and the growth of sigma
        self.last = None                   # the last prediction, which `update` can use again

    # -- prediction ---------------------------------------------------------------------
    def predict(self, x):
        """The mean and the standard deviation at ``x``, an array of ``d`` inputs."""
        x = np.asarray(x, float)
        if self.n < 3:
            return (self.y[:self.n].mean() if self.n else 0.0), np.sqrt(self.spread)
        f = self._predict(x)
        self.last = self.n, x.copy(), f
        return f['mean'], f['sigma'] * (1 + self.slope * f['beyond'])

    def _predict(self, x):
        """The mixture of the kernels at ``x`` with its calibrated sigma, and how far ``x`` lies beyond its neighbours."""
        f = self._condition(x)
        # The sigma of each kernel covers 68% of the errors it made at the neighbours when they arrived
        errors = self.errors[f['i']][:, f['used']]
        k = int(0.68 * len(errors))
        factor = np.maximum(np.partition(errors, k, axis=0)[k], 1e-3)
        f['sigma'] = np.sqrt(f['w'] @ (f['vars'] * factor + (f['means'] - f['mean']) ** 2))
        f['beyond'] = max(self.nearest.distance_from_centre(x, f['i']) - 1, 0.0)
        return f

    def _condition(self, x, skip=None):
        """The predictions of the kernels from the neighbours of ``x``, and their mixture."""
        i = self._neighbours(x, skip)
        m = len(i)
        X, y, noise = self.X[i], self.y[i], self.noise[i] / self.spread
        ready = self.network is not None and self.network.scale is not None
        g = self.network(np.vstack((X, x))) if ready else np.zeros(m + 1)
        used = np.flatnonzero(~self.on_residual | ready)
        offset = np.where(self.on_residual, g[-1], 0.0)[used]
        fits = [self.kernels[k].condition(X - x, y - g[:-1] if self.on_residual[k] else y, noise, 1e-14 * self.spread) for k in used]
        # A kernel with long length scales extrapolates without limit: no more than one range beyond the targets seen
        mean = np.clip(np.array([f['mean'] for f in fits]) + offset, 2 * self.low - self.high, 2 * self.high - self.low)
        var = np.array([f['var'] for f in fits])
        fit = np.array([f['score'] for f in fits])
        # The weights: how well a kernel describes the neighbours, and how well it predicted the nearer half of them
        total = GATE_FIT * fit + GATE_PAST * self.scores[i[m // 2:]].sum(0)[used]
        w = np.exp(total - total.max())
        w /= w.sum()
        return dict(i=i, used=used, fits=fits, offset=offset, means=mean, vars=var, fit=fit, w=w, mean=w @ mean)

    def _neighbours(self, x, skip):
        """The points nearest to ``x`` in the average of the kernels' metrics, the furthest first."""
        if self.metric_changed:
            self.metric_changed = False
            M = sum((0.5 * s + 0.5 / len(self.kernels)) * k.L @ k.L.T / np.sum(k.L ** 2) for s, k in zip(self.share, self.kernels))
            if self.nearest.is_outdated(M):
                self.nearest.rebuild(M, self.X[:self.n])
        return self.nearest.search(x, self.n_neighbours, skip)

    # -- learning -----------------------------------------------------------------------
    def update(self, x, y, sigma):
        """Adds the point ``x`` with the target ``y`` and its standard deviation ``sigma``."""
        x, y, sigma, n = np.asarray(x, float), float(y), float(sigma), self.n
        scores, errors = np.zeros(len(self.kernels)), np.ones(len(self.kernels))
        if n >= 3:
            known = self.last is not None and self.last[0] == n and np.array_equal(self.last[1], x)
            f = self.last[2] if known else self._predict(x)
            errors[f['used']] = ((y - f['means']) ** 2 - self.noise_is_real * sigma ** 2) / f['vars']
            if f['beyond'] > 0:
                self.far.append((f['beyond'], ((y - f['mean']) ** 2 - self.noise_is_real * sigma ** 2) / f['sigma'] ** 2))
                if len(self.far) >= FAR_LEAST:
                    beyond, square = np.array(self.far).T
                    k = int(0.68 * len(square))
                    self.slope = (np.sqrt(max(np.partition(square, k)[k], 1.0)) - 1) / beyond.mean()
            lp = self._log_density(f, y)
            scores[:] = lp.min() - lp.max()
            scores[f['used']] = lp - lp.max()
            scores = np.maximum(scores, -10.0)
            w = f['w'] * np.exp(scores[f['used']])
            self.share *= 0.99
            self.share[f['used']] += 0.01 * w / max(w.sum(), 1e-300)
            if n >= FIRST_POINTS:
                self._learn_from(f, y, lp)
        self._store(x, y, sigma, scores, errors)
        if n < FIRST_POINTS:
            self._start_kernels()
        elif n < REPLAY_UNTIL:
            for j in self.rng.randint(self.n, size=3 if n < WARM_UP else 1):
                f = self._condition(self.X[j], skip=j)
                self._learn_from(f, self.y[j], self._log_density(f, self.y[j]))
        if self.n in GRID_AT:
            self._search_grid()
        if self.n == WARM_UP:
            self._share_metric()
        if self.network is not None:
            self.network.observe(self.X[:self.n], self.y[:self.n], self.noise[:self.n], NETWORK_EVERY)

    def _log_density(self, f, y):
        m = len(f['i'])
        return -0.5 * np.log(f['vars']) - 0.5 * (m + 1) * np.log1p((y - f['means']) ** 2 / (f['vars'] * m))

    def _learn_from(self, f, y, lp):
        """Adds the gradients at one point, weighted by how well each kernel does. The kernels of the target
        and those of the residual are weighted apart, since the network has seen the neighbours: their
        residuals make its kernels look better than they are."""
        total, residual = f['fit'] + lp, self.on_residual[f['used']]
        for group in (np.flatnonzero(residual), np.flatnonzero(~residual)):
            if len(group):
                w = np.exp(total[group] - total[group].max())
                w /= w.sum()
                for j, wj in zip(group, w):
                    if wj > 0.02:
                        self.pending.append((f['used'][j], wj, self.kernels[f['used'][j]].gradient(f['fits'][j], y - f['offset'][j])))
        self.n_pending += 1
        if self.n_pending == BATCH:
            for k, kernel in enumerate(self.kernels):
                mine = [(w, g) for j, w, g in self.pending if j == k]
                if sum(w for w, _ in mine) > 0.05:
                    kernel.learn(*(sum(w * g[part] for w, g in mine) / BATCH for part in range(3)))
            self.pending, self.n_pending, self.metric_changed = [], 0, True

    def _start_kernels(self):
        """The first length scales, from the spread of the first points."""
        width = self.X[:self.n].std(0)
        width = np.where(width > 0, width, max(width.max(), 1e-12) if width.any() else 1.0)
        for k in self.kernels:
            k.L = np.diag(1 / (width * np.sqrt(self.d)))
        self.metric_changed = True

    def _search_grid(self):
        """Looks for a better overall scale and noise of the kernels of the target than the gradient has found so far."""
        i = self.rng.permutation(self.n)[:128]
        X, y, noise = self.X[i] - self.X[i].mean(0), self.y[i], self.noise[i] / self.spread
        for k in self.kernels:
            if k.on_residual:
                continue
            L, log_noise = k.L, k.log_noise
            tried = []
            for scale in GRID_SCALES:
                for grid_noise in (log_noise, *np.log(GRID_NOISES)):
                    k.L, k.log_noise = L * scale, grid_noise
                    bonus = 2.0 * (scale == 1 and grid_noise == log_noise)
                    tried.append((k.condition(X, y, noise, 1e-14 * self.spread)['score'] + bonus, scale, grid_noise))
            _, scale, k.log_noise = max(tried)
            k.L = L * scale
        self.metric_changed = True

    def _share_metric(self):
        """Gives every kernel the metric of the one used most for the target itself. From here on they specialise."""
        best = self.kernels[int(np.argmax(np.where(self.on_residual, -1.0, self.share)))]
        for k in self.kernels:
            k.L, k.log_noise = best.L, best.log_noise
        self.metric_changed = True

    def _store(self, x, y, sigma, scores, errors):
        n = self.n
        if n == len(self.y):
            self.X, self.y, self.noise, self.scores, self.errors = (
                np.concatenate((a, np.empty_like(a))) for a in (self.X, self.y, self.noise, self.scores, self.errors))
        self.X[n], self.y[n], self.noise[n], self.scores[n], self.errors[n] = x, y, sigma ** 2, scores, errors
        self.low, self.high = min(self.low, y), max(self.high, y)
        self.nearest.add(x)
        self.n += 1
        if self.n < 100 or self.n % 50 == 0:
            self.spread = self.y[:self.n].var() or 1.0
