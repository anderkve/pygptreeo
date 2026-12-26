"""StreamGP: online regression from one memory of points, with a few shared kernels and a small network.

A prediction is conditioned on the stored points nearest to the query. No
factorisation is kept, so the kernels and the network can change with every
point without refitting anything. The method is described in docs/design.md.
"""
import os
import pickle
import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs, dtrtri

from pygptreeo.nearest_points import NearestPoints
from pygptreeo.stream_network import StreamNetwork

ROOT3, ROOT5 = np.sqrt(3.0), np.sqrt(5.0)


# A kernel is a function of the squared distance: it returns the correlation and its derivative by the squared distance
def matern32(r2):
    s = ROOT3 * np.sqrt(r2)
    e = np.exp(-s)
    return (1 + s) * e, -1.5 * e


def matern52(r2):
    s = ROOT5 * np.sqrt(r2)
    e = np.exp(-s)
    return (1 + s + s * s / 3) * e, (-5 / 6) * (1 + s) * e


def rbf(r2):
    k = np.exp(-0.5 * r2)
    return k, -0.5 * k


KERNELS = {'matern32': matern32, 'matern52': matern52, 'rbf': rbf}

GATE = 0.05                      # how sharply the kernels are mixed by how well each describes the neighbours
BATCH = 8                        # points per step of the kernels
FIRST_POINTS = 10                # nothing is learned before this many points
WARM_UP = 200                    # up to here the kernels are trained on three stored points per new one, and
REPLAY_UNTIL = 1000              # up to here on one
GRID_AT = (15, 40, 100, 190)     # numbers of points at which the scale and the noise of the kernels are looked for on a grid
GRID_SCALES, GRID_NOISES = (0.25, 0.5, 1.0, 2.0, 4.0), (1e-6, 1e-3, 0.03, 0.3)
NETWORK_EVERY = 6                # points per step of the network
RECENT, RECENT_LEAST = 200, 20   # the sigma of the mixture is scaled to its errors at the last points, this many,
                                 # and not before the second number
FAR_WINDOW, FAR_LEAST = 200, 20  # the same for the growth of sigma away from the points, from the predictions made there


class RunningStep:
    """The momentum of a gradient over the root of its mean square, with one mean square for all entries."""

    def __init__(self, shape=()):
        self.g, self.v, self.t = np.zeros(shape), 0.0, 0

    def __call__(self, g, square):
        self.t += 1
        self.g = 0.9 * self.g + 0.1 * g
        self.v = 0.99 * self.v + 0.01 * square
        return (self.g / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.99 ** self.t)) + 1e-12)


class StreamKernel:
    """A kernel of the distance ``|(x - x') L|``, with ``L`` a full matrix, for all outputs.

    ``kernel`` is a name in KERNELS or a function like those. ``L``, a noise term
    and the scale of the declared noise are learned from the predictions of new
    points. Each output has its own amplitude, which has a closed form at every
    query.
    """

    def __init__(self, d, kernel, on_residual, rate=0.03):
        self.kernel = KERNELS[kernel] if isinstance(kernel, str) else kernel
        self.on_residual, self.rate = on_residual, rate
        self.L = np.eye(d)
        self.log_noise = np.log(1e-6)
        self.log_amplitude = 0.0         # turns the declared noise variances into units of the kernel
        self.metric_step, self.noise_step, self.amplitude_step = RunningStep((d, d)), RunningStep(), RunningStep()
        self.count, self.weight, self.sums = 0, 0.0, [0.0, 0.0, 0.0]     # the gradients since the last step

    def condition(self, X, Y, noise, least):
        """The GP of the points ``X``, relative to the query, and their targets ``Y``, one column per output.

        Returns for each output the prediction and the log density of the points
        when each is left out in turn, and what the gradient needs. ``least`` is
        per output the smallest variance that is told from a constant function.
        """
        m = len(Y)
        Z = X @ self.L
        G = Z @ Z.T
        q = G.diagonal().copy()
        r2 = q[:, None] + q - 2 * G
        R, slope = self.kernel(np.maximum(r2, 0, out=r2))
        k, slope_q = self.kernel(q)
        own_noise = np.exp(self.log_noise)
        noise = noise * np.exp(-self.log_amplitude)
        diagonal, failed = 1 + own_noise + noise, True
        while failed:
            R.flat[::m + 1] = diagonal
            C, failed = dpotrf(R, lower=1)
            diagonal = diagonal + 1e-6

        # Kriging with an unknown constant mean
        solved = dpotrs(C, np.column_stack((np.ones(m), k, Y)), lower=1)[0]
        one, b, A = solved[:, 0], solved[:, 1], solved[:, 2:]
        sum_one = one.sum()
        mean = A.sum(0) / sum_one
        A = A - one[:, None] * mean
        u = (1 - k @ one) / sum_one
        b = b + u * one                                          # the weights of the prediction
        chi2 = np.einsum('ij,ij->j', Y, A)
        flat = chi2 <= m * least                                 # the targets do not differ from a constant
        chi2 = np.maximum(chi2, m * least)
        amplitude = chi2 / max(m - 1, 1)
        v = max(1 - k @ b + u, 1e-12) + own_noise

        Ci = dtrtri(C, lower=1)[0]
        left = np.maximum((Ci * Ci).sum(0) - one * one / sum_one, 1e-300)
        score = 0.5 * (np.log(left).sum() - m * np.log(amplitude)) - 0.5 * (A * A / left[:, None]).sum(0) / amplitude
        return dict(mean=mean + k @ A, var=amplitude * v, score=score, flat=flat,
                    Z=Z, slope=slope, slope_q=slope_q, A=A, b=b, v=v, chi2=chi2, noise=noise)

    def gradient(self, f, y, weights):
        """The gradient of the sum over the outputs of ``weights`` times -log p(y), for the Student t
        densities that ``f`` predicts: by ``S`` in the change ``L (1 + S)`` of the metric, and by the logs
        of the noise and of the amplitude."""
        A, b, v, Z, m = f['A'], f['b'], f['v'], f['Z'], len(f['b'])
        error = (y - f['mean']) / v
        C = A - b[:, None] * error
        w = (m + 1) / (f['chi2'] + error ** 2 * v)
        total = weights.sum()
        # -log p(y) changes with the correlations by W between the points and by Wq with the query
        W = (total / v) * (b[:, None] * b) - (C * (weights * w)) @ C.T + (A * (weights * m / f['chi2'])) @ A.T
        Wq = -(total / v) * b - C @ (weights * error * w)
        on_diagonal = W.diagonal()
        noise = 0.5 * np.exp(self.log_noise) * (on_diagonal.sum() + weights @ (1 / v - error ** 2 * w))
        amplitude = -0.5 * (on_diagonal @ f['noise'])
        W = W * f['slope']
        metric = 2 * ((Z * (W.sum(1) + Wq * f['slope_q'])[:, None]).T @ Z - Z.T @ (W @ Z))
        return metric, noise, amplitude

    def collect(self, weight, gradient):
        """Takes the gradient at one point. After BATCH points a step follows; returns whether it did."""
        self.count += 1
        if gradient is not None:
            self.weight += weight
            self.sums = [s + g for s, g in zip(self.sums, gradient)]
        if self.count < BATCH:
            return False
        if self.weight > 0.05:
            self.learn(*(s / BATCH for s in self.sums))
        self.count, self.weight, self.sums = 0, 0.0, [0.0, 0.0, 0.0]
        return True

    def learn(self, metric, noise, amplitude):
        S = -self.rate * self.metric_step(metric, np.mean(np.diag(metric) ** 2))
        S *= min(1.0, 0.3 / max(np.abs(S).sum(1).max(), 1e-12))
        self.L = self.L + self.L @ S
        self.log_noise = np.clip(self.log_noise - 2 * self.rate * self.noise_step(noise, noise ** 2), np.log(1e-10), np.log(0.5))
        self.log_amplitude -= 2 * self.rate * self.amplitude_step(amplitude, amplitude ** 2 + 1e-4)


class StreamGP:
    """Online regression of a function from a stream of points, with an uncertainty for every prediction.

    Parameters
    ----------
    n_outputs : int
        Number of outputs. They share the kernels; each has its own amplitude,
        mixture of the kernels, network and calibration.
    n_neighbours : int
        Number of stored points a prediction is conditioned on.
    network : bool
        Whether a small network learns the large-scale shape of each output.
        Without it an update and a prediction take about half the time.
    kernels : sequence of str or callable
        The kernels that model the outputs: 'matern32', 'matern52', 'rbf', or a
        function ``f(r2)`` that returns the correlation at the squared distance
        ``r2`` (an array) and its derivative by ``r2``. The distance is measured
        in a metric that the learner finds, so a kernel has no length scale of
        its own. Kernels of one kind stay equal, so give each a different kind.
        `save` needs a function of the user to be defined at the top of a module.
    residual_kernel : str or callable
        The kernel that models what the network leaves of the outputs.
    noise_is_real : bool
        Whether the targets have the noise that is declared for them. If so, it is
        taken out of the errors that the sigma of the mixture is scaled to, and
        sigma is that of the function. Otherwise sigma covers the observed values.
    max_memory_mb : float or None
        The memory the learner stays within. At the limit it drops a tenth of
        its points: half of them those that were predicted most accurately when
        they arrived, and half at random.
    random_state : int or None
    """

    def __init__(self, n_outputs=1, n_neighbours=64, network=True, kernels=('matern32', 'matern52'),
                 residual_kernel='matern52', noise_is_real=False, max_memory_mb=None, random_state=None):
        self.n_outputs, self.n_neighbours, self.noise_is_real = n_outputs, n_neighbours, noise_is_real
        self.use_network, self.max_memory_mb = network, max_memory_mb
        self.kernel_choice = [(k, False) for k in kernels] + [(residual_kernel, True)] * network
        self.rng = np.random.RandomState(random_state)
        self.n, self.n_features = 0, None          # the number of points, and of inputs: that of the first point
        self.clock = 0                             # the number of updates so far
        self.spread = np.ones(n_outputs)           # the variances of the targets
        self.low, self.high = np.full(n_outputs, np.inf), np.full(n_outputs, -np.inf)      # and their ranges
        # The last errors of the mixture over its variance, and how many there have been. The same for the
        # predictions made away from the points, with how far away in the first column. And what follows from them
        self.recent, self.n_recent, self.sigma_scale = np.empty((RECENT, n_outputs)), 0, np.ones(n_outputs)
        self.far, self.n_far, self.slope = np.empty((FAR_WINDOW, 1 + n_outputs)), 0, np.zeros(n_outputs)
        self.last = None                           # the last prediction, which `update` can use again

    def _start(self, d):
        p = self.n_outputs
        self.n_features = d
        self.kernels = [StreamKernel(d, *k) for k in self.kernel_choice]
        self.on_residual = np.array([k.on_residual for k in self.kernels])
        self.networks = [StreamNetwork(d, self.rng) for _ in range(p)] if self.use_network else []
        K = len(self.kernels)
        self.share = np.ones(K) / K                # how much each kernel has been used lately
        self.X, self.Y, self.noise = np.empty((64, d)), np.empty((64, p)), np.empty((64, p))
        self.errors = np.empty((64, K, p))         # the squared error of each kernel at each point when it arrived, over its variance
        self.surprise = np.empty(64)               # the squared error of each point when it arrived, over the variance of the targets
        self.nearest, self.metric_changed = NearestPoints(d), True
        self.max_points = None
        if self.max_memory_mb is not None:
            # A point takes its row in each array above, and up to three rows of inputs and an index in the search
            fixed = sum(W.nbytes for network in self.networks for W in network.W + network.mean + network.move)
            self.max_points = int((self.max_memory_mb * 2 ** 20 - fixed) / (8 * (4 * d + 2 * p + K * p + 2)))

    # -- prediction ---------------------------------------------------------------------
    def predict(self, X):
        """The means and the standard deviations at the points ``X``, of shape (N, n_features) or
        (n_features,) for one point: two arrays of shape (N, n_outputs)."""
        out = np.array([self._predict_one(x) for x in np.atleast_2d(np.asarray(X, float))])
        return out[:, 0], out[:, 1]

    def _predict_one(self, x):
        if self.n < 3:
            return (self.Y[:self.n].mean(0) if self.n else np.zeros(self.n_outputs)), np.sqrt(self.spread)
        f = self._predict(x)
        self.last = self.clock, x.copy(), f
        return f['mean'], f['sigma'] * (1 + self.slope * f['beyond'])

    def _predict(self, x):
        """The mixture of the kernels at ``x`` with its calibrated sigma, and how far ``x`` lies beyond its neighbours."""
        f = self._condition(x)
        # The sigma of each kernel covers 68% of the errors it made at the neighbours when they
        # arrived, and that of the mixture is then scaled to the last errors of the mixture
        k = int(0.68 * len(f['i']))
        factor = np.maximum(np.partition(self.errors[f['i']][:, f['used']], k, axis=0)[k], 1e-3)
        f['sigma_of_kernels'] = np.sqrt((f['w'] * (f['vars'] * factor + (f['means'] - f['mean']) ** 2)).sum(0))
        f['sigma'] = f['sigma_of_kernels'] * self.sigma_scale
        f['beyond'] = max(self.nearest.distance_from_centre(x, f['i']) - 1, 0.0)
        return f

    def _condition(self, x, skip=None):
        """The predictions of the kernels from the neighbours of ``x``, and their mixture, for every output."""
        i = self._neighbours(x, skip)
        m = len(i)
        X, Y, noise = self.X[i], self.Y[i], (self.noise[i] / self.spread).sum(1) / self.n_outputs
        ready = bool(self.networks) and self.networks[0].scale is not None
        G = np.zeros((m + 1, self.n_outputs))
        if ready:
            G = np.column_stack([network(np.vstack((X, x))) for network in self.networks])
        used = np.flatnonzero(~self.on_residual | ready)
        offset = np.where(self.on_residual[used, None], G[-1], 0.0)
        fits = [self.kernels[k].condition(X - x, Y - G[:-1] if self.on_residual[k] else Y, noise, 1e-14 * self.spread) for k in used]
        # A kernel with long length scales extrapolates without limit: no more than one range beyond the targets seen
        means = np.clip(np.array([f['mean'] for f in fits]) + offset, 2 * self.low - self.high, 2 * self.high - self.low)
        variances = np.array([f['var'] for f in fits])
        fit = np.array([f['score'] for f in fits])
        # The weights: how well each kernel describes the neighbours
        w = np.exp(GATE * (fit - fit.max(0)))
        w /= w.sum(0)
        return dict(i=i, used=used, fits=fits, offset=offset, means=means, vars=variances, fit=fit, w=w, mean=(w * means).sum(0))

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
        """Adds one point: its inputs ``x``, its targets ``y`` (a float, or one per output) and their
        standard deviations ``sigma`` (one number, or one per output)."""
        p = self.n_outputs
        x = np.asarray(x, float).ravel()
        y, sigma = (np.broadcast_to(np.asarray(a, float).ravel(), (p,)) for a in (y, sigma))
        if self.n_features is None:
            self._start(len(x))
        t, K = self.clock, len(self.kernels)       # the schedule below goes by the number of updates so far
        errors, surprise = np.ones((K, p)), np.inf
        if self.n >= 3:
            known = self.last is not None and self.last[0] == t and np.array_equal(self.last[1], x)
            f = self.last[2] if known else self._predict(x)
            used = f['used']
            errors[used] = (y - f['means']) ** 2 / f['vars']
            surprise = ((y - f['mean']) ** 2 / self.spread).max()
            self._calibrate(f, (y - f['mean']) ** 2 - self.noise_is_real * sigma ** 2)
            lp = self._log_density(f, y)
            w = f['w'] * np.exp(np.maximum(lp - lp.max(0), -10.0))
            self.share *= 0.99
            self.share[used] += 0.01 * (w / np.maximum(w.sum(0), 1e-300)).sum(1) / p
            if t >= FIRST_POINTS:
                self._learn_from(f, y, lp)
        self._store(x, y, sigma, errors, surprise)
        if t < FIRST_POINTS:
            self._start_kernels()
        elif t < REPLAY_UNTIL:
            for j in self.rng.randint(self.n, size=3 if t < WARM_UP else 1):
                f = self._condition(self.X[j], skip=j)
                self._learn_from(f, self.Y[j], self._log_density(f, self.Y[j]))
        if self.clock in GRID_AT:
            self._search_grid()
        if self.clock == WARM_UP:
            self._share_metric()
        for j, network in enumerate(self.networks):
            network.observe(self.X[:self.n], self.Y[:self.n, j], self.noise[:self.n, j], NETWORK_EVERY)

    def batch_update(self, X, y, sigma):
        """Adds the points ``X``, of shape (N, n_features), one after the other as `update` does. ``y`` has
        shape (N, n_outputs), or (N,) for one output; ``sigma`` is one number, or an array of shape (N,)
        or (N, n_outputs)."""
        X = np.atleast_2d(np.asarray(X, float))
        N = len(X)
        y = np.asarray(y, float).reshape(N, -1)
        sigma = np.asarray(sigma, float)
        sigma = np.broadcast_to(sigma[:, None] if sigma.ndim == 1 else sigma, y.shape)
        for i in range(N):
            self.update(X[i], y[i], sigma[i])

    def _calibrate(self, f, squared_error):
        """Scales the sigma of the mixture, and its growth away from the points, to the last errors."""
        self.recent[self.n_recent % RECENT] = squared_error / f['sigma_of_kernels'] ** 2
        self.n_recent += 1
        if self.n_recent >= RECENT_LEAST:
            recent = np.sort(self.recent[:self.n_recent], axis=0)
            if self.noise_is_real:
                # The mean squared error of the function, less the noise, with its standard error added
                scale = recent.mean(0) + recent.std(0) / np.sqrt(len(recent))
            else:
                # One sigma covers 68% of the last errors of the mixture, and two sigma 95%
                scale = np.maximum(recent[int(0.68 * len(recent))], recent[int(0.95 * len(recent))] / 4)
            self.sigma_scale = np.sqrt(np.maximum(scale, 1e-3))
        if f['beyond'] > 0:
            self.far[self.n_far % FAR_WINDOW, 0] = f['beyond']
            self.far[self.n_far % FAR_WINDOW, 1:] = squared_error / f['sigma'] ** 2
            self.n_far += 1
            if self.n_far >= FAR_LEAST:
                far = self.far[:self.n_far]
                k = int(0.68 * len(far))
                self.slope = (np.sqrt(np.maximum(np.partition(far[:, 1:], k, axis=0)[k], 1.0)) - 1) / far[:, 0].mean()

    def _log_density(self, f, y):
        m = len(f['i'])
        return -0.5 * np.log(f['vars']) - 0.5 * (m + 1) * np.log1p((y - f['means']) ** 2 / (f['vars'] * m))

    def _learn_from(self, f, y, lp):
        """Gives the kernels their gradients at one point, weighted by how well each does for each output.
        The kernels of the target and those of the residual are weighted apart, since the network has seen
        the neighbours: their residuals make its kernels look better than they are."""
        used, total = f['used'], f['fit'] + lp
        residual = self.on_residual[used]
        for group in (np.flatnonzero(~residual), np.flatnonzero(residual)):
            if len(group):
                w = np.exp(total[group] - total[group].max(0))
                w /= w.sum(0)
                for j, wj in zip(group, w):
                    # Neighbours with one and the same target say nothing about a kernel: their gradient is rounding
                    wj = np.where(f['fits'][j]['flat'], 0.0, wj)
                    kernel, weight, gradient = self.kernels[used[j]], wj.sum() / self.n_outputs, None
                    if weight > 0.02:
                        gradient = kernel.gradient(f['fits'][j], y - f['offset'][j], wj / self.n_outputs)
                    self.metric_changed |= kernel.collect(weight, gradient)

    def _start_kernels(self):
        """The first length scales, from the spread of the first points."""
        width = self.X[:self.n].std(0)
        width = np.where(width > 0, width, max(width.max(), 1e-12) if width.any() else 1.0)
        for k in self.kernels:
            k.L = np.diag(1 / (width * np.sqrt(self.n_features)))
        self.metric_changed = True

    def _search_grid(self):
        """Looks for a better overall scale and noise of the kernels of the target than the gradient has found so far."""
        i = self.rng.permutation(self.n)[:128]
        X, Y, noise = self.X[i] - self.X[i].mean(0), self.Y[i], (self.noise[i] / self.spread).sum(1) / self.n_outputs
        for k in self.kernels:
            if k.on_residual:
                continue
            L, log_noise = k.L, k.log_noise
            tried = []
            for scale in GRID_SCALES:
                for grid_noise in (log_noise, *np.log(GRID_NOISES)):
                    k.L, k.log_noise = L * scale, grid_noise
                    bonus = 2.0 * (scale == 1 and grid_noise == log_noise)
                    tried.append((k.condition(X, Y, noise, 1e-14 * self.spread)['score'].sum() + bonus, scale, grid_noise))
            _, scale, k.log_noise = max(tried)
            k.L = L * scale
        self.metric_changed = True

    def _share_metric(self):
        """Gives every kernel the metric of the one used most for the target itself. From here on they specialise."""
        best = self.kernels[int(np.argmax(np.where(self.on_residual, -1.0, self.share)))]
        for k in self.kernels:
            k.L, k.log_noise = best.L, best.log_noise
        self.metric_changed = True

    def _store(self, x, y, sigma, errors, surprise):
        if self.n == self.max_points:
            self._forget()
        n = self.n
        if n == len(self.X):
            more = min(n, (self.max_points or 2 * n) - n)
            self.X, self.Y, self.noise, self.errors, self.surprise = (
                np.concatenate((a, np.empty((more, *a.shape[1:]), a.dtype)))
                for a in (self.X, self.Y, self.noise, self.errors, self.surprise))
        self.X[n], self.Y[n], self.noise[n], self.errors[n] = x, y, sigma ** 2, errors
        self.surprise[n] = surprise
        self.clock += 1
        self.low, self.high = np.minimum(self.low, y), np.maximum(self.high, y)
        self.nearest.add(x)
        self.n += 1
        if self.clock < 100 or self.clock % 50 == 0:
            spread = self.Y[:self.n].var(0)
            self.spread = np.where(spread > 0, spread, 1.0)

    # -- memory -------------------------------------------------------------------------
    def _forget(self):
        """Drops a tenth of the points. Half of them are those that were predicted most accurately when
        they arrived, which add least. The other half are random, which thins all regions alike."""
        n = self.n
        rest = np.argsort(self.surprise[:n], kind='stable')[n // 20:]
        keep = np.sort(rest[self.rng.permutation(len(rest))[n // 10 - n // 20:]])
        for a in (self.X, self.Y, self.noise, self.errors, self.surprise):
            a[:len(keep)] = a[keep]
        self.n = len(keep)
        self.nearest.rebuild(self.nearest.M, self.X[:self.n])

    @property
    def memory_mb(self):
        """The size of the learner's arrays, in MB."""
        arrays = [self.X, self.Y, self.noise, self.errors, self.surprise, self.nearest.X]
        arrays += [W for network in self.networks for W in network.W + network.mean + network.move]
        if self.nearest.n_cells:
            arrays += [self.nearest.cells, self.nearest.members]
        return sum(a.nbytes for a in arrays) / 2 ** 20

    # -- files --------------------------------------------------------------------------
    def save(self, path):
        """Saves the learner to a file, which `StreamGP.load` reads. The file is written under a
        temporary name and then renamed, so a process that reads `path` meanwhile gets the previous file."""
        temporary = f"{path}.tmp"
        with open(temporary, 'wb') as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)

    @staticmethod
    def load(path):
        """Loads a learner from a file that `save` wrote."""
        with open(path, 'rb') as file:
            return pickle.load(file)
