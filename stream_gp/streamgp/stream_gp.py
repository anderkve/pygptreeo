"""StreamGP: learns a function from a stream of data points.

All points are stored. A prediction is made from the stored points nearest to
the input point, with a few kernels that all points share and a small network
for the large-scale shape of the function. See docs/design.md.
"""
import os
import pickle

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs, dtrtri

from streamgp.nearest_points import NearestPoints
from streamgp.stream_network import StreamNetwork

ROOT3, ROOT5 = np.sqrt(3.0), np.sqrt(5.0)


# A kernel is a function of the squared distance r2. It returns the correlation
# and its derivative by r2.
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

SHARPNESS = 0.05                 # of the mixing weights: 0 would give all kernels the same weight
RATE = 0.03                      # learning rate of the kernels
BATCH = 8                        # points per training step of the kernels
LEAST_SHARE = 0.05               # each kernel of the target function is trained on at least this share of a point
FLAT = 1e-14                     # targets count as constant below this share of the variance of all targets
FIRST_POINTS = 10                # the kernels are not trained before this many points
GROWTH = 300                     # the length scales of an input follow a growth of its spread beyond this factor
WARM_UP = 200                    # below this many points the kernels also train on three stored points per new one
REPLAY_UNTIL = 1000              # from WARM_UP to this many points they train on one stored point per new one
GRID_AT = (15, 40, 100, 190)     # numbers of points at which the factors of GRID_SCALES are tried
GRID_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)     # factors on the matrix L of a kernel
MOST_NETWORKS = 32               # up to this many outputs have a network each
COMPONENTS = 8                   # with more outputs, the networks learn this many components of the outputs
TOGETHER = 128                   # points that arrive together are added in parts of at most this many
WINDOW = 200                     # sigma is scaled to this many of the last errors
WINDOW_LEAST = 20                # sigma is not scaled before there are this many errors
CHECK_EVERY = 8                  # updates per stored point that is predicted again, for the growth of sigma with age
OLD = 0.2                        # such a point counts if its neighbours are at least this old
FRESH = 4                        # the age of a set of neighbours is that of its FRESH-th newest point
FADING = 8                       # the outermost neighbours of a prediction, which fade out with their distance
OUTSIDE = 0.9                    # this share of the last new points count as inside their neighbours
# The arrays of a learner with a row per stored point
ROWS = ('X', 'Y', 'noise', 'errors', 'surprise', 'components', 'component_noise', 'arrival')


class RunningStep:
    """An Adam-like step: the running mean of a gradient, divided by the root of
    its running mean square. The mean square is one number for all entries."""

    def __init__(self, shape=()):
        self.g, self.v, self.t = np.zeros(shape), 0.0, 0

    def __call__(self, g, square):
        self.t += 1
        self.g = 0.9 * self.g + 0.1 * g
        self.v = 0.99 * self.v + 0.01 * square
        return (self.g / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.99 ** self.t)) + 1e-12)


class Window:
    """The last WINDOW rows of numbers that were added."""

    def __init__(self, width):
        self.all, self.n = np.empty((WINDOW, width)), 0

    def add(self, *row):
        self.all[self.n % WINDOW] = np.hstack(row)
        self.n += 1

    @property
    def rows(self):
        return self.all[:self.n]


def variance_scale(errors):
    """The factor on the variance with which two sigma cover 95% of the squared errors, which are
    given in units of the variance."""
    k = int(0.95 * len(errors))
    return np.partition(errors, k, axis=0)[k] / 4


def value_at(position, values, weights):
    """The value at a position in the rising order of ``values`` along the first axis, counted
    from 0, where each value takes up a length of its weight: the mean over the length from
    ``position`` to ``position + 1``. It changes continuously with the weights."""
    part = np.clip(np.cumsum(weights[np.argsort(values, axis=0)], axis=0), position, position + 1)
    part[1:] -= part[:-1]
    part[0] -= position
    return (part * np.sort(values, axis=0)).sum(0)


def growth(rows):
    """The growth of sigma per unit of the first column with which two sigma cover 95% of the
    squared errors in the other columns."""
    return (np.sqrt(np.maximum(variance_scale(rows[:, 1:]), 1.0)) - 1) / rows[:, 0].mean()


class StreamKernel:
    """A kernel and what is learned for it: the matrix ``L`` of the distance
    ``|(x - x') L|``, a noise term, and a scale for the noise given by the user.

    The mean and the amplitude are not stored. They are fitted to the neighbours
    at every prediction.
    """

    def __init__(self, d, kernel, on_residual):
        self.kernel = KERNELS[kernel] if isinstance(kernel, str) else kernel
        self.on_residual = on_residual      # whether it models what the network leaves over
        self.L = np.eye(d)
        self.log_noise = np.log(1e-6)
        self.log_amplitude = 0.0            # log of the scale for the given noise
        self.metric_step, self.noise_step, self.amplitude_step = (
            RunningStep((d, d)), RunningStep(), RunningStep())
        # The points since the last step, and the sums of their gradients (None if no point had one)
        self.count, self.sums = 0, None

    def condition(self, X, Y, noise, least, present=None):
        """Fits a GP to the neighbours and predicts at the input point.

        Args:
            X: Inputs of the neighbours minus the input point, shape (m, d), the nearest first.
            Y: Their targets, one column per output.
            noise: Their noise variances, in units of the variance of the targets.
            least: Per output, the variance below which the targets count as constant.
            present: How much of each neighbour is left, from 1 down to 0 for one that has
                faded out. None for all of every neighbour.

        Returns:
            A dict with, per output: the prediction (``mean``, ``var``), the log
            density of the neighbours when each is predicted from the others
            (``score``), whether the targets are constant (``flat``), and what
            `gradient` needs.
        """
        m = len(Y)
        if present is None:
            present = np.ones(m)
        Z = X @ self.L
        G = Z @ Z.T
        q = G.diagonal().copy()
        r2 = q[:, None] + q - 2 * G
        R, slope = self.kernel(np.maximum(r2, 0, out=r2))       # between the neighbours
        k, slope_q = self.kernel(q)                             # with the input point
        noise = noise * np.exp(-self.log_amplitude)
        diagonal, failed, jitter = 1 + np.exp(self.log_noise) + noise, True, 0.0
        while failed:
            R.flat[::m + 1] = diagonal + jitter
            C, failed = dpotrf(R, lower=1)
            jitter = max(10 * jitter, 1e-6)
        Ci = dtrtri(C, lower=1)[0]
        # Row i of Ci holds what neighbour i adds to the nearer ones. With the rows weighted by what
        # is left of the neighbours, the fit does not step where a neighbour is replaced
        right = np.column_stack((np.ones(m), k, Y))
        f = self._fit(Ci.T @ (present[:, None] * (Ci @ right)), k, Y, least, present.sum())
        # Each neighbour predicted from the others
        left = np.maximum(present @ (Ci * Ci) - f['one'] ** 2 / f['one'].sum(), 1e-300)
        score = (0.5 * (present @ np.log(left) - f['count'] * np.log(f['amplitude']))
                 - 0.5 * (present[:, None] * f['A'] ** 2 / left[:, None]).sum(0) / f['amplitude'])
        return dict(f, score=score, Z=Z, slope=slope, slope_q=slope_q, noise=noise, C=C, right=right, least=least)

    def _fit(self, solved, k, Y, least, count):
        """A GP with an unknown constant mean, from the inverse of the matrix times the columns
        (1, k, Y). ``count`` is the number of neighbours, less what has faded out."""
        one, b, A = solved[:, 0], solved[:, 1], solved[:, 2:]
        sum_one = one.sum()
        mean = A.sum(0) / sum_one
        A = A - one[:, None] * mean
        u = (1 - k @ one) / sum_one
        b = b + u * one                                         # weights of the neighbours in the prediction
        chi2 = np.einsum('ij,ij->j', Y, A)
        flat = chi2 <= len(Y) * least
        chi2 = np.maximum(chi2, len(Y) * least)
        amplitude = chi2 / max(count - 1, 1)
        v = max(1 - k @ b + u, 1e-12) + np.exp(self.log_noise)
        return dict(mean=mean + k @ A, var=amplitude * v, flat=flat, one=one, A=A, b=b, v=v, chi2=chi2,
                    amplitude=amplitude, count=count)

    def gradient(self, f, y, weights):
        """The gradient of ``-log p(y)``, summed over the outputs with ``weights``.

        ``p`` is the Student-t density of the prediction ``f`` of `condition`, made
        with all neighbours in full. Returns the gradient by ``S`` in the change
        ``L (1 + S)`` of the matrix, by the log of the noise term and by the log of
        the noise scale.
        """
        m = len(f['right'])
        f = dict(f, **self._fit(dpotrs(f['C'], f['right'], lower=1)[0], f['right'][:, 1], f['right'][:, 2:], f['least'], m))
        A, b, v, Z = f['A'], f['b'], f['v'], f['Z']
        error = (y - f['mean']) / v
        C = A - b[:, None] * error
        w = (m + 1) / (f['chi2'] + error ** 2 * v)
        total = weights.sum()
        # The derivatives by the correlations: W between the neighbours, Wq with the input point
        W = (total / v) * (b[:, None] * b) - (C * (weights * w)) @ C.T + (A * (weights * m / f['chi2'])) @ A.T
        Wq = -(total / v) * b - C @ (weights * error * w)
        on_diagonal = W.diagonal()
        noise = 0.5 * np.exp(self.log_noise) * (on_diagonal.sum() + weights @ (1 / v - error ** 2 * w))
        amplitude = -0.5 * (on_diagonal @ f['noise'])
        W = W * f['slope']
        metric = 2 * ((Z * (W.sum(1) + Wq * f['slope_q'])[:, None]).T @ Z - Z.T @ (W @ Z))
        return metric, noise, amplitude

    def collect(self, gradient):
        """Adds the gradient at one point, or None for a point without one. After
        BATCH points the kernel takes a step. Returns whether the batch is complete."""
        self.count += 1
        if gradient is not None:
            self.sums = gradient if self.sums is None else [s + g for s, g in zip(self.sums, gradient)]
        if self.count < BATCH:
            return False
        if self.sums is not None:
            self.learn(*(s / BATCH for s in self.sums))
        self.count, self.sums = 0, None
        return True

    def learn(self, metric, noise, amplitude):
        """One training step, from the mean gradients of a batch."""
        S = -RATE * self.metric_step(metric, np.mean(np.diag(metric) ** 2))
        S *= min(1.0, 0.3 / max(np.abs(S).sum(1).max(), 1e-12))        # no row changes by more than 30%
        self.L = self.L + self.L @ S
        self.log_noise = np.clip(self.log_noise - 2 * RATE * self.noise_step(noise, noise ** 2),
                                 np.log(1e-10), np.log(0.5))
        self.log_amplitude -= 2 * RATE * self.amplitude_step(amplitude, amplitude ** 2 + 1e-4)


class StreamGP:
    """Learns a function from a stream of data points and predicts it with an
    uncertainty.

    Attributes:
        n (int): Number of stored points.
        n_features (int): Number of inputs, taken from the first data point.
        n_coordinates (int): Number of coordinates that the learner works in.
        kernels (list): The kernels (StreamKernel), those for the target
            function first.
        memory_mb (float): Size of the learner's arrays, in MB.
    """

    def __init__(self, n_outputs=1, n_neighbours=64, network=True, kernels=('matern32', 'matern52'),
                 residual_kernel='matern52', coordinates=None, baseline=None, noise_is_real=False,
                 max_memory_mb=None, random_state=None):
        """
        Args:
            n_outputs (int): Number of outputs. They share the kernels.
            n_neighbours (int): Number of stored points used for a prediction.
            network (bool): Whether a small neural network learns the
                large-scale shape of each output, or of the leading
                components of many outputs.
            kernels (sequence): The kernels for the target function. Each is
                'matern32', 'matern52', 'rbf', or a function ``f(r2)`` that
                returns the correlation at the squared distance ``r2`` (an
                array) and its derivative by ``r2``. Use different kinds: two
                of the same kind stay copies of each other. For `save`, a
                function has to be defined at the top level of a module.
            residual_kernel: The kernel for what the network leaves over,
                given in the same way.
            coordinates: A function of the input points, shape
                (N, n_features), that returns the coordinates in which the
                learner works, shape (N, n_coordinates). The kernels measure
                distances in these coordinates, and the network takes them
                as its inputs. See docs/problem_specific_priors.md. For
                `save`, the function has to be defined at the top level of a
                module.
            baseline: A function of the input points that returns an
                approximation of the target, shape (N,) or (N, n_outputs).
                The learner then learns the target minus the baseline.
            noise_is_real (bool): Whether the targets really have the noise
                given by ``sigma``. If so, the predicted sigma is that of the
                noise-free function. Otherwise it covers the given values.
            max_memory_mb (Optional[float]): Memory limit. At the limit a
                tenth of the points are dropped.
            random_state (Optional[int]): Seed of the random numbers.
        """
        self.n_outputs, self.n_neighbours, self.noise_is_real = n_outputs, n_neighbours, noise_is_real
        self.coordinates, self.baseline = coordinates, baseline
        self.use_network, self.max_memory_mb = network, max_memory_mb
        self.kernel_choice = [(k, False) for k in kernels]
        if network:
            self.kernel_choice.append((residual_kernel, True))
        self.rng = np.random.RandomState(random_state)
        self.n, self.n_features, self.n_coordinates = 0, None, None
        self.clock = 0                              # number of updates so far
        self.spread = np.ones(n_outputs)            # variance of the targets, per output
        self.low, self.high = np.full(n_outputs, np.inf), np.full(n_outputs, -np.inf)      # their range
        # Squared errors over the predicted variance, per output, to which sigma is scaled
        self.recent = Window(n_outputs)             # of the last new points
        self.far = Window(1 + n_outputs)            # of those outside their neighbours, after the distance
        self.old = Window(1 + n_outputs)            # of stored points predicted again, after the age of the neighbours
        self.sigma_scale = np.ones(n_outputs)       # the scale of sigma
        self.slope = np.zeros(n_outputs)            # its growth with the distance outside the neighbours
        self.age_slope = np.zeros(n_outputs)        # its growth with the age of the neighbours
        # The distances of the last new points from the centre of their neighbours, in units of the
        # neighbours' spread, and the distance beyond which a point counts as outside its neighbours
        self.offsets, self.outside = Window(1), np.inf
        self.check_rng = np.random.RandomState(random_state)        # picks the stored points
        self.last = None                            # the latest prediction, which `update` can reuse

    def _start(self, d):
        """Sets up the kernels, the networks and the arrays for points with ``d`` coordinates."""
        p = self.n_outputs
        self.n_coordinates = d
        self.kernels = [StreamKernel(d, *k) for k in self.kernel_choice]
        self.on_residual = np.array([k.on_residual for k in self.kernels])
        # One network per output. With many outputs the networks learn the components of the
        # outputs along `directions`, and `components` holds those of the stored points
        n_networks = n_components = 0
        if self.use_network:
            n_components = COMPONENTS if p > MOST_NETWORKS else 0
            n_networks = n_components or p
        self.networks = [StreamNetwork(d, self.rng) for _ in range(n_networks)]
        self.directions = None
        self.components = np.empty((64, n_components))
        self.component_noise = np.empty_like(self.components)
        K = len(self.kernels)
        self.share = np.ones(K) / K                 # how much each kernel has been used lately
        self.X, self.Y, self.noise = np.empty((64, d)), np.empty((64, p)), np.empty((64, p))
        # Per point, from the prediction made when it arrived: the squared error of each kernel over
        # its variance, and the squared error of the mixture over the variance of the targets
        self.errors, self.surprise = np.empty((64, K, p)), np.empty(64)
        self.arrival = np.empty(64)                 # per point, the number of updates when it came
        self.x_low, self.x_high = np.full(d, np.inf), np.full(d, -np.inf)       # the range of the inputs
        self.nearest, self.metric_changed = NearestPoints(d), True
        self.max_points = None
        if self.max_memory_mb is not None:
            # A point takes a row in each of its arrays, and up to three rows of inputs and an index in the search
            row = sum(a[:1].nbytes for a in self._rows()) + 8 * (3 * d + 1)
            fixed = sum(network.nbytes for network in self.networks)
            self.max_points = int((self.max_memory_mb * 2 ** 20 - fixed) / row)

    # -- prediction ---------------------------------------------------------------------
    def predict(self, X):
        """Predicts at one or more input points.

        Args:
            X: Array of shape (N, n_features), or (n_features,) for one point.

        Returns:
            The means and the standard deviations: two arrays of shape (N, n_outputs).
        """
        X = np.atleast_2d(np.asarray(X, float))
        out = np.array([self._predict_one(x) for x in self._coordinates(X)])
        return out[:, 0] + self._baseline(X), out[:, 1]

    def _coordinates(self, X):
        return X if self.coordinates is None else self._finite(self.coordinates(X), 'coordinates')

    def _baseline(self, X):
        return 0.0 if self.baseline is None else self._finite(self.baseline(X), 'baseline').reshape(len(X), -1)

    @staticmethod
    def _finite(values, name):
        """The values of a function given by the user, as an array. Values that are not finite would
        leave the kernels without a factorisation."""
        values = np.asarray(values, float)
        if not np.isfinite(values).all():
            raise ValueError(f"'{name}' returned values that are not finite")
        return values

    def _predict_one(self, x):
        if self.n < 3:
            return (self.Y[:self.n].mean(0) if self.n else np.zeros(self.n_outputs)), np.sqrt(self.spread)
        f = self._predict(x)
        self.last = self.clock, x.copy(), f
        return f['mean'], f['sigma'] * (1 + self.slope * f['beyond']) * (1 + self.age_slope * f['age'])

    def _predict(self, x, skip=None):
        """The mixture of the kernels at ``x``, its sigma, how far ``x`` lies outside its neighbours,
        and their age: the share of all updates that came after the FRESH-th newest of them. A
        neighbour that fades out counts by what is left of it."""
        f = self._mixture(x, skip)
        i, present = f['neighbours'], f['present']
        count = present.sum()
        # The variance of each kernel is first scaled to cover 68% of the errors
        # that the kernel made at the neighbours when they arrived
        at = int(0.68 * len(i)) * count / len(i)
        factor = np.maximum(value_at(at, self.errors[i][:, f['used']], present), 1e-3)
        spread_of_means = (f['means'] - f['mean']) ** 2
        f['unscaled_sigma'] = np.sqrt((f['weights'] * (f['variances'] * factor + spread_of_means)).sum(0))
        f['sigma'] = f['unscaled_sigma'] * self.sigma_scale
        f['from_centre'] = self.nearest.distance_from_centre(x, i, present)
        f['beyond'] = max(f['from_centre'] - self.outside, 0.0)
        f['age'] = 1 - value_at(max(count - FRESH, 0.0), self.arrival[i], present) / self.clock
        return f

    def _mixture(self, x, skip=None):
        """The predictions of the kernels from the neighbours of ``x``, and their mixture, per output.
        ``skip`` is the index of a stored point that is left out."""
        i, present = self._neighbours(x, skip)
        m = len(i)
        X, Y, noise = self.X[i], self.Y[i], self._relative_noise(i)
        ready = bool(self.networks) and self.networks[0].scale is not None
        G = np.zeros((m + 1, self.n_outputs))       # the networks at the neighbours and at x
        if ready:
            G = np.column_stack([network(np.vstack((X, x))) for network in self.networks])
            if self.directions is not None:
                G = G @ self.directions
        used = np.flatnonzero(~self.on_residual | ready)
        offset = np.where(self.on_residual[used, None], G[-1], 0.0)
        least = FLAT * self.spread
        fits = [self.kernels[k].condition(X - x, Y - G[:-1] if self.on_residual[k] else Y, noise, least, present)
                for k in used]
        # A prediction stays within the range of the targets, extended by its width on either side
        means = np.array([f['mean'] for f in fits]) + offset
        means = np.clip(means, 2 * self.low - self.high, 2 * self.high - self.low)
        variances = np.array([f['var'] for f in fits])
        scores = np.array([f['score'] for f in fits])
        weights = np.exp(SHARPNESS * (scores - scores.max(0)))
        weights /= weights.sum(0)
        return dict(neighbours=i, present=present, used=used, fits=fits, offset=offset, means=means,
                    variances=variances, scores=scores, weights=weights, mean=(weights * means).sum(0))

    def _relative_noise(self, i):
        """The noise variances of the points ``i`` over the variance of the targets, averaged over the outputs."""
        return (self.noise[i] / self.spread).mean(1)

    def _neighbours(self, x, skip):
        """The stored points nearest to ``x``, the nearest first, and how much of each is left. The
        distance is that of the mean of the kernels' metrics. The FADING outermost neighbours fade
        out with their distance, to nothing at the distance of the first point beyond them."""
        if self.metric_changed:
            self.metric_changed = False
            if self.nearest.is_outdated():
                M = sum(k.L @ k.L.T / np.sum(k.L ** 2) for k in self.kernels) / len(self.kernels)
                self.nearest.rebuild(M, self.X[:self.n])
        i, d2, beyond = self.nearest.search(x, self.n_neighbours, skip)
        present, first = np.ones(len(i)), len(i) - FADING
        if beyond is not None and first > 0:
            r, end = np.sqrt(d2[first - 1:]), np.sqrt(beyond)
            present[first:] = (end - r[1:]) / max(end - r[0], 1e-300)
        return i, present

    # -- learning -----------------------------------------------------------------------
    def update(self, x, y, sigma=0.0, train=True):
        """Adds one data point.

        Args:
            x: The input point.
            y: The target value, or one per output.
            sigma: The standard deviation of the noise of ``y``: one number, or one per output.
                Zero for a value without noise.
            train (bool): Whether the kernels and the networks learn from the point. If not, the
                point is stored, and sigma is still scaled to its error.
        """
        X = np.asarray(x, float).reshape(1, -1)
        if self.n_features is None:
            self.n_features = X.shape[1]
        y = np.asarray(y, float).ravel() - np.ravel(self._baseline(X))
        self._update(self._coordinates(X)[0], y, sigma, train)

    def _update(self, x, y, sigma, train=True):
        """Adds one data point, given by its coordinates and its target minus the baseline."""
        p = self.n_outputs
        y, sigma = (np.broadcast_to(np.asarray(a, float).ravel(), (p,)) for a in (y, sigma))
        if self.n_coordinates is None:
            self._start(len(x))
        t, K = self.clock, len(self.kernels)
        errors, surprise = np.ones((K, p)), np.inf
        if self.n >= 3:
            # The prediction of this point from the points stored so far
            known = self.last is not None and self.last[0] == t and np.array_equal(self.last[1], x)
            f = self.last[2] if known else self._predict(x)
            used = f['used']
            errors[used] = (y - f['means']) ** 2 / f['variances']
            surprise = ((y - f['mean']) ** 2 / self.spread).max()
            self._calibrate(f, (y - f['mean']) ** 2 - self.noise_is_real * sigma ** 2)
            log_density = self._log_density(f, y)
            self.share[used] += 0.01 * (f['weights'].mean(1) - self.share[used])
            if train and t >= FIRST_POINTS:
                self._train_kernels(f, y, log_density)
        self._store(x, y, sigma, errors, surprise)
        self.metric_changed |= not train            # the search then still sorts new points into its cells
        if t < FIRST_POINTS:
            self._set_first_length_scales()
        elif train and t < REPLAY_UNTIL:
            # Train on stored points as well, each predicted without itself
            for j in self.rng.randint(self.n, size=3 if t < WARM_UP else 1):
                f = self._mixture(self.X[j], skip=j)
                self._train_kernels(f, self.Y[j], self._log_density(f, self.Y[j]))
        if self.n >= self.next_look:
            self._follow_spread()
        if self.clock in GRID_AT:
            self._search_grid()
        if self.clock == WARM_UP:
            self._share_metric()
        if self.networks and p > MOST_NETWORKS and self.n >= self.networks[0].next_scaling:
            self._set_directions()
        if train:
            targets, noise = self.Y, self.noise
            if self.directions is not None:
                targets, noise = self.components, self.component_noise
            for j, network in enumerate(self.networks):
                network.observe(self.X[:self.n], targets[:self.n, j], noise[:self.n, j])
        if self.clock % CHECK_EVERY == 0:
            self._check_old_point()

    def _check_old_point(self):
        """Predicts a stored point from the others. If its neighbours are old, the error is used for
        the growth of sigma with their age. The point is the one nearest to a random place in the
        range of the inputs, so that all regions are checked, however few of the points they hold."""
        place = self.x_low + self.check_rng.rand(self.n_coordinates) * (self.x_high - self.x_low)
        j = int(self._neighbours(place, None)[0][0])
        f = self._predict(self.X[j], skip=j)
        if f['age'] < OLD:
            return
        sigma = f['sigma'] * (1 + self.slope * f['beyond'])
        squared_error = (self.Y[j] - f['mean']) ** 2 - self.noise_is_real * self.noise[j]
        self.old.add(f['age'], squared_error / sigma ** 2)
        if self.old.n >= WINDOW_LEAST:
            self.age_slope = growth(self.old.rows)

    def batch_update(self, X, y, sigma=0.0, together=False):
        """Adds several data points, one after the other.

        Args:
            X: The input points, shape (N, n_features).
            y: The target values, shape (N, n_outputs), or (N,) for one output.
            sigma: The standard deviations of the noise: one number, or an
                array of shape (N,) or (N, n_outputs).
            together (bool): Whether the points arrive together, e.g. from
                evaluations in parallel. Each point is then predicted from
                the points stored before this call, and the kernels and
                sigma learn from these predictions. A large batch is added
                in parts of TOGETHER points.
        """
        X = np.atleast_2d(np.asarray(X, float))
        N = len(X)
        if self.n_features is None:
            self.n_features = X.shape[1]
        y = np.asarray(y, float).reshape(N, -1) - self._baseline(X)
        X = self._coordinates(X)
        sigma = np.asarray(sigma, float)
        sigma = np.broadcast_to(sigma[:, None] if sigma.ndim == 1 else sigma, y.shape)
        size = TOGETHER if together else 1
        for start in range(0, N, size):
            part = range(start, min(start + size, N))
            predictions = [self._predict(X[i]) for i in part] if together and self.n >= 3 else []
            for k, i in enumerate(part):
                if predictions:
                    self.last = self.clock, X[i], predictions[k]
                self._update(X[i], y[i], sigma[i])

    def _calibrate(self, f, squared_error):
        """Scales sigma, and its growth outside the neighbours, to the last errors, and sets the
        distance from the centre of its neighbours beyond which a point is outside them."""
        self.recent.add(squared_error / f['unscaled_sigma'] ** 2)
        if self.recent.n >= WINDOW_LEAST:
            recent = self.recent.rows
            if self.noise_is_real:
                # The mean of the errors, from which the noise was subtracted, plus its standard error
                scale = recent.mean(0) + recent.std(0) / np.sqrt(len(recent))
            else:
                scale = variance_scale(recent)
            self.sigma_scale = np.sqrt(np.maximum(scale, 1e-3))
        if f['beyond'] > 0:
            self.far.add(f['beyond'], squared_error / f['sigma'] ** 2)
            if self.far.n >= WINDOW_LEAST:
                self.slope = growth(self.far.rows)
        self.offsets.add(f['from_centre'])
        if self.offsets.n >= WINDOW_LEAST:
            offsets = self.offsets.rows[:, 0]
            k = int(OUTSIDE * len(offsets))
            self.outside = np.partition(offsets, k)[k]

    def _log_density(self, f, y):
        """The log density that each kernel's prediction gives ``y``, up to a constant."""
        m = len(f['neighbours'])
        z2 = (y - f['means']) ** 2 / (f['variances'] * m)
        return -0.5 * np.log(f['variances']) - 0.5 * (m + 1) * np.log1p(z2)

    def _train_kernels(self, f, y, log_density):
        """Gives the kernels their gradients at one point with the prediction ``f``.

        The kernels for the target function share the point by how well they describe it and
        its neighbours, each with at least LEAST_SHARE. The kernel on the network residual
        gets all of it.
        """
        used, total = f['used'], f['scores'] + log_density
        target = ~self.on_residual[used]
        share = np.ones_like(total)
        w = np.exp(total[target] - total[target].max(0))
        share[target] = np.maximum(w / w.sum(0), LEAST_SHARE)
        for j, k in enumerate(used):
            fit = f['fits'][j]
            # Neighbours that all have the same target say nothing about a kernel
            w = np.where(fit['flat'], 0.0, share[j])
            gradient = None
            if w.any():
                gradient = self.kernels[k].gradient(fit, y - f['offset'][j], w / self.n_outputs)
            self.metric_changed |= self.kernels[k].collect(gradient)

    def _set_directions(self):
        """Sets the directions that the networks learn to the leading principal components of the
        stored outputs, turned so that each stays as close as possible to the direction it replaces."""
        n = self.n
        sample = self.Y[self.rng.permutation(n)[:1024]]
        new = np.linalg.svd(sample - sample.mean(0), full_matrices=False)[2][:len(self.networks)]
        if self.directions is not None:
            U, _, Vt = np.linalg.svd(self.directions @ new.T)
            new = (U @ Vt) @ new
        self.directions = new
        self.components[:n], self.component_noise[:n] = self.Y[:n] @ new.T, self.noise[:n] @ (new ** 2).T

    def _set_first_length_scales(self):
        """Sets the length scales of all kernels from the spread of the points so far."""
        X = self.X[:self.n]
        width = X.std(0)
        # A coordinate that is constant so far, to within rounding, gets the largest width of the others
        varies = width > 1e-8 * np.abs(X).max(0)
        width = np.where(varies, width, width[varies].max() if varies.any() else 1.0)
        for k in self.kernels:
            k.L = np.diag(1 / (width * np.sqrt(self.n_coordinates)))
        # The largest spread of each input so far, and the number of points at which it is looked at next
        self.width, self.next_look = width, int(1.5 * self.n) + 1
        self.metric_changed = True

    def _follow_spread(self):
        """Lengthens the length scales of an input whose spread has grown more than GROWTH times
        since the last look: the first points said little about it, and the kernels are slow to
        learn a change of scale that large."""
        width = self.X[:self.n].std(0)
        grown = width > GROWTH * self.width
        if grown.any():
            factor = np.ones(len(width))
            factor[grown] = self.width[grown] / width[grown]
            for k in self.kernels:
                k.L = k.L * factor[:, None]
            self.metric_changed = True
        self.width, self.next_look = np.maximum(self.width, width), int(1.5 * self.n) + 1

    def _search_grid(self):
        """Tries the factors of GRID_SCALES on the matrix of each kernel of the target function, on up
        to 128 points, and keeps the best. The current matrix is kept unless another is clearly better."""
        i = self.rng.permutation(self.n)[:128]
        X, Y = self.X[i] - self.X[i].mean(0), self.Y[i]
        noise = self._relative_noise(i)
        for k in self.kernels:
            if k.on_residual:
                continue
            L, scores = k.L, []
            for scale in GRID_SCALES:
                k.L = L * scale
                scores.append(k.condition(X, Y, noise, FLAT * self.spread)['score'].sum() + 2.0 * (scale == 1))
            k.L = L * GRID_SCALES[int(np.argmax(scores))]
        self.metric_changed = True

    def _share_metric(self):
        """Gives all kernels the matrix and the noise term of the most used kernel of the target function."""
        best = self.kernels[int(np.argmax(np.where(self.on_residual, -1.0, self.share)))]
        for k in self.kernels:
            k.L, k.log_noise = best.L, best.log_noise
        self.metric_changed = True

    def _store(self, x, y, sigma, errors, surprise):
        if self.n == self.max_points:
            self._forget()
        n = self.n
        if n == len(self.X):            # the arrays are full: double them, up to the memory limit
            more = min(n, (self.max_points or 2 * n) - n)
            for name, a in zip(ROWS, self._rows()):
                setattr(self, name, np.concatenate((a, np.empty((more, *a.shape[1:])))))
        self.X[n], self.Y[n], self.noise[n], self.errors[n] = x, y, sigma ** 2, errors
        if self.directions is not None:
            self.components[n], self.component_noise[n] = self.directions @ y, self.directions ** 2 @ sigma ** 2
        self.surprise[n] = surprise
        self.clock += 1
        self.arrival[n] = self.clock
        self.low, self.high = np.minimum(self.low, y), np.maximum(self.high, y)
        self.x_low, self.x_high = np.minimum(self.x_low, x), np.maximum(self.x_high, x)
        self.nearest.add(x)
        self.n += 1
        if self.clock < 100 or self.clock % 50 == 0:
            spread = self.Y[:self.n].var(0)
            self.spread = np.where(spread > 0, spread, 1.0)

    # -- memory -------------------------------------------------------------------------
    def _forget(self):
        """Drops a tenth of the points: half of them those that were predicted most accurately when
        they arrived, the other half at random."""
        n = self.n
        rest = np.argsort(self.surprise[:n], kind='stable')[n // 20:]
        keep = np.sort(rest[self.rng.permutation(len(rest))[n // 10 - n // 20:]])
        for a in self._rows():
            a[:len(keep)] = a[keep]
        self.n = len(keep)
        self.nearest.rebuild(self.nearest.M, self.X[:self.n])

    def _rows(self):
        """The arrays with a row per stored point."""
        return [getattr(self, name) for name in ROWS]

    @property
    def memory_mb(self):
        arrays = [*self._rows(), self.nearest.X]
        if self.nearest.n_cells:
            arrays += [self.nearest.cells, self.nearest.members]
        return (sum(a.nbytes for a in arrays) + sum(network.nbytes for network in self.networks)) / 2 ** 20

    # -- files --------------------------------------------------------------------------
    def save(self, path):
        """Saves the learner to a file, which `StreamGP.load` reads. The file is written under a
        temporary name and then renamed, so a reader of ``path`` never sees a partial file."""
        temporary = f"{path}.tmp"
        with open(temporary, 'wb') as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)

    @staticmethod
    def load(path):
        """Loads a learner from a file written by `save`."""
        with open(path, 'rb') as file:
            return pickle.load(file)
