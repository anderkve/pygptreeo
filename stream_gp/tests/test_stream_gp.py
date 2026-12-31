import os
import tempfile
import unittest

import numpy as np

from streamgp import StreamGP
from streamgp.nearest_points import NearestPoints
from streamgp.stream_gp import KERNELS, StreamKernel, value_at
from streamgp.stream_network import StreamNetwork, silu


def target(X):
    return np.sin(5 * X[:, 0]) + X[:, 1] * X[:, 2]


def cauchy(r2):
    """A user-defined kernel: the correlation at the squared distance r2, and its derivative by r2."""
    k = 1 / (1 + r2)
    return k, -k ** 2


def with_ratio(X):
    """Coordinates given by the user: the inputs and the ratio of the first two."""
    return np.column_stack((X, X[:, 0] / (0.1 + X[:, 1])))


def rough_target(X):
    """A baseline given by the user: an approximation of `target`."""
    return np.sin(5 * X[:, 0])


def run(X, y, sigma=1e-6, **kwargs):
    """Runs a stream: each point is predicted, then learned. Returns the learner and the predictions."""
    learner = StreamGP(random_state=0, **kwargs)
    y = np.reshape(y, (len(X), -1))
    mean, std = np.empty(y.shape), np.empty(y.shape)
    for i, x in enumerate(X):
        m, s = learner.predict(x)
        mean[i], std[i] = m[0], s[0]
        learner.update(x, y[i], sigma)
    return learner, mean.squeeze(), std.squeeze()


class TestStreamKernel(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(0)
        self.X = 0.3 * self.rng.randn(20, 3)
        self.Y = np.column_stack((np.sin(3 * self.X[:, 0]) + self.X[:, 1] * self.X[:, 2], np.cos(2 * self.X[:, 1])))
        self.noise = np.full(20, 1e-3)

    def kernel(self, kind):
        k = StreamKernel(3, kind, False)
        k.L = 1.5 * np.eye(3) + 0.2 * self.rng.randn(3, 3)
        k.log_noise = np.log(1e-2)
        return k

    def test_gradient(self):
        y, weights, m, h = np.array([0.05, 0.9]), np.array([0.7, 0.2]), 20, 1e-5
        for kind in KERNELS:
            k = self.kernel(kind)

            def loss():
                f = k.condition(self.X, self.Y, self.noise, np.zeros(2))
                chi2 = f['chi2'] + (y - f['mean']) ** 2 / f['v']
                each = 0.5 * np.log(f['v']) + (m + 1) / 2 * np.log(chi2) - m / 2 * np.log(f['chi2'])
                return weights @ each

            metric, noise, amplitude = k.gradient(k.condition(self.X, self.Y, self.noise, np.zeros(2)), y, weights)
            L = k.L
            for a in range(3):
                for b in range(3):
                    S = np.zeros((3, 3)); S[a, b] = h
                    k.L = L + L @ S; up = loss()
                    k.L = L - L @ S; down = loss()
                    self.assertAlmostEqual((up - down) / (2 * h), metric[a, b], places=6)
            k.L = L
            for name, value in (('log_noise', noise), ('log_amplitude', amplitude)):
                p = getattr(k, name)
                setattr(k, name, p + h); up = loss()
                setattr(k, name, p - h); down = loss()
                setattr(k, name, p)
                self.assertAlmostEqual((up - down) / (2 * h), value, places=6)

    def test_a_step_is_limited(self):
        """No row of the matrix changes by more than 30% in a step, however large the gradient."""
        k = StreamKernel(5, 'matern52', False)
        metric = np.full((5, 5), 1e6)
        np.fill_diagonal(metric, 1e-3)
        k.learn(metric, 0.0, 0.0)
        self.assertLessEqual(np.abs(k.L - np.eye(5)).sum(1).max(), 0.3 + 1e-12)

    def test_slopes_of_the_kernels(self):
        r2, h = np.linspace(0.01, 9.0, 50), 1e-6
        for kernel in KERNELS.values():
            np.testing.assert_allclose(kernel(r2)[1], (kernel(r2 + h)[0] - kernel(r2 - h)[0]) / (2 * h), rtol=1e-6)
            self.assertEqual(kernel(np.zeros(1))[0][0], 1.0)

    def test_left_out_score(self):
        k = self.kernel('matern32')
        f = k.condition(self.X, self.Y, self.noise, np.zeros(2))
        amplitude, total = f['chi2'] / 19, np.zeros(2)
        for i in range(20):
            j = np.arange(20) != i
            g = k.condition(self.X[j] - self.X[i], self.Y[j], self.noise[j], np.zeros(2))
            v = amplitude * (g['v'] + self.noise[i])
            total += -0.5 * np.log(v) - 0.5 * (self.Y[i] - g['mean']) ** 2 / v
        np.testing.assert_allclose(total, f['score'], atol=1e-6)

    def test_a_neighbour_that_has_faded_out(self):
        """With nothing left of the furthest neighbour the fit is that of the others, and two
        neighbours of which as much is left can change places."""
        k = self.kernel('matern52')
        order = np.argsort((self.X ** 2).sum(1))
        X, Y, noise = self.X[order], self.Y[order], self.noise[order]
        present = np.ones(20)
        present[-1] = 0.0
        with_it, without = k.condition(X, Y, noise, np.zeros(2), present), k.condition(X[:-1], Y[:-1], noise[:-1], np.zeros(2))
        present[-4:] = 0.7, 0.4, 0.4, 0.1
        swapped = np.arange(20)
        swapped[[17, 18]] = 18, 17
        one, other = k.condition(X, Y, noise, np.zeros(2), present), k.condition(X[swapped], Y[swapped], noise[swapped], np.zeros(2), present)
        for name in ('mean', 'var', 'score'):
            np.testing.assert_allclose(with_it[name], without[name], rtol=1e-8)
            np.testing.assert_allclose(one[name], other[name], rtol=1e-8)
        self.assertGreater(np.abs(one['mean'] - with_it['mean']).max(), 1e-6)

    def test_value_at(self):
        """The value at a position in the rising order, for values that count with weights."""
        values, weights = np.random.RandomState(0).rand(30, 2), np.ones(30)
        np.testing.assert_allclose(value_at(12, values, weights), np.sort(values, axis=0)[12])
        weights[5] = 0.0
        np.testing.assert_allclose(value_at(12, values, weights), np.sort(np.delete(values, 5, 0), axis=0)[12])
        ordered = np.arange(4.0)
        self.assertAlmostEqual(value_at(1, ordered, np.array([1, 0.25, 1, 1])), 0.25 * 1 + 0.75 * 2)

    def test_outputs_do_not_mix(self):
        k = self.kernel('matern52')
        both = k.condition(self.X, self.Y, self.noise, np.zeros(2))
        for j in range(2):
            one = k.condition(self.X, self.Y[:, j:j + 1], self.noise, np.zeros(1))
            for name in ('mean', 'var', 'score'):
                np.testing.assert_allclose(both[name][j], one[name][0], rtol=1e-10)


class TestStreamNetwork(unittest.TestCase):
    def test_slope_of_the_activation(self):
        z, h = np.linspace(-800, 800, 41), 1e-5
        value, slope = silu(z)
        self.assertTrue(np.isfinite(value).all())
        np.testing.assert_allclose((silu(z + h)[0] - silu(z - h)[0]) / (2 * h), slope, atol=1e-8)

    def test_rescaling_keeps_the_function(self):
        rng = np.random.RandomState(0)
        X = rng.rand(300, 3); y = target(X)
        net = StreamNetwork(3, rng)
        for n in range(1, 101):
            net.observe(X[:n], y[:n], np.zeros(n))
        before = net(X)
        net.rescale(1.2 * X + 1, 3 * y - 2)
        np.testing.assert_allclose(net(X), before, atol=1e-10)

    def test_rescaling_after_a_large_growth_of_the_spread(self):
        """The weights for an input whose spread grows a million times stay small."""
        rng = np.random.RandomState(0)
        X = rng.rand(200, 3)
        X[:100, 0] = 0.5 + 1e-6 * X[:100, 0]
        net = StreamNetwork(3, rng)
        for n in range(1, 201):
            net.observe(X[:n], target(X[:n]), np.zeros(n))
        self.assertLess(np.abs(net.W[0][:, 0]).max(), 100)

    def test_an_accurate_network_trains_more_often(self):
        rng = np.random.RandomState(0)
        X = rng.rand(1500, 3)
        steps = []
        for y in (target(X), rng.randn(1500)):         # a target that the network learns, and noise
            net = StreamNetwork(3, rng)
            for n in range(1, 1501):
                net.observe(X[:n], y[:n], np.zeros(n))
            steps.append(net.steps)
        self.assertLessEqual(steps[1], 1500 // 6)
        self.assertGreater(steps[0], 3 * steps[1])

    def test_learns(self):
        rng = np.random.RandomState(0)
        X = rng.rand(3000, 3); y = target(X)
        net = StreamNetwork(3, rng)
        for n in range(1, 2001):
            net.observe(X[:n], y[:n], np.zeros(n))
        self.assertLess(np.std(net(X[2000:]) - y[2000:]), 0.02 * y.std())


class TestNearestPoints(unittest.TestCase):
    def test_finds_the_nearest_points(self):
        """All of them where few cells lie within their reach, and most of them otherwise."""
        rng = np.random.RandomState(0)
        for d, n, least in ((3, 6000, 1.0), (8, 6000, 1.0), (10, 20000, 0.9)):
            X = rng.rand(n, d)
            M = np.diag(np.arange(1.0, d + 1)); M /= np.trace(M)
            points = NearestPoints(d)
            for x in X[:n - 1000]:
                points.add(x)
            points.rebuild(M, X[:n - 1000])
            for x in X[n - 1000:]:
                points.add(x)
            self.assertGreater(points.n_cells, 16)
            found = []
            for q in rng.rand(50, d):
                D = np.einsum('ij,jk,ik->i', X - q, M, X - q)
                i, squared, beyond = points.search(q, 64)
                np.testing.assert_allclose(squared, D[i], rtol=1e-9)
                self.assertTrue(np.all(np.diff(squared) >= 0))         # the nearest first
                self.assertGreaterEqual(beyond, squared[-1])
                found.append(len(np.intersect1d(i, np.argsort(D)[:64])) / 64)
                if least == 1.0:
                    self.assertAlmostEqual(beyond, np.sort(D)[64], places=12)
            self.assertGreaterEqual(np.mean(found), least)

    def test_skips_a_point(self):
        X = np.random.RandomState(0).rand(4000, 3)
        for n in (30, 4000):
            points = NearestPoints(3)
            for x in X[:n]:
                points.add(x)
            points.rebuild(np.eye(3) / 3, X[:n])
            self.assertEqual(points.search(X[7], 20)[0][0], 7)
            self.assertNotIn(7, points.search(X[7], 20, skip=7)[0])
            self.assertEqual(len(np.unique(points.search(X[7], 64, skip=7)[0])), min(64, n - 1))
            self.assertEqual(points.search(X[7], 64, skip=7)[2] is None, n == 30)       # no point beyond all the others

    def test_cells_are_made_again_with_many_new_points(self):
        X = np.random.RandomState(0).rand(21200, 3)
        points = NearestPoints(3)
        for x in X[:20000]:
            points.add(x)
        points.rebuild(np.eye(3) / 3, X[:20000])
        for x in X[20000:21000]:
            points.add(x)
        self.assertFalse(points.is_outdated())
        for x in X[21000:]:
            points.add(x)
        self.assertTrue(points.is_outdated())


class TestStreamGP(unittest.TestCase):
    def setUp(self):
        self.X = np.random.RandomState(0).rand(1200, 3)
        self.y = target(self.X)

    def test_error_and_coverage(self):
        _, mean, sigma = run(self.X, self.y)
        error = np.abs(mean - self.y)[600:]
        self.assertLess(np.sqrt(np.mean(error ** 2)), 0.01 * self.y.std())
        self.assertTrue(0.6 < np.mean(error < sigma[600:]) < 0.9)
        self.assertGreater(np.mean(error < 2 * sigma[600:]), 0.9)

    def test_without_the_network(self):
        learner, mean, _ = run(self.X[:600], self.y[:600], network=False)
        self.assertEqual(len(learner.kernels), 2)
        self.assertLess(np.abs(mean - self.y[:600])[300:].max(), 0.05)

    def test_units_do_not_matter(self):
        _, a, sa = run(self.X[:400], self.y[:400])
        _, b, sb = run(1000 * self.X[:400] - 300, 50 * self.y[:400] + 7, sigma=50e-6)
        np.testing.assert_allclose((b[1:] - 7) / 50, a[1:], atol=1e-3)        # the first has no data to go by
        np.testing.assert_allclose(np.median(sb / 50 / sa), 1, atol=0.05)

    def test_noise_is_real(self):
        noise = 0.1
        y = self.y + noise * np.random.RandomState(1).randn(1200)
        cover = {}
        for real in (False, True):
            _, mean, sigma = run(self.X, y, sigma=noise, noise_is_real=real)
            cover[real] = np.mean(np.abs(mean - self.y)[600:] < sigma[600:])
        self.assertGreater(cover[False], 0.85)
        self.assertLess(cover[True], cover[False] - 0.05)

    def test_a_prediction_does_not_step(self):
        """Along a line the mean and sigma change gradually where the set of neighbours changes."""
        learner, *_ = run(self.X[:600], self.y[:600])
        line = np.array([0.2, 0.3, 0.4]) + np.linspace(0, 1, 300)[:, None] * np.array([0.6, 0.3, 0.1])
        found = [np.sort(learner._neighbours(x, None)[0]) for x in line]
        changes = 0
        for a, b, before, after in zip(line[:-1], line[1:], found[:-1], found[1:]):
            if np.array_equal(before, after):
                continue
            changes += 1
            for _ in range(40):         # the place of the change, by halving
                middle = 0.5 * (a + b)
                if np.array_equal(np.sort(learner._neighbours(middle, None)[0]), before):
                    a = middle
                else:
                    b = middle
            (mean_a, sigma_a), (mean_b, sigma_b) = learner.predict(a), learner.predict(b)
            self.assertLess(abs(mean_a - mean_b)[0, 0], 1e-3 * sigma_a[0, 0])
            self.assertLess(abs(sigma_a - sigma_b)[0, 0], 1e-3 * sigma_a[0, 0])
        self.assertGreater(changes, 50)

    def test_sigma_grows_away_from_the_points(self):
        """The stream moves along the first input. Sigma grows for input points further ahead of it."""
        rng = np.random.RandomState(0)
        X = rng.rand(1500, 3); X[:, 0] = np.linspace(0, 0.6, 1500) + 0.02 * rng.randn(1500)
        learner, *_ = run(X, np.sin(15 * X[:, 0]) + X[:, 1] * X[:, 2])
        self.assertGreater(learner.slope[0], 0)
        queries = rng.rand(30, 3)
        sigma = []
        for x0 in (0.3, 0.7, 1.0):
            queries[:, 0] = x0
            sigma.append(learner.predict(queries)[1].mean())
        self.assertTrue(sigma[0] < sigma[1] < sigma[2])

    def test_a_point_at_the_edge_of_the_stream_is_outside_its_neighbours(self):
        """A stream with a first input below 0.6. About one in ten of its points arrived outside their
        neighbours. A point in the middle of its region is inside them. A point at the edge is not,
        and its sigma grows at the rate learned from the points that arrived outside."""
        rng = np.random.RandomState(1)
        X = rng.rand(1500, 2) * (0.6, 1)
        learner, *_ = run(X, np.sin(6 * X[:, 0]) * np.cos(4 * X[:, 1]))
        self.assertEqual(learner.offsets.n, 1497)       # the points that were predicted from neighbours
        self.assertTrue(100 < learner.far.n < 250)
        self.assertGreater(learner.slope[0], 0)
        middle, edge = np.array([0.3, 0.5]), np.array([0.6, 0.5])
        self.assertEqual(learner._predict(middle)['beyond'], 0)
        f = learner._predict(edge)
        self.assertGreater(f['beyond'], 0.05)
        np.testing.assert_allclose(learner.predict(edge)[1][0], f['sigma'] * (1 + learner.slope * f['beyond']) * (1 + learner.age_slope * f['age']))

    def test_sigma_grows_with_the_age_of_the_neighbours(self):
        """The stream moves to a small region. If sigma then becomes too small for the stored points
        elsewhere, it grows where the neighbours are old."""
        rng = np.random.RandomState(0)
        X = np.vstack((rng.rand(300, 3), 0.9 + 0.02 * rng.randn(300, 3)))
        learner = StreamGP(random_state=0)
        learner.batch_update(X, target(X), 1e-6)
        old, new = np.full(3, 0.2), np.full(3, 0.9)
        self.assertGreater(learner._predict(old)['age'], 0.45)
        self.assertLess(learner._predict(new)['age'], 0.1)
        learner.sigma_scale = learner.sigma_scale / 10
        before = [learner.predict(x)[1][0, 0] for x in (old, new)]
        for _ in range(100):
            learner._check_old_point()
        growth = [learner.predict(x)[1][0, 0] / b for x, b in zip((old, new), before)]
        self.assertGreater(growth[0], 3)
        self.assertLess(growth[1], 1.5)

    def test_a_point_that_is_only_stored(self):
        """With ``train=False`` a point is stored, and the kernels and the network stay as they are."""
        learner, *_ = run(self.X[:400], self.y[:400])
        before = [k.L.copy() for k in learner.kernels] + [W.copy() for W in learner.networks[0].W]
        error = np.abs(learner.predict(self.X[400:440])[0][:, 0] - self.y[400:440]).max()
        for x, y in zip(self.X[400:440], self.y[400:440]):
            learner.update(x, y, 1e-6, train=False)
        for a, b in zip([k.L for k in learner.kernels] + learner.networks[0].W, before):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(learner.n, 440)
        self.assertLess(np.abs(learner.predict(self.X[400:440])[0][:, 0] - self.y[400:440]).max(), 0.01 * error)

    def test_stored_points_enter_the_cells_of_the_search(self):
        """Also points that are only stored are sorted into the cells of the neighbour search."""
        X = np.random.RandomState(0).rand(5000, 3)
        y = target(X)
        learner = StreamGP(random_state=0)
        learner.batch_update(X[:1600], y[:1600], 1e-6)
        for x, v in zip(X[1600:], y[1600:]):
            learner.update(x, v, 1e-6, train=False)
        self.assertLessEqual(learner.nearest.n - learner.nearest.n_in_cells, 2500)

    def test_extrapolation_is_limited(self):
        X = 0.1 * self.X[:300]
        learner, *_ = run(X, 1 + 10 * X[:, 0])
        self.assertAlmostEqual(learner.predict([0.11, 0.05, 0.05])[0][0, 0], 2.1, delta=0.02)
        self.assertLess(learner.predict([5.0, 0.05, 0.05])[0][0, 0], 3.001)

    def test_odd_streams(self):
        """A constant target, a constant input, one point repeated, and a single input."""
        rng = np.random.RandomState(0)
        same = np.tile(self.X[:1], (250, 1))
        flat = self.X[:250].copy(); flat[:, 1] = 0.5
        for X, y in ((self.X[:250], np.full(250, 3.0)), (flat, target(flat)), (same, 1 + 0.1 * rng.randn(250)),
                     (self.X[:250, :1], self.X[:250, 0] ** 2)):
            with np.errstate(all='raise', under='ignore'):
                learner, mean, sigma = run(X, y, sigma=0.01)
            self.assertTrue(np.isfinite(mean).all() and np.isfinite(sigma).all() and (sigma > 0).all())
            self.assertLess(np.abs(mean[100:] - y[100:]).max(), 0.6)

    def test_a_flat_region_trains_no_kernel(self):
        """Points in a region where the target is constant do not change the kernels."""
        X = np.random.RandomState(0).rand(1300, 3)
        y = target(X)
        X[1000:] += 5
        y[1000:] = 2.0
        learner = StreamGP(random_state=0)
        learner.batch_update(X[:1100], y[:1100], 1e-6)
        before = [k.L.copy() for k in learner.kernels[:2]]
        learner.batch_update(X[1100:], y[1100:], 1e-6)
        for k, L in zip(learner.kernels, before):
            np.testing.assert_array_equal(k.L, L)
        np.testing.assert_allclose(learner.predict(X[-5:])[0], 2.0, atol=1e-9)

    def test_no_kernel_stops_learning(self):
        """A kernel with length scales that are far too long is still trained."""
        X = np.random.RandomState(0).rand(700, 3)
        y = target(X)
        learner = StreamGP(network=False, random_state=0)
        learner.batch_update(X[:400], y[:400], 1e-6)
        poor = learner.kernels[0]
        poor.L = poor.L / 30
        before = np.linalg.norm(poor.L)
        learner.batch_update(X[400:], y[400:], 1e-6)
        self.assertGreater(np.linalg.norm(poor.L), 1.2 * before)

    def test_batches(self):
        """`batch_update` gives the same learner as `predict` and `update` point by point."""
        a, *_ = run(self.X[:300], self.y[:300])
        b, c = StreamGP(random_state=0), StreamGP(random_state=0)
        b.batch_update(self.X[:300], self.y[:300], 1e-6)
        c.batch_update(self.X[:150], self.y[:150, None], np.full((150, 1), 1e-6))
        c.batch_update(self.X[150:300], self.y[150:300], np.full(150, 1e-6))
        mean, std = a.predict(self.X[500:520])
        self.assertEqual(mean.shape, (20, 1))
        for other in (b, c):
            np.testing.assert_array_equal(other.predict(self.X[500:520]), (mean, std))

    def test_points_that_arrive_together(self):
        """With ``together`` each point of a batch is predicted without the others."""
        rng = np.random.RandomState(0)
        X = rng.rand(320, 3)
        X[300:] = X[300] + 1e-3 * rng.randn(20, 3)      # a cluster of points near each other
        y = target(X)
        surprise = {}
        for together in (True, False):
            learner = StreamGP(random_state=0)
            learner.batch_update(X[:300], y[:300], 1e-6)
            before = learner.predict(X[300:])[0][:, 0]
            learner.batch_update(X[300:], y[300:], 1e-6, together=together)
            surprise[together] = learner.surprise[300:320]
        np.testing.assert_allclose(surprise[True], (y[300:] - before) ** 2 / learner.spread[0], rtol=1e-9)
        self.assertLess(np.median(surprise[False][5:]), 0.1 * np.median(surprise[True][5:]))

    def test_a_large_batch_together(self):
        """A batch of many points that arrive together leaves the kernels usable."""
        X = np.random.RandomState(0).rand(2800, 3)
        y = target(X)
        learner = StreamGP(random_state=0)
        learner.batch_update(X[:300], y[:300], 1e-6)
        learner.batch_update(X[300:2300], y[300:2300], 1e-6, together=True)
        error = learner.predict(X[2300:])[0][:, 0] - y[2300:]
        self.assertLess(np.sqrt(np.mean(error ** 2)), 1e-5)

    def test_save_and_load(self):
        learner, *_ = run(self.X[:400], self.y[:400])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'learner.pkl')
            learner.save(path)
            loaded = StreamGP.load(path)
            self.assertEqual(os.listdir(folder), ['learner.pkl'])
        for g in (learner, loaded):
            g.batch_update(self.X[400:450], self.y[400:450], 1e-6)
        np.testing.assert_array_equal(loaded.predict(self.X[500:520]), learner.predict(self.X[500:520]))

    def test_chosen_kernels(self):
        """Kernels chosen by name and a user-defined kernel work, also after saving and loading."""
        plain, mean, _ = run(self.X, self.y)
        named, same, _ = run(self.X, self.y, kernels=('matern32', 'matern52'), residual_kernel='matern52')
        np.testing.assert_array_equal(same, mean)
        self.assertEqual(len(plain.kernels), 3)
        for kwargs in (dict(kernels=('matern52', cauchy)), dict(kernels=('rbf',), residual_kernel=cauchy),
                       dict(kernels=(cauchy,), network=False)):
            learner, mean, sigma = run(self.X, self.y, **kwargs)
            self.assertEqual(len(learner.kernels), len(kwargs['kernels']) + kwargs.get('network', True))
            error = np.abs(mean - self.y)[600:]
            self.assertLess(np.sqrt(np.mean(error ** 2)), 0.05 * np.ptp(self.y))
            self.assertGreater(np.mean(error <= 2 * sigma[600:]), 0.85)
            with tempfile.TemporaryDirectory() as folder:
                learner.save(os.path.join(folder, 'learner.pkl'))
                loaded = StreamGP.load(os.path.join(folder, 'learner.pkl'))
            np.testing.assert_array_equal(loaded.predict(self.X[:5]), learner.predict(self.X[:5]))

    def test_coordinates_and_baseline(self):
        """A learner with coordinates and a baseline is a plain learner of the target minus the
        baseline in these coordinates, also for points that arrive together, for points that are
        only stored, and after loading."""
        X, y = self.X[:400], self.y[:400]
        Z, rest = with_ratio(X), y - rough_target(X)
        learner, mean, sigma = run(X[:300], y[:300], coordinates=with_ratio, baseline=rough_target)
        plain, plain_mean, plain_sigma = run(Z[:300], rest[:300])
        np.testing.assert_allclose(mean, plain_mean + rough_target(X[:300]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(sigma, plain_sigma, rtol=1e-12)
        self.assertEqual((learner.n_features, learner.n_coordinates), (3, 4))
        learner.batch_update(X[300:340], y[300:340], 1e-6, together=True)
        plain.batch_update(Z[300:340], rest[300:340], 1e-6, together=True)
        for i in range(340, 360):
            learner.update(X[i], y[i], 1e-6, train=False)
            plain.update(Z[i], rest[i], 1e-6, train=False)
        self.assertEqual(learner.n, 360)
        with tempfile.TemporaryDirectory() as folder:
            learner.save(os.path.join(folder, 'learner.pkl'))
            loaded = StreamGP.load(os.path.join(folder, 'learner.pkl'))
        expected = plain.predict(Z[360:])
        for g in (learner, loaded):
            mean, sigma = g.predict(X[360:])
            np.testing.assert_allclose(mean, expected[0] + rough_target(X[360:])[:, None], rtol=0, atol=1e-12)
            np.testing.assert_allclose(sigma, expected[1], rtol=1e-12)

    def test_a_coordinate_that_is_nearly_constant(self):
        """A coordinate that varies only within rounding over the first points, and by much more later."""
        X = self.X[:600].copy()
        X[:, 0] = np.linspace(0, 1, 600)
        saturating = lambda X: np.column_stack((X, np.tanh(40 * (X[:, 0] - 0.5))))
        self.assertLess(np.ptp(saturating(X[:10])[:, 3]), 1e-12)
        _, mean, sigma = run(X, target(X), coordinates=saturating)
        self.assertTrue(np.isfinite(mean).all() and np.isfinite(sigma).all())
        self.assertLess(np.sqrt(np.mean((mean - target(X))[300:] ** 2)), 0.05)

    def test_inputs_with_an_odd_start(self):
        """The first input hardly varies over the first points, or has a single value there and
        then a spread far larger than that of the other inputs."""
        hardly, single = self.X.copy(), self.X.copy()
        hardly[:100, 0] = 0.5 + 1e-6 * hardly[:100, 0]
        single[:100, 0] = 0.5
        for X, units in ((hardly, 1.0), (single, 1e6)):
            _, mean, _ = run(X * [units, 1, 1], target(X))
            self.assertLess(np.sqrt(np.mean((mean - target(X))[800:] ** 2)), 5e-3 * self.y.std())

    def test_sigma_is_optional(self):
        learner = StreamGP(random_state=0)
        learner.batch_update(self.X[:50], self.y[:50])
        learner.update(self.X[50], self.y[50])
        self.assertEqual(learner.n, 51)

    def test_values_that_are_not_finite(self):
        with np.errstate(all='ignore'):
            with self.assertRaises(ValueError):
                StreamGP(coordinates=lambda X: np.log(X - 2)).update(self.X[0], 1.0, 1e-6)
            with self.assertRaises(ValueError):
                StreamGP(baseline=lambda X: X[:, 0] / 0).predict(self.X[:3])

    def test_a_baseline_for_each_output(self):
        Y = np.column_stack((self.y, 2 * self.y))[:300]
        both = lambda X: np.column_stack((rough_target(X), 2 * rough_target(X)))
        _, mean, sigma = run(self.X[:300], Y, n_outputs=2, baseline=both)
        _, plain_mean, plain_sigma = run(self.X[:300], Y - both(self.X[:300]), n_outputs=2)
        np.testing.assert_allclose(mean, plain_mean + both(self.X[:300]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(sigma, plain_sigma, rtol=1e-12)

    def test_before_any_point(self):
        mean, std = StreamGP(n_outputs=2).predict(np.zeros((3, 4)))
        self.assertEqual((mean.shape, std.shape), ((3, 2), (3, 2)))


class TestMemoryLimit(unittest.TestCase):
    def test_stays_within_the_limit(self):
        """A stream that moves along the first input, with a memory limit."""
        rng = np.random.RandomState(0)
        X = rng.rand(3000, 3); X[:, 0] = np.linspace(0, 1, 3000) + 0.03 * rng.randn(3000)
        y = np.sin(8 * X[:, 0]) + X[:, 1] * X[:, 2]
        learner = StreamGP(max_memory_mb=0.5, random_state=0)
        mean, largest = np.empty(3000), 0.0
        for i in range(3000):
            mean[i] = learner.predict(X[i])[0][0, 0]
            learner.update(X[i], y[i], 1e-6)
            largest = max(largest, learner.memory_mb)
        self.assertLess(largest, 0.5)
        self.assertLess(learner.n, 3000)
        self.assertGreater(learner.n, 1000)
        self.assertLess(np.sqrt(np.mean((mean - y)[1500:] ** 2)), 0.01 * y.std())

    def test_the_points_predicted_best_go_first(self):
        X = np.random.RandomState(0).rand(600, 3)
        learner, *_ = run(X, target(X))
        before = np.sort(learner.surprise[:600])
        learner._forget()
        self.assertEqual(learner.n, 540)
        self.assertGreater(learner.surprise[:540].min(), before[29])
        self.assertTrue(np.isfinite(learner.predict(X[:3])[0]).all())

    def test_no_limit(self):
        X = np.random.RandomState(0).rand(300, 3)
        learner, *_ = run(X, target(X))
        self.assertEqual(learner.n, 300)
        self.assertGreater(learner.memory_mb, 0)


class TestOutputs(unittest.TestCase):
    def setUp(self):
        self.X = np.random.RandomState(0).rand(700, 3)
        self.y = target(self.X)

    def test_outputs_that_agree(self):
        """An output that is another output in other units gets the same predictions in those units."""
        Y = np.column_stack((self.y, 3 * self.y + 1))
        _, one, one_sigma = run(self.X, self.y, network=False)
        _, two, two_sigma = run(self.X, Y, sigma=(1e-6, 3e-6), n_outputs=2, network=False)
        np.testing.assert_allclose(two[5:, 0], one[5:], atol=1e-7)
        np.testing.assert_allclose(two[5:, 1], 3 * one[5:] + 1, atol=3e-7)
        np.testing.assert_allclose(two_sigma[5:, 1], 3 * two_sigma[5:, 0], rtol=1e-4)
        np.testing.assert_allclose(two_sigma[5:, 0], one_sigma[5:], rtol=1e-4)

    def test_outputs_that_differ(self):
        Y = np.column_stack((self.y, np.cos(4 * self.X[:, 2]) * self.X[:, 0], np.full(700, 2.0)))
        learner, mean, sigma = run(self.X, Y, n_outputs=3)
        error = np.abs(mean - Y)[400:]
        self.assertLess(error[:, :2].max(), 0.05)
        self.assertLess(error[:, 2].max(), 1e-6)
        self.assertTrue(np.all(np.mean(error[:, :2] < 2 * sigma[400:, :2], axis=0) > 0.85))
        self.assertEqual(learner.predict(self.X[:5])[0].shape, (5, 3))

    def test_many_outputs(self):
        """With more than 32 outputs the networks learn components of the outputs."""
        grid = np.linspace(0, 1, 40)
        Y = np.sin(4 * self.X[:, :1] + 3 * grid) + self.X[:, 1:2] * self.X[:, 2:] * grid
        learner, mean, sigma = run(self.X, Y, n_outputs=40, max_memory_mb=2.0)
        self.assertEqual(len(learner.networks), 8)
        self.assertLess(learner.n, 700)
        n, D = learner.n, learner.directions
        np.testing.assert_allclose(D @ D.T, np.eye(8), atol=1e-10)
        np.testing.assert_allclose(learner.components[:n], learner.Y[:n] @ D.T, atol=1e-10)
        error = np.abs(mean - Y)[400:]
        self.assertLess(error.max(), 0.05)
        self.assertGreater(np.mean(error < 2 * sigma[400:]), 0.85)
        # New directions are those nearest to the old ones
        learner._set_directions()
        M = D @ learner.directions.T
        np.testing.assert_allclose(M, M.T, atol=1e-10)
        self.assertGreater(np.linalg.eigvalsh(M).min(), -1e-10)


if __name__ == '__main__':
    unittest.main()
