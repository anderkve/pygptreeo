"""python -m unittest prototypes/stream_gp/test_stream_gp.py"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nearest import NearestPoints
from network import Network
from stream_gp import PRIOR, Kernel, StreamGP


def target(X):
    return np.sin(5 * X[:, 0]) + X[:, 1] * X[:, 2]


def run(X, y, sigma=1e-6, **kwargs):
    learner = StreamGP(X.shape[1], **kwargs)
    out = np.empty((len(X), 2))
    for i, x in enumerate(X):
        out[i] = learner.predict(x)
        learner.update(x, y[i], sigma)
    return learner, out[:, 0], out[:, 1]


class TestKernel(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(0)
        self.X = 0.3 * self.rng.randn(20, 3)
        self.y = np.sin(3 * self.X[:, 0]) + self.X[:, 1] * self.X[:, 2]
        self.noise = np.full(20, 1e-3)

    def kernel(self, smoothness):
        k = Kernel(3, smoothness, False)
        k.L = 1.5 * np.eye(3) + 0.2 * self.rng.randn(3, 3)
        k.log_noise = np.log(1e-2)
        return k

    def test_gradient(self):
        y, m, h = 0.05, 20, 1e-5
        for smoothness in (1.5, 2.5):
            k = self.kernel(smoothness)

            def loss():
                f = k.condition(self.X, self.y, self.noise, 0.0)
                chi2 = f['chi2'] + (y - f['mean']) ** 2 / f['v']
                return (0.5 * np.log(f['v']) + (m + 1) / 2 * np.log(chi2) - m / 2 * np.log(f['chi2'])
                        + 0.5 * PRIOR * np.sum(f['Z'] ** 2) / m)

            metric, noise, amplitude = k.gradient(k.condition(self.X, self.y, self.noise, 0.0), y)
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

    def test_left_out_score(self):
        k = self.kernel(1.5)
        f = k.condition(self.X, self.y, self.noise, 0.0)
        amplitude, total = f['chi2'] / 19, 0.0
        for i in range(20):
            j = np.arange(20) != i
            g = k.condition(self.X[j] - self.X[i], self.y[j], self.noise[j], 0.0)
            v = amplitude * (g['v'] + self.noise[i])
            total += -0.5 * np.log(v) - 0.5 * (self.y[i] - g['mean']) ** 2 / v
        self.assertAlmostEqual(total, f['score'], places=6)


class TestNetwork(unittest.TestCase):
    def test_rescaling_keeps_the_function(self):
        rng = np.random.RandomState(0)
        X = rng.rand(300, 3); y = target(X)
        net = Network(3, rng)
        for n in range(1, 101):
            net.observe(X[:n], y[:n], np.zeros(n), 6)
        before = net(X)
        net.rescale(5 * X + 1, 3 * y - 2)
        np.testing.assert_allclose(net(X), before, atol=1e-10)

    def test_learns(self):
        rng = np.random.RandomState(0)
        X = rng.rand(3000, 3); y = target(X)
        net = Network(3, rng)
        for n in range(1, 2001):
            net.observe(X[:n], y[:n], np.zeros(n), 6)
        self.assertLess(np.std(net(X[2000:]) - y[2000:]), 0.02 * y.std())


class TestNearestPoints(unittest.TestCase):
    def test_finds_most_of_the_nearest_points(self):
        rng = np.random.RandomState(0)
        for d, least in ((3, 0.99), (8, 0.8)):
            X = rng.rand(6000, d)
            M = np.diag(np.arange(1.0, d + 1)); M /= np.trace(M)
            points = NearestPoints(d)
            for x in X[:5000]:
                points.add(x)
            points.rebuild(M, X[:5000])
            for x in X[5000:]:
                points.add(x)
            self.assertGreater(points.n_cells, 16)
            found = []
            for q in rng.rand(50, d):
                D = np.einsum('ij,jk,ik->i', X - q, M, X - q)
                i = points.search(q, 64)
                self.assertTrue(np.all(np.diff(D[i]) <= 1e-12))        # the furthest first
                found.append(len(np.intersect1d(i, np.argsort(D)[:64])) / 64)
            self.assertGreater(np.mean(found), least)

    def test_skips_a_point(self):
        X = np.random.RandomState(0).rand(4000, 3)
        for n in (30, 4000):
            points = NearestPoints(3)
            for x in X[:n]:
                points.add(x)
            points.rebuild(np.eye(3) / 3, X[:n])
            self.assertIn(7, points.search(X[7], 20))
            self.assertNotIn(7, points.search(X[7], 20, skip=7))
            self.assertEqual(len(np.unique(points.search(X[7], 64, skip=7))), min(64, n - 1))


class TestStreamGP(unittest.TestCase):
    def setUp(self):
        self.X = np.random.RandomState(0).rand(1200, 3)
        self.y = target(self.X)

    def test_error_and_coverage(self):
        _, mean, sigma = run(self.X, self.y)
        error = np.abs(mean - self.y)[600:]
        self.assertLess(np.sqrt(np.mean(error ** 2)), 0.01 * self.y.std())
        self.assertTrue(0.55 < np.mean(error < sigma[600:]) < 0.85)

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

    def test_sigma_grows_away_from_the_points(self):
        """A stream that moves along the first input, and queries further ahead of it."""
        rng = np.random.RandomState(0)
        X = rng.rand(1500, 3); X[:, 0] = np.linspace(0, 0.6, 1500) + 0.02 * rng.randn(1500)
        learner, *_ = run(X, np.sin(15 * X[:, 0]) + X[:, 1] * X[:, 2])
        self.assertGreater(learner.slope, 0)
        sigma = [np.mean([learner.predict(np.r_[x0, q])[1] for q in rng.rand(30, 2)]) for x0 in (0.3, 0.7, 1.0)]
        self.assertTrue(sigma[0] < sigma[1] < sigma[2])

    def test_extrapolation_is_limited(self):
        X = 0.1 * self.X[:300]
        learner, *_ = run(X, 1 + 10 * X[:, 0])
        self.assertAlmostEqual(learner.predict(np.array([0.11, 0.05, 0.05]))[0], 2.1, delta=0.02)
        self.assertLess(learner.predict(np.array([5.0, 0.05, 0.05]))[0], 3.001)

    def test_odd_streams(self):
        """A constant target, a constant input, the same point again and again, and one input."""
        rng = np.random.RandomState(0)
        same = np.tile(self.X[:1], (250, 1))
        flat = self.X[:250].copy(); flat[:, 1] = 0.5
        for X, y in ((self.X[:250], np.full(250, 3.0)), (flat, target(flat)), (same, 1 + 0.1 * rng.randn(250)),
                     (self.X[:250, :1], self.X[:250, 0] ** 2)):
            with np.errstate(all='raise', under='ignore'):
                learner, mean, sigma = run(X, y, sigma=0.01)
            self.assertTrue(np.isfinite(mean).all() and np.isfinite(sigma).all() and (sigma > 0).all())
            self.assertLess(np.abs(mean[100:] - y[100:]).max(), 0.6)

    def test_update_without_predict(self):
        """`update` alone leaves the learner as `predict` and `update` do."""
        a, *_ = run(self.X[:300], self.y[:300])
        b = StreamGP(3)
        for x, y in zip(self.X[:300], self.y[:300]):
            b.update(x, y, 1e-6)
        self.assertEqual(a.predict(self.X[500]), b.predict(self.X[500]))


if __name__ == '__main__':
    unittest.main()
