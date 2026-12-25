"""A small network that learns the large-scale shape of the target while the stream runs."""
import numpy as np
from scipy.linalg.lapack import dposv


def silu(z):
    """The activation ``z * sigmoid(z)`` and its slope."""
    s = 0.5 * (1 + np.tanh(0.5 * z))
    return z * s, s * (1 + z * (1 - s))


class StreamNetwork:
    """A network of SiLU units trained on minibatches of the memory by damped Gauss-Newton steps with momentum.

    A step solves a linear system of the size of the minibatch. Its damping is the
    mean squared error of the newest points before they are trained on: it falls
    as the network improves, and stays at the noise level for noisy targets.
    Predictions use a running average of the weights.
    """

    def __init__(self, d, rng, width=48, depth=3, batch=192, rate=0.5, momentum=0.8, average=0.05, start=30):
        self.rng, self.batch, self.rate, self.momentum, self.average = rng, batch, rate, momentum, average
        sizes = [d] + [width] * depth + [1]
        self.W = [rng.randn(b, a + 1) / np.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]   # the last column is the bias
        self.W[0] *= 0.5
        for W in self.W[1:]:
            W[:, -1] = 0.0
        self.W[-1][:] = 0.0
        self.mean = [W.copy() for W in self.W]
        self.move = [np.zeros_like(W) for W in self.W]
        self.steps, self.loss = 0, 1.0
        self.next_scaling, self.scale = start, None      # scale: mean and spread of the inputs, then of the targets

    def __call__(self, X):
        mx, sx, my, sy = self.scale
        a = (X - mx) / sx
        for W in self.mean[:-1]:
            a = silu(a @ W[:, :-1].T + W[:, -1])[0]
        W = self.mean[-1]
        return (a @ W[0, :-1] + W[0, -1]) * sy + my

    def observe(self, X, y, noise, every):
        """Trains on all points so far, with one step for ``every`` new points and more at the start."""
        n = len(y)
        if n >= self.next_scaling:
            self.rescale(X, y)
            self.next_scaling = int(1.5 * n) + 1
        if self.scale is not None and n % every == 0:
            self.step(X, y, noise, every)
            if n < 300:
                self.step(X, y, noise, 0)
                self.step(X, y, noise, 0)

    def rescale(self, X, y):
        """Takes the scaling from the points and changes the weights so that the function stays the same."""
        spread = X.std(0)
        new = X.mean(0), np.where(spread > 0, spread, 1.0), y.mean(), y.std() or 1.0
        if self.scale is not None:
            mx, sx, my, sy = self.scale
            for W in (self.W, self.mean):
                W[0] = np.column_stack((W[0][:, :-1] * new[1] / sx, W[0][:, -1] + W[0][:, :-1] @ ((new[0] - mx) / sx)))
                W[-1] = W[-1] * sy / new[3]
                W[-1][:, -1] += (my - new[2]) / new[3]
            self.move = [np.zeros_like(W) for W in self.W]
        self.scale = new

    def step(self, X, y, noise, n_new):
        """One step on the ``n_new`` latest points, which are new to the network, and a random sample of the others."""
        n = len(y)
        i = self.rng.randint(n, size=min(self.batch, n))
        i[:n_new] = np.arange(n - n_new, n)
        i = np.unique(i)
        mx, sx, my, sy = self.scale
        one = np.ones((len(i), 1))
        a, slopes = [np.hstack(((X[i] - mx) / sx, one))], []
        for W in self.W[:-1]:
            h, slope = silu(a[-1] @ W.T)
            a.append(np.hstack((h, one)))
            slopes.append(slope)
        error = a[-1] @ self.W[-1][0] - (y[i] - my) / sy
        if n_new:
            self.loss = 0.95 * self.loss + 0.05 * min(np.mean(error[-n_new:] ** 2), 10.0)

        # The derivative of the output by the weights of a layer is an outer product g a^T
        g = [one]
        for W, slope in zip(self.W[:0:-1], slopes[::-1]):
            g.append((g[-1] @ W[:, :-1]) * slope)
        g.reverse()
        K = sum((gl @ gl.T) * (al @ al.T) for gl, al in zip(g, a))
        K.flat[::len(i) + 1] += np.trace(K) / len(i) * (np.clip(self.loss, 1e-8, 1.0) + noise[i] / sy ** 2)
        ahead = sum(((gl @ P) * al).sum(1) for gl, al, P in zip(g, a, self.move))
        z = dposv(K, error - self.momentum * ahead, lower=1)[1]
        self.steps += 1
        w = max(self.average, 1 / self.steps)
        for k, (gl, al) in enumerate(zip(g, a)):
            self.move[k] = self.momentum * self.move[k] + (gl * z[:, None]).T @ al
            self.W[k] = self.W[k] - self.rate * self.move[k]
            self.mean[k] = self.mean[k] + w * (self.W[k] - self.mean[k])
