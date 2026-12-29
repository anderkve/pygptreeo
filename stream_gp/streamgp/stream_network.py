"""A small neural network for StreamGP, which learns the large-scale shape of the target function."""
import numpy as np
from scipy.linalg.lapack import dposv

WIDTH, DEPTH = 48, 3    # units per layer, and number of layers
START = 30              # number of points at which the training starts
EVERY = 6               # new points per training step, at most
SOONER = 30             # a step comes sooner if the network is accurate: after SOONER times its error on new points
BATCH = 192             # points in a training step
RATE, MOMENTUM = 0.5, 0.8       # step size and momentum of the training
AVERAGE = 0.05          # weight of the newest weights in the running average
GROWTH = 1.5            # the network keeps its values along an input whose spread grows up to this factor

def silu(z):
    """The activation ``z * sigmoid(z)`` and its derivative."""
    s = 0.5 * (1 + np.tanh(0.5 * z))
    return z * s, s * (1 + z * (1 - s))


class StreamNetwork:
    """A network of SiLU units for one output, trained on the stored points.

    A training step solves for the change of the weights that would remove the
    errors on a sample of the points, to first order (a Gauss-Newton step). The
    step is damped, more so while the error on the newest points is large, and
    has momentum. Predictions use a running average of the weights.
    """

    def __init__(self, d, rng):
        """A network for ``d`` inputs. ``rng`` is a numpy RandomState."""
        self.rng = rng
        sizes = [d] + [WIDTH] * DEPTH + [1]
        # The weights of each layer, with the bias in the last column. The output starts at zero
        self.W = [rng.randn(b, a + 1) / np.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.W[0] *= 0.5
        for W in self.W[1:]:
            W[:, -1] = 0.0
        self.W[-1][:] = 0.0
        self.mean = [W.copy() for W in self.W]              # running average of the weights
        self.move = [np.zeros_like(W) for W in self.W]      # momentum
        self.steps, self.loss = 0, 1.0                      # loss: running mean squared error on new points
        self.new = 0                                        # points since the last training step
        # scale: mean and spread of the inputs and of the targets, None until the training starts
        self.next_scaling, self.scale = START, None

    def __call__(self, X):
        """The network at the points ``X``."""
        mx, sx, my, sy = self.scale
        a = (X - mx) / sx
        for W in self.mean[:-1]:
            a = silu(a @ W[:, :-1].T + W[:, -1])[0]
        W = self.mean[-1]
        return (a @ W[0, :-1] + W[0, -1]) * sy + my

    @property
    def nbytes(self):
        return sum(W.nbytes for W in self.W + self.mean + self.move)

    def observe(self, X, y, noise):
        """Called with all points so far after each new point. Takes a training step when EVERY
        points are new, or sooner the smaller the network's error on new points is: where it
        is accurate, more steps make it more accurate still."""
        n = len(y)
        if n >= self.next_scaling:
            self.rescale(X, y)
            self.next_scaling = int(1.5 * n) + 1
        if self.scale is not None:
            self.new += 1
            if self.new >= min(EVERY, SOONER * np.sqrt(self.loss)):
                self.step(X, y, noise)
                self.new = 0

    def rescale(self, X, y):
        """Standardises inputs and targets by the mean and spread of the points, and adjusts
        the weights so that the network gives the same values as before. Along an input whose
        spread has grown more than GROWTH times it keeps its weights instead, which would
        become too large: its function there stretches with the spread."""
        spread = X.std(0)
        new = X.mean(0), np.where(spread > 0, spread, 1.0), y.mean(), y.std() or 1.0
        if self.scale is not None:
            mx, sx, my, sy = self.scale
            grown = new[1] > GROWTH * sx
            for W in (self.W, self.mean):
                inputs = W[0][:, :-1]
                bias = W[0][:, -1] + inputs @ np.where(grown, 0.0, (new[0] - mx) / sx)
                W[0] = np.column_stack((np.where(grown, inputs, inputs * new[1] / sx), bias))
                W[-1] = W[-1] * sy / new[3]
                W[-1][:, -1] += (my - new[2]) / new[3]
            self.move = [np.zeros_like(W) for W in self.W]
        self.scale = new

    def step(self, X, y, noise):
        """One training step on the new points and a random sample of the others."""
        n = len(y)
        i = self.rng.randint(n, size=min(BATCH, n))
        i[:self.new] = np.arange(n - self.new, n)
        i = np.unique(i)
        mx, sx, my, sy = self.scale
        one = np.ones((len(i), 1))
        # Forward: a[l] holds the inputs of layer l with a column of ones for the bias
        a, slopes = [np.hstack(((X[i] - mx) / sx, one))], []
        for W in self.W[:-1]:
            h, slope = silu(a[-1] @ W.T)
            a.append(np.hstack((h, one)))
            slopes.append(slope)
        error = a[-1] @ self.W[-1][0] - (y[i] - my) / sy
        self.loss = 0.95 * self.loss + 0.05 * min(np.mean(error[-self.new:] ** 2), 10.0)

        # Backward: g[l] is the derivative of the output by the outputs of layer l. The derivative
        # by the weights of a layer is the outer product g a^T, which gives K = J J^T without J
        g = [one]
        for W, slope in zip(self.W[:0:-1], slopes[::-1]):
            g.append((g[-1] @ W[:, :-1]) * slope)
        g.reverse()
        K = sum((gl @ gl.T) * (al @ al.T) for gl, al in zip(g, a))
        damping = np.clip(self.loss, 1e-8, 1.0) + noise[i] / sy ** 2
        K.flat[::len(i) + 1] += np.trace(K) / len(i) * damping
        ahead = sum(((gl @ P) * al).sum(1) for gl, al, P in zip(g, a, self.move))      # the momentum's part
        z = dposv(K, error - MOMENTUM * ahead, lower=1)[1]
        self.steps += 1
        w = max(AVERAGE, 1 / self.steps)
        for k, (gl, al) in enumerate(zip(g, a)):
            self.move[k] = MOMENTUM * self.move[k] + (gl * z[:, None]).T @ al
            self.W[k] = self.W[k] - RATE * self.move[k]
            self.mean[k] = self.mean[k] + w * (self.W[k] - self.mean[k])
