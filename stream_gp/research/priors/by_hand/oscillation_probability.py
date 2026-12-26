"""Prior for oscillation_probability, made by hand with the formula of the target at hand."""
import numpy as np


def _inputs(X):
    E = 0.3 * (6.0 / 0.3) ** X[:, 0]
    return E, 0.67 + 0.23 * X[:, 1], 0.13 + 0.04 * X[:, 2], 2 * np.pi * X[:, 3], 2.3e-3 + 0.4e-3 * X[:, 4]


def coordinates(X):
    """The inputs, the oscillation phase, the CP phase as a point on the circle, and the two amplitude factors."""
    E, th23, th13, delta, dm31 = _inputs(X)
    phase = 1.267 * dm31 * 1300.0 / E
    return np.column_stack((X, phase, np.cos(delta), np.sin(delta), np.sin(th23) ** 2, np.sin(2 * th13) ** 2, np.log(E)))


def baseline(X):
    """The leading term in vacuum."""
    E, th23, th13, delta, dm31 = _inputs(X)
    return np.sin(th23) ** 2 * np.sin(2 * th13) ** 2 * np.sin(1.267 * dm31 * 1300.0 / E) ** 2
