"""Prior for resonance_xsec, made by hand with the formula of the target at hand."""
import numpy as np


def _inputs(X):
    log = lambda u, lo, hi: lo * (hi / lo) ** u
    return log(X[:, 0], 200, 5000), log(X[:, 1], 10, 2500), 0.05 + 0.95 * X[:, 2], 0.1 + 1.4 * X[:, 3]


def _flux(m):
    x = np.clip(m / 13000.0, 1e-6, 0.999)
    return x ** -5.5 * (1 - x) ** 12


def coordinates(X):
    """The inputs, the masses on a logarithmic scale, the velocity of the dark matter and the ratio of the couplings."""
    M, m, gq, gx = _inputs(X)
    velocity = np.sqrt(np.clip(1 - 4 * m ** 2 / M ** 2, 0, None))
    return np.column_stack((X, np.log(M), np.log(2 * m / M), velocity, np.log(gx / gq), np.log(gq)))


def baseline(X):
    """The production rate: the quark coupling squared times the flux at the mass that is produced."""
    M, m, gq, gx = _inputs(X)
    return np.log10(gq ** 2 * _flux(np.maximum(M, 2 * m)))
