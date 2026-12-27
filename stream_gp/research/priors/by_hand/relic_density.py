"""Prior for relic_density, made by hand with the formula of the target at hand."""
import numpy as np


def _inputs(X):
    log = lambda u, lo, hi: lo * (hi / lo) ** u
    return log(X[:, 0], 10, 1000), log(X[:, 1], 20, 2000), log(X[:, 2], 0.05, 2), log(X[:, 3], 0.005, 0.1)


def coordinates(X):
    """The inputs, the mass ratio and the width, and the distance from the resonance in units of the width."""
    m, mA, g, width = _inputs(X)
    r = 2 * m / mA
    return np.column_stack((X, np.log(r), np.log(width), np.arcsinh((r ** 2 - 1) / width)))


def baseline(X):
    """The cross-section is g^4 / mA^2 times a function of the two ratios."""
    m, mA, g, width = _inputs(X)
    return -4 * np.log10(g) + 2 * np.log10(mA)
