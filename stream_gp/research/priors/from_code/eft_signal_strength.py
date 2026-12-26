"""Prior for a Higgs signal strength in an effective field theory, a smooth ratio of quadratic polynomials in six Wilson coefficients."""

import numpy as np


def coordinates(X):
    """The inputs, the squares c_i^2 of the coefficients c = 2 u - 1 for the quadratic terms of each squared amplitude,
    and |c|^2, the distance from the Standard Model point, along which the production cross-section grows."""
    c2 = (2 * X - 1) ** 2
    return np.column_stack((X, c2, c2.sum(axis=1)))


def baseline(X):
    """The Standard Model value 1, which the signal strength takes exactly where all coefficients vanish."""
    return np.ones(len(X))


settings = {'kernels': ('matern32', 'matern52', 'rbf')}
