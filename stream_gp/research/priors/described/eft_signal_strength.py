"""Prior for an EFT Higgs signal strength: the squared Wilson coefficients as coordinates, and a smooth kernel."""

import numpy as np


def coordinates(X):
    """The inputs, and the squares of the Wilson coefficients c = 2 u - 1.

    The squares are for the quadratic terms of the cross-section and the widths, which grow away from the SM point.
    """
    c = 2 * X - 1
    return np.column_stack((X, c ** 2))


settings = {'kernels': ('matern32', 'matern52', 'rbf')}
