"""Prior for the oscillation probability P(nu_mu -> nu_e), made from the source code of the computation."""

import numpy as np


def coordinates(X):
    """The inputs without delta_CP, then 1/E (the size of the solar terms), the matter enhancement 1/(1 - A),
    and the two oscillating factors sin((1 - A) D) and cos(D + delta_CP), through which the phase and delta_CP enter."""
    u1, u2, u3, u4, u5 = X.T
    E = 0.3 * 20.0 ** u1
    delta = 2 * np.pi * u4
    dm31 = 2.3e-3 + 0.4e-3 * u5
    D = 1.267 * dm31 * 1300.0 / E
    A = 7.6e-5 * 2.85 * E / dm31
    return np.column_stack((u1, u2, u3, u5, 1 / E, 1 / (1 - A), np.sin((1 - A) * D), np.cos(D + delta)))


settings = {'kernels': ('matern32', 'matern52', 'rbf')}
