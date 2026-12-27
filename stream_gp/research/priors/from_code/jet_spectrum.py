"""Prior for the inclusive jet spectrum: the kinematic edge and the running coupling as coordinates, the kinematic factors as baseline."""

import numpy as np

SQRT_S, M_Z = 13000.0, 91.19


def _kinematics(X):
    """p_T in GeV, and the distance from the kinematic edge, 1 - x_T cosh(y)."""
    pt = 50.0 * 40.0 ** X[:, 0]
    xt = 2 * pt / SQRT_S
    y = X[:, 1] * np.minimum(3.0, 0.95 * np.arccosh(1.0 / xt))
    return pt, np.clip(1.0 - xt * np.cosh(y), 1e-6, None)


def coordinates(X):
    """u1, u3 and u4 (log p_T, alpha_s(M_Z), log of the scale ratio); the log of the distance from the kinematic edge, through which
    alone the rapidity u2 enters; and the log of the one-loop coupling at the renormalisation scale, for the coupling and scale dependence."""
    pt, edge = _kinematics(X)
    alpha_mz = 0.110 + 0.015 * X[:, 2]
    mu = 0.5 * 4.0 ** X[:, 3] * pt
    alpha = alpha_mz / (1.0 + 23.0 / (12 * np.pi) * alpha_mz * np.log(mu ** 2 / M_Z ** 2))
    return np.column_stack((X[:, 0], X[:, 2], X[:, 3], np.log(edge), np.log(alpha)))


def baseline(X):
    """The normalisation, the power law in p_T, the suppression towards the kinematic edge, and the leading power of alpha_s(M_Z)."""
    pt, edge = _kinematics(X)
    return 12.0 - 4.5 * np.log10(pt) + 9.0 * np.log10(edge) + 2.0 * np.log10(0.110 + 0.015 * X[:, 2])


settings = {'kernels': ('matern32', 'matern52', 'rbf')}
