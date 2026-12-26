"""Prior for the tree-level mass of the lightest MSSM neutralino, from M_1, M_2, mu and tan(beta)."""

import numpy as np

MZ = 91.1876
SIN2_THETA_W = 0.2312

settings = {'kernels': ('matern32', 'matern52', 'rbf')}


def _lightest_state(X):
    """sin(2 beta), mu, and the mass and the bino, wino and higgsino fractions of the lightest state.

    It is the lightest state of the bino, the wino and the higgsino combination of mass +mu, which mix.
    """
    u1, u2, u3, u4 = X.T
    M1, M2, mu = 50 * 20 ** u1, 100 * 10 ** u2, 100 * 10 ** u3
    tan_beta = 2 + 48 * u4
    sin_2beta = 2 * tan_beta / (1 + tan_beta ** 2)
    mixing2 = 0.5 * MZ ** 2 * (1 + sin_2beta)
    bino_mixing2, wino_mixing2 = mixing2 * SIN2_THETA_W, mixing2 * (1 - SIN2_THETA_W)
    centre = (M1 + M2 + mu) / 3
    d1, d2, d3 = M1 - centre, M2 - centre, mu - centre
    p = np.sqrt((d1 ** 2 + d2 ** 2 + d3 ** 2 + 2 * mixing2) / 6)
    r = (d1 * d2 * d3 - bino_mixing2 * d2 - wino_mixing2 * d1) / (2 * p ** 3)
    mass = centre + 2 * p * np.cos((np.arccos(np.clip(r, -1, 1)) + 2 * np.pi) / 3)
    bino, wino = bino_mixing2 / (M1 - mass) ** 2, wino_mixing2 / (M2 - mass) ** 2
    higgsino = 1 / (1 + bino + wino)
    return sin_2beta, mu, mass, bino * higgsino, wino * higgsino, higgsino


def coordinates(X):
    """The inputs, sin(2 beta) (the only way tan(beta) enters), the mass and the bino and wino fractions of the
    lightest state, its shift by the mixing, and the estimated shift from the higgsino combination of mass -mu."""
    sin_2beta, mu, mass, bino, wino, higgsino = _lightest_state(X)
    mixing_shift = (mu - mass) * higgsino
    other_higgsino_shift = (1 - sin_2beta) / (1 + sin_2beta) * (mu - mass) / (mu + mass) * mixing_shift
    return np.column_stack((X, sin_2beta, mass, bino, wino, mixing_shift, other_higgsino_shift))


def baseline(X):
    """The mass in GeV of the lightest state of the bino, the wino and the higgsino combination of mass +mu."""
    return _lightest_state(X)[2]
