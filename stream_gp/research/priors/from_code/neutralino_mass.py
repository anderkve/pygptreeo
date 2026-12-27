"""Prior for the lightest neutralino mass in GeV: the smallest mass parameter, and the distances from the level crossings."""

import numpy as np

M_Z, SIN2_W = 91.19, 0.231
MIX_BINO, MIX_WINO = M_Z * np.sqrt(SIN2_W), M_Z * np.sqrt(1 - SIN2_W)


def _parameters(X):
    """M_1, M_2 and mu in GeV, and tan beta."""
    u1, u2, u3, u4 = X.T
    return 50.0 * 20.0 ** u1, 100.0 * 10.0 ** u2, 100.0 * 10.0 ** u3, 2.0 + 48.0 * u4


def coordinates(X):
    """The three log masses; sin(2 beta), through which alone tan beta enters; and for each pair of mass
    parameters the distance from their crossing, in units of the mixing that rounds it, compressed."""
    M1, M2, mu, tan_beta = _parameters(X)
    sin_2beta = 2 * tan_beta / (1 + tan_beta ** 2)
    bino_higgsino = np.arcsinh((M1 - mu) / MIX_BINO)
    wino_higgsino = np.arcsinh((M2 - mu) / MIX_WINO)
    bino_wino = np.arcsinh((M1 - M2) * mu / (MIX_BINO * MIX_WINO))
    return np.column_stack((X[:, :3], sin_2beta, bino_higgsino, wino_higgsino, bino_wino))


def baseline(X):
    """The smallest of M_1, M_2 and mu, with the kink between the lighter gaugino and mu rounded on the scale M_Z / 2."""
    M1, M2, mu, _ = _parameters(X)
    gaugino = np.minimum(M1, M2)
    return 0.5 * (gaugino + mu) - np.sqrt(0.25 * (gaugino - mu) ** 2 + (0.5 * M_Z) ** 2)
