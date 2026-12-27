"""Prior for log10 d sigma / d m_ll of pp -> lepton pair at 13 TeV with an interfering Z' (dilepton_spectrum)."""

import numpy as np


def _variables(X):
    """m_ll in GeV, x = (m_ll / M)^2, the coupling g and a guess of the relative width w of the Z'."""
    u1, u2, u3, u4 = X.T
    m = 500 * 10 ** u1
    M = 1000 + 3500 * u2
    g = 0.1 + 0.9 * u3
    w = 0.005 + 0.025 * g ** 2 * (1 + 3 * u4)
    return m, (m / M) ** 2, g, w


def coordinates(X):
    """The inputs, log(m_ll / M), the distance from the pole in widths (arcsinh), the log of the squared Z' amplitude
    relative to the continuum amplitude, a rough log of the ratio to the continuum, and the log of the width."""
    m, x, g, w = _variables(X)
    D = (x - 1) ** 2 + w ** 2
    pole = np.arcsinh((x - 1) / w)
    resonant = np.log(g ** 4 * x ** 2 / D)
    ratio = np.log((((1 + g ** 2) * x - 1) ** 2 + w ** 2) / D)
    return np.column_stack((X, 0.5 * np.log(x), pole, resonant, ratio, np.log(w)))


def baseline(X):
    """The fall of the Drell-Yan continuum with m_ll: a power law times a factor for the kinematic limit,
    both less steep than expected, so that the remainder still falls."""
    m = _variables(X)[0]
    return -4 * np.log10(m / 1000) + 6 * np.log10(1 - m / 13000)
