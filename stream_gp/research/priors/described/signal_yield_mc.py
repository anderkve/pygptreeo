"""Prior for the Monte Carlo signal yield of a pair-produced particle that decays to an invisible one."""

import numpy as np

settings = {'noise_is_real': True}


def _parameters(X):
    """The parent mass and the mass splitting in GeV, and the branching ratio."""
    u1, u2, u3, u4 = X.T
    m1 = 300 + 1200 * u1
    splitting = m1 * np.maximum(1 - 0.97 * u2, 0.01)
    b = np.maximum(0.05 + 0.95 * u3, 0.01)
    return m1, splitting, b


def coordinates(X):
    """The inputs; log m_1 for the power-law fall of the cross-section; the mass splitting and its
    logarithm for the turn-on of the efficiency; log b for the powers of the branching ratio."""
    m1, splitting, b = _parameters(X)
    return np.column_stack((X, np.log(m1), splitting, np.log(splitting), np.log(b)))


def baseline(X):
    """The fall of a strong pair-production cross-section at 13 TeV with m_1, at a nominal level,
    and one power of the branching ratio."""
    m1, splitting, b = _parameters(X)
    m = m1 / 1000
    return 4.3 - 4.24 * np.log10(m) - 1.35 * m + np.log10(b)
