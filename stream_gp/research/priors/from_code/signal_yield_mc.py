"""Prior for 'signal_yield_mc', from its source code: coordinates and baseline for log10 of the signal yield."""

import numpy as np


def _parameters(X):
    """Parent mass and mass splitting in GeV, the visible branching ratio, and the jet-energy-scale factor."""
    u1, u2, u3, u4 = X.T
    m1 = 300.0 + 1200.0 * u1
    dm = m1 * (1.0 - 0.97 * u2)
    b = 0.05 + 0.95 * u3
    jes = 1.0 + 0.1 * (4.0 * u4 - 2.0)
    return m1, dm, b, jes


def coordinates(X):
    """The inputs; the mass splitting below each of the two selection turn-ons (150 and 90 GeV times the jet energy
    scale) and its saturating ratio to the upper one; the turn-on in the parent mass at 350 GeV; and log(b)."""
    m1, dm, b, jes = _parameters(X)
    return np.column_stack((X, np.minimum(dm - 150.0 * jes, 0.0), np.minimum(dm - 90.0 * jes, 0.0),
                            np.tanh(dm / (150.0 * jes)), np.tanh(m1 / 350.0), np.log(b)))


def baseline(X):
    """log10 of the luminosity times the power-law cross-section, and of the one power of b that all channels share."""
    m1, dm, b, jes = _parameters(X)
    return np.log10(140.0 * 500.0) - 7.6 * np.log10(m1 / 500.0) + np.log10(b)
