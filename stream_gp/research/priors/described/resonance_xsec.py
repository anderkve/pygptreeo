"""Prior for log10 of the cross-section pp -> mediator -> dark-matter pair at 13 TeV, built from its description."""

import numpy as np

SQRT_S = 13000.0
QUARK_CHANNELS = 18.0
OFF_SHELL = 1e-3


def _parameters(X):
    """The mediator mass and the dark-matter mass in GeV, and the couplings to quarks and to dark matter."""
    u1, u2, u3, u4 = X.T
    return 200.0 * 25.0 ** u1, 10.0 * 250.0 ** u2, 0.05 + 0.95 * u3, 0.1 + 1.4 * u4


def _log10_luminosity(mass):
    """A rough quark-antiquark luminosity at 13 TeV for producing this mass: a power law that steepens
    towards the kinematic limit. The normalisation is arbitrary."""
    x = mass / SQRT_S
    return -3.5 * np.log10(x) + 9.0 * np.log10(1.0 - x)


def coordinates(X):
    """The inputs, the velocity at the threshold M = 2 m, log10 of the threshold factor of the invisible branching
    ratio (with a floor below it), log(g_chi / g_q), log(width / M), the distance to the threshold in widths, and
    log10 of the luminosity lost when the pair is heavier than the mediator."""
    M, m, g_q, g_chi = _parameters(X)
    above = 1.0 - 4.0 * m ** 2 / M ** 2
    beta = np.sqrt(np.clip(above, 0.0, None))
    to_quarks = QUARK_CHANNELS * g_q ** 2
    to_dark = g_chi ** 2 * beta * (1.0 + 2.0 * m ** 2 / M ** 2)
    branching = to_dark / (to_dark + to_quarks)
    branching_open = g_chi ** 2 / (g_chi ** 2 + to_quarks)
    width = (to_quarks + to_dark) / (12.0 * np.pi)
    return np.column_stack((
        X,
        beta,
        np.log10((branching + OFF_SHELL * g_chi ** 2) / branching_open),
        np.log(g_chi / g_q),
        np.log(width),
        np.arcsinh(above / width),
        _log10_luminosity(np.maximum(M, 2.0 * m)) - _log10_luminosity(M),
    ))


def baseline(X):
    """log10 of g_q^2 for the production, of a rough parton luminosity at the mediator mass, and of the invisible
    branching ratio that the couplings give far above the threshold."""
    M, m, g_q, g_chi = _parameters(X)
    return _log10_luminosity(M) + np.log10(g_q ** 2 * g_chi ** 2 / (g_chi ** 2 + QUARK_CHANNELS * g_q ** 2))
