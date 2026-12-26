"""Prior for resonance_xsec from its source code: threshold and width-ratio coordinates, common prefactor as baseline."""

import numpy as np


def _parameters(X):
    """Mediator mass, dark-matter mass, quark coupling and dark-matter coupling of the unit-cube inputs."""
    u1, u2, u3, u4 = X.T
    return 200.0 * 25.0 ** u1, 10.0 * 250.0 ** u2, 0.05 + 0.95 * u3, 0.1 + 1.4 * u4


def coordinates(X):
    """The inputs; the log velocity of the dark matter, with a floor below the threshold M = 2 m; the off-shell
    suppression log(1 + 4 m^2 / M^2); the log ratio of the invisible to the quark width; and log g_chi."""
    M, m, gq, gx = _parameters(X)
    ratio = 4 * m ** 2 / M ** 2
    log_beta = 0.5 * np.log(np.clip(1 - ratio, 1e-6, None))
    return np.column_stack((X, log_beta, np.log1p(ratio), 2 * np.log(gx / gq) + log_beta, np.log(gx)))


def baseline(X):
    """The factors common to the on-shell and the off-shell part: g_q^2 and the parton flux at max(M, 2 m)."""
    M, m, gq, gx = _parameters(X)
    x = np.maximum(M, 2 * m) / 13000.0
    return 2 * np.log10(gq) + 12 * np.log10(1 - x) - 5.5 * np.log10(x)
