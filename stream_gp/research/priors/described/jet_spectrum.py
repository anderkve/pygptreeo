"""Prior for log10 of the inclusive jet cross-section d sigma / d p_T d y at 13 TeV, built from its description."""

import numpy as np

SQRT_S = 13000.0
M_Z = 91.1876
B0 = 23 / (12 * np.pi)


def _physics(X):
    """p_T in GeV, the rapidity y, the energy fraction x = 2 p_T cosh(y) / sqrt(s) of the jet (1 at the
    kinematic limit), and the one-loop alpha_s at the renormalisation scale."""
    u1, u2, u3, u4 = X.T
    pT = 50 * 40 ** u1
    xT = 2 * pT / SQRT_S
    y = u2 * np.minimum(3, np.arccosh(1 / xT))
    x = xT * np.cosh(y)
    alpha_mz = 0.110 + 0.015 * u3
    mu = pT * 0.5 * 4 ** u4
    alpha_s = alpha_mz / (1 + B0 * alpha_mz * np.log(mu ** 2 / M_Z ** 2))
    return pT, y, x, alpha_s


def coordinates(X):
    """The inputs, the rapidity y, log(1 - x) for the power-law fall towards the kinematic limit, and
    log alpha_s(mu), which combines p_T, alpha_s(M_Z) and the scale."""
    pT, y, x, alpha_s = _physics(X)
    return np.column_stack((X, y, np.log(np.clip(1 - x, 1e-6, None)), np.log(alpha_s)))


def baseline(X):
    """The leading-order power of the coupling, alpha_s(mu)^2, and a power law p_T^-5 for most of the
    fall with p_T, both relative to mid-range values."""
    pT, y, x, alpha_s = _physics(X)
    return 2 * np.log10(alpha_s / 0.1) - 5 * np.log10(pT / 300)
