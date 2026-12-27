"""Prior for log10 of the relic density from freeze-out through an s-channel mediator and into mediator pairs."""

import numpy as np

X_F = 20.0
NODES, WEIGHTS = np.polynomial.legendre.leggauss(48)
NODES, WEIGHTS = (NODES + 1) / 2, WEIGHTS / 2


def _parameters(X):
    """The dark-matter mass in GeV, q = (2 m / m_A)^2, the coupling, and the width over the mediator mass."""
    u1, u2, u3, u4 = np.atleast_2d(X).T
    return 10 * 100 ** u1, 100 ** (2 * (u1 - u2)), 0.05 * 40 ** u3, 0.005 * 20 ** u4


def _thermal_average(q, w):
    """The Breit-Wigner factor q^2 (1 + e) / ((q (1 + e) - 1)^2 + w^2), averaged over the kinetic energy e at
    m / T = X_F. The integration variable u, with q (1 + e) - 1 = w sinh(u), resolves the pole."""
    q, w = q[:, None], w[:, None]
    u0 = np.arcsinh((q - 1) / w)
    u1 = np.arcsinh((q - 1 + 30 * q / X_F) / w)
    u = u0 + (u1 - u0) * NODES ** 2
    t = 2 * X_F * w / q * np.cosh((u + u0) / 2) * np.sinh((u - u0) / 2)
    f = np.sqrt(t) * np.exp(-t) * (1 + t / X_F) / np.cosh(u)
    return (4 * X_F / np.sqrt(np.pi) * q / w * (u1 - u0))[:, 0] * ((f * NODES) @ WEIGHTS)


def coordinates(X):
    """The inputs; log(2 m / m_A); the distance from the pole 2 m = m_A in widths, compressed; the velocity of the
    mediators in the pair channel; log10 of the Breit-Wigner factor of sigma v at rest, and thermally averaged."""
    m, q, g, w = _parameters(X)
    pole = np.arcsinh((q - 1) / w)
    velocity = np.sqrt(np.clip(1 - 4 / q, 0, None))
    at_rest = np.log10(q ** 2 / ((q - 1) ** 2 + w ** 2))
    thermal = np.log10(_thermal_average(q, w))
    return np.column_stack((np.atleast_2d(X), np.log(q) / 2, pole, velocity, at_rest, thermal))


def baseline(X):
    """Omega h^2 = 2.5e-10 GeV^-2 / (sigma v) with sigma v = g^4 / (32 pi m^2): the scaling with the mass and the
    coupling, in a rough normalisation."""
    m, q, g, w = _parameters(X)
    return np.log10(2.5e-10 * 32 * np.pi * m ** 2 / g ** 4)
