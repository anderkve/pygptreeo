"""Prior for log10 of the loop-induced width of a scalar S into two photons (W, top and new-fermion loops)."""

import numpy as np

M_W, M_T, VEV = 80.379, 172.76, 246.22
G_F, ALPHA = 1.1663787e-5, 1 / 137.036


def _parameters(X):
    """The physical parameters m_S [GeV], c_t, c_V and m_F [GeV] from the unit-cube inputs."""
    u1, u2, u3, u4 = X.T
    return 50 * 20 ** u1, 4 * u2 - 2, 2 * u3, 100 * 6 ** u4


def _f(tau):
    """The one-loop function f(tau) with tau = m_S^2 / (4 m^2), which is complex above the threshold tau = 1."""
    below = np.arcsin(np.sqrt(np.minimum(tau, 1))) ** 2
    beta = np.sqrt(np.clip(1 - 1 / tau, 0, None))
    above = -0.25 * (np.log((1 + beta) / (1 - beta)) - 1j * np.pi) ** 2
    return np.where(tau <= 1, below, above)


def _fermion_loop(tau):
    """The spin-1/2 loop amplitude, 4/3 for a heavy fermion."""
    return 2 * (tau + (tau - 1) * _f(tau)) / tau ** 2


def _w_loop(tau):
    """The W loop amplitude, -7 for a light scalar."""
    return -(2 * tau ** 2 + 3 * tau + 3 * (2 * tau - 1) * _f(tau)) / tau ** 2


def _amplitudes(X):
    """The W-plus-top amplitude with its scale factors, the loop function of the new fermion, and v / m_F."""
    m_S, c_t, c_V, m_F = _parameters(X)
    known = c_V * _w_loop(m_S ** 2 / (4 * M_W ** 2)) + 4 / 3 * c_t * _fermion_loop(m_S ** 2 / (4 * M_T ** 2))
    return known, _fermion_loop(m_S ** 2 / (4 * m_F ** 2)), VEV / m_F


def coordinates(X):
    """The inputs; the real and imaginary parts of the W-plus-top amplitude and of the new-fermion loop, in which
    the interference is linear and the thresholds are built in; and log10 |amplitude|^2 for two guesses of the
    new fermion's coupling (independent of m_F, and falling as 1 / m_F), which follow the cancellation valleys."""
    known, new, decoupling = _amplitudes(X)
    guesses = [np.log10(np.abs(known + scale * new) ** 2 + 1e-3) for scale in (1, decoupling)]
    return np.column_stack((X, known.real, known.imag, new.real, new.imag, *guesses))


def baseline(X):
    """The prefactor of a loop-induced two-photon width, G_F alpha^2 m_S^3 / (128 sqrt(2) pi^3), as log10 in GeV."""
    m_S = _parameters(X)[0]
    return np.log10(G_F * ALPHA ** 2 / (128 * np.sqrt(2) * np.pi ** 3)) + 3 * np.log10(m_S)
