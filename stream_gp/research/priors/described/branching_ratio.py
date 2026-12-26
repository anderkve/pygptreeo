"""Prior for the invisible branching ratio of a Higgs-like scalar, from its tree-level decay widths."""

import numpy as np

G_F = 1.1663787e-5
ALPHA_S = 0.118
M_B, M_TAU, M_TOP, M_W = 4.18, 1.777, 173.0, 80.379


def _velocity(m, m_S):
    """The velocity of a decay product of mass m, zero where the decay is closed."""
    return np.sqrt(np.clip(1 - 4 * m ** 2 / m_S ** 2, 0, 1))


def _physics(X):
    """The couplings, the velocities at the dark, W and top thresholds, and the tree-level widths divided by m_S:
    the visible one (fermions and gluons scale with kappa_f^2, W pairs with kappa_V^2) and the dark one."""
    u1, u2, u3, u4, u5 = X.T
    m_S = 20 * 50 ** u1
    kappa_f = 0.1 + 1.9 * u2
    kappa_V = 0.1 + 1.9 * u3
    g_chi = 0.01 + 0.29 * u4
    m_chi = 5 * 80 ** u5
    beta_chi, beta_W, beta_top = _velocity(m_chi, m_S), _velocity(M_W, m_S), _velocity(M_TOP, m_S)
    c = G_F / (4 * np.sqrt(2) * np.pi)
    fermions = c * (3 * M_B ** 2 * _velocity(M_B, m_S) ** 3 + M_TAU ** 2 * _velocity(M_TAU, m_S) ** 3
                    + 3 * M_TOP ** 2 * beta_top ** 3)
    gluons = c * ALPHA_S ** 2 * m_S ** 2 / (9 * np.pi ** 2)
    W_pairs = c * m_S ** 2 / 2 * beta_W * (beta_W ** 2 + 12 * (M_W / m_S) ** 4)
    visible = kappa_f ** 2 * (fermions + gluons) + kappa_V ** 2 * W_pairs
    dark = g_chi ** 2 * beta_chi ** 3 / (8 * np.pi)
    return kappa_f, kappa_V, g_chi, beta_chi, beta_W, beta_top, visible, dark


def coordinates(X):
    """The inputs; the velocities at the dark, W and top thresholds; the two coupling ratios a branching ratio depends on;
    the log of dark over visible width for a massless dark fermion; and the tree-level branching ratio."""
    kappa_f, kappa_V, g_chi, beta_chi, beta_W, beta_top, visible, dark = _physics(X)
    return np.column_stack((X, beta_chi, beta_W, beta_top, np.log(g_chi / kappa_f), np.log(g_chi / kappa_V),
                            np.log(g_chi ** 2 / (8 * np.pi * visible)), dark / (dark + visible)))


def baseline(X):
    """The tree-level branching ratio: dark width over total width, zero below the dark threshold."""
    *_, visible, dark = _physics(X)
    return dark / (dark + visible)
