"""Prior for log10 of the relic density, from the source code: the exact scaling with m and g, and the resonance at m_A = 2 m."""

import numpy as np


def coordinates(X):
    """For the target minus the baseline, which depends on m_A / m and the width over mass alone: log(m_A / (2 m)), the log
    width (u4), the distance from the pole in widths and in freeze-out temperatures, and the mediator-pair phase space."""
    u1, u2, u3, u4 = X.T
    rho = np.log(100.0) * (u2 - u1)
    r2 = np.exp(2 * rho)
    gamma = 0.005 * 20.0 ** u4
    in_widths = np.arcsinh(2 * np.tanh(rho) / gamma)
    in_temperatures = np.tanh(22.0 / 10.0 * (r2 - 1))
    pair_phase_space = np.clip(1 - 4 * r2, 0, None) ** 1.5
    return np.column_stack((rho, u4, in_widths, in_temperatures, pair_phase_space))


def baseline(X):
    """The exact factor m^2 / g^4 with the constants of the code, times 1 + (m_A / (2 m))^4, which joins the limits of a
    light and a heavy mediator. It carries all of the dependence on m and g separately."""
    u1, u2, u3, u4 = X.T
    m, g = 10.0 * 100.0 ** u1, 0.05 * 40.0 ** u3
    r4 = 100.0 ** (4 * (u2 - u1))
    return np.log10(0.12 * 2.2e-26 / 1.17e-17 * 8 * np.pi * m ** 2 / g ** 4 * (1 + r4))
