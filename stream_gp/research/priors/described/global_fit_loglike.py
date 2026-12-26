"""Prior for the total log-likelihood of a toy dark-matter global fit, made from its description."""

import numpy as np


def _nuisance_penalty(X):
    """The Gaussian constraints of the four nuisances that are given in standard deviations (u6 to u9)."""
    return -0.5 * np.sum((6 * X[:, 5:9] - 3) ** 2, axis=1)


def coordinates(X):
    """The inputs, log g and log lambda^2 for power laws in the couplings, the constraints of the nuisances and of
    (top mass, alpha_s, density), and rough logs of the relic density (m^2 / g^4) and the detection rate (rho lambda^2 / m)."""
    u_m, u_g, lam, u_mt, u_as = X.T[:5]
    rho = 0.2 + 0.4 * X[:, 9]
    log_m = np.log(100) + u_m * np.log(20)
    log_g = np.log(0.1 + 1.9 * u_g)
    log_lam2 = np.log(lam ** 2 + 0.02 ** 2)
    sm_penalty = -0.5 * ((6 * u_mt - 3) ** 2 + (6 * u_as - 3) ** 2 + ((rho - 0.4) / 0.1) ** 2)
    log_omega = 2 * log_m - 4 * log_g
    log_rate = np.log(rho) + log_lam2 - log_m
    return np.column_stack((X, log_g, log_lam2, _nuisance_penalty(X), sm_penalty, log_omega, log_rate))


def baseline(X):
    """Half of the nuisance constraints: they are in the sum in full for good points and drop out where the total
    saturates."""
    return 0.5 * _nuisance_penalty(X)
