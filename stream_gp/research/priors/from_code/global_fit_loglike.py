"""Prior for the global-fit log-likelihood: the nuisance constraints as baseline, the scaling variables of the observables as coordinates."""

import numpy as np


def _parameters(X):
    """The physical parameters from the unit-cube inputs, the mass in TeV and the four pulls in standard deviations."""
    u = X.T
    pulls = 6.0 * u[5:9] - 3.0
    return 0.1 * 20.0 ** u[0], 0.1 + 1.9 * u[1], u[2], 170.6 + 4.2 * u[3], 0.115 + 0.006 * u[4], pulls, 0.2 + 0.4 * u[9]


def baseline(X):
    """The Gaussian constraints on the seven nuisance parameters, saturated at -40 like the target.

    This is the target without the terms of the observables, which can only lower it."""
    m, g, lam, mt, alpha_s, pulls, rho = _parameters(X)
    chi2 = ((mt - 172.7) / 0.7) ** 2 + ((alpha_s - 0.118) / 0.001) ** 2 + (pulls ** 2).sum(axis=0) + (np.log(rho / 0.4) / 0.3) ** 2
    return 40.0 * np.tanh(-chi2 / 80.0)


def coordinates(X):
    """The inputs, the baseline, and the combinations through which the observables depend on the inputs.

    Signal yield (powers of coupling and mass, efficiency pull), the sum of couplings that divides it, relic density
    (mass squared over quartic couplings), direct-detection rate, shift of the precision observable, background pulls squared."""
    m, g, lam, mt, alpha_s, (lumi, bkg1, bkg2, eff), rho = _parameters(X)
    signal = 4 * np.log(g) - 6 * np.log(m) + np.log(1 + 0.1 * eff)
    couplings = np.log(g ** 2 + lam ** 2 + 0.1)
    relic = 2 * np.log(m) - np.log(g ** 4 + lam ** 4)
    detection = rho * lam ** 2 / m
    shift = (lam / m) ** 2
    backgrounds = bkg1 ** 2 + bkg2 ** 2
    return np.column_stack((X, baseline(X), signal, couplings, relic, detection, shift, backgrounds))
