"""Prior for the oscillation probability P(nu_mu -> nu_e) at 1300 km in matter of constant density."""

import numpy as np

PHASE = 1.2669 * 1300.0  # Delta m^2 L / (4 E) for eV^2 and GeV
MATTER = 0.5 * 7.632e-14 * 2.848 * 0.5 * 1300.0 * 5.0677e9  # V L / 2 for 2.848 g/cm^3 and Y_e = 0.5
DM21 = 7.5e-5
S12SQ = 0.307
SIN2TH12 = 2 * np.sqrt(S12SQ * (1 - S12SQ))
COS2TH12 = 1 - 2 * S12SQ

settings = {'kernels': ('matern32', 'matern52', 'rbf')}


def _parameters(X):
    """The physical parameters: E in GeV, theta_23, theta_13 and delta_CP in rad, Delta m^2_31 in eV^2."""
    u_e, u_23, u_13, u_cp, u_31 = X.T
    return 0.3 * 20.0 ** u_e, 0.67 + 0.23 * u_23, 0.13 + 0.04 * u_13, 2 * np.pi * u_cp, 2.3e-3 + 0.4e-3 * u_31


def _amplitude(X):
    """Leading-order amplitude: the theta_13 term with its matter effect, turned by the phase of the
    interference and delta_CP, plus the solar term."""
    energy, theta23, theta13, delta, dm31 = _parameters(X)
    phase21 = PHASE * DM21 / energy
    phase_ee = PHASE * dm31 / energy - S12SQ * phase21
    c = np.hypot(np.cos(2 * theta13) - MATTER / phase_ee, np.sin(2 * theta13))
    atm = np.sin(theta23) * np.sin(2 * theta13) * np.sin(c * phase_ee) / c
    sol = np.cos(theta23) * np.cos(theta13) * SIN2TH12 * phase21 * np.sin(MATTER) / MATTER
    return atm * np.exp(-1j * (phase_ee - COS2TH12 * phase21 + delta)) + sol


def coordinates(X):
    """The inputs without delta_CP, the oscillation phase Delta m^2_31 L / (4 E), cos and sin of delta_CP
    (the target is periodic in it), and the real and imaginary parts of the leading-order amplitude."""
    energy, _, _, delta, dm31 = _parameters(X)
    amplitude = _amplitude(X)
    return np.column_stack((X[:, [0, 1, 2, 4]], PHASE * dm31 / energy, np.cos(delta), np.sin(delta),
                            amplitude.real, amplitude.imag))


def baseline(X):
    """The leading-order probability: the squared modulus of the amplitude."""
    return np.abs(_amplitude(X)) ** 2
