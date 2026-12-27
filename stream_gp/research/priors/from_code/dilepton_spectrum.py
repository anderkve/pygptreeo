"""Prior for the dilepton spectrum with a Z' resonance, from the source code of the computation."""

import numpy as np


def coordinates(X):
    """u1 and u3, log(m_ll / M), the log of the relative width, and the distances of m_ll^2 from the pole
    and from the interference zero in units of the width, compressed. M and the extra width enter only through these."""
    u1, u2, u3, u4 = X.T
    mll, M, g, extra = 500.0 * 10.0 ** u1, 1000.0 + 3500.0 * u2, 0.1 + 0.9 * u3, 3.0 * u4
    r2 = (mll / M) ** 2
    relative_width = 0.03 * g ** 2 * (1.0 + extra) + 0.005
    pole = np.arcsinh((r2 - 1.0) / relative_width)
    zero = np.arcsinh(((1.0 + 10.0 * g ** 2) * r2 - 1.0) / relative_width)
    return np.column_stack((u1, u3, np.log(mll / M), np.log(relative_width), pole, zero))


def baseline(X):
    """log10 of the continuum prefactor: the parton luminosity at m_ll, divided by m_ll^2."""
    mll = 500.0 * 10.0 ** X[:, 0]
    x = mll / 13000.0
    return -5.5 * np.log10(x) + 12.0 * np.log10(1.0 - x) - 2.0 * np.log10(mll)


settings = {'kernels': ('matern32', 'matern52', 'rbf')}
