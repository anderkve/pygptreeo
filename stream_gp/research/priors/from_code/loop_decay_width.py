"""Prior for the loop-induced diphoton width of a scalar, made from the source code of the computation."""

import numpy as np

M_W, M_TOP = 80.4, 173.0


def _parameters(X):
    """The scalar mass, the top and W coupling factors and the mass of the new fermion."""
    u1, u2, u3, u4 = np.atleast_2d(X).T
    return 50.0 * 20.0 ** u1, 4.0 * u2 - 2.0, 2.0 * u3, 100.0 * 6.0 ** u4


def _threshold(tau):
    """Square-root distances from the pair threshold at tau = 1: one for the side below it, one for the side above."""
    return np.sqrt(np.clip(1.0 - tau, 0.0, None)), np.sqrt(np.clip(1.0 - 1.0 / tau, 0.0, None))


def coordinates(X):
    """The scalar mass and the couplings, log(m_S / 2 m_F) in place of m_F, and the two threshold distances of the
    W, top and new-fermion loops. The last one is the amplitude with every loop in its low-mass limit, compressed."""
    mS, ct, cV, mF = _parameters(X)
    edges = [c for m in (M_W, M_TOP, mF) for c in _threshold(mS ** 2 / (4.0 * m ** 2))]
    amplitude = -7.0 * cV + 16.0 / 9.0 * ct + 4.0 / 3.0
    return np.column_stack((np.atleast_2d(X)[:, :3], np.log(mS / (2.0 * mF)), *edges, np.arcsinh(amplitude)))


def baseline(X):
    """The prefactor of the width, which grows as the third power of the scalar mass."""
    return 3.0 * np.log10(_parameters(X)[0] / 125.0)
