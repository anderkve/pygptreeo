"""Prior for the invisible branching ratio of a Higgs-like scalar, made from the source code of the computation."""

import numpy as np

M_W, M_TOP, VEV = 80.4, 173.0, 246.0


def coordinates(X):
    """u1 for the scalar mass, the logs of the invisible width over the fermion and over the vector width (the couplings
    and the dark mass enter through these alone), the log of the W threshold factor with its off-shell tail, the top velocity."""
    u1, u2, u3, u4, u5 = X.T
    mS, mx = 20.0 * 50.0 ** u1, 5.0 * 80.0 ** u5
    kf, kV, gx = 0.1 + 1.9 * u2, 0.1 + 1.9 * u3, 0.01 + 0.29 * u4
    invisible = gx ** 2 * np.clip(1 - 4 * mx ** 2 / mS ** 2, 0, None) ** 1.5
    beta_W = np.sqrt(np.clip(1 - 4 * M_W ** 2 / mS ** 2, 0, None))
    beta_top = np.sqrt(np.clip(1 - 4 * M_TOP ** 2 / mS ** 2, 0, None))
    return np.column_stack((u1,
                            np.log(invisible / kf ** 2 + 1e-6),
                            np.log(invisible / (kV * mS / VEV) ** 2 + 1e-6),
                            np.log(beta_W + 3e-3) - np.clip(2 * M_W - mS, 0, None) / 12,
                            beta_top))
