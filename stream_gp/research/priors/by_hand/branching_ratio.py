"""Prior for branching_ratio, made by hand with the formula of the target at hand."""
import numpy as np

M_W, M_TOP = 80.4, 173.0


def coordinates(X):
    """The inputs, ratios of the couplings, and the velocities at the three thresholds."""
    log = lambda u, lo, hi: lo * (hi / lo) ** u
    mS, kf, kV = log(X[:, 0], 20, 1000), 0.1 + 1.9 * X[:, 1], 0.1 + 1.9 * X[:, 2]
    gx, mx = 0.01 + 0.29 * X[:, 3], log(X[:, 4], 5, 400)
    velocity = lambda mass: np.sqrt(np.clip(1 - 4 * mass ** 2 / mS ** 2, 0, None))
    return np.column_stack((X, np.log(mS), np.log(gx / kf), np.log(kV / kf), velocity(mx) ** 3, velocity(M_W),
                            velocity(M_TOP) ** 3, np.log(2 * mx / mS)))
