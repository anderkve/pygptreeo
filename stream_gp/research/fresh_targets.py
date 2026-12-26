"""Standard test functions on the unit cube: a second set of held-out targets for bench.py.

Each takes the points as columns, like the targets of pygptreeo's ``examples/target_functions.py``.
"""
import numpy as np


def scaled(x, low, high):
    """The rows of ``x`` from the unit interval to the ranges ``low`` to ``high``."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    x = np.asarray(x, float)
    return (low + (high - low) * x.T).T


def borehole(x):
    rw, r, Tu, Hu, Tl, Hl, L, Kw = scaled(x, [0.05, 100, 63070, 990, 63.1, 700, 1120, 9855],
                                          [0.15, 50000, 115600, 1110, 116, 820, 1680, 12045])
    log = np.log(r / rw)
    return 2 * np.pi * Tu * (Hu - Hl) / (log * (1 + 2 * L * Tu / (log * rw ** 2 * Kw) + Tu / Tl))


def piston(x):
    M, S, V0, k, P0, Ta, T0 = scaled(x, [30, 0.005, 0.002, 1000, 90000, 290, 340], [60, 0.020, 0.010, 5000, 110000, 296, 360])
    A = P0 * S + 19.62 * M - k * V0 / S
    V = S / (2 * k) * (np.sqrt(A ** 2 + 4 * k * P0 * V0 * Ta / T0) - A)
    return 2 * np.pi * np.sqrt(M / (k + S ** 2 * P0 * V0 * Ta / (T0 * V ** 2)))


def otl_circuit(x):
    Rb1, Rb2, Rf, Rc1, Rc2, beta = scaled(x, [50, 25, 0.5, 1.2, 0.25, 50], [150, 70, 3, 2.5, 1.2, 300])
    Vb1 = 12 * Rb2 / (Rb1 + Rb2)
    g = beta * (Rc2 + 9)
    return (Vb1 + 0.74) * g / (g + Rf) + 11.35 * Rf / (g + Rf) + 0.74 * Rf * g / ((g + Rf) * Rc1)


def wing_weight(x):
    Sw, Wfw, A, sweep, q, taper, tc, Nz, Wdg, Wp = scaled(
        x, [150, 220, 6, -10, 16, 0.5, 0.08, 2.5, 1700, 0.025], [200, 300, 10, 10, 45, 1, 0.18, 6, 2500, 0.08])
    c = np.cos(np.radians(sweep))
    return (0.036 * Sw ** 0.758 * Wfw ** 0.0035 * (A / c ** 2) ** 0.6 * q ** 0.006 * taper ** 0.04
            * (100 * tc / c) ** -0.3 * (Nz * Wdg) ** 0.49 + Sw * Wp)


def robot_arm(x):
    x = np.asarray(x, float)
    angle = np.cumsum(2 * np.pi * x[:4], axis=0)
    return np.hypot((x[4:] * np.cos(angle)).sum(0), (x[4:] * np.sin(angle)).sum(0))


def hartmann(x):
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
    P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                         [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
    x = np.asarray(x, float)
    return -sum(a * np.exp(-(row * (x.T - p) ** 2).sum(-1)) for a, row, p in zip(alpha, A, P))


def friedman(x):
    """Five of the ten inputs have no effect."""
    x = np.asarray(x, float)
    return 10 * np.sin(np.pi * x[0] * x[1]) + 20 * (x[2] - 0.5) ** 2 + 10 * x[3] + 5 * x[4]


def shekel(x):
    beta = 0.1 * np.array([1, 2, 2, 4, 4, 6, 3, 7, 5, 5])
    C = np.array([[4, 1, 8, 6, 3, 2, 5, 8, 6, 7], [4, 1, 8, 6, 7, 9, 3, 1, 2, 3.6]] * 2)
    x = 10 * np.asarray(x, float)
    return -sum(1 / (((x.T - c) ** 2).sum(-1) + b) for b, c in zip(beta, C.T))


def schwefel(x):
    x = scaled(x, -500, 500)
    return 418.9829 * len(x) - (x * np.sin(np.sqrt(np.abs(x)))).sum(0)


def styblinski_tang(x):
    x = scaled(x, -5, 5)
    return 0.5 * (x ** 4 - 16 * x ** 2 + 5 * x).sum(0)


def gramacy_lee(x):
    x = scaled(x, -2, 6)
    return x[0] * np.exp(-x[0] ** 2 - x[1] ** 2)


def dette_pepelyshev(x):
    x = np.asarray(x, float)
    tail = sum(i * np.log1p(x[2:i].sum(0)) for i in range(4, 9))
    return 4 * (x[0] - 2 + 8 * x[1] - 8 * x[1] ** 2) ** 2 + (3 - 4 * x[1]) ** 2 + 16 * np.sqrt(x[2] + 1) * (2 * x[2] - 1) ** 2 + tail


# name: (function, number of inputs)
TARGETS = {'borehole': (borehole, 8), 'piston': (piston, 7), 'otl_circuit': (otl_circuit, 6), 'wing_weight': (wing_weight, 10),
           'robot_arm': (robot_arm, 8), 'hartmann': (hartmann, 6), 'friedman': (friedman, 10), 'shekel': (shekel, 4),
           'schwefel': (schwefel, 4), 'styblinski_tang': (styblinski_tang, 5), 'gramacy_lee': (gramacy_lee, 2),
           'dette_pepelyshev': (dette_pepelyshev, 8)}
