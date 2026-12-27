"""A periodic input given as it is, or as a point on a circle (docs/benchmarks.md, section 7).

    python periodic.py

Each stream has 5000 points, predicted before they are learned. Prints the NRMSE
of the last quarter of the predictions.
"""
import bench          # first: it limits numpy to one thread per process

import numpy as np

from streamgp import StreamGP


def on_a_circle(X, column, period):
    """``X`` with the input ``column`` replaced by two coordinates on a circle of circumference ``period``."""
    angle, radius = 2 * np.pi * X[:, column] / period, period / (2 * np.pi)
    return np.column_stack((np.delete(X, column, axis=1), radius * np.cos(angle), radius * np.sin(angle)))


def late_error(X, y_observed, sigma, y):
    gp, N = StreamGP(random_state=0), len(y)
    mean = np.zeros(N)
    for i in range(N):
        mean[i] = gp.predict(X[i])[0][0, 0]
        gp.update(X[i], y_observed[i], sigma[i])
    return np.sqrt(np.mean((mean - y)[3 * N // 4:] ** 2)) / np.ptp(y)


def phase(X, periods):
    """A target with ``periods`` periods of its first input within the unit interval."""
    y = np.cos(2 * np.pi * periods * X[:, 0] + 3 * X[:, 1]) * (1 + X[:, 2]) + X[:, 3] ** 2
    return y + np.sin(3 * X[:, 4]) * X[:, 5] if X.shape[1] == 6 else y


if __name__ == '__main__':
    N, rng, cases = 5000, np.random.RandomState(0), {}
    for stream in ('uniform', 'walker'):
        X, y, y_observed, sigma, *_ = bench.make_data('oscillation_probability', stream, N, 0.0, 1)
        cases[f'oscillation_probability, {stream}: delta_CP, one period'] = X, y_observed, sigma, y, 3, 1.0
    for d, periods in ((4, 1), (4, 4), (6, 4)):
        X = rng.rand(N, d)
        y = phase(X, periods)
        cases[f'{d} inputs, {periods} period(s) of the first'] = X, y, np.full(N, 1e-6), y, 0, 1 / periods
    for name, (X, y_observed, sigma, y, column, period) in cases.items():
        plain, circle = late_error(X, y_observed, sigma, y), late_error(on_a_circle(X, column, period), y_observed, sigma, y)
        print(f'{name:55s} as it is {plain:.1e}   on a circle {circle:.1e}   ratio {plain / circle:.1f}')
