"""StreamGP with a problem-specific prior, against the default learner.

The target is a toy cross-section: a mediator of mass M is produced with a
flux that falls steeply with M, and decays to a pair of particles of mass m
if M > 2 m. The prior gives the learner the variables in which this target
is simple (`coordinates`) and the part of it that is known beforehand
(`baseline`). Both learners get the same stream, and each point is predicted
before it is learned. Prints the error of these predictions and the share of
them within two sigma, for the first 1000 points and for the last quarter
of the stream. See docs/problem_specific_priors.md.

    OMP_NUM_THREADS=1 python examples/example_problem_specific_prior.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from streamgp import StreamGP


def cross_section(X):
    """log10 of the cross-section. Inputs: mediator mass M and particle mass m in GeV, and the
    couplings of the mediator to quarks and to the particle."""
    M, m, g_quark, g_particle = X.T
    flux = (M / 13000) ** -5.5 * (1 - M / 13000) ** 12
    velocity = np.sqrt(np.clip(1 - 4 * m ** 2 / M ** 2, 0, None))
    to_quarks = 18 * g_quark ** 2
    to_particles = g_particle ** 2 * (1 + 2 * m ** 2 / M ** 2) * velocity
    off_shell = 1e-4 * g_particle ** 2 / (1 + 4 * m ** 2 / M ** 2) ** 2
    return np.log10(g_quark ** 2 * flux * (to_particles / (to_quarks + to_particles) + off_shell))


def coordinates(X):
    """The inputs, the masses on a logarithmic scale, the velocity of the decay products, which
    is zero below the threshold, and the ratio of the couplings, which sets the branching ratio."""
    M, m, g_quark, g_particle = X.T
    velocity = np.sqrt(np.clip(1 - 4 * m ** 2 / M ** 2, 0, None))
    return np.column_stack((X, np.log(M), np.log(2 * m / M), velocity, np.log(g_particle / g_quark)))


def baseline(X):
    """The production rate: the coupling to quarks squared, times the flux."""
    M, m, g_quark, g_particle = X.T
    return np.log10(g_quark ** 2 * (M / 13000) ** -5.5 * (1 - M / 13000) ** 12)


def errors(learner, X, y, sigma):
    """The error of each point's prediction, made before the point is learned, and its sigma."""
    error, std = np.empty(len(X)), np.empty(len(X))
    for i, x in enumerate(X):
        mean, sd = learner.predict(x)
        error[i], std[i] = mean[0, 0] - y[i], sd[0, 0]
        learner.update(x, y[i], sigma[i])
    return error, std


N = 4000
rng = np.random.RandomState(1)
u = rng.rand(N, 4)
X = np.column_stack((200 * 25 ** u[:, 0], 10 * 250 ** u[:, 1], 0.05 + 0.95 * u[:, 2], 0.1 + 1.4 * u[:, 3]))
y = cross_section(X)
sigma = np.full(N, 1e-3)

learners = {'default': StreamGP(random_state=1),
            'with the prior': StreamGP(coordinates=coordinates, baseline=baseline, random_state=1)}
for name, learner in learners.items():
    error, std = errors(learner, X, y, sigma)
    print(f"{name:15s}" + '   '.join(
        f"{label}: NRMSE {np.sqrt(np.mean(error[part] ** 2)) / np.ptp(y):.1e}, "
        f"within 2 sigma {np.mean(np.abs(error[part]) <= 2 * std[part]):.2f}"
        for label, part in (('points 100 to 1000', slice(100, 1000)), ('last quarter', slice(3 * N // 4, None)))))
