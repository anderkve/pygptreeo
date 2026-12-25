"""Streams of points in the order a scanner evaluates them while it minimises an energy (minus a log-likelihood)."""
import numpy as np


def differential_evolution(energy, d, N, rng, F=0.7, CR=0.9, converged=1e-3):
    """Every point that rand/1/bin differential evolution evaluates: the first population, then all trial
    points. A population whose spread has fallen below ``converged`` is replaced by a new random one."""
    NP = max(20 * d, 60)
    stream, n, population = [], 0, None
    while n < N:
        if population is None or population.std(0).max() < converged:
            trial = population = rng.rand(NP, d)
            E = energy(population.T)
        else:
            r = np.array([rng.choice(NP - 1, 3, replace=False) for _ in range(NP)])
            r += r >= np.arange(NP)[:, None]                  # none of the three is the point itself
            trial = population[r[:, 0]] + F * (population[r[:, 1]] - population[r[:, 2]])
            cross = rng.rand(NP, d) < CR
            cross[np.arange(NP), rng.randint(d, size=NP)] = True
            trial = np.abs(np.where(cross, trial, population))
            trial = np.clip(1 - np.abs(1 - trial), 0, 1)      # reflected at the walls
            E_trial = energy(trial.T)
            better = E_trial <= E
            population = np.where(better[:, None], trial, population)
            E = np.where(better, E_trial, E)
        stream.append(trial)
        n += NP
    return np.vstack(stream)[:N]


def nested_sampling(energy, d, N, rng, batch=16):
    """The live points of nested sampling, then every point proposed from the ellipsoid around them."""
    n_live = max(10 * d, 50)
    live = rng.rand(n_live, d)
    E = energy(live.T)
    stream, n = [live.copy()], n_live
    while n < N:
        mean = live.mean(0)
        A = np.linalg.cholesky(np.cov(live.T) + 1e-18 * np.eye(d))
        radius = 1.1 * np.sqrt((np.linalg.solve(A, (live - mean).T) ** 2).sum(0).max())
        u = rng.randn(batch, d)
        u *= (radius * rng.rand(batch) ** (1 / d) / np.linalg.norm(u, axis=1))[:, None]
        proposed = mean + u @ A.T
        proposed = proposed[((proposed >= 0) & (proposed <= 1)).all(1)]
        if len(proposed) == 0:
            continue
        stream.append(proposed)
        n += len(proposed)
        for x, e in zip(proposed, energy(proposed.T)):
            worst = np.argmax(E)
            if e < E[worst]:
                live[worst], E[worst] = x, e
    return np.vstack(stream)[:N]


STREAMS = {'de': differential_evolution, 'nested': nested_sampling}
