"""Finds the stored points nearest to an input point, for StreamGP."""
import numpy as np

CELL = 64           # points per cell, up to twice as many
CELLS_SEARCHED = 16
BRUTE_FORCE = 1500  # with fewer points there are no cells, and every point is compared
MOST_NEW = 2500     # the cells are made again when more points than this are in no cell


class NearestPoints:
    """The points sorted into cells, for a fast search of the nearest ones.

    The cells are made by halving the points again and again, each time along the
    direction in which they spread most. A search compares the points of the
    cells nearest to the input point and the points added since the cells were
    made, so its result is approximate. Distances are ``|(x - x') A|``, where
    ``A`` comes from the metric given to `rebuild`.
    """

    def __init__(self, d):
        self.d = d
        self.A = None
        self.X = np.empty((64, d))             # all points, times A
        self.n = 0
        self.n_cells, self.n_in_cells = 0, 0   # number of cells, and of points in them

    def add(self, x):
        if self.n == len(self.X):
            self.X = np.concatenate((self.X, np.empty_like(self.X)))
        self.X[self.n] = x if self.A is None else x @ self.A
        self.n += 1

    def is_outdated(self, M):
        """Whether the cells should be made again: the metric ``M`` (of unit trace) differs
        enough from the one in use, or too many points are in no cell."""
        new = self.n - self.n_in_cells
        if self.A is None or new > max(BRUTE_FORCE, min(0.5 * self.n, MOST_NEW)):
            return True
        if new < 0.05 * self.n and self.n > BRUTE_FORCE:
            return False
        return np.abs(M - self.M).sum() > 0.1

    def rebuild(self, M, X):
        """Makes the cells for the points ``X`` in the metric ``M``. ``X`` replaces the points held so far."""
        w, V = np.linalg.eigh(M)
        self.M, self.A = M, V * np.sqrt(np.maximum(w, 1e-12))
        self.n = len(X)
        self.X[:self.n] = X @ self.A
        self.n_cells, self.n_in_cells = 0, 0
        if self.n <= BRUTE_FORCE:
            return
        levels = int(np.log2(self.n // CELL))
        size = self.n >> levels
        i = np.arange(size << levels)[None]
        P = self.X[i[0]][None]
        for _ in range(levels):
            half = P.shape[1] // 2
            axis = np.argmax(P.max(1) - P.min(1), axis=1)
            along = np.take_along_axis(P, axis[:, None, None], 2)[..., 0]
            order = np.argpartition(along, half, axis=1)
            i = np.take_along_axis(i, order, 1).reshape(-1, half)
            P = np.take_along_axis(P, order[..., None], 1).reshape(-1, half, self.d)
        self.cells, self.members = P, i
        self.low, self.high = P.min(1), P.max(1)
        self.n_cells, self.n_in_cells = len(i), i.size

    def search(self, x, m, skip=None):
        """The indices of the ``m`` points nearest to ``x``, the furthest first. ``skip`` is an
        index that is left out."""
        q = x @ self.A
        if self.n_cells:
            gap = np.maximum(np.maximum(self.low - q, q - self.high), 0)      # from the box of each cell
            c = np.einsum('ij,ij->i', gap, gap)
            if self.n_cells > CELLS_SEARCHED:
                c = np.argpartition(c, CELLS_SEARCHED)[:CELLS_SEARCHED]
            else:
                c = np.arange(self.n_cells)
            D = np.concatenate((self.cells[c].reshape(-1, self.d), self.X[self.n_in_cells:self.n])) - q
            index = np.concatenate((self.members[c].ravel(), np.arange(self.n_in_cells, self.n)))
        else:
            D, index = self.X[:self.n] - q, None
        D = np.einsum('ij,ij->i', D, D)
        if skip is not None:
            D[skip if index is None else index == skip] = np.inf
        m = min(m, len(D) - (skip is not None))
        i = np.argpartition(D, m)[:m] if m < len(D) else np.arange(m)
        i = i[np.argsort(-D[i])]
        return i if index is None else index[i]

    def distance_from_centre(self, x, i):
        """The distance of ``x`` from the mean of the points ``i``, in units of the root mean
        square distance of these points from their mean."""
        P = self.X[i]
        centre = P.mean(0)
        P = P - centre
        q = x @ self.A - centre
        return np.sqrt(q @ q / max(np.einsum('ij,ij->', P, P) / len(i), 1e-300))
