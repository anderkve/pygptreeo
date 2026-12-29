"""Finds the stored points nearest to an input point, for StreamGP."""
import numpy as np

CELL = 64           # points per cell, up to twice as many
CELLS_SEARCHED = 16
CELLS_MOST = 64     # searched at most, where further cells can hold one of the nearest points
BRUTE_FORCE = 1500  # with fewer points there are no cells, and every point is compared
MOST_NEW = 2500     # the cells are made again when more points than this are in no cell


class NearestPoints:
    """The points sorted into cells, for a fast search of the nearest ones.

    The cells are made by halving the points again and again, each time along the
    direction in which they spread most. A search compares the points of the
    cells nearest to the input point and the points added since the cells were
    made. Its result is exact unless more than CELLS_MOST cells lie within reach
    of the nearest points. Distances are ``|(x - x') A|``, where ``A`` comes from
    the metric given to `rebuild`.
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

    def is_outdated(self):
        """Whether the cells should be made again: more than 5% of the points, or MOST_NEW, are in no cell."""
        return self.n - self.n_in_cells > min(0.05 * self.n, MOST_NEW)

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
        """The ``m`` points nearest to ``x``, the nearest first: their indices, their squared
        distances, and the squared distance of the next nearest point (None if there is none).
        ``skip`` is an index that is left out."""
        q = x @ self.A
        index = np.arange(self.n_in_cells, self.n)          # the points in no cell
        D = self.X[self.n_in_cells:self.n] - q
        D = np.einsum('ij,ij->i', D, D)
        if self.n_cells:
            gap = np.maximum(np.maximum(self.low - q, q - self.high), 0)      # from the box of each cell
            gap = np.einsum('ij,ij->i', gap, gap)
            c = np.argpartition(gap, CELLS_SEARCHED - 1)[:CELLS_SEARCHED]
            D, index = self._with_cells(D, index, q, c)
            if len(D) > m + 1:
                # Further cells that can hold a point nearer than the first point beyond the m nearest
                gap[c] = np.inf
                c = np.flatnonzero(gap < np.partition(D, m + 1)[m + 1])
                if len(c) > CELLS_MOST - CELLS_SEARCHED:
                    c = c[np.argpartition(gap[c], CELLS_MOST - CELLS_SEARCHED)[:CELLS_MOST - CELLS_SEARCHED]]
                if len(c):
                    D, index = self._with_cells(D, index, q, c)
        if skip is not None:
            D[index == skip] = np.inf
        m = min(m, len(D) - (skip is not None))
        i = np.argpartition(D, min(m, len(D) - 1))[:m + 1]
        i = i[np.argsort(D[i])]
        beyond = D[i[m]] if len(i) > m and np.isfinite(D[i[m]]) else None
        return index[i[:m]], D[i[:m]], beyond

    def _with_cells(self, D, index, q, c):
        """Adds the points of the cells ``c`` to the squared distances ``D`` and the indices."""
        P = self.cells[c].reshape(-1, self.d) - q
        return np.concatenate((D, np.einsum('ij,ij->i', P, P))), np.concatenate((index, self.members[c].ravel()))

    def distance_from_centre(self, x, i, weights):
        """The distance of ``x`` from the mean of the points ``i``, in units of the root mean
        square distance of these points from their mean. The points count with ``weights``."""
        P = self.X[i]
        centre = weights @ P / weights.sum()
        P = P - centre
        q = x @ self.A - centre
        return np.sqrt(q @ q / max(weights @ np.einsum('ij,ij->i', P, P) / weights.sum(), 1e-300))
