"""Active-set least squares with incremental orthogonal transformations."""

import math
import operator
import sys

from piko.science._axis import floats, real_array
from piko.science.linalg._matrix import rows
from piko.science.linalg._qr import _apply, _reflector


def _inputs(A, b, allow_column):
    a = real_array(A)
    b = real_array(b)
    if a.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix")
    m, _ = a.shape
    if b.shape != (m,) and not (allow_column and b.shape == (m, 1)):
        raise ValueError("Expected a vector matching the matrix row count")
    if not all(map(math.isfinite, a._flat())) or not all(
        map(math.isfinite, b._flat())
    ):
        raise ValueError("Inputs must be finite")
    return a, b


class _ActiveQR:
    """Keep the free columns triangular and every other column in the same basis."""

    def __init__(self, columns, target):
        self.cols = columns
        self.target = target
        self.free = []
        self.fixed = dict.fromkeys(range(len(columns)))
        self.rtol = max(len(columns), len(target)) * sys.float_info.epsilon

    def enter(self, j):
        k = len(self.free)
        col = self.cols[j]
        # An effectively dependent column cannot improve the residual.
        if k >= len(col) or math.hypot(*col[k:]) <= self.rtol * math.hypot(
            *col[:k]
        ):
            return False
        del self.fixed[j]
        tau = _reflector(col, k)
        other = [self.cols[i] for i in self.fixed]
        other.append(self.target)
        _apply(other, col, k, tau)
        col[k + 1 :] = [0.0] * (len(col) - k - 1)
        self.free.append(j)
        return True

    def leave(self, position):
        # Deleting one column introduces only a single subdiagonal.
        # Apply Givens rotations to restore the triangular system.
        j = self.free.pop(position)
        self.fixed[j] = None
        for i in range(position, len(self.free)):
            pivot = self.cols[self.free[i]]
            norm = math.hypot(pivot[i], pivot[i + 1])
            c, s = pivot[i] / norm, pivot[i + 1] / norm
            for col in [*self.cols, self.target]:
                a, b = col[i], col[i + 1]
                col[i], col[i + 1] = c * a + s * b, c * b - s * a
            pivot[i], pivot[i + 1] = norm, 0.0

    def solve(self):
        rhs = self.target[: len(self.free)]
        for k in reversed(range(len(self.free))):
            col = self.cols[self.free[k]]
            value = rhs[k] / col[k]
            rhs[k] = value
            for i in range(k):
                rhs[i] -= col[i] * value
        return rhs

    def release(self):
        k = len(self.free)
        if k >= len(self.target):
            return False
        # The trailing coordinates are the residual after projecting out
        # all free variables. No explicit Q or normal equations are needed.
        residual = self.target[k:]
        scores = []
        for j in self.fixed:
            score = math.sumprod(self.cols[j][k:], residual)
            if score > 0:
                scores.append((score, -j))
        for _, negative in sorted(scores, reverse=True):
            if self.enter(-negative):
                return True
        return False


def nnls(A, b, *, maxiter=None):
    """Minimize the Euclidean residual norm subject to nonnegative coefficients."""
    a, b = _inputs(A, b, True)
    m, n = a.shape
    limit = 3 * n if not maxiter else operator.index(maxiter)
    x = [0.0] * n
    target = list(map(float, b._flat()))
    if not m or not n:
        return floats(x, (n,)), math.hypot(*target)
    columns = rows(a.T)
    # Rescale extreme columns individually to keep scalar products finite.
    # Ordinary problems retain the original gradient ordering.
    scales = []
    for col in columns:
        largest = max(map(abs, col))
        scale = largest if largest and not 1e-100 <= largest <= 1e100 else 1.0
        if scale != 1.0:
            col[:] = [v / scale for v in col]
        scales.append(scale)
    size = max(map(abs, target))
    if size and not 1e-100 <= size <= 1e100:
        target = [v / size for v in target]
    else:
        size = 1.0

    qr = _ActiveQR(columns, target)
    while qr.release():
        while True:
            limit -= 1
            if limit <= 0:
                raise RuntimeError("Maximum number of iterations reached.")
            trial = qr.solve()
            if min(trial) > 0:
                for j, v in zip(qr.free, trial):
                    x[j] = v
                break
            # Travel to the first zero on the line to the unconstrained
            # optimum. Refit on this face before releasing another variable.
            fraction, position = min(
                (x[j] / (x[j] - v) if x[j] else 0.0, i)
                for i, (j, v) in enumerate(zip(qr.free, trial))
                if v <= 0
            )
            for j, v in zip(qr.free, trial):
                x[j] = max(0.0, x[j] + fraction * (v - x[j]))
            x[qr.free[position]] = 0.0
            qr.leave(position)
            if not qr.free:
                break

    result = [v * size / scale for v, scale in zip(x, scales)]
    return floats(result, (n,)), math.hypot(*target[len(qr.free) :]) * size
