"""Limited-memory inverse Hessian products for dense real vectors."""

import math

from piko.science._axis import floats, real_array
from piko.science.linalg._matrix import rows

from piko import np


def two_loop(history, vector, scale):
    """Apply successive inverse BFGS updates, starting from scale times I."""
    work = vector.copy()
    coefficients = []
    for s, y, sy in reversed(history):
        alpha = math.sumprod(s, work) / sy
        coefficients.append(alpha)
        work = [v - alpha * w for v, w in zip(work, y)]
    if scale != 1.0:
        work = [v * scale for v in work]
    for (s, y, sy), alpha in zip(history, reversed(coefficients)):
        change = alpha - math.sumprod(y, work) / sy
        work = [v + change * w for v, w in zip(work, s)]
    return work


class LbfgsInvHessProduct:
    """Inverse Hessian approximation represented by recent correction pairs."""

    def __init__(self, sk, yk):
        """Store steps and gradient changes as matching real matrices."""
        sk, yk = real_array(sk), real_array(yk)
        if sk.ndim != 2 or sk.shape != yk.shape:
            raise ValueError("Expected matching two-dimensional corrections")
        self.sk = sk.astype("float64")
        self.yk = yk.astype("float64")
        self.n_corrs, n = sk.shape
        self.shape = (n, n)
        self.ndim = 2
        self.dtype = np.dtype("float64")
        curvature = [
            math.sumprod(s, y) for s, y in zip(rows(self.sk), rows(self.yk))
        ]
        if any(not v or not math.isfinite(v) for v in curvature):
            raise ValueError("Corrections must have finite nonzero curvature")
        self.rho = floats([1 / v for v in curvature], (self.n_corrs,))

    def _history(self):
        return [
            (s, y, 1 / rho)
            for s, y, rho in zip(
                rows(self.sk), rows(self.yk), self.rho._flat()
            )
        ]

    def matvec(self, x):
        """Multiply by a vector or a single column."""
        v = real_array(x)
        n = self.shape[1]
        if v.shape not in ((n,), (n, 1)):
            raise ValueError("Expected a matching vector or single column")
        return floats(
            two_loop(self._history(), list(map(float, v._flat())), 1.0),
            v.shape,
        )

    def matmat(self, x):
        """Apply the stored corrections to each column of a real matrix."""
        a = real_array(x)
        if a.ndim != 2 or a.shape[0] != self.shape[1]:
            raise ValueError("Expected a matrix with a matching row count")
        history = self._history()
        data = []
        for col in rows(a.T):
            data.extend(two_loop(history, col, 1.0))
        return floats(data, a.T.shape).T

    def dot(self, x):
        """Apply the operator to a vector or matrix."""
        a = real_array(x)
        return self.matvec(a) if a.ndim == 1 else self.matmat(a)

    def __matmul__(self, x):
        """Apply the operator using matrix multiplication syntax."""
        return self.dot(x)

    def todense(self):
        """Materialize the full inverse Hessian approximation."""
        return self.matmat(np.eye(self.shape[0]))
