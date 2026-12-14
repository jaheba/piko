"""Pivoted QR steps and diagnostics for Levenberg-Marquardt fits."""

import math

from piko.np._array import _result
from piko.science._axis import floats
from piko.science.linalg._matrix import rows, substitute, transpose
from piko.science.linalg._qr import _apply, factor_columns
from piko.science.optimize._trust import TrustRegion


class Linearization:
    """Compress a tall problem to a square upper triangular factor."""

    def __init__(self, columns, values):
        n, m = len(columns), len(values)
        self.cols = [col.copy() for col in columns]
        self.tau, self.pivots = factor_columns(self.cols, m, True)
        projection = values.copy()
        for i, tau in enumerate(self.tau):
            _apply([projection], self.cols[i], i, tau)
        self.qtf = projection[:n]
        self.r = [
            [0.0] * i + [col[i] for col in self.cols[i:]] for i in range(n)
        ]
        cutoff = abs(self.r[0][0]) * max(n, m) * math.ulp(1.0)
        self.full_rank = all(
            abs(row[i]) > cutoff for i, row in enumerate(self.r)
        )
        self.damped = None

    def diagnostics(self):
        n, m = len(self.cols), len(self.cols[0])
        # MINPACK scales the stored reflector tails by tau.
        data = []
        for i, (col, tau) in enumerate(zip(self.cols, self.tau)):
            data.extend(col[: i + 1])
            data.extend(tau * v for v in col[i + 1 :])
        return {
            "fjac": floats(data, (n, m)),
            "ipvt": _result(self.pivots, (n,), "int32"),
            "qtf": floats(self.qtf, (n,)),
        }

    def covariance(self):
        if not self.full_rank:
            return None
        n = len(self.r)
        columns = [[0.0] * n for _ in range(n)]
        for i, col in enumerate(columns):
            col[i] = 1.0
        substitute(self.r, columns, False)
        # Undo column pivoting on the rows of R^-1, then form the Gram
        # matrix. This avoids squaring the condition before the solve.
        inverse = [None] * n
        for i, row in zip(self.pivots, zip(*columns)):
            inverse[i] = row
        return floats(
            [math.sumprod(a, b) for a in inverse for b in inverse], (n, n)
        )

    def propose(self, radius, scale):
        n = len(scale)
        weights = [scale[i] for i in self.pivots]
        # Most iterations take the full Gauss-Newton step. Defer the
        # singular decomposition until the model needs regularization.
        if self.full_rank and self.damped is None:
            step = [-v for v in self.qtf]
            substitute(self.r, [step], False)
            size = math.hypot(*(v / w for v, w in zip(step, weights)))
            if size <= radius:
                gain = 0.5 * math.sumprod(self.qtf, self.qtf)
                return self._unpivot(step), gain, size
        if self.damped is None:
            cols = transpose(self.r)
            gradient = [math.sumprod(c, self.qtf) for c in cols]
            self.damped = TrustRegion(
                cols,
                self.qtf,
                gradient,
                [0.0] * n,
                weights,
                [-math.inf] * n,
                [math.inf] * n,
            )
        step, gain, size = self.damped.propose(radius)
        return self._unpivot(step), gain, size

    def _unpivot(self, step):
        result = [0.0] * len(step)
        for i, value in zip(self.pivots, step):
            result[i] = value
        return result


def diagnostics(result):
    return Linearization(rows(result.jac.T), result.fun.tolist()).diagnostics()
