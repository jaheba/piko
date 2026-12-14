"""Function and Jacobian handling for systems of real equations."""

import math
import operator

from piko.science._axis import real_array
from piko.science.linalg._matrix import rows
from piko.science.optimize._differences import vector
from piko.science.optimize._objective import point


class BudgetReached(Exception):
    """Stop when a residual evaluation would exceed the requested budget."""


class System:
    """Check dimensions and count all residual and derivative calls."""

    def __init__(
        self,
        fun,
        args,
        jac,
        n,
        limit,
        col_deriv,
        eps,
        band=None,
        *,
        square=True,
    ):
        self.fun = fun
        self.jac = jac
        self.args = args if isinstance(args, tuple) else (args,)
        self.n = n
        self.m = n if square else None
        self.limit = operator.index(limit)
        if self.limit < 0:
            raise ValueError("Expected nonnegative evaluation limit")
        if not self.limit:
            self.limit = (100 if jac else 200) * (n + 1)
        self.nfev = self.njev = 0
        self.col_deriv = col_deriv
        self.step = math.sqrt(max(math.ulp(1.0), float(eps or 0)))
        self.last = None
        if band is None:
            self.band = None
        else:
            lo, hi = map(operator.index, band)
            if lo < 0 or hi < 0:
                raise ValueError("Expected nonnegative Jacobian bandwidths")
            self.band = lo, hi

    def residual(self, x):
        if self.nfev >= self.limit:
            raise BudgetReached
        self.nfev += 1
        values = self.fun(point(x), *self.args)
        if self.jac is True:
            values, jac = values
            self.last = x, jac
        f = vector(values, "residual")
        if self.m is None:
            self.m = len(f)
            if self.m < self.n:
                raise ValueError(
                    "Expected at least as many residuals as variables"
                )
        if len(f) != self.m:
            raise ValueError("Unexpected residual length")
        return f

    def columns(self, x, f):
        if self.jac is None or self.jac is False:
            return self._differences(x, f)
        if self.jac is True:
            if self.last[0] is not x:
                self.residual(x)
            values = self.last[1]
        else:
            values = self.jac(point(x), *self.args)
        self.njev += 1
        a = real_array(values)
        if self.n == 1 and a.size == self.m and a.ndim < 2:
            return [list(map(float, a._flat()))]
        if not self.col_deriv:
            a = a.T
        if a.shape != (self.n, self.m):
            raise ValueError("Unexpected Jacobian shape")
        return rows(a)

    def _differences(self, x, f):
        # Columns separated by the bandwidth have disjoint row supports.
        # Perturb one such group in a single call to the residual function.
        m, n = self.m, self.n
        lo, hi = self.band or (m - 1, n - 1)
        stride = min(lo + hi + 1, n)
        result = [[0.0] * m for _ in range(n)]
        for start in range(stride):
            trial = x.copy()
            group = range(start, n, stride)
            for j in group:
                step = self.step * abs(x[j]) or self.step
                trial[j] += step
                if trial[j] == x[j]:
                    trial[j] = math.nextafter(x[j], math.inf)
            values = self.residual(trial)
            for j in group:
                h = trial[j] - x[j]
                col = result[j]
                for i in range(max(0, j - hi), min(m, j + lo + 1)):
                    col[i] = (values[i] - f[i]) / h
        return result


def scaling(diag, n):
    if diag is None:
        return None
    scale = vector(diag, "diag")
    if len(scale) != n or not all(0 < v < math.inf for v in scale):
        raise ValueError("Expected one positive finite scale per variable")
    return scale
