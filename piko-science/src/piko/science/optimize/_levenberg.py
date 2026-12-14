"""Least-squares interfaces with MINPACK-style return values."""

import math
import warnings

from piko.science._optimize_result import OptimizeResult
from piko.science.linalg._matrix import rows
from piko.science.optimize._differences import vector
from piko.science.optimize._least_squares import iterate
from piko.science.optimize._lm import Linearization
from piko.science.optimize._objective import point
from piko.science.optimize._system import BudgetReached, System, scaling


class _Fit(System):
    def jacobian(self, x, f):
        self.current = x, f
        cols = self.columns(x, f)
        if not all(all(map(math.isfinite, c)) for c in cols):
            raise ValueError("Expected finite Jacobian")
        return cols


def levenberg(
    fun,
    x,
    args,
    jac,
    *,
    col_deriv=False,
    ftol=1.49012e-8,
    xtol=1.49012e-8,
    gtol=0.0,
    maxiter=0,
    eps=None,
    factor=100,
    diag=None,
    diagnostics=True,
):
    n = len(x)
    if not 0 < factor < math.inf or not all(
        0 <= v < math.inf for v in (ftol, xtol, gtol)
    ):
        raise ValueError("Expected positive factor and nonnegative tolerances")
    diag = scaling(diag, n)
    scale = None if diag is None else [1 / v for v in diag]
    problem = _Fit(fun, args, jac, n, maxiter, col_deriv, eps, square=False)
    info = {}
    covariance = None
    try:
        fit = iterate(
            problem,
            x,
            [-math.inf] * n,
            [math.inf] * n,
            scale,
            problem.limit,
            ftol,
            xtol,
            gtol,
            lm=True,
            factor=factor,
        )
        status = {0: 5, 1: 4, 2: 1, 3: 2, 4: 3}[fit.status]
        message = fit.message
        solution, residual = fit.x, fit.fun
        if diagnostics:
            qr = Linearization(rows(fit.jac.T), residual.tolist())
            info = qr.diagnostics()
            if fit.success:
                covariance = qr.covariance()
    except BudgetReached:
        # Count finite-difference probes as residual calls on these APIs.
        # The last accepted point may lack a complete Jacobian.
        status = 5
        message = "The function evaluation limit was reached."
        solution, residual = map(point, problem.current)
    if jac:
        info["njev"] = problem.njev
    return OptimizeResult(
        x=solution,
        fun=residual,
        method="lm",
        nfev=problem.nfev,
        cov_x=covariance,
        status=status,
        success=status in (1, 2, 3, 4),
        message=message,
        **info,
    )


def leastsq(
    func,
    x0,
    args=(),
    Dfun=None,
    full_output=False,
    col_deriv=False,
    ftol=1.49012e-8,
    xtol=1.49012e-8,
    gtol=0.0,
    maxfev=0,
    epsfcn=None,
    factor=100,
    diag=None,
):
    """Minimize a sum of squares, optionally returning covariance and QR data."""
    result = levenberg(
        func,
        vector(x0, "x0"),
        args,
        Dfun,
        col_deriv=col_deriv,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        maxiter=maxfev,
        eps=epsfcn,
        factor=factor,
        diag=diag,
        diagnostics=full_output,
    )
    if full_output:
        info = {
            key: result[key]
            for key in ("nfev", "njev", "fjac", "ipvt", "qtf")
            if key in result
        }
        info["fvec"] = result.fun
        return result.x, result.cov_x, info, result.message, result.status
    if not result.success:
        warnings.warn(result.message, RuntimeWarning, stacklevel=2)
    return result.x, result.status
