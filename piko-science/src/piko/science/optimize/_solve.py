"""Public nonlinear equation solvers."""

import warnings

from piko.science.optimize._differences import vector
from piko.science.optimize._hybrid import hybrid
from piko.science.optimize._levenberg import levenberg


def root(
    fun,
    x0,
    args=(),
    method="hybr",
    jac=None,
    tol=None,
    callback=None,
    options=None,
):
    """Solve a system of real equations using hybrid iteration or least squares."""
    method = method.lower()
    if method not in ("hybr", "lm"):
        raise NotImplementedError("Expected method='hybr' or 'lm'")
    if callback is not None:
        raise NotImplementedError("These methods do not support callbacks")
    if jac is not None and not callable(jac) and not isinstance(jac, bool):
        raise ValueError("Expected a callable or boolean jac")
    x = vector(x0, "x0")
    options = dict(options or {})
    if tol is not None:
        options.setdefault("xtol", tol)
    solver = hybrid if method == "hybr" else levenberg
    return solver(fun, x, args, jac, **options)


def fsolve(
    func,
    x0,
    args=(),
    fprime=None,
    full_output=False,
    col_deriv=False,
    xtol=1.49012e-8,
    maxfev=0,
    band=None,
    epsfcn=None,
    factor=100,
    diag=None,
):
    """Find a zero of a square real system, optionally returning QR diagnostics."""
    result = hybrid(
        func,
        vector(x0, "x0"),
        args,
        fprime,
        col_deriv=col_deriv,
        xtol=xtol,
        maxfev=maxfev,
        band=band,
        eps=epsfcn,
        factor=factor,
        diag=diag,
    )
    if full_output:
        info = {
            key: result[key]
            for key in ("nfev", "njev", "fjac", "r", "qtf")
            if key in result
        }
        info["fvec"] = result.fun
        return result.x, info, result.status, result.message
    if not result.success:
        warnings.warn(result.message, RuntimeWarning, stacklevel=2)
    return result.x
