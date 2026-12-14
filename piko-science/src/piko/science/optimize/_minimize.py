"""Dispatch and callback handling for scalar objectives of real vectors."""

import inspect
import math
import warnings

from piko.science._axis import real_array
from piko.science._optimize_result import OptimizeResult
from piko.science.optimize._curve import OptimizeWarning
from piko.science.optimize._limited import limited
from piko.science.optimize._objective import Objective, point
from piko.science.optimize._powell import powell
from piko.science.optimize._second_order import second_order
from piko.science.optimize._simplex import nelder_mead
from piko.science.optimize._smooth import smooth

_COMMON = {"maxiter", "return_all", "disp"}
_GRADIENT = {"gtol", "norm", "eps", "finite_diff_rel_step", "c1", "c2"}
_TRUST = _COMMON | {"gtol", "eta", "initial_trust_radius", "max_trust_radius"}
_SECOND = {"newton-cg", "trust-ncg", "trust-exact", "dogleg"}
_OPTIONS = {
    "newton-cg": _COMMON | {"eps", "xtol", "c1", "c2"},
    "dogleg": _TRUST,
    "trust-ncg": _TRUST,
    "trust-exact": _TRUST,
    "powell": _COMMON | {"xtol", "ftol", "maxfev", "direc"},
    "nelder-mead": _COMMON
    | {"xatol", "fatol", "adaptive", "maxfev", "initial_simplex"},
    "bfgs": _COMMON | _GRADIENT | {"xrtol", "hess_inv0"},
    "cg": _COMMON | _GRADIENT,
    "l-bfgs-b": {
        "maxiter",
        "disp",
        "maxcor",
        "ftol",
        "gtol",
        "eps",
        "maxfun",
        "maxls",
        "finite_diff_rel_step",
    },
}


def _box(bounds, n):
    if bounds is None:
        return [-math.inf] * n, [math.inf] * n
    low, high = [], []
    for left, right in bounds:
        a = -math.inf if left is None else float(left)
        b = math.inf if right is None else float(right)
        if not a <= b or a == math.inf or b == -math.inf:
            raise ValueError("Invalid bounds")
        low.append(a)
        high.append(b)
    if len(low) != n:
        raise ValueError("Expected one pair of bounds per variable")
    return low, high


def minimize(
    fun,
    x0,
    args=(),
    method=None,
    jac=None,
    hess=None,
    hessp=None,
    bounds=None,
    constraints=(),
    tol=None,
    callback=None,
    options=None,
):
    """Minimize a real scalar objective of one vector by a supported local method."""
    if constraints:
        raise NotImplementedError("General constraints are unsupported")
    if method is None:
        method = "bfgs" if bounds is None else "l-bfgs-b"
    method = method.lower()
    if method not in _OPTIONS:
        raise ValueError("Unsupported minimization method")
    if method not in _SECOND and (hess is not None or hessp is not None):
        raise NotImplementedError(
            "Choose a second-order method to supply a Hessian"
        )
    options = dict(options or {})
    unknown = options.keys() - _OPTIONS[method]
    if unknown:
        raise ValueError(f"Unknown solver options: {sorted(unknown)}")
    if options.get("disp"):
        raise NotImplementedError("Verbose output is unsupported")
    if tol is not None:
        if method == "newton-cg":
            options.setdefault("xtol", tol)
        elif method == "powell":
            options.setdefault("xtol", tol)
            options.setdefault("ftol", tol)
        elif method == "nelder-mead":
            options.setdefault("fatol", tol)
            options.setdefault("xatol", tol)
        else:
            options.setdefault("gtol", tol)
            if method == "l-bfgs-b":
                options.setdefault("ftol", tol)
    initial = real_array(x0)
    if initial.ndim > 1 or not initial.size:
        raise ValueError("Expected a nonempty vector")
    x = list(map(float, initial._flat()))
    if bounds is not None and method not in (
        "nelder-mead",
        "l-bfgs-b",
        "powell",
    ):
        raise ValueError("This solver does not support bounds")
    low, high = _box(bounds, len(x))
    if any(v < a or v > b for v, a, b in zip(x, low, high)):
        if method in ("nelder-mead", "powell"):
            warnings.warn(
                "Initial guess is not within the specified bounds",
                OptimizeWarning,
                stacklevel=2,
            )
        x = [min(b, max(a, v)) for v, a, b in zip(x, low, high)]
    if not isinstance(args, tuple):
        args = (args,)
    problem = Objective(
        fun,
        args,
        jac,
        low,
        high,
        options.get("eps", 1e-8 if method == "l-bfgs-b" else None),
        options.get("finite_diff_rel_step"),
    )
    history = [point(x)] if options.get("return_all") else None
    intermediate = callback is not None and set(
        inspect.signature(callback).parameters
    ) == {"intermediate_result"}

    def observe(values, cost):
        if history is not None:
            history.append(point(values))
        if callback is not None:
            try:
                if intermediate:
                    callback(
                        intermediate_result=OptimizeResult(
                            x=point(values), fun=cost
                        )
                    )
                else:
                    callback(point(values))
            except StopIteration:
                return True
        return False

    if method in _SECOND:
        result = second_order(
            problem, x, method, hess, hessp, observe, options
        )
    elif method == "powell":
        result = powell(problem, x, observe, options)
    elif method == "nelder-mead":
        result = nelder_mead(problem, x, observe, options)
    elif method == "l-bfgs-b":
        result = limited(problem, x, observe, options)
    else:
        result = smooth(problem, x, method, observe, options)
    if history is not None:
        result.allvecs = history
    return result
