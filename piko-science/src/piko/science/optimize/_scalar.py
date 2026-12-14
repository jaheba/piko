"""Bracketing and one-dimensional derivative-free minimization."""

import math
import operator
import warnings

from piko.science._optimize_result import OptimizeResult

_GOLDEN = (3 - math.sqrt(5)) / 2
_EXPAND = (1 + math.sqrt(5)) / 2


class _BracketError(RuntimeError):
    """No finite descending and ascending triple could be found."""


def bracket(func, xa=0.0, xb=1.0, args=(), grow_limit=110.0, maxiter=1000):
    """Expand two initial points to bracket a local minimum downhill."""
    if grow_limit <= 1:
        raise ValueError("grow_limit must exceed one")
    a, b = float(xa), float(xb)
    fa, fb = float(func(a, *args)), float(func(b, *args))
    if fa < fb:
        a, b, fa, fb = b, a, fb, fa
    c = b + _EXPAND * (b - a)
    fc = float(func(c, *args))
    calls = 3
    for _ in range(operator.index(maxiter) + 1):
        if not math.isfinite(c) or math.isnan(fc):
            break
        if fc >= fb:
            if (fa > fb or fc > fb) and (a < b < c or c < b < a):
                return a, b, c, fa, fb, fc, calls
            break
        # A downhill parabolic estimate may jump directly to a distant
        # minimum. Bound the growth and fall back to a golden expansion.
        r = (b - a) * (fb - fc)
        q = (b - c) * (fb - fa)
        trial = c + _EXPAND * (c - b)
        if q != r:
            estimate = b - ((b - c) * q - (b - a) * r) / (2 * (q - r))
            if (estimate - trial) * (c - b) > 0:
                limit = b + grow_limit * (c - b)
                trial = min(estimate, limit) if c > b else max(estimate, limit)
        if not math.isfinite(trial):
            break
        a, b, c = b, c, trial
        fa, fb, fc = fb, fc, float(func(c, *args))
        calls += 1
    error = _BracketError("Could not find a finite minimum bracket")
    error.calls = calls
    error.x, error.fun = min(
        ((a, fa), (b, fb), (c, fc)), key=lambda pair: pair[1]
    )
    if any(map(math.isnan, (fa, fb, fc))):
        error.x = error.fun = math.nan
    raise error


def _initial(fun, args, brack):
    if brack is None or len(brack) == 2:
        a, b, c, _, fb, _, calls = bracket(
            fun, *(brack if brack is not None else ()), args=args
        )
    elif len(brack) == 3:
        a, b, c = map(float, brack)
        if not (a < b < c or c < b < a):
            raise ValueError(
                "The middle bracket point must lie between the endpoints"
            )
        fa, fb, fc = (float(fun(x, *args)) for x in (a, b, c))
        if not fa > fb < fc:
            raise ValueError("The middle bracket value must be the lowest")
        calls = 3
    else:
        raise ValueError("Expected a pair or triple of bracket points")
    return min(a, c), b, max(a, c), fb, calls


def _toward(x, target):
    """Move a golden fraction of the interval without overflowing its width."""
    width = target - x
    if math.isfinite(width):
        return x + _GOLDEN * width
    return (1.0 - _GOLDEN) * x + _GOLDEN * target


def _golden_search(fun, args, initial, xtol, maxiter):
    lo, x, hi, fx, calls = initial
    if hi - x > x - lo:
        a, fa = x, fx
        b = _toward(x, hi)
        fb = float(fun(b, *args))
    else:
        b, fb = x, fx
        a = _toward(x, lo)
        fa = float(fun(a, *args))
    calls += 1
    iterations = 0
    while (
        hi / 2 - lo / 2 > xtol * (abs(a) / 2 + abs(b) / 2)
        and iterations < maxiter
    ):
        if fb < fa:
            lo, a, fa = a, b, fb
            b = _toward(a, hi)
            fb = float(fun(b, *args))
        else:
            hi, b, fb = b, a, fa
            a = _toward(b, lo)
            fa = float(fun(a, *args))
        iterations += 1
        calls += 1
    x, fx = (a, fa) if fa < fb else (b, fb)
    success = iterations < maxiter and math.isfinite(fx)
    return OptimizeResult(
        x=x,
        fun=fx,
        nit=iterations,
        nfev=calls,
        success=success,
        message="Solution found."
        if success
        else "Golden search did not converge.",
    )


def _brent_search(fun, args, initial, atol, rtol, maxiter, bounded):
    lo, x, hi, fx, calls = initial
    w = v = x
    fw = fv = fx
    iterations = 1 if bounded else 0
    previous = step = 0.0
    status = 0
    while True:
        center = lo / 2 + hi / 2
        epsilon = rtol * abs(x) + atol
        if abs(x - center) <= 2 * epsilon - (hi / 2 - lo / 2):
            break
        # Interpolate through the three best points only if the resulting
        # displacement is safely inside the bracket and makes progress.
        proposal = math.inf
        if abs(previous) > epsilon:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            if q != r:
                proposal = ((x - v) * q - (x - w) * r) / (2 * (r - q))
        if abs(proposal) < abs(previous) / 2 and lo < x + proposal < hi:
            previous, step = step, proposal
            if min(x + step - lo, hi - x - step) < 2 * epsilon:
                step = math.copysign(epsilon, center - x)
        else:
            target = lo if x >= center else hi
            previous = target - x
            step = (
                _GOLDEN * previous
                if math.isfinite(previous)
                else _toward(x, target) - x
            )
        trial = x + math.copysign(max(abs(step), epsilon), step)
        if trial == x:
            # Even a zero absolute tolerance cannot request an interval
            # narrower than the spacing between representable inputs.
            trial = math.nextafter(x, lo if step < 0 else hi)
            if not lo < trial < hi:
                break
        ft = float(fun(trial, *args))
        calls += 1
        if ft <= fx:
            if trial < x:
                hi = x
            else:
                lo = x
            v, fv, w, fw, x, fx = w, fw, x, fx, trial, ft
        else:
            if trial < x:
                lo = trial
            else:
                hi = trial
            if ft <= fw or w == x:
                v, fv, w, fw = w, fw, trial, ft
            elif ft <= fv or v == x or v == w:
                v, fv = trial, ft
        iterations += 1
        if iterations >= maxiter:
            status = 1
            break
    if math.isnan(fx):
        status = 2
    messages = (
        "Solution found.",
        "Maximum number of function calls reached.",
        "NaN result encountered.",
    )
    return OptimizeResult(
        x=x,
        fun=fx,
        nit=iterations,
        nfev=calls,
        status=status,
        success=status == 0,
        message=messages[status],
    )


def minimize_scalar(
    fun,
    bracket=None,
    bounds=None,
    args=(),
    method=None,
    tol=None,
    options=None,
):
    """Minimize a real function with Brent, golden or finite bounded search."""
    if not isinstance(args, tuple):
        args = (args,)
    method = (
        ("bounded" if bounds is not None else "brent")
        if method is None
        else method.lower()
    )
    if method not in ("bounded", "golden", "brent"):
        raise ValueError("Unsupported scalar minimizer")
    bounded = method == "bounded"
    if bounded != (bounds is not None):
        raise ValueError("Only the bounded method accepts and requires bounds")
    options = dict(options or {})
    key = "xatol" if bounded else "xtol"
    default = {"golden": 2**-26, "brent": 1.48e-8, "bounded": 1e-5}[method]
    tolerance = options.pop(key, default if tol is None else tol)
    maxiter = operator.index(
        options.pop("maxiter", 5000 if method == "golden" else 500)
    )
    if options.pop("disp", 0) or options:
        raise NotImplementedError(f"Supported options are {key} and maxiter")
    if not tolerance >= 0 or maxiter < 1:
        raise ValueError("Invalid tolerance or maxiter")
    if bounded:
        if bracket is not None:
            raise ValueError(
                "A bracket is unnecessary for bounded minimization"
            )
        lo, hi = map(float, bounds)
        if not math.isfinite(lo) or not math.isfinite(hi) or hi < lo:
            raise ValueError("Expected finite bounds in ascending order")
        x = _toward(lo, hi)
        initial = lo, x, hi, float(fun(x, *args)), 1
        return _brent_search(
            fun,
            args,
            initial,
            tolerance / 3,
            math.sqrt(2.2e-16),
            maxiter,
            True,
        )
    try:
        initial = _initial(fun, args, bracket)
    except _BracketError as error:
        return OptimizeResult(
            success=False,
            fun=error.fun,
            x=error.x,
            nit=0,
            nfev=error.calls,
            message=str(error),
        )
    if method == "golden":
        return _golden_search(fun, args, initial, tolerance, maxiter)
    return _brent_search(fun, args, initial, 1e-11, tolerance, maxiter, False)


def brent(func, args=(), brack=None, tol=1.48e-8, full_output=0, maxiter=500):
    """Minimize a scalar function using bracketed parabolic interpolation."""
    result = minimize_scalar(
        func,
        brack,
        args=args,
        method="brent",
        tol=tol,
        options={"maxiter": maxiter},
    )
    if full_output:
        return result.x, result.fun, result.nit, result.nfev
    return result.x


def golden(func, args=(), brack=None, tol=2**-26, full_output=0, maxiter=5000):
    """Minimize a scalar function by golden-section search."""
    result = minimize_scalar(
        func,
        brack,
        args=args,
        method="golden",
        tol=tol,
        options={"maxiter": maxiter},
    )
    if full_output:
        return result.x, result.fun, result.nfev
    return result.x


def fminbound(
    func, x1, x2, args=(), xtol=1e-5, maxfun=500, full_output=0, disp=1
):
    """Find a minimum between two finite endpoints with an absolute tolerance."""
    if disp not in (0, 1):
        raise NotImplementedError("Iteration printing is unsupported")
    result = minimize_scalar(
        func, bounds=(x1, x2), args=args, tol=xtol, options={"maxiter": maxfun}
    )
    if disp and not result.success:
        warnings.warn(result.message, RuntimeWarning, stacklevel=2)
    if full_output:
        return result.x, result.fun, result.status, result.nfev
    return result.x
