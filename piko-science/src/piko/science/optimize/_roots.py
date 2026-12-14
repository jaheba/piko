"""Scalar root finding for real functions."""

import math
import operator
import sys
import warnings

from piko.science._optimize_result import RootResults

_RTOL = 4 * sys.float_info.epsilon


def _finish(result, full_output, disp):
    if not result.converged and disp:
        raise RuntimeError(
            f"Failed to converge after {result.iterations} iterations, value is {result.root}."
        )
    if full_output:
        return result.root, result
    return result.root


class _NaNError(ValueError):
    def __init__(self, x, calls):
        super().__init__(
            f"The function value at x={x} is NaN, solver cannot continue."
        )
        self.x = x
        self.calls = calls


def _bracket(f, a, b, args, xtol, rtol, maxiter, method):
    maxiter = operator.index(maxiter)
    if maxiter < 0 or not xtol > 0 or not rtol >= _RTOL:
        raise ValueError(f"Require maxiter >= 0, xtol > 0 and rtol >= {_RTOL}")
    if not isinstance(args, tuple):
        args = (args,)
    calls = 0

    def evaluate(x):
        nonlocal calls
        calls += 1
        value = float(f(x, *args))
        if math.isnan(value):
            raise _NaNError(x, calls)
        return value

    a, b = float(a), float(b)
    fa, fb = evaluate(a), evaluate(b)
    if not fa or not fb:
        return RootResults(a if not fa else b, 0, calls, 0, method)
    if (fa > 0) == (fb > 0):
        raise ValueError("f(a) and f(b) must have different signs")

    if method == "ridder":
        root = a
        for i in range(1, maxiter + 1):
            mid = a / 2 + b / 2
            fm = evaluate(mid)
            if not fm:
                return RootResults(mid, i, calls, 0, method)
            # Scale before multiplying to avoid overflow in fm² - fa*fb.
            scale = max(abs(fa), abs(fb), abs(fm))
            ratio = fm / scale
            norm = math.sqrt(ratio * ratio - (fa / scale) * (fb / scale))
            half = b / 2 - a / 2
            tol = xtol + rtol * abs(mid)
            if abs(half) <= tol / 2:
                return RootResults(mid, i, calls, 0, method)
            shift = (
                half * math.copysign(1.0, fa) * ratio / norm if norm else 0.0
            )
            root = mid + math.copysign(
                min(abs(shift), abs(half) - tol / 2), shift
            )
            value = evaluate(root)
            if not value:
                return RootResults(root, i, calls, 0, method)
            if (value > 0) != (fm > 0):
                a, fa, b, fb = mid, fm, root, value
            elif (value > 0) != (fa > 0):
                b, fb = root, value
            else:
                a, fa = root, value
            if abs(b - a) <= xtol + rtol * abs(root):
                return RootResults(root, i, calls, 0, method)
        return RootResults(root, maxiter, calls, -2, method)

    if method == "bisect":
        for i in range(1, maxiter + 1):
            midpoint = a / 2 + b / 2
            value = evaluate(midpoint)
            if value == 0 or abs(midpoint - a) < xtol + rtol * abs(midpoint):
                return RootResults(midpoint, i, calls, 0, method)
            if (value > 0) == (fa > 0):
                a = midpoint
            else:
                b = midpoint
        return RootResults(a, maxiter, calls, -2, method)

    # Brent-Dekker. b is the best estimate, c the opposite endpoint,
    # and a the preceding estimate used for inverse interpolation.
    c, fc = a, fa
    previous = step = b - a
    for i in range(1, maxiter + 1):
        if (fb > 0) == (fc > 0):
            c, fc = a, fa
            previous = step = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol = (xtol + rtol * abs(b)) / 2
        half = c / 2 - b / 2
        if not fb or abs(half) <= tol:
            return RootResults(b, i, calls, 0, method)
        proposal = math.inf
        if abs(previous) > tol and abs(fa) > abs(fb):
            ratio = fb / fa
            if a == c:
                proposal = (b - c) * ratio / (1 - ratio)
            else:
                q, r = fa / fc, fb / fc
                denominator = (q - 1) * (r - 1) * (1 - ratio)
                if denominator:
                    proposal = (
                        ratio
                        * (2 * half * q * (q - r) - (b - a) * (r - 1))
                        / denominator
                    )
        if abs(proposal) < min(
            abs(previous) / 2, 1.5 * abs(half) - tol / 2
        ) and (proposal > 0) == (half > 0):
            previous, step = step, proposal
        else:
            previous = step = half
        a, fa = b, fb
        b += step if abs(step) > tol else math.copysign(tol, half)
        fb = evaluate(b)
    return RootResults(b, maxiter, calls, -2, method)


def bisect(
    f,
    a,
    b,
    args=(),
    xtol=2e-12,
    rtol=_RTOL,
    maxiter=100,
    full_output=False,
    disp=True,
):
    """Bisect a sign-changing interval until the root is located."""
    return _finish(
        _bracket(f, a, b, args, xtol, rtol, maxiter, "bisect"),
        full_output,
        disp,
    )


def brentq(
    f,
    a,
    b,
    args=(),
    xtol=2e-12,
    rtol=_RTOL,
    maxiter=100,
    full_output=False,
    disp=True,
):
    """Find a bracketed root with safeguarded inverse interpolation."""
    return _finish(
        _bracket(f, a, b, args, xtol, rtol, maxiter, "brentq"),
        full_output,
        disp,
    )


def ridder(
    f,
    a,
    b,
    args=(),
    xtol=2e-12,
    rtol=_RTOL,
    maxiter=100,
    full_output=False,
    disp=True,
):
    """Refine a sign-changing bracket with Ridder's exponential correction."""
    return _finish(
        _bracket(f, a, b, args, xtol, rtol, maxiter, "ridder"),
        full_output,
        disp,
    )


def newton(
    func,
    x0,
    fprime=None,
    args=(),
    tol=1.48e-8,
    maxiter=50,
    fprime2=None,
    x1=None,
    rtol=0.0,
    full_output=False,
    disp=True,
):
    """Find a real scalar root by Newton, Halley or secant iteration."""
    maxiter = operator.index(maxiter)
    if maxiter < 1 or tol <= 0:
        raise ValueError("maxiter and tol must be positive")
    x = float(x0)
    calls = 0
    method = "newton" if fprime is not None else "secant"
    if fprime is None:
        previous = x
        if x1 is None:
            x = x * 1.0001 + (0.0001 if x >= 0 else -0.0001)
        elif x1 == x:
            raise ValueError("x1 and x0 must be different")
        else:
            x = float(x1)
        old_value = func(previous, *args)
        value = func(x, *args)
        calls += 2
        if abs(value) < abs(old_value):
            previous, x = x, previous
            old_value, value = value, old_value

    for i in range(1, maxiter + 1):
        if fprime is not None:
            value = func(x, *args)
            calls += 1
            if not value:
                return _finish(
                    RootResults(x, i - 1, calls, 0, method), full_output, disp
                )
            derivative = fprime(x, *args)
            calls += 1
            if not derivative:
                if not disp:
                    warnings.warn(
                        "Derivative was zero.", RuntimeWarning, stacklevel=2
                    )
                return _finish(
                    RootResults(x, i, calls, -2, method), full_output, disp
                )
            step = value / derivative
            if fprime2 is not None:
                method = "halley"
                correction = step * fprime2(x, *args) / (2 * derivative)
                calls += 1
                if abs(correction) < 1:
                    step /= 1 - correction
            candidate = x - step
        else:
            if value == old_value:
                if not disp:
                    warnings.warn(
                        "Secant slope was zero.", RuntimeWarning, stacklevel=2
                    )
                result = RootResults((x + previous) / 2, i, calls, -2, method)
                return _finish(result, full_output, disp)
            if abs(value) > abs(old_value):
                ratio = old_value / value
                candidate = (previous - ratio * x) / (1 - ratio)
            else:
                ratio = value / old_value
                candidate = (x - ratio * previous) / (1 - ratio)
        if abs(candidate - x) <= tol + rtol * abs(x):
            return _finish(
                RootResults(candidate, i, calls, 0, method), full_output, disp
            )
        previous, x = x, candidate
        if fprime is None:
            old_value, value = value, func(x, *args)
            calls += 1
    return _finish(
        RootResults(x, maxiter, calls, -2, method), full_output, disp
    )


def root_scalar(
    f,
    args=(),
    method=None,
    bracket=None,
    fprime=None,
    fprime2=None,
    x0=None,
    x1=None,
    xtol=None,
    rtol=None,
    maxiter=None,
    options=None,
):
    """Dispatch a bracketed or derivative-based scalar root search."""
    if options:
        raise NotImplementedError("Solver-specific options are not supported")
    if not isinstance(args, tuple):
        args = (args,)
    if method is None:
        if bracket is not None:
            method = "brentq"
        elif fprime or fprime2 is True:
            method = "halley" if fprime2 else "newton"
        else:
            method = "secant" if x1 is not None else "newton"
    method = method.lower()
    combined = fprime is True or fprime2 is True
    evaluations = 0
    if combined:
        # A combined callback returns (f, f') or (f, f', f''). Keep only
        # the current point so a long solve cannot retain old samples.
        last = None
        values = None
        original = f

        def component(index):
            def evaluate(x, *args):
                nonlocal last, values, evaluations
                if x != last:
                    values = original(x, *args)
                    evaluations += 1
                    last = x
                return values[index]

            return evaluate

        f = component(0)
        fprime = component(1)
        if fprime2 is True:
            fprime2 = component(2)

    if method in ("bisect", "brentq", "ridder"):
        if bracket is None:
            raise ValueError("A bracket is required")
        a, b = bracket
        try:
            return _bracket(
                f,
                a,
                b,
                args,
                2e-12 if xtol is None else xtol,
                _RTOL if rtol is None else rtol,
                100 if maxiter is None else maxiter,
                method,
            )
        except _NaNError as e:
            return RootResults(e.x, math.nan, e.calls, str(e), method)
    if method not in ("newton", "halley", "secant"):
        raise ValueError(f"Unsupported solver {method!r}")
    if x0 is None:
        raise ValueError("x0 is required")
    if method == "newton" and not fprime:
        # Reuse the objective evaluation in the finite-difference estimate.
        original = f

        def value_at(x, *args):
            nonlocal current
            current = original(x, *args)
            return current

        current = None

        def derivative_at(x, *args):
            step = math.copysign(
                math.sqrt(sys.float_info.epsilon) * max(1.0, abs(x)), x
            )
            other = x + step
            return (original(other, *args) - current) / (other - x)

        f, fprime = value_at, derivative_at
    if method != "secant" and not callable(fprime):
        raise ValueError("A first derivative callable is required")
    if method == "halley" and not callable(fprime2):
        raise ValueError("A second derivative callable is required")
    result = newton(
        f,
        x0,
        fprime if method != "secant" else None,
        args,
        1.48e-8 if xtol is None else xtol,
        50 if maxiter is None else maxiter,
        fprime2 if method == "halley" else None,
        x1,
        0.0 if rtol is None else rtol,
        True,
        False,
    )[1]
    if combined:
        result.function_calls = evaluations
    return result
