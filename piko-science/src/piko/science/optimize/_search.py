"""Strong Wolfe search along a descent direction."""

import math
import operator
import warnings

from piko.science.optimize._differences import vector
from piko.science.optimize._objective import Objective, point


def _interpolate(left, right, value, slope, other):
    # Minimize the quadratic matching both values and the derivative at
    # the better endpoint. Bisect if it cannot reliably shrink the interval.
    width = right - left
    linear = slope * width
    curvature = other - value - linear
    if curvature > 0:
        fraction = -0.5 * linear / curvature
        if 0.1 <= fraction <= 0.9:
            return left + fraction * width
    return left + 0.5 * width


def wolfe(
    problem,
    x,
    direction,
    value,
    gradient,
    previous,
    c1,
    c2,
    maximum=math.inf,
    condition=None,
    iterations=20,
    *,
    accept_bound=False,
):
    """Expand a trial interval, then refine a bracket without reevaluating its ends."""
    if not 0 < c1 < c2 < 1:
        raise ValueError("Expected 0 < c1 < c2 < 1")
    initial = math.sumprod(gradient, direction)
    if initial >= 0 or not math.isfinite(initial) or maximum <= 0:
        return None
    step = min(1.0, maximum)
    if previous is not None and previous > value:
        estimate = 2.02 * (value - previous) / initial
        if estimate > 0:
            step = min(step, estimate)

    left, f_left, d_left = 0.0, value, initial
    upper = None
    # L-BFGS-B caps the whole line search, including bracket refinement.
    limit = iterations if accept_bound else iterations + 50
    for attempt in range(limit):
        if upper is None:
            if attempt >= iterations:
                return None
        else:
            right, f_right = upper
            step = _interpolate(left, right, f_left, d_left, f_right)
            if step == left or step == right:
                return None
        trial = [
            min(b, max(a, v + step * d))
            for v, d, a, b in zip(x, direction, problem.low, problem.high)
        ]
        f = problem.value(trial)
        if (
            not math.isfinite(f)
            or f > value + c1 * step * initial
            or (left and f >= f_left)
        ):
            upper = step, f
            continue
        g = problem.gradient(trial, f)
        slope = math.sumprod(g, direction)
        if not math.isfinite(slope):
            upper = step, f
            continue
        acceptable = abs(slope) <= -c2 * initial
        if accept_bound and step == maximum and slope < 0:
            acceptable = True
        if acceptable and (condition is None or condition(step, trial, f, g)):
            return step, trial, f, g
        if upper is not None:
            if slope * (upper[0] - left) >= 0:
                upper = left, f_left
        elif slope >= 0:
            upper = left, f_left
        elif step == maximum:
            return None
        left, f_left, d_left = step, f, slope
        if upper is None:
            step = min(2 * step, maximum)
    return None


def line_search(
    f,
    myfprime,
    xk,
    pk,
    gfk=None,
    old_fval=None,
    old_old_fval=None,
    args=(),
    c1=1e-4,
    c2=0.9,
    amax=None,
    extra_condition=None,
    maxiter=10,
):
    """Find a step satisfying the strong Wolfe conditions."""
    x = vector(xk, "xk")
    p = vector(pk, "pk")
    n = len(x)
    problem = Objective(f, args, myfprime, [-math.inf] * n, [math.inf] * n)
    value = problem.value(x) if old_fval is None else float(old_fval)
    if gfk is None:
        g = problem.gradient(x, value)
        problem.njev = 0
    else:
        g = vector(gfk, "gfk")
    if len(p) != n or len(g) != n:
        raise ValueError("Expected matching vector lengths")

    def accept(step, trial, cost, gradient):
        return extra_condition(step, point(trial), cost, point(gradient))

    result = wolfe(
        problem,
        x,
        p,
        value,
        g,
        old_old_fval,
        c1,
        c2,
        math.inf if amax is None else amax,
        accept if extra_condition is not None else None,
        operator.index(maxiter),
    )
    if result is None:
        warnings.warn(
            "The line search algorithm did not converge",
            RuntimeWarning,
            stacklevel=2,
        )
        return None, problem.nfev, problem.njev, None, value, None
    step, _, cost, gradient = result
    return step, problem.nfev, problem.njev, cost, value, point(gradient)
