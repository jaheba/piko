"""Derivative-free minimization along an evolving set of directions."""

import math
import warnings

from piko.science._axis import floats, real_array
from piko.science._optimize_result import OptimizeResult
from piko.science.linalg import svdvals
from piko.science.linalg._matrix import rows
from piko.science.optimize._curve import OptimizeWarning
from piko.science.optimize._objective import point
from piko.science.optimize._scalar import minimize_scalar
from piko.science.optimize._simplex import _MESSAGES, _limit


class _BudgetReached(Exception):
    pass


def _directions(initial, n):
    if initial is None:
        directions = [[0.0] * n for _ in range(n)]
        for i, row in enumerate(directions):
            row[i] = 1.0
        return directions
    a = real_array(initial)
    if a.shape != (n, n) or not all(map(math.isfinite, a._flat())):
        raise ValueError("Expected finite square direction matrix")
    scales = svdvals(a)
    if scales[-1] <= math.ulp(1.0) * n * scales[0]:
        warnings.warn(
            "Directions are rank deficient. Some parameters may remain fixed.",
            OptimizeWarning,
            stacklevel=4,
        )
    return rows(a)


def _interval(x, direction, low, high):
    lo, hi = -math.inf, math.inf
    for v, d, a, b in zip(x, direction, low, high):
        if not d:
            continue
        if d < 0:
            a, b = b, a
        lo = max(lo, (a - v) / d)
        hi = min(hi, (b - v) / d)
    return lo, hi


def _advance(x, direction, step, problem):
    return [
        min(b, max(a, v + step * d))
        for v, d, a, b in zip(x, direction, problem.low, problem.high)
    ]


def _line(x, value, direction, problem, evaluate, xtol):
    if not any(direction):
        return x, value
    lo, hi = _interval(x, direction, problem.low, problem.high)
    if lo == hi:
        return x, value
    best = x

    def objective(step):
        nonlocal best, value
        trial = _advance(x, direction, step, problem)
        cost = evaluate(trial)
        if cost < value:
            best, value = trial, cost
        return cost

    if not math.isfinite(lo) and not math.isfinite(hi):
        minimize_scalar(objective, tol=xtol * 100)
    elif math.isfinite(lo) and math.isfinite(hi):
        result = minimize_scalar(objective, bounds=(lo, hi), tol=xtol)
        for endpoint in (lo, hi):
            if endpoint and abs(result.x - endpoint) <= 2 * (
                xtol + 3.0e-8 * abs(endpoint)
            ):
                objective(endpoint)
    else:
        # Map a half-line to a finite interval with an open endpoint.
        result = minimize_scalar(
            lambda t: objective(math.tan(t)),
            bounds=(math.atan(lo), math.atan(hi)),
            tol=xtol,
        )
        endpoint = hi if math.isfinite(hi) else lo
        if endpoint and abs(result.x - math.atan(endpoint)) <= 2 * (
            xtol + 5.0e-8
        ):
            objective(endpoint)
    return best, value


def powell(problem, x, observe, options):
    n = len(x)
    directions = _directions(options.get("direc"), n)
    xtol = options.get("xtol", 1.0e-4)
    ftol = options.get("ftol", 1.0e-4)
    if not xtol >= 0 or not ftol >= 0:
        raise ValueError("Expected nonnegative tolerances")
    iterations = _limit(options.get("maxiter"))
    evaluations = _limit(options.get("maxfev"))
    if iterations == evaluations == math.inf:
        iterations = evaluations = 1000 * n

    def evaluate(trial):
        if problem.nfev >= evaluations:
            raise _BudgetReached
        return problem.value(trial)

    bounded = any(map(math.isfinite, problem.low + problem.high))
    changed = False
    nit = 0
    value = math.inf
    status = 0
    try:
        value = evaluate(x)
        origin = x
        while nit < iterations and math.isfinite(value):
            initial = value
            largest = 0.0
            replace = 0
            for i, direction in enumerate(directions):
                before = value
                x, value = _line(x, value, direction, problem, evaluate, xtol)
                if before - value > largest:
                    replace, largest = i, before - value
            nit += 1
            if observe(x, value):
                status = 99
                break
            if nit >= iterations or problem.nfev >= evaluations:
                break
            decrease = initial - value
            if 2 * decrease <= ftol * (abs(initial) + abs(value)) + 1.0e-20:
                # A rotated set can leave no feasible descent direction
                # at a box face even when projected descent is possible.
                # Verify convergence once along the original coordinates.
                if bounded and changed:
                    directions = _directions(None, n)
                    changed = False
                    origin = x
                    continue
                break
            # Extrapolate the full sweep. Powell's quadratic test chooses
            # whether its displacement should replace the most productive
            # direction, maintaining a set of only n search directions.
            displacement = [v - u for v, u in zip(x, origin)]
            origin = x
            _, hi = _interval(x, displacement, problem.low, problem.high)
            if hi <= 0:
                continue
            probe = evaluate(_advance(x, displacement, min(1.0, hi), problem))
            if probe >= initial:
                continue
            scale = max(abs(initial), abs(value), abs(probe))
            curvature = (initial - value) / scale + (probe - value) / scale
            residual = (decrease - largest) / scale
            if (
                2 * curvature * residual * residual
                < (largest / scale) * ((initial - probe) / scale) ** 2
            ):
                x, value = _line(
                    x, value, displacement, problem, evaluate, xtol
                )
                step = [v - u for v, u in zip(x, origin)]
                if any(step):
                    directions[replace] = directions[-1]
                    directions[-1] = step
                    changed = True
    except _BudgetReached:
        status = 1

    if not status:
        if problem.nfev >= evaluations:
            status = 1
        elif nit >= iterations:
            status = 2
        elif not math.isfinite(value):
            status = 3
    return OptimizeResult(
        x=point(x),
        fun=value,
        direc=floats([v for row in directions for v in row], (n, n)),
        nit=nit,
        nfev=problem.nfev,
        status=status,
        success=status == 0,
        message="Nonfinite objective value"
        if status == 3
        else _MESSAGES[status],
    )
