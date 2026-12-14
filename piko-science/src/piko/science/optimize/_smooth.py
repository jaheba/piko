"""Smooth unconstrained minimization by BFGS or nonlinear conjugate gradients."""

import math
import operator

from piko.science._axis import floats, real_array
from piko.science._optimize_result import OptimizeResult
from piko.science.linalg._cholesky import factor
from piko.science.linalg._matrix import rows
from piko.science.optimize._objective import point
from piko.science.optimize._search import wolfe

_MESSAGES = {
    0: "Optimization terminated successfully.",
    1: "Maximum number of iterations has been exceeded.",
    2: "Desired error not necessarily achieved due to precision loss.",
    3: "Non-finite objective or derivative encountered.",
    99: "`callback` raised `StopIteration`.",
}


def _inverse(initial, n):
    if initial is None:
        matrix = [[0.0] * n for _ in range(n)]
        for i, row in enumerate(matrix):
            row[i] = 1.0
        return matrix
    a = real_array(initial)
    if a.shape != (n, n) or not all(map(math.isfinite, a._flat())):
        raise ValueError("Expected a finite square initial inverse Hessian")
    matrix = rows(a)
    for i, row in enumerate(matrix):
        if any(row[j] != matrix[j][i] for j in range(i)):
            raise ValueError("Expected a symmetric initial inverse Hessian")
    factor([row.copy() for row in matrix], True, False)
    return matrix


def _update(matrix, step, change):
    curvature = math.sumprod(step, change)
    if curvature <= 0:
        return
    product = [math.sumprod(row, change) for row in matrix]
    weight = curvature + math.sumprod(change, product)
    scaled = [v / curvature for v in step]
    # Expand the inverse BFGS update as a symmetric rank-two correction.
    # This avoids two dense matrix products on every iteration.
    for i, row in enumerate(matrix):
        a = scaled[i]
        b = a * weight - product[i]
        for j in range(i + 1):
            row[j] += b * scaled[j] - a * product[j]
            matrix[j][i] = row[j]


def _conjugate(direction, gradient, change, previous):
    # Polak-Ribiere with restart if the new direction loses descent.
    denom = math.sumprod(previous, previous)
    beta = max(0.0, math.sumprod(gradient, change) / denom) if denom else 0.0
    candidate = [beta * d - g for d, g in zip(direction, gradient)]
    if math.sumprod(candidate, gradient) <= -0.01 * math.sumprod(
        gradient, gradient
    ):
        return candidate
    return [-g for g in gradient]


def _norm(values, order):
    if order == math.inf:
        return max(map(abs, values))
    if order == 2:
        return math.hypot(*values)
    if order == 1:
        return sum(map(abs, values))
    if order == -math.inf:
        return min(map(abs, values))
    raise ValueError("Expected norm of 1, 2, inf or -inf")


def smooth(problem, x, method, observe, options):
    n = len(x)
    cg = method == "cg"
    inverse = None if cg else _inverse(options.get("hess_inv0"), n)
    c1, c2 = options.get("c1", 1e-4), options.get("c2", 0.4 if cg else 0.9)
    if not 0 < c1 < c2 < 1:
        raise ValueError("Expected 0 < c1 < c2 < 1")
    gtol = options.get("gtol", 1e-5)
    xrtol = options.get("xrtol", 0.0)
    order = options.get("norm", math.inf)
    limit = options.get("maxiter")
    limit = n * 200 if limit is None else operator.index(limit)
    value = problem.value(x)
    gradient = problem.gradient(x, value)
    previous = value + math.hypot(*gradient) / 2
    direction = [-v for v in gradient]
    nit = 0
    while True:
        if not math.isfinite(value) or not all(map(math.isfinite, gradient)):
            status = 3
            break
        if nit >= limit:
            status = 1
            break
        if _norm(gradient, order) <= gtol:
            status = 0
            break
        if not cg:
            direction = [-math.sumprod(row, gradient) for row in inverse]
        result = wolfe(
            problem, x, direction, value, gradient, previous, c1, c2
        )
        if result is None and cg:
            # Accumulated gradient error can spoil conjugacy near a minimum.
            # Retry a steepest descent step without the old step estimate.
            direction = [-v for v in gradient]
            result = wolfe(
                problem, x, direction, value, gradient, None, c1, c2
            )
        if result is None:
            status = 2
            break
        _, trial, cost, derivative = result
        step = [v - u for v, u in zip(trial, x)]
        change = [v - u for v, u in zip(derivative, gradient)]
        if cg:
            direction = _conjugate(direction, derivative, change, gradient)
        else:
            _update(inverse, step, change)
        previous, value = value, cost
        x, gradient = trial, derivative
        nit += 1
        if observe(x, value):
            status = 99
            break
        if xrtol and math.hypot(*step) <= xrtol * (xrtol + math.hypot(*x)):
            status = 0
            break

    result = OptimizeResult(
        x=point(x),
        fun=value,
        jac=point(gradient),
        nit=nit,
        nfev=problem.nfev,
        njev=problem.njev,
        status=status,
        success=status == 0,
        message=_MESSAGES[status],
    )
    if not cg:
        result.hess_inv = floats([v for row in inverse for v in row], (n, n))
    return result
