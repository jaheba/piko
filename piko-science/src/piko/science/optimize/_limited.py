"""Bound-constrained limited-memory quasi-Newton minimization."""

import math
import operator
import sys
from collections import deque

from piko.science._axis import floats
from piko.science._optimize_result import OptimizeResult
from piko.science.linalg._matrix import LinAlgError
from piko.science.optimize._compact import direction
from piko.science.optimize._inverse import LbfgsInvHessProduct
from piko.science.optimize._objective import point
from piko.science.optimize._search import wolfe


def _maximum(x, step, low, high):
    result = math.inf
    for v, d, a, b in zip(x, step, low, high):
        if d:
            result = min(result, ((b if d > 0 else a) - v) / d)
    return result


def _next(problem, history, x, value, gradient, first, maxls):
    low, high = problem.low, problem.high
    while True:
        try:
            step = direction(history, x, gradient, low, high)
        except LinAlgError:
            if not history:
                raise
            history.clear()
            continue
        maximum = _maximum(x, step, low, high)
        if first and maximum > 1:
            length = math.hypot(*step)
            if length > 1:
                step = [v / length for v in step]
                maximum *= length
        result = wolfe(
            problem,
            x,
            step,
            value,
            gradient,
            None,
            1e-4,
            0.9,
            maximum,
            iterations=maxls,
            accept_bound=True,
        )
        if result is not None or not history:
            return result
        # Roundoff can destroy the descent property of an old model.
        # Retry with a projected gradient before reporting search failure.
        history.clear()


def limited(problem, x, observe, options):
    n = len(x)
    low, high = problem.low, problem.high
    memory = operator.index(options.get("maxcor", 10))
    iterations = operator.index(options.get("maxiter", 15000))
    evaluations = operator.index(options.get("maxfun", 15000))
    maxls = operator.index(options.get("maxls", 20))
    if maxls < 1 or memory < 1:
        raise ValueError("maxcor and maxls must be positive")
    gtol = options.get("gtol", 1e-5)
    ftol = options.get("ftol", 1e7 * sys.float_info.epsilon)
    value = problem.value(x)
    if low == high:
        return OptimizeResult(
            x=point(x),
            fun=value,
            nfev=1,
            njev=0,
            nhev=0,
            success=True,
            message="All independent variables were fixed by bounds.",
        )
    gradient = problem.gradient(x, value)
    history = deque(maxlen=memory)
    nit = 0
    while True:
        if not math.isfinite(value) or not all(map(math.isfinite, gradient)):
            status, message = (
                2,
                "Non-finite objective or derivative encountered.",
            )
            break
        projected = max(
            abs(min(b - v, max(a - v, -g)))
            for v, g, a, b in zip(x, gradient, low, high)
        )
        if projected <= gtol:
            status, message = (
                0,
                "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
            )
            break
        result = _next(problem, history, x, value, gradient, not nit, maxls)
        if result is None:
            status, message = 2, "Line search failed."
            break
        _, trial, cost, derivative = result
        s = [v - u for v, u in zip(trial, x)]
        y = [v - u for v, u in zip(derivative, gradient)]
        improvement = value - cost
        threshold = ftol * max(1.0, abs(value), abs(cost))
        directional = -math.sumprod(s, gradient)
        x, value, gradient = trial, cost, derivative
        nit += 1
        if observe(x, value):
            status, message = 99, "`callback` raised `StopIteration`."
            break
        if nit >= iterations:
            status, message = (
                1,
                "Maximum number of iterations has been exceeded.",
            )
            break
        if problem.nfev > evaluations:
            status, message = (
                1,
                "Maximum number of function evaluations has been exceeded.",
            )
            break
        if improvement <= threshold:
            status, message = (
                0,
                "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
            )
            break
        sy = math.sumprod(s, y)
        if sy > sys.float_info.epsilon * max(0.0, directional):
            history.append((s, y, sy))

    shape = (len(history), n)
    sk = floats([v for s, _, _ in history for v in s], shape)
    yk = floats([v for _, y, _ in history for v in y], shape)
    return OptimizeResult(
        x=point(x),
        fun=value,
        jac=point(gradient),
        nit=nit,
        nfev=problem.nfev,
        njev=problem.njev,
        status=status,
        success=status == 0,
        message=message,
        hess_inv=LbfgsInvHessProduct(sk, yk),
    )
