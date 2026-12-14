"""Line-search and trust-region methods with second derivatives."""

import math
import operator

from piko.science._optimize_result import OptimizeResult
from piko.science.linalg._matrix import LinAlgError, array
from piko.science.optimize._hessian import Hessian
from piko.science.optimize._objective import point
from piko.science.optimize._quadratic import conjugate, dogleg, exact
from piko.science.optimize._search import wolfe
from piko.science.optimize._smooth import _MESSAGES

_TRUST = {"trust-ncg": conjugate, "dogleg": dogleg, "trust-exact": exact}


def _result(problem, hessian, x, value, g, nit, status, message=None):
    result = OptimizeResult(
        x=point(x),
        fun=value,
        jac=point(g),
        nit=nit,
        nfev=problem.nfev,
        njev=problem.njev,
        nhev=hessian.calls,
        status=status,
        success=status == 0,
        message=message or _MESSAGES[status],
    )
    if hessian.matrix is not None and hessian.x is x:
        result.hess = array(hessian.matrix, (len(x), len(x)), "float64")
    return result


def _newton(problem, hessian, x, observe, options):
    n = len(x)
    limit = operator.index(options.get("maxiter", 200 * n))
    xtol = options.get("xtol", 1.0e-5)
    c1, c2 = options.get("c1", 1.0e-4), options.get("c2", 0.9)
    if not 0 < c1 < c2 < 1 or not xtol >= 0:
        raise ValueError("Invalid line-search or step tolerance")
    value = problem.value(x)
    g = problem.gradient(x, value)
    nit = 0
    status = 1
    while nit < limit:
        if not math.isfinite(value) or not all(map(math.isfinite, g)):
            status = 3
            break
        if not any(g):
            status = 0
            break
        hessian.update(x, g)
        direction, _, gain = conjugate(hessian)
        if not math.isfinite(gain):
            status = 3
            break
        search = wolfe(problem, x, direction, value, g, None, c1, c2)
        if search is None:
            status = 2
            break
        _, trial, value, g = search
        change = sum(abs(a - b) for a, b in zip(trial, x))
        x = trial
        nit += 1
        if observe(x, value):
            status = 99
            break
        if change <= n * xtol:
            status = 0
            break
    return _result(problem, hessian, x, value, g, nit, status)


def _trust(problem, hessian, x, observe, options, solve):
    limit = operator.index(options.get("maxiter", 200 * len(x)))
    radius = options.get("initial_trust_radius", 1.0)
    maximum = options.get("max_trust_radius", 1000.0)
    eta = options.get("eta", 0.15)
    gtol = options.get("gtol", 1.0e-4)
    if not 0 < radius < maximum or not 0 <= eta < 0.25 or not gtol >= 0:
        raise ValueError("Invalid trust-region parameters")
    value = problem.value(x)
    g = problem.gradient(x, value)
    nit = 0
    message = None
    refresh = True
    while True:
        if not math.isfinite(value) or not all(map(math.isfinite, g)):
            status = 3
            break
        if refresh:
            hessian.update(x, g)
            refresh = False
        if math.hypot(*g) <= gtol:
            status = 0
            break
        if nit >= limit:
            status = 1
            break
        try:
            step, boundary, gain = solve(hessian, radius)
        except LinAlgError:
            if solve is not dogleg:
                raise
            status = 3
            message = (
                "A positive-definite Hessian is required for the dogleg step."
            )
            break
        if not gain > 0 or not math.isfinite(gain):
            status = 2
            message = "The quadratic model failed to predict improvement."
            break
        trial = [v + s for v, s in zip(x, step)]
        cost = problem.value(trial)
        ratio = (value - cost) / gain if math.isfinite(cost) else -math.inf
        if ratio < 0.25:
            radius *= 0.25
        elif ratio > 0.75 and boundary:
            radius = min(2 * radius, maximum)
        if ratio > eta:
            x, value = trial, cost
            g = problem.gradient(x, value)
            refresh = True
        nit += 1
        if observe(x, value):
            status = 99
            break
        if not radius or (not refresh and trial == x):
            status = 2
            break
    return _result(problem, hessian, x, value, g, nit, status, message)


def second_order(problem, x, method, hess, hessp, observe, options):
    hessian = Hessian(
        problem,
        hess,
        hessp,
        method,
        options.get("eps", math.sqrt(math.ulp(1.0))),
    )
    if method == "newton-cg":
        return _newton(problem, hessian, x, observe, options)
    return _trust(problem, hessian, x, observe, options, _TRUST[method])
