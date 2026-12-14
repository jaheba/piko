"""Nonlinear least squares for dense real Jacobians."""

import math
import operator
import sys
import warnings

from piko.np._array import _view
from piko.science._axis import floats, real_array
from piko.science._optimize_result import OptimizeResult
from piko.science.optimize._differences import (
    differences,
    limits,
    parameters,
    vector,
)
from piko.science.optimize._lm import Linearization
from piko.science.optimize._objective import point as _array
from piko.science.optimize._trust import TrustRegion

_EPS = sys.float_info.epsilon
_MESSAGES = {
    -2: "Stopped because callback raised StopIteration.",
    0: "The maximum number of function evaluations is exceeded.",
    1: "`gtol` termination condition is satisfied.",
    2: "`ftol` termination condition is satisfied.",
    3: "`xtol` termination condition is satisfied.",
    4: "Both `ftol` and `xtol` termination conditions are satisfied.",
}


def _loss(name, t):
    # Return rho(t²), its first derivative and the curvature multiplier
    # rho'(t²)+2*t²*rho''(t²) for the residual Jacobian.
    z = t * t
    if name == "soft_l1":
        root = math.hypot(1.0, t)
        return 2 * (z / (root + 1)), 1 / root, (1 / root) ** 3
    if name == "huber":
        if abs(t) <= 1:
            return z, 1.0, 1.0
        return 2 * abs(t) - 1, 1 / abs(t), 0.0
    if name == "cauchy":
        first = 1 / (1 + z)
        return math.log1p(z), first, first * (2 * first - 1)
    first = 1 / (1 + z * z)
    return math.atan(z), first, first * (4 * first - 3)


def _cost(values, loss, scale):
    if loss == "linear":
        return 0.5 * math.sumprod(values, values)
    return 0.5 * scale * scale * sum(_loss(loss, v / scale)[0] for v in values)


def _linearize(values, cols, loss, scale):
    if loss == "linear":
        return values, cols
    adjusted = []
    factors = []
    for value in values:
        _, weight, curvature = _loss(loss, value / scale)
        factor = math.sqrt(max(_EPS, curvature))
        factors.append(factor)
        adjusted.append(value * weight / factor)
    return adjusted, [[v * w for v, w in zip(col, factors)] for col in cols]


def _strict(x, low, high):
    result = []
    for value, a, b in zip(x, low, high):
        if value <= a:
            value = math.nextafter(a, b)
        elif value >= b:
            value = math.nextafter(b, a)
        if not a < value < b:
            raise ValueError("Bounds have no representable interior")
        result.append(value)
    return result


def _active(x, low, high, tolerance):
    result = []
    for v, a, b in zip(x, low, high):
        if math.isfinite(a) and v - a <= min(
            b - v, tolerance * max(1.0, abs(a))
        ):
            result.append(-1)
        elif math.isfinite(b) and b - v <= tolerance * max(1.0, abs(b)):
            result.append(1)
        else:
            result.append(0)
    return _view(result, (len(x),), "int64")


def _tolerances(ftol, xtol, gtol, lm):
    result = []
    for v in (ftol, xtol, gtol):
        if v is None or v <= _EPS:
            if lm:
                raise ValueError(
                    "LM requires all tolerances above machine precision"
                )
            if v is not None:
                warnings.warn(
                    "Disabling a tolerance below machine precision",
                    RuntimeWarning,
                    stacklevel=3,
                )
            v = 0.0
        result.append(v)
    if not any(result):
        raise ValueError(
            "At least one tolerance must exceed machine precision"
        )
    return result


def _scale(x_scale, n, lm):
    if x_scale is None:
        x_scale = "jac" if lm else 1.0
    if isinstance(x_scale, str):
        if x_scale != "jac":
            raise ValueError("Expected positive scales or 'jac'")
        return None
    scale = parameters(x_scale, n, "scale")
    if not all(v > 0 and math.isfinite(v) for v in scale):
        raise ValueError("Expected finite positive scales")
    return scale


def _optimality(x, low, high, g, cols, values, lm):
    if lm:
        norm = math.hypot(*values)
        if not norm:
            return 0.0
        return max(
            abs(v) / norm / (math.hypot(*col) or 1.0)
            for v, col in zip(g, cols)
        )
    optimality = 0.0
    for value, a, b, derivative in zip(x, low, high, g):
        distance = b - value if derivative < 0 else value - a
        optimality = max(
            optimality,
            abs(derivative) * (distance if math.isfinite(distance) else 1.0),
        )
    return optimality


class _Problem:
    def __init__(self, fun, jac, args, kwargs, low, high, diff_step):
        self.fun = fun
        self.jac = jac
        self.args = args
        self.kwargs = kwargs
        self.low = low
        self.high = high
        self.steps = (
            parameters(diff_step, len(low), "difference step")
            if diff_step is not None
            else None
        )
        self.size = None

    def residual(self, x):
        values = vector(
            self.fun(_array(x), *self.args, **self.kwargs), "residual"
        )
        if self.size is None:
            self.size = len(values)
        elif self.size != len(values):
            raise ValueError("The number of residuals must remain constant")
        return values

    def jacobian(self, x, f):
        if callable(self.jac):
            a = real_array(self.jac(_array(x), *self.args, **self.kwargs))
            if a.ndim == 1 and len(f) == 1:
                a = a.reshape(1, -1)
            if a.shape != (len(f), len(x)):
                raise ValueError(
                    "The Jacobian must have one row per residual and one column per variable"
                )
            cols = [list(map(float, col)) for col in zip(*a.tolist())]
        else:
            cols = differences(
                self.residual, x, f, self.jac, self.steps, self.low, self.high
            )
        if not all(all(map(math.isfinite, col)) for col in cols):
            raise ValueError("The Jacobian must be finite")
        return cols


def least_squares(
    fun,
    x0,
    jac="2-point",
    bounds=(-math.inf, math.inf),
    method="trf",
    ftol=1e-8,
    xtol=1e-8,
    gtol=1e-8,
    x_scale=None,
    loss="linear",
    f_scale=1.0,
    diff_step=None,
    tr_solver=None,
    tr_options=None,
    jac_sparsity=None,
    max_nfev=None,
    verbose=0,
    args=(),
    kwargs=None,
    callback=None,
    workers=None,
):
    """Fit real residuals by dense trust-region or damped least squares."""
    if method not in ("trf", "lm"):
        raise ValueError("Expected 'trf' or 'lm'")
    lm = method == "lm"
    if not callable(jac) and jac not in ("2-point", "3-point"):
        raise ValueError(
            "Expected a callable or a real finite-difference method"
        )
    if loss not in ("linear", "soft_l1", "huber", "cauchy", "arctan") or (
        lm and loss != "linear"
    ):
        raise ValueError("Unsupported loss for this method")
    if not math.isfinite(f_scale) or f_scale <= 0:
        raise ValueError("f_scale must be positive and finite")
    if (
        tr_solver not in (None, "exact")
        or tr_options
        or jac_sparsity is not None
        or verbose
        or workers is not None
    ):
        raise NotImplementedError(
            "Expected a dense single-worker solve without verbose output"
        )
    if lm and callback is not None:
        raise NotImplementedError("Callbacks require the trust-region method")
    x = vector(x0, "x0")
    n = len(x)
    low, high = limits(bounds, n)
    if lm and any(map(math.isfinite, low + high)):
        raise ValueError("LM does not support bounds")
    if any(
        not a <= v <= b or not math.isfinite(v)
        for v, a, b in zip(x, low, high)
    ):
        raise ValueError("Initial values must be finite and within bounds")
    x = _strict(x, low, high)
    ftol, xtol, gtol = _tolerances(ftol, xtol, gtol, lm)
    scale = _scale(x_scale, n, lm)
    limit = 100 * n if max_nfev is None else operator.index(max_nfev)
    if limit <= 0:
        raise ValueError("max_nfev must be positive")
    problem = _Problem(fun, jac, args, kwargs or {}, low, high, diff_step)
    return iterate(
        problem,
        x,
        low,
        high,
        scale,
        limit,
        ftol,
        xtol,
        gtol,
        lm=lm,
        loss=loss,
        f_scale=f_scale,
        callback=callback,
    )


def iterate(
    problem,
    x,
    low,
    high,
    scale,
    limit,
    ftol,
    xtol,
    gtol,
    *,
    lm,
    loss="linear",
    f_scale=1.0,
    callback=None,
    factor=100.0,
):
    """Run a dense least-squares iteration on validated parameters."""
    n = len(x)
    dynamic = scale is None
    values = problem.residual(x)
    m = len(values)
    if lm and m < n:
        raise ValueError("LM requires at least as many residuals as variables")
    if not all(map(math.isfinite, values)):
        raise ValueError("Residuals are not finite at the initial point")
    cost = _cost(values, loss, f_scale)
    nfev, njev = 1, 0
    status = radius = None
    step = []
    while True:
        cols = problem.jacobian(x, values)
        njev += 1
        residual, cols = _linearize(values, cols, loss, f_scale)
        gradient = [math.sumprod(col, residual) for col in cols]
        optimality = _optimality(x, low, high, gradient, cols, values, lm)
        if status is not None:
            break
        if optimality < gtol or not optimality:
            status = 1
            break
        if nfev >= limit:
            status = 0
            break

        if dynamic:
            updated = [1 / (math.hypot(*col) or 1.0) for col in cols]
            if scale is not None:
                updated = list(map(min, scale, updated))
                # When robust residuals re-enter their quadratic region
                # the Jacobian scale can change by orders of magnitude.
                # Preserve the last accepted step in the new coordinates.
                previous = math.hypot(*(v / s for v, s in zip(step, scale)))
                if previous:
                    current = math.hypot(
                        *(v / s for v, s in zip(step, updated))
                    )
                    radius *= current / previous
            scale = updated
        model = (
            Linearization(cols, residual)
            if lm
            else TrustRegion(cols, residual, gradient, x, scale, low, high)
        )
        if radius is None:
            radius = math.hypot(*(v / s for v, s in zip(x, scale)))
            if radius < math.sqrt(_EPS):
                radius = 1.0
            if lm:
                radius *= factor

        while nfev < limit:
            step, predicted, size = (
                model.propose(radius, scale) if lm else model.propose(radius)
            )
            trial = _strict([v + d for v, d in zip(x, step)], low, high)
            candidate = problem.residual(trial)
            nfev += 1
            new_cost = (
                _cost(candidate, loss, f_scale)
                if all(map(math.isfinite, candidate))
                else math.inf
            )
            improvement = cost - new_cost
            ratio = improvement / predicted if predicted > 0 else 0.0
            if ratio < 0.25:
                radius = 0.25 * size
            elif ratio > 0.75 and size >= 0.95 * radius:
                radius *= 2

            cost_done = improvement < ftol * cost and ratio > 0.25
            step_done = math.hypot(*step) < xtol * (xtol + math.hypot(*x))
            if cost_done or step_done:
                status = (
                    4 if cost_done and step_done else 2 if cost_done else 3
                )
            if improvement > 0:
                x, values, cost = trial, candidate, new_cost
                if callback is not None:
                    try:
                        callback(_array(x))
                    except StopIteration:
                        status = -2
                break
            if not radius or status is not None:
                if status is None:
                    status = 0
                break
        if improvement <= 0 or math.isnan(improvement):
            if status is None:
                status = 0
            break

    return OptimizeResult(
        x=_array(x),
        cost=cost,
        fun=_array(values),
        jac=floats([v for col in cols for v in col], (n, m)).T,
        grad=_array(gradient),
        optimality=optimality,
        active_mask=_active(x, low, high, xtol),
        nfev=nfev,
        njev=None if lm and not callable(problem.jac) else njev,
        status=status,
        message=_MESSAGES[status],
        success=status > 0,
    )
