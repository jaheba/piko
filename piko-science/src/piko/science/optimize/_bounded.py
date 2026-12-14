"""Bounded dense linear least squares."""

import math
import operator
import sys

from piko.science._axis import floats
from piko.science._optimize_result import OptimizeResult
from piko.science.linalg._matrix import rows
from piko.science.linalg._svd import lstsq
from piko.science.optimize._differences import limits
from piko.science.optimize._least_squares import _active, _optimality, _strict
from piko.science.optimize._linear import _ActiveQR, _inputs
from piko.science.optimize._trust import TrustRegion

_MESSAGES = {
    -1: "The algorithm was not able to make progress on the last iteration.",
    0: "The maximum number of iterations is exceeded.",
    1: "The first-order optimality measure is less than `tol`.",
    2: "The relative change of the cost function is less than `tol`.",
    3: "The unconstrained solution is optimal.",
}


def _residual(matrix, target, x):
    return [math.sumprod(row, x) - value for row, value in zip(matrix, target)]


def _projected(gradient, x, low, high):
    return [
        max(0.0, -g) if v == a else max(0.0, g) if v == b else abs(g)
        for g, v, a, b in zip(gradient, x, low, high)
    ]


def _shift(qr, index, value):
    # The transformed right side excludes contributions at fixed bounds.
    if value:
        for i, v in enumerate(qr.cols[index]):
            qr.target[i] += v * value


def _fit_free(qr, x, low, high):
    while qr.free:
        trial = qr.solve()
        fraction = 1.0
        hit = None
        for i, (j, value) in enumerate(zip(qr.free, trial)):
            if low[j] <= value <= high[j]:
                continue
            bound = low[j] if value < low[j] else high[j]
            ratio = (bound - x[j]) / (value - x[j])
            if ratio <= fraction:
                fraction, hit = ratio, (i, j, bound)
        if hit is None:
            for j, value in zip(qr.free, trial):
                x[j] = value
            break
        for j, value in zip(qr.free, trial):
            x[j] = min(high[j], max(low[j], x[j] + fraction * (value - x[j])))
        position, j, bound = hit
        x[j] = bound
        _shift(qr, j, -bound)
        qr.leave(position)


def _bvls(columns, target, x, low, high, tol, limit):
    qr = _ActiveQR([col.copy() for col in columns], target.copy())
    for i, v in enumerate(x):
        if v <= low[i]:
            x[i] = low[i]
        elif v >= high[i]:
            x[i] = high[i]
        else:
            qr.enter(i)
    for j in qr.fixed:
        _shift(qr, j, -x[j])

    for iteration in range(1, limit + 1):
        _fit_free(qr, x, low, high)
        k = len(qr.free)
        residual = qr.target[k:]
        scores = []
        for j in qr.fixed:
            direction = math.sumprod(qr.cols[j][k:], residual)
            if (direction > 0 and x[j] < high[j]) or (
                direction < 0 and x[j] > low[j]
            ):
                scores.append((abs(direction), j))
        if not scores or max(scores)[0] < tol:
            return x, iteration, 1
        if iteration == limit:
            break
        for _, j in sorted(scores, reverse=True):
            if qr.enter(j):
                _shift(qr, j, x[j])
                break
        else:
            return x, iteration, -1
    return x, limit, 0


def _initial(value, low, high):
    # Reflect an infeasible estimate back into the box. A margin leaves
    # room for the first scaled step if the reflection lands on a bound.
    if math.isfinite(low) and math.isfinite(high):
        span = high - low
        if not low <= value <= high and math.isfinite(span):
            value = low + span - abs((value - low) % (2 * span) - span)
        if value <= low + 0.1 or value >= high - 0.1:
            if span < 0.2:
                return low + span / 2
            return min(high - 0.1, max(low + 0.1, value))
    elif value <= low + 0.1:
        return low + max(0.1, low - value)
    elif value >= high - 0.1:
        return high - max(0.1, value - high)
    return value


def _trf(matrix, columns, target, x, low, high, tol, limit):
    x = _strict(
        [_initial(v, a, b) for v, a, b in zip(x, low, high)], low, high
    )
    values = _residual(matrix, target, x)
    norm = math.hypot(*values)
    scale = [1 / (math.hypot(*col) or 1.0) for col in columns]
    for iteration in range(1, limit + 1):
        gradient = [math.sumprod(col, values) for col in columns]
        if _optimality(x, low, high, gradient, columns, values, False) < tol:
            return x, iteration, 1
        # The linear residual model is exact, so only the bounds restrict
        # the step. Backtrack if rounding or reflection increases the cost.
        model = TrustRegion(columns, values, gradient, x, scale, low, high)
        step, _, _ = model.propose(math.inf)
        alpha = 1.0
        while True:
            trial = _strict(
                [v + alpha * d for v, d in zip(x, step)], low, high
            )
            candidate = _residual(matrix, target, trial)
            new_norm = math.hypot(*candidate)
            if new_norm <= norm:
                break
            alpha *= 0.5
            if alpha < sys.float_info.epsilon:
                return x, iteration, -1
        if norm - new_norm <= tol * norm * 0.5:
            return trial, iteration, 2
        x, values, norm = trial, candidate, new_norm
    return x, limit, 0


def lsq_linear(
    A,
    b,
    bounds=(-math.inf, math.inf),
    method="trf",
    tol=1e-10,
    lsq_solver=None,
    lsmr_tol=None,
    max_iter=None,
    verbose=0,
    *,
    lsmr_maxiter=None,
):
    """Fit a real dense linear model with optional componentwise bounds."""
    if method not in ("trf", "bvls"):
        raise ValueError("Expected 'trf' or 'bvls'")
    if (
        lsq_solver not in (None, "exact")
        or lsmr_tol is not None
        or lsmr_maxiter is not None
        or verbose
    ):
        raise NotImplementedError(
            "Expected the dense exact solver without verbose output"
        )
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    a, b = _inputs(A, b, False)
    m, n = a.shape
    if not m or not n:
        raise ValueError("Expected a nonempty matrix")
    limit = (
        (100 if method == "trf" else n + 1)
        if max_iter is None
        else operator.index(max_iter)
    )
    if limit <= 0:
        raise ValueError("max_iter must be positive")
    low, high = limits(bounds, n)
    matrix, columns = rows(a), rows(a.T)
    target = list(map(float, b._flat()))
    solution, _, rank, singular = lstsq(
        a.astype("float64", copy=False),
        floats(target, (m,)),
        cond=max(m, n) * sys.float_info.epsilon,
        check_finite=False,
    )
    x = list(solution._flat())
    initial = _residual(matrix, target, x)
    residuals = [math.sumprod(initial, initial)] if rank == n and m > n else []
    unbounded = (
        solution,
        floats(residuals, (len(residuals),)),
        rank,
        singular,
    )
    if all(lo <= v <= hi for v, lo, hi in zip(x, low, high)):
        status, nit = 3, 0
    elif method == "bvls":
        x, nit, status = _bvls(columns, target, x, low, high, tol, limit)
    else:
        x, nit, status = _trf(
            matrix, columns, target, x, low, high, tol, limit
        )

    values = _residual(matrix, target, x) if nit else initial
    gradient = [math.sumprod(col, values) for col in columns]
    if not nit:
        optimality = max(map(abs, gradient))
        mask = floats([0.0] * n, (n,))
    elif method == "bvls":
        optimality = max(_projected(gradient, x, low, high))
        mask = _active(x, low, high, 0.0).astype("float64")
    else:
        optimality = _optimality(
            x, low, high, gradient, columns, values, False
        )
        mask = _active(x, low, high, tol)
    return OptimizeResult(
        x=floats(x, (n,)),
        fun=floats(values, (m,)),
        cost=0.5 * math.sumprod(values, values),
        optimality=optimality,
        active_mask=mask,
        unbounded_sol=unbounded,
        nit=nit,
        status=status,
        message=_MESSAGES[status],
        success=status > 0,
    )
