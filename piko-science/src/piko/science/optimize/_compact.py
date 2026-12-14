"""Compact quadratic model for bound-constrained L-BFGS steps."""

import math

from piko.science.linalg._lu import _factor, _solve_factor
from piko.science.linalg._matrix import LinAlgError
from piko.science.optimize._inverse import two_loop


def _decomposition(matrix):
    pivots, singular = _factor(matrix, len(matrix))
    if singular is not None:
        raise LinAlgError("Singular correction matrix")

    def solve(vector):
        result = vector.copy()
        _solve_factor(matrix, pivots, [result], 0)
        return result

    return solve


def _compact(history, theta):
    # Byrd, Lu, Nocedal & Zhu (1995). Write B = theta I - W M^-1 W.T,
    # where W = [Y, theta S]. Only M, of order twice the history length,
    # requires a dense factorization.
    m = len(history)
    columns = [y for _, y, _ in history]
    columns.extend([theta * v for v in s] for s, _, _ in history)
    matrix = [[0.0] * (2 * m) for _ in range(2 * m)]
    for i, (s, _, sy) in enumerate(history):
        matrix[i][i] = -sy
        for j in range(i):
            matrix[m + i][j] = matrix[j][m + i] = math.sumprod(s, columns[j])
        for j in range(i + 1):
            matrix[m + i][m + j] = matrix[m + j][m + i] = math.sumprod(
                s, columns[m + j]
            )
    return columns, matrix


def _cauchy(x, gradient, low, high, theta, columns, solve):
    # Follow the projected negative gradient. Once a variable reaches its
    # bound the direction changes. Update W.T @ direction in O(history)
    # per breakpoint, without traversing all variables again.
    direction = []
    breaks = []
    for i, (v, g, a, b) in enumerate(zip(x, gradient, low, high)):
        bound = a if g > 0 else b
        if not g or v == bound:
            direction.append(0.0)
        else:
            direction.append(-g)
            if math.isfinite(bound):
                breaks.append(((v - bound) / g, i))
    breaks.sort()
    breaks.append((math.inf, None))
    rate = [math.sumprod(col, direction) for col in columns]
    offset = [0.0] * len(columns)
    norm2 = math.sumprod(direction, direction)
    time = 0.0
    for end, index in breaks:
        if end > time:
            weights = solve(rate)
            slope = (theta * time - 1) * norm2 - math.sumprod(offset, weights)
            curvature = theta * norm2 - math.sumprod(rate, weights)
            if slope >= 0:
                break
            if curvature <= 0:
                raise LinAlgError("Lost positive curvature in quadratic model")
            length = -slope / curvature
            if length < end - time or index is None:
                time += length
                break
            offset = [v + (end - time) * d for v, d in zip(offset, rate)]
            time = end
        delta = direction[index]
        norm2 = max(0.0, norm2 - delta * delta)
        for k, col in enumerate(columns):
            rate[k] -= delta * col[index]

    trial = [
        min(b, max(a, v + time * d))
        for v, d, a, b in zip(x, direction, low, high)
    ]
    # Set crossed variables exactly on the bound even after roundoff.
    for end, index in breaks:
        if end > time or index is None:
            break
        trial[index] = low[index] if gradient[index] > 0 else high[index]
    return trial


def _subspace(x, gradient, trial, low, high, theta, columns, matrix, solve):
    free = [
        i for i, (v, a, b) in enumerate(zip(trial, low, high)) if a < v < b
    ]
    step = [v - u for v, u in zip(trial, x)]
    if not free:
        return step
    weights = solve([math.sumprod(col, step) for col in columns])
    basis = [[col[i] for i in free] for col in columns]
    residual = [
        gradient[i] + theta * step[i] - math.sumprod(row, weights)
        for i, row in zip(free, zip(*basis))
    ]
    # Woodbury inversion in the free subspace. Restrict the columns of W
    # before forming the Gram matrix to keep storage linear in problem size.
    reduced = [
        [theta * v - math.sumprod(col, other) for v, other in zip(row, basis)]
        for row, col in zip(matrix, basis)
    ]
    solve_free = _decomposition(reduced)
    coefficients = solve_free([math.sumprod(col, residual) for col in basis])
    # Move along the reduced Newton direction only to the first bound.
    # Clipping each coordinate independently can turn a long step in a
    # nearly flat subspace into an almost orthogonal search direction.
    changes = [
        -(r + math.sumprod(row, coefficients)) / theta
        for r, row in zip(residual, zip(*basis))
    ]
    fraction = 1.0
    for i, d in zip(free, changes):
        if d:
            bound = high[i] if d > 0 else low[i]
            fraction = min(fraction, (bound - trial[i]) / d)
    candidate = step.copy()
    for i, d in zip(free, changes):
        candidate[i] = (
            min(high[i], max(low[i], trial[i] + fraction * d)) - x[i]
        )
    if math.sumprod(candidate, gradient) >= 0:
        return step
    return candidate


def direction(history, x, gradient, low, high):
    if not history:
        return [
            min(b - v, max(a - v, -g))
            for v, g, a, b in zip(x, gradient, low, high)
        ]
    _, y, sy = history[-1]
    theta = math.sumprod(y, y) / sy
    if not math.isfinite(theta) or not theta:
        raise LinAlgError("Invalid Hessian scaling")
    # When the unconstrained quadratic minimum is feasible it also solves
    # the box problem. Skip both compact factorizations in this common case.
    step = two_loop(history, [-g for g in gradient], 1 / theta)
    if all(a <= v + d <= b for a, v, d, b in zip(low, x, step, high)):
        return step
    columns, matrix = _compact(history, theta)
    solve = _decomposition([row.copy() for row in matrix])
    trial = _cauchy(x, gradient, low, high, theta, columns, solve)
    return _subspace(
        x, gradient, trial, low, high, theta, columns, matrix, solve
    )
