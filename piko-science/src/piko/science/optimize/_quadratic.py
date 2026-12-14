"""Quadratic model steps for Newton and trust-region methods."""

import math

from piko.science.linalg._cholesky import factor, solve_factor
from piko.science.linalg._matrix import array


def _along(x, d, alpha):
    return [v + alpha * p for v, p in zip(x, d)]


def _boundary(x, d, radius):
    # Solve ||x+t*d||=radius with a cancellation-free quadratic formula.
    norm = math.hypot(*d)
    projection = math.sumprod(x, d) / norm
    length = math.hypot(*x)
    slack = max(0.0, (radius - length) * (radius + length))
    root = math.hypot(projection, math.sqrt(slack))
    if projection > 0:
        return (-projection - root) / norm, slack / (projection + root) / norm
    if projection < 0:
        return -slack / (root - projection) / norm, (root - projection) / norm
    return -root / norm, root / norm


def conjugate(hessian, radius=math.inf):
    """Truncated CG with negative-curvature and boundary handling."""
    g = hessian.gradient
    n = len(g)
    bounded = math.isfinite(radius)
    norm = math.hypot(*g) if bounded else sum(map(abs, g))
    threshold = norm * min(0.5, math.sqrt(norm))
    x = [0.0] * n
    residual = g
    d = [-v for v in g]
    square = math.sumprod(g, g)
    gain = 0.0
    for i in range(20 * n):
        hd = hessian.product(d)
        curvature = math.sumprod(d, hd)
        if not math.isfinite(curvature):
            return x, False, math.nan
        slope = math.sumprod(residual, d)
        if curvature <= 0 and not bounded:
            if i:
                return x, False, gain
            # At the origin, the negative gradient is a descent direction
            # even if the local quadratic has no finite minimum.
            scale = square / -curvature if curvature < 0 else 1.0
            return [scale * v for v in d], False, square * scale
        alpha = square / curvature if curvature > 0 else 0.0
        candidate = _along(x, d, alpha)
        if bounded and (curvature <= 0 or math.hypot(*candidate) >= radius):
            lo, hi = _boundary(x, d, radius)
            # Evaluate the model difference directly, avoiding an extra
            # Hessian-vector callback on the proposed step.
            left = -lo * (slope + 0.5 * lo * curvature)
            right = -hi * (slope + 0.5 * hi * curvature)
            if curvature <= 0 and left > right:
                return _along(x, d, lo), True, gain + left
            return _along(x, d, hi), True, gain + right
        gain -= alpha * (slope + 0.5 * alpha * curvature)
        x = candidate
        residual = _along(residual, hd, alpha)
        new_square = math.sumprod(residual, residual)
        size = math.sqrt(new_square) if bounded else sum(map(abs, residual))
        if size <= threshold or not new_square:
            break
        beta = new_square / square
        d = [beta * p - v for p, v in zip(d, residual)]
        square = new_square
    return x, False, gain


def _model(hessian, x, boundary):
    linear = math.sumprod(x, hessian.gradient)
    return x, boundary, -linear - 0.5 * math.sumprod(x, hessian.product(x))


def dogleg(hessian, radius):
    """Follow steepest descent, then head toward the full Newton step."""
    g = hessian.gradient
    if hessian.newton is None:
        lower = factor([row.copy() for row in hessian.matrix], True, False)
        newton = [-v for v in g]
        solve_factor(lower, [newton], True, False)
        hessian.newton = newton
    newton = hessian.newton
    if math.hypot(*newton) <= radius:
        return _model(hessian, newton, False)
    norm = math.hypot(*g)
    curvature = math.sumprod(g, hessian.product(g))
    scale = math.sumprod(g, g) / curvature
    if norm * scale >= radius:
        return _model(hessian, [-radius * (v / norm) for v in g], True)
    cauchy = [-scale * v for v in g]
    delta = [a - b for a, b in zip(newton, cauchy)]
    _, step = _boundary(cauchy, delta, radius)
    return _model(hessian, _along(cauchy, delta, step), True)


def _secular(values, gradient, radius):
    # Work in eigenvector coordinates, shifting by the smallest
    # nonnegative multiplier that makes the Hessian semidefinite.
    shift = max(0.0, -values[0])
    gaps = [v + shift for v in values]
    x = [-g / d if d else 0.0 for g, d in zip(gradient, gaps)]
    size = math.hypot(*x)
    if size <= radius and all(d or not g for g, d in zip(gradient, gaps)):
        if not shift:
            return x, False
        # Hard case: the gradient is orthogonal to the eigenspace of
        # most negative curvature. Complete the step in that eigenspace.
        x[0] = math.sqrt((radius - size) * (radius + size))
        return x, True
    # A safeguarded Newton iteration on 1/||x(lambda)|| - 1/radius.
    # Retain the excess over shift separately for near-hard cases.
    lo, hi = 0.0, math.hypot(*gradient) / radius
    delta = max(max(abs(g) / radius - d for g, d in zip(gradient, gaps)), 0.0)
    if not delta:
        delta = hi * 0.5
    for _ in range(100):
        x = [-g / (d + delta) for g, d in zip(gradient, gaps)]
        size = math.hypot(*x)
        if abs(size - radius) <= 1.0e-13 * radius:
            break
        if size > radius:
            lo = delta
        else:
            hi = delta
        slope = sum((v / size) ** 2 / (d + delta) for v, d in zip(x, gaps))
        trial = delta + (size / radius - 1) / slope
        delta = trial if lo < trial < hi else (hi + lo) / 2
    return x, True


def exact(hessian, radius):
    """Solve the dense trust-region subproblem in a spectral basis."""
    from piko.science.linalg import eigh

    if hessian.spectral is None:
        n = len(hessian.gradient)
        values, basis = eigh(array(hessian.matrix, (n, n), "float64"))
        gradient = [
            math.sumprod(row, hessian.gradient) for row in basis.T.tolist()
        ]
        hessian.spectral = values.tolist(), basis.tolist(), gradient
    values, basis, gradient = hessian.spectral
    step, boundary = _secular(values, gradient, radius)
    return _model(
        hessian, [math.sumprod(row, step) for row in basis], boundary
    )
