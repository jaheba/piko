"""Dense trust-region subproblems for nonlinear least squares."""

import math
import sys

from piko.np._array import _view
from piko.science.linalg._svd import _decompose


def _length(direction, low, high):
    maximum = math.inf
    for v, a, b in zip(direction, low, high):
        if v:
            maximum = min(maximum, (b if v > 0 else a) / v)
    return maximum


def _model(gradient, cols, step):
    # The quadratic part is the squared norm of J times the step.
    change = [math.sumprod(row, step) for row in zip(*cols)]
    return -math.sumprod(gradient, step) - 0.5 * math.sumprod(change, change)


def _ray(point, direction, radius, low, high, cols, gradient):
    # Minimize the quadratic model along a feasible ray clipped to the
    # ball and the box. Work with a unit direction for stable intersections.
    norm = math.hypot(*direction)
    if not norm:
        return point
    d = [v / norm for v in direction]
    projection = math.sumprod(d, point)
    remaining = max(0.0, radius * radius - math.sumprod(point, point))
    root = math.hypot(projection, math.sqrt(remaining))
    end = (
        remaining / (root + projection)
        if projection > 0
        else root - projection
    )
    for x, v, a, b in zip(point, d, low, high):
        if v:
            end = min(end, ((b if v > 0 else a) - x) / v)
    slope = math.sumprod(gradient, d)
    curvature = 0.0
    for row in zip(*cols):
        value = math.sumprod(row, d)
        curvature += value * value
        slope += value * math.sumprod(row, point)
    if curvature:
        end = min(end, -slope / curvature)
    return [x + max(0.0, end) * v for x, v in zip(point, d)]


class TrustRegion:
    """Reuse the singular basis while shrinking a rejected trial step."""

    def __init__(self, jacobian, residual, gradient, x, scale, low, high):
        n = len(x)
        self.weights = []
        penalty = []
        for value, g, s, a, b in zip(x, gradient, scale, low, high):
            # Coleman-Li scaling slows motion toward an active bound.
            distance = b - value if g < 0 else value - a if g > 0 else math.inf
            if math.isfinite(distance):
                self.weights.append(math.sqrt(distance) * math.sqrt(s))
                penalty.append(math.sqrt(abs(g)) * math.sqrt(s))
            else:
                self.weights.append(s)
                penalty.append(0.0)
        self.gradient = [g * w for g, w in zip(gradient, self.weights)]
        self.low = [(a - v) / w for a, v, w in zip(low, x, self.weights)]
        self.high = [(b - v) / w for b, v, w in zip(high, x, self.weights)]
        self.cols = [
            [v * w for v in col] for col, w in zip(jacobian, self.weights)
        ]
        if any(penalty):
            residual = [*residual, *([0.0] * n)]
            for i, col in enumerate(self.cols):
                col.extend([0.0] * n)
                col[len(jacobian[i]) + i] = penalty[i]
        m = len(residual)
        data = [v for col in self.cols for v in col]
        a = _view(data, (n, m), "float64").T
        left, s, right = _decompose(a)
        # Work with singular values relative to the largest one so the
        # product of two large unscaled values never has to be formed.
        largest = s[0] if s and s[0] else 1.0
        self.s = [v / largest for v in s]
        self.projections = [
            -math.sumprod(col, residual) / largest for col in left
        ]
        self.right = list(zip(*right))
        self.tol = max(m, n) * sys.float_info.epsilon

    def _step(self, radius):
        coeffs = [
            p / s if s > self.tol else 0.0
            for s, p in zip(self.s, self.projections)
        ]
        if math.hypot(*coeffs) > radius:
            # Find a nonnegative damping parameter for which the
            # regularized step meets the radius. The norm is decreasing.
            numerators = [s * p for s, p in zip(self.s, self.projections)]
            squares = [s * s for s in self.s]
            lo, hi = 0.0, math.hypot(*numerators) / radius
            damping = hi
            for _ in range(60):
                denom = [v + damping for v in squares]
                coeffs = [
                    v / d if d else 0.0 for v, d in zip(numerators, denom)
                ]
                length = math.hypot(*coeffs)
                if abs(length - radius) <= 1e-8 * radius:
                    break
                if length > radius:
                    lo = damping
                else:
                    hi = damping
                derivative = (
                    sum(
                        (v / length) ** 2 / d
                        for v, d in zip(coeffs, denom)
                        if d
                    )
                    if length
                    else 0.0
                )
                candidate = (
                    damping + (length / radius - 1) / derivative
                    if derivative
                    else lo
                )
                damping = candidate if lo < candidate < hi else (lo + hi) / 2
            if length:
                coeffs = [v * (radius / length) for v in coeffs]
        return [math.sumprod(row, coeffs) for row in self.right]

    def propose(self, radius):
        step = self._step(radius)
        limit = _length(step, self.low, self.high)
        if limit < 1.0:
            # Truncation stops all variables at the first boundary.
            # Also minimize along the projected direction so variables
            # far from a bound can still make substantial progress.
            projected = [
                min(b, max(a, z)) for z, a, b in zip(step, self.low, self.high)
            ]
            hit = [v * limit for v in step]
            bounce = [
                -v if z <= a or z >= b else v
                for z, v, a, b in zip(hit, step, self.low, self.high)
            ]
            args = radius, self.low, self.high, self.cols, self.gradient
            reflected = _ray(hit, bounce, *args)
            downhill = _ray(
                [0.0] * len(step), [-v for v in self.gradient], *args
            )
            projected = _ray([0.0] * len(step), projected, *args)
            step = max(
                (hit, projected, reflected, downhill),
                key=lambda p: _model(self.gradient, self.cols, p),
            )
        prediction = _model(self.gradient, self.cols, step)
        return (
            [z * w for z, w in zip(step, self.weights)],
            prediction,
            math.hypot(*step),
        )
