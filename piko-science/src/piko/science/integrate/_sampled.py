"""Numerical integration of real sampled data and vectorized functions."""

import math
import operator
from functools import lru_cache
from itertools import accumulate, pairwise, repeat

from piko.science._axis import Vectors, floats, real_array


def _spacings(vectors, x, dx, strict):
    def differences(row):
        h = tuple(float(b - a) for a, b in pairwise(row))
        if strict and not all(v > 0 for v in h):
            raise ValueError("x must be strictly increasing")
        return h

    if x is None:
        return repeat((float(dx),) * (vectors.length - 1))
    a = real_array(x)
    if a.ndim == 1:
        if a.size != vectors.length:
            raise ValueError("x must match the sample length")
        return repeat(differences(a._flat()))
    if a.shape != vectors.shape:
        raise ValueError("x must be one-dimensional or match y")
    return map(differences, Vectors.along(a, vectors.axis))


def _trapezoids(row, h):
    return ((a + b) * width * 0.5 for (a, b), width in zip(pairwise(row), h))


def _first_interval(a, b, c, u, v):
    # Integrate the interpolating quadratic through three consecutive
    # samples over its first interval. Reverse the inputs for the last.
    ratio = u / (u + v)
    cross = u * u / (v * (u + v))
    return u * ((3 - ratio) * a + (3 + ratio + cross) * b - cross * c) / 6


def _simpson_pieces(row, h):
    if len(row) < 3:
        yield from _trapezoids(row, h)
        return
    for i in range(0, len(row) - 2, 2):
        a, b, c = row[i : i + 3]
        u, v = h[i : i + 2]
        yield _first_interval(a, b, c, u, v)
        yield _first_interval(c, b, a, v, u)
    if len(row) % 2 == 0:
        yield _first_interval(row[-1], row[-2], row[-3], h[-1], h[-2])


def _simpson_sum(row, h):
    if len(row) < 3:
        return sum(_trapezoids(row, h), 0.0)

    def pieces():
        for i in range(0, len(row) - 2, 2):
            u, v = h[i], h[i + 1]
            width = u + v
            if u == v:
                yield u * (row[i] + 4 * row[i + 1] + row[i + 2]) / 3
            else:
                yield (
                    width
                    * (
                        (2 - v / u) * row[i]
                        + width * width / (u * v) * row[i + 1]
                        + (2 - u / v) * row[i + 2]
                    )
                    / 6
                )
        if len(row) % 2 == 0:
            yield _first_interval(row[-1], row[-2], row[-3], h[-1], h[-2])

    return sum(pieces())


def _uniform_simpson(row, dx):
    n = len(row)
    if n < 3:
        return dx * sum(row) / 2 if n == 2 else 0.0
    last = n - 1 if n % 2 else n - 2
    terms = (
        row[0] + row[last] + 4 * sum(row[1:last:2]) + 2 * sum(row[2:last:2])
    )
    if n % 2 == 0:
        terms += (5 * row[-1] + 8 * row[-2] - row[-3]) / 4
    return dx * terms / 3


def _uniform_pieces(row, dx):
    if len(row) == 2:
        yield sum(row) * dx / 2
        return
    scale = dx / 12
    for i in range(0, len(row) - 2, 2):
        a, b, c = row[i], row[i + 1], row[i + 2]
        yield (5 * a + 8 * b - c) * scale
        yield (5 * c + 8 * b - a) * scale
    if len(row) % 2 == 0:
        yield (5 * row[-1] + 8 * row[-2] - row[-3]) * scale


def trapezoid(y, x=None, dx=1.0, axis=-1):
    """Integrate in sample order using the composite trapezoidal rule."""
    vectors = Vectors.along(real_array(y), axis)
    if x is None:
        dx = float(dx)
        return vectors.reduced(
            [
                dx * (sum(row[1:-1]) + (row[0] + row[-1]) / 2)
                if len(row) > 1
                else 0.0
                for row in vectors
            ]
        )
    widths = _spacings(vectors, x, dx, False)
    values = [sum(_trapezoids(row, h), 0.0) for row, h in zip(vectors, widths)]
    return vectors.reduced(values)


def simpson(y, x=None, *, dx=1.0, axis=-1):
    """Integrate quadratic segments and correct the final unpaired interval."""
    vectors = Vectors.along(real_array(y), axis)
    if not vectors.length:
        raise IndexError("Expected at least one sample")
    if x is None:
        return vectors.reduced(
            [_uniform_simpson(row, float(dx)) for row in vectors]
        )
    widths = _spacings(vectors, x, dx, False)
    values = []
    for row, h in zip(vectors, widths):
        if any(width == 0 for width in h):
            raise ValueError("Repeated sample coordinates are unsupported")
        values.append(_simpson_sum(row, h))
    return vectors.reduced(values)


def _cumulative(y, x, dx, axis, initial, quadratic):
    vectors = Vectors.along(real_array(y), axis)
    if not vectors.length:
        raise ValueError("Expected at least one sample")

    length = vectors.length - 1 + (initial is not None)
    data = []
    if quadratic and x is None:
        kernel, widths = _uniform_pieces, repeat(float(dx))
    else:
        kernel = _simpson_pieces if quadratic else _trapezoids
        widths = _spacings(vectors, x, dx, quadratic)
    for row, h in zip(vectors, widths):
        if initial is None:
            data.extend(accumulate(kernel(row, h)))
        else:
            data.extend(accumulate(kernel(row, h), initial=float(initial)))
    return vectors.restore(data, length)


def cumulative_trapezoid(y, x=None, dx=1.0, axis=-1, initial=None):
    """Accumulate trapezoid areas with an optional leading zero."""
    if initial is not None and initial != 0:
        raise ValueError("initial must be None or zero")
    return _cumulative(y, x, dx, axis, initial, False)


def cumulative_simpson(y, *, x=None, dx=1.0, axis=-1, initial=None):
    """Accumulate integrated quadratic segments with a scalar initial value."""
    return _cumulative(y, x, dx, axis, initial, True)


def romb(y, dx=1.0, axis=-1, show=False):
    """Integrate 2**k + 1 equally spaced samples by Romberg extrapolation."""
    if show:
        raise NotImplementedError(
            "Printing the extrapolation table is unsupported"
        )
    vectors = Vectors.along(real_array(y), axis)
    n = vectors.length - 1
    if n < 1 or n & (n - 1):
        raise ValueError("Expected 2**k + 1 samples")

    def integrate(row):
        previous = [(row[0] + row[-1]) * n * dx / 2]
        stride = n // 2
        while stride:
            estimate = previous[0] / 2 + stride * dx * sum(
                row[stride :: 2 * stride]
            )
            current = [estimate]
            factor = 4
            for old in previous:
                estimate += (estimate - old) / (factor - 1)
                current.append(estimate)
                factor *= 4
            previous = current
            stride //= 2
        return previous[-1]

    return vectors.reduced([integrate(row) for row in vectors])


@lru_cache(maxsize=32)
def _gauss_legendre(n):
    # Symmetric pairs of Legendre roots. Cache immutable coefficients only,
    # never objects passed to the user's function.
    nodes = [0.0] * n
    weights = [0.0] * n
    for i in range((n + 1) // 2):
        z = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(50):
            previous, current = 1.0, z
            for degree in range(2, n + 1):
                previous, current = (
                    current,
                    ((2 * degree - 1) * z * current - (degree - 1) * previous)
                    / degree,
                )
            derivative = n * (previous - z * current) / (1 - z * z)
            change = current / derivative
            z -= change
            if abs(change) <= 2e-16:
                break
        else:
            raise ArithmeticError("Legendre root iteration failed")
        nodes[i], nodes[-i - 1] = -z, z
        weights[i] = weights[-i - 1] = 2 / (
            (1 - z * z) * derivative * derivative
        )
    return tuple(nodes), tuple(weights)


def fixed_quad(func, a, b, args=(), n=5):
    """Apply n-point Gauss-Legendre quadrature to a vectorized function."""
    n = operator.index(n)
    if n < 1 or not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("Expected a positive order and finite endpoints")
    nodes, weights = _gauss_legendre(n)
    half = b / 2 - a / 2
    mid = a / 2 + b / 2
    points = floats([mid + half * v for v in nodes], (n,))
    values = real_array(func(points, *args))
    if values.ndim == 0:
        return (b - a) * values.item(), None
    vectors = Vectors.along(values, -1)
    if vectors.length != n:
        raise ValueError("The final axis of func's output must match n")
    return vectors.reduced(
        [half * math.sumprod(row, weights) for row in vectors]
    ), None
