"""Cubic interpolation with linear-time construction."""

import cmath
import math
from itertools import pairwise, repeat

from piko.science._axis import Vectors, numeric_array, real_array
from piko.science.interpolate._polynomial import (
    PPoly,
    _coefficients,
    _knots,
    _steps,
)


def _hermite(y, h, slope, d):
    a, b = [], []
    for i, (width, m) in enumerate(zip(h, slope)):
        a.append(((d[i] - m) + (d[i + 1] - m)) / width / width)
        b.append((3 * m - 2 * d[i] - d[i + 1]) / width)
    return a, b, d[:-1], y[:-1]


def _pchip_edge(h0, h1, m0, m1):
    d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    if not m0 or (d > 0) != (m0 > 0):
        return 0.0
    if (m0 > 0) != (m1 > 0) and abs(d) > 3 * abs(m0):
        return 3 * m0
    return d


def _pchip(h, m):
    if len(h) == 1:
        return [m[0], m[0]]
    d = [_pchip_edge(h[0], h[1], m[0], m[1])]
    for (a, b), (left, right) in zip(pairwise(h), pairwise(m)):
        if not left or not right or (left > 0) != (right > 0):
            d.append(0.0)
        else:
            d.append(3 * (a + b) / ((a + 2 * b) / left + (2 * a + b) / right))
    d.append(_pchip_edge(h[-1], h[-2], m[-1], m[-2]))
    return d


def _boundary(spec, shape):
    if isinstance(spec, str):
        orders = {"not-a-knot": 0, "clamped": 1, "natural": 2}
        if spec not in orders:
            raise ValueError("Invalid spline boundary condition")
        return orders[spec], repeat(0.0), False
    if (
        not isinstance(spec, (tuple, list))
        or len(spec) != 2
        or spec[0] not in (1, 2)
    ):
        raise ValueError(
            "Expected (order, values) for a first or second derivative"
        )
    values = numeric_array(spec[1])
    if values.shape != shape or not all(map(cmath.isfinite, values._flat())):
        raise ValueError(
            "Endpoint derivatives must be finite and match the sample shape"
        )
    return spec[0], values._flat(), values.dtype.kind == "c"


class _Curvatures:
    """Factor the spline equations once for all output components."""

    def __init__(self, h, left, right, periodic):
        self.h = h
        self.left, self.right = left, right
        self.periodic = periodic
        if (len(h) == 1 and periodic) or (
            len(h) <= 2 and left == right == 0 and not periodic
        ):
            return

        lower = [0.0, *h]
        upper = [*h, 0.0]
        diagonal = [0.0, *(2 * (a + b) for a, b in pairwise(h)), 0.0]
        start, stop = 0, len(h) + 1
        # A not-a-knot condition eliminates the endpoint by continuity
        # of third derivatives. The reduced system remains tridiagonal.
        if periodic:
            start, stop = 1, len(h)
        else:
            if left == 0 and len(h) > 1:
                start = 1
                diagonal[1], upper[1] = h[0] + 2 * h[1], h[1] - h[0]
            elif left == 2:
                diagonal[0], upper[0] = 1.0, 0.0
            else:
                diagonal[0] = 2 * h[0]
            if right == 0 and len(h) > 1:
                stop = len(h)
                diagonal[-2], lower[-2] = h[-1] + 2 * h[-2], h[-2] - h[-1]
            elif right == 2:
                diagonal[-1], lower[-1] = 1.0, 0.0
            else:
                diagonal[-1] = 2 * h[-1]

        for i in range(start + 1, stop):
            lower[i] /= diagonal[i - 1]
            diagonal[i] -= lower[i] * upper[i - 1]
        self.start, self.stop = start, stop
        self.factors = lower, diagonal, upper
        if periodic:
            # Eliminate the shared endpoint curvature. Interior solutions
            # depend affinely on it, with the same slope for every column.
            response = [0.0] * (len(h) + 1)
            response[1] -= h[0]
            response[-2] -= h[-1]
            self._solve(response)
            self.response = response
            self.pivot = (
                2 * (h[0] + h[-1]) + h[0] * response[1] + h[-1] * response[-2]
            )

    def _solve(self, rhs):
        lower, diagonal, upper = self.factors
        for i in range(self.start + 1, self.stop):
            rhs[i] -= lower[i] * rhs[i - 1]
        rhs[self.stop - 1] /= diagonal[self.stop - 1]
        for i in range(self.stop - 2, self.start - 1, -1):
            rhs[i] = (rhs[i] - upper[i] * rhs[i + 1]) / diagonal[i]

    def __call__(self, m, lo, hi):
        h = self.h
        if len(h) == 1 and (self.periodic or self.left == self.right == 0):
            return [0.0, 0.0]
        if len(h) == 2 and self.left == self.right == 0 and not self.periodic:
            return [2 * (m[1] - m[0]) / sum(h)] * 3
        rhs = [0.0, *(6 * (b - a) for a, b in pairwise(m)), 0.0]
        if self.periodic:
            self._solve(rhs)
            endpoint = (
                6 * (m[0] - m[-1]) - h[0] * rhs[1] - h[-1] * rhs[-2]
            ) / self.pivot
            for i in range(1, len(h)):
                rhs[i] += endpoint * self.response[i]
            rhs[0] = rhs[-1] = endpoint
            return rhs
        if self.left == 0:
            if len(h) > 1:
                rhs[1] *= h[1] / (h[0] + h[1])
        else:
            rhs[0] = 6 * (m[0] - lo) if self.left == 1 else lo
        if self.right == 0:
            if len(h) > 1:
                rhs[-2] *= h[-2] / (h[-1] + h[-2])
        else:
            rhs[-1] = 6 * (hi - m[-1]) if self.right == 1 else hi
        self._solve(rhs)
        if self.start:
            rhs[0] = rhs[1] + h[0] / h[1] * (rhs[1] - rhs[2])
        if self.stop < len(rhs):
            rhs[-1] = rhs[-2] + h[-1] / h[-2] * (rhs[-2] - rhs[-3])
        return rhs


class CubicHermiteSpline(PPoly):
    """Piecewise cubic interpolation with specified first derivatives."""

    def __init__(self, x, y, dydx, axis=0, extrapolate=None):
        """Match both y and dydx at each knot."""
        y = numeric_array(y)
        derivatives = Vectors.along(numeric_array(dydx), axis)
        if derivatives.dtype.kind == "c" and y.dtype.kind != "c":
            y = y.astype("complex128")
        if derivatives.shape != y.shape:
            raise ValueError("y and dydx must have matching shapes")
        rows = iter(derivatives)

        def coefficients(values, h, slopes):
            d = next(rows)
            if not all(map(cmath.isfinite, d)):
                raise ValueError("dydx must be finite")
            return _hermite(values, h, slopes, d)

        self._construct(x, y, axis, extrapolate, coefficients)

    def _construct(self, x, y, axis, extrapolate, coefficients):
        knots = _knots(x)
        h = _steps(knots)
        vectors = Vectors.along(numeric_array(y), axis)
        complex_data = vectors.dtype.kind == "c"
        convert = complex if complex_data else float
        finite = cmath.isfinite if complex_data else math.isfinite
        if vectors.length != len(knots):
            raise ValueError("y must match x along the interpolation axis")

        def column(row):
            values = tuple(map(convert, row))
            if not all(map(finite, values)):
                raise ValueError("y must be finite")
            slopes = [
                (b - a) / width for (a, b), width in zip(pairwise(values), h)
            ]
            return coefficients(values, h, slopes)

        c = _coefficients(
            map(column, vectors),
            vectors.outer,
            4,
            len(h),
            "complex128" if complex_data else "float64",
        )
        self._setup(knots, c, vectors.axis, extrapolate)


class PchipInterpolator(CubicHermiteSpline):
    """Shape-preserving piecewise cubic interpolation with continuous slopes."""

    def __init__(self, x, y, axis=0, extrapolate=None):
        """Choose slopes that preserve monotonicity between adjacent knots."""

        def coefficients(values, h, slopes):
            return _hermite(values, h, slopes, _pchip(h, slopes))

        self._construct(x, real_array(y), axis, extrapolate, coefficients)


def _akima(slopes, modified):
    if len(slopes) == 1:
        return [slopes[0], slopes[0]]
    first, second = slopes[:2]
    before, last = slopes[-2:]
    # Extend secant slopes linearly by two intervals at either end.
    m = [
        3 * first - 2 * second,
        2 * first - second,
        *slopes,
        2 * last - before,
        3 * last - 2 * before,
    ]
    changes = [abs(b - a) for a, b in pairwise(m)]
    if modified:
        changes = [
            v + 0.5 * abs(a + b) for v, (a, b) in zip(changes, pairwise(m))
        ]
    weights = [a + b for a, b in zip(changes, changes[2:])]
    threshold = 1e-9 * max(weights)
    return [
        (changes[i + 2] * m[i + 1] + changes[i] * m[i + 2]) / w
        if w > threshold
        else 0.5 * (m[i] + m[i + 3])
        for i, w in enumerate(weights)
    ]


class Akima1DInterpolator(CubicHermiteSpline):
    """Piecewise cubic interpolation with local Akima or modified Akima slopes."""

    def __init__(self, x, y, axis=0, *, method="akima", extrapolate=None):
        """Estimate derivatives from changes in adjacent secant slopes."""
        if method not in ("akima", "makima"):
            raise ValueError("Expected method='akima' or 'makima'")
        if extrapolate is None:
            extrapolate = False

        def coefficients(values, h, slopes):
            return _hermite(
                values, h, slopes, _akima(slopes, method == "makima")
            )

        self._construct(x, real_array(y), axis, extrapolate, coefficients)


class CubicSpline(CubicHermiteSpline):
    """Cubic spline with continuous first and second derivatives."""

    def __init__(self, x, y, axis=0, bc_type="not-a-knot", extrapolate=None):
        """Fit cubic pieces with specified derivative or periodic boundaries."""
        y = numeric_array(y)
        shape = Vectors.along(y, axis).outer
        periodic = isinstance(bc_type, str) and bc_type == "periodic"
        if periodic:
            if extrapolate is None:
                extrapolate = "periodic"
            left = right = 0
            low = high = repeat(0.0)
        else:
            if isinstance(bc_type, str):
                bc_type = (bc_type, bc_type)
            if not isinstance(bc_type, (tuple, list)) or len(bc_type) != 2:
                raise ValueError("Expected a pair of boundary conditions")
            left, low, complex_low = _boundary(bc_type[0], shape)
            right, high, complex_high = _boundary(bc_type[1], shape)
            if (complex_low or complex_high) and y.dtype.kind != "c":
                y = y.astype("complex128")

        system = None

        def coefficients(values, h, slopes):
            nonlocal system
            if periodic and not cmath.isclose(
                values[0], values[-1], rel_tol=1e-15, abs_tol=1e-15
            ):
                raise ValueError(
                    "Periodic endpoints must have matching values"
                )
            if system is None:
                system = _Curvatures(h, left, right, periodic)
            curvatures = system(slopes, next(low), next(high))
            a, b, c = [], [], []
            for (u, v), width, m in zip(pairwise(curvatures), h, slopes):
                a.append((v - u) / (6 * width))
                b.append(u / 2)
                c.append(m - width * (2 * u + v) / 6)
            return a, b, c, values[:-1]

        self._construct(x, y, axis, extrapolate, coefficients)
