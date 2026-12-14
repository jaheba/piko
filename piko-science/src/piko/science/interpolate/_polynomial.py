"""Piecewise polynomials with coefficients in descending order."""

import math
import operator
from bisect import bisect_right
from itertools import batched

from piko.np._array import _offsets, _view
from piko.science._axis import floats, numeric_array, real_array


def _knots(x):
    a = real_array(x)
    if a.ndim != 1 or a.size < 2:
        raise ValueError("x must be a vector of at least two points")
    values = list(map(float, a._flat()))
    if not all(map(math.isfinite, values)):
        raise ValueError("x must be finite")
    return values


def _steps(x):
    h = [x[i + 1] - x[i] for i in range(len(x) - 1)]
    if not all(v > 0 for v in h):
        raise ValueError("x must be strictly increasing")
    return h


def _samples(values, shape, dtype):
    if dtype in ("complex64", "complex128"):
        result = _view(list(map(complex, values)), shape, "complex128")
        return result if dtype == "complex128" else result.astype("complex64")
    return floats(values, shape, dtype)


def _restore(data, outer, axis, shape, dtype="float64"):
    # A query replaces the original interpolation axis with all query dimensions.
    out = _samples(data, outer + shape, dtype)
    if not shape or axis == len(outer):
        return out
    axes = list(range(len(outer)))
    return out.transpose(
        axes[:axis] + list(range(len(outer), out.ndim)) + axes[axis:]
    )


def _integral(c, x):
    # Choose the integration constant in each piece to maintain continuity.
    degree = len(c)
    result = [[v / (degree - k) for v in row] for k, row in enumerate(c)]
    constants = []
    value = 0.0
    for i in range(len(x) - 1):
        constants.append(value)
        h = x[i + 1] - x[i]
        delta = 0.0
        for row in result:
            delta = (delta + row[i]) * h
        value += delta
    result.append(constants)
    return result


def _locations(points, knots, stride, extrapolate):
    # Reuse the current or next interval for ordered queries.
    last = len(knots) - 2
    i = 0
    for v in points:
        if extrapolate == "periodic":
            v = knots[0] + (v - knots[0]) % (knots[-1] - knots[0])
        if math.isnan(v) or (
            not extrapolate and not knots[0] <= v <= knots[-1]
        ):
            yield 0, math.nan
            continue
        if not knots[i] <= v < knots[i + 1]:
            if i < last and knots[i + 1] <= v < knots[i + 2]:
                i += 1
            else:
                i = bisect_right(knots, v, 1, last + 1) - 1
        yield i * stride, v - knots[i]


def _evaluate(c, locations, nu):
    # Index the selected intervals in the original coefficient buffer.
    # A query should never need to unpack or differentiate every interval.
    data = c._data
    degree = c.shape[0] - 1
    step = c._strides[0]
    offsets = _offsets(c.shape[2:], c._strides[2:], c._offset)
    values = []
    if degree == 3 and not nu:
        for c3 in offsets:
            c2, c1, c0 = c3 + step, c3 + 2 * step, c3 + 3 * step
            values.extend(
                ((data[c3 + i] * t + data[c2 + i]) * t + data[c1 + i]) * t
                + data[c0 + i]
                for i, t in locations
            )
        return values

    if nu > degree:
        return [
            math.nan if math.isnan(t) else 0.0
            for _ in offsets
            for _, t in locations
        ]
    leading = math.perm(degree, nu)
    factors = [math.perm(k, nu) for k in range(degree - 1, nu - 1, -1)]
    for base in offsets:
        for i, t in locations:
            if math.isnan(t):
                values.append(math.nan)
                continue
            pos = base + i
            value = data[pos] * leading
            for factor in factors:
                pos += step
                value = value * t + data[pos] * factor
            values.append(value)
    return values


def _differentiate(c, n):
    if n >= len(c):
        return [[0.0] * len(c[0])]
    out = []
    for k in range(len(c) - n):
        factor = math.perm(len(c) - 1 - k, n)
        out.append([factor * v for v in c[k]])
    return out


class PPoly:
    """Piecewise polynomial on increasing knots in a local power basis."""

    def __init__(self, c, x, extrapolate=None, axis=0):
        """Construct from consecutive degree and interval axes in c."""
        knots = _knots(x)
        _steps(knots)
        c = numeric_array(c)
        axis = operator.index(axis)
        if not 0 <= axis < c.ndim - 1:
            raise ValueError("Expected adjacent coefficient and interval axes")
        if not c.shape[axis] or c.shape[axis + 1] != len(knots) - 1:
            raise ValueError("Invalid coefficient shape")
        axes = list(range(c.ndim))
        axes[axis : axis + 2] = []
        self._setup(
            knots,
            c.transpose(axis, axis + 1, *axes).astype(
                "complex128" if c.dtype.kind == "c" else "float64"
            ),
            axis,
            extrapolate,
        )

    def _setup(self, knots, c, axis, extrapolate):
        if extrapolate not in (True, False, None, "periodic"):
            raise ValueError("Invalid extrapolation mode")
        self.axis = axis
        self.extrapolate = True if extrapolate is None else extrapolate
        self.x = floats(knots, (len(knots),))
        self.c = c

    def _columns(self):
        # The leading axes are always (degree + 1, number of intervals).
        axes = list(range(2, self.c.ndim))

        rows = batched(
            self.c.transpose(*axes, 0, 1)._flat(), self.c.shape[1], strict=True
        )
        return batched(rows, self.c.shape[0], strict=True)

    def __call__(self, x, nu=0, extrapolate=None):
        """Evaluate the polynomial or its nu-th derivative at the given points."""
        nu = operator.index(nu)
        if nu < 0:
            raise ValueError("nu must be nonnegative")
        points = real_array(x)
        knots = self.x._data
        if extrapolate is None:
            extrapolate = self.extrapolate
        locations = _locations(
            points._flat(), knots, self.c._strides[1], extrapolate
        )
        if self.c.ndim > 2:
            # Only multi-channel outputs need to revisit the same queries.
            locations = list(locations)
        values = _evaluate(self.c, locations, nu)
        return _restore(
            values, self.c.shape[2:], self.axis, points.shape, self.c.dtype
        )

    def derivative(self, nu=1):
        """Return a polynomial differentiated nu times, piece by piece."""
        nu = operator.index(nu)
        if nu < 0:
            return self.antiderivative(-nu)
        columns = (_differentiate(col, nu) for col in self._columns())
        return self._derived(
            columns, max(1, self.c.shape[0] - nu), self.extrapolate
        )

    def antiderivative(self, nu=1):
        """Return a continuous antiderivative vanishing at the first knot."""
        nu = operator.index(nu)
        if nu < 0:
            return self.derivative(-nu)

        def integrate(col):
            for _ in range(nu):
                col = _integral(col, self.x._data)
            return col

        extrapolate = (
            False if self.extrapolate == "periodic" else self.extrapolate
        )
        return self._derived(
            map(integrate, self._columns()), self.c.shape[0] + nu, extrapolate
        )

    def _derived(self, columns, count, extrapolate):
        result = object.__new__(PPoly)
        coeffs = _coefficients(
            columns, self.c.shape[2:], count, self.c.shape[1], self.c.dtype
        )
        result._setup(self.x._data.copy(), coeffs, self.axis, extrapolate)
        return result

    def integrate(self, a, b, extrapolate=None):
        """Integrate over the oriented interval from a to b."""
        if extrapolate is None:
            extrapolate = self.extrapolate
        primitive = self.antiderivative()
        if extrapolate == "periodic":
            start, end = self.x._data[0], self.x._data[-1]
            period = end - start
            count_a, ra = divmod(a - start, period)
            count_b, rb = divmod(b - start, period)
            value = (
                (count_b - count_a) * primitive(end)
                + primitive(start + rb)
                - primitive(start + ra)
            )
        else:
            value = primitive(b, extrapolate=extrapolate) - primitive(
                a, extrapolate=extrapolate
            )
        return numeric_array(value)


def _coefficients(columns, outer, count, intervals, dtype):
    values = [v for col in columns for row in col for v in row]
    c = _samples(values, outer + (count, intervals), dtype)
    return c.transpose(-2, -1, *range(len(outer)))
