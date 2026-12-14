"""B-spline evaluation, refinement and calculus in the local basis."""

import math
import operator
from bisect import bisect_right
from itertools import pairwise

from piko.np._array import _axis_index, _view
from piko.science._axis import floats, numeric_array, real_array
from piko.science.interpolate._polynomial import _knots


def _validate(t, k):
    k = operator.index(k)
    if k < 0 or len(t) < 2 * (k + 1):
        raise ValueError("Too few knots for the spline degree")
    n = len(t) - k - 1
    if not t[k] < t[n] or any(a > b for a, b in pairwise(t)):
        raise ValueError(
            "Expected nondecreasing knots with a nonempty base interval"
        )
    return n


def _basis(t, k, i, x, nu=0):
    """Return all active basis weights on span i, including repeated knots."""
    # Starting with one degree-zero function, split each contribution
    # between adjacent functions. For derivatives the final nu steps use
    # the differentiated recurrence and avoid finite differences.
    if nu > k:
        return [0.0] * (k + 1)
    weights = [1.0] + [0.0] * k
    for degree in range(1, k + 1):
        carry = 0.0
        derivative = degree > k - nu
        for j in range(degree):
            left = t[i + 1 + j - degree]
            right = t[i + 1 + j]
            if right == left:
                weights[j] = carry
                carry = 0.0
                continue
            ratio = weights[j] / (right - left)
            if derivative:
                weights[j] = carry - degree * ratio
                carry = degree * ratio
            else:
                weights[j] = carry + (right - x) * ratio
                carry = (x - left) * ratio
        weights[degree] = carry
    return weights


def _cubic(t, i, x):
    # Unroll the six local basis splits for the common cubic case. Every
    # denominator spans the selected knot interval, so repetitions outside
    # a nonempty interval do not require individual zero tests.
    a, b, c, d, e, f = t[i - 2 : i + 4]
    if c == d:
        return _basis(t, 3, i, x)
    low = d - x
    high = x - c
    left = low / (d - c) / (d - b)
    right = high / (d - c) / (e - c)
    first = low * left / (d - a)
    middle = ((x - b) * left + (e - x) * right) / (e - b)
    last = high * right / (f - c)
    return [
        low * first,
        (x - a) * first + (e - x) * middle,
        (x - b) * middle + (f - x) * last,
        high * last,
    ]


def _rows(points, t, k, mode, nu=0):
    n = len(t) - k - 1
    start, stop = t[k], t[n]
    cubic = k == 3 and nu == 0
    i = k
    for x in points:
        if mode == "periodic":
            x = start + (x - start) % (stop - start)
        if math.isnan(x) or (not mode and not start <= x <= stop):
            yield -1, None
            continue
        # Ordered sites usually stay in the current span or advance one.
        if not t[i] <= x < t[i + 1]:
            if i + 1 < n and t[i + 1] <= x < t[i + 2]:
                i += 1
            else:
                i = bisect_right(t, x, k + 1, n) - 1
        yield i - k, _cubic(t, i, x) if cubic else _basis(t, k, i, x, nu)


def _coefficients(a, axis):
    axis = _axis_index(axis, a.ndim)
    dims = list(range(a.ndim))
    dims.pop(axis)
    target = "complex128" if a.dtype.kind == "c" else "float64"
    c = a.transpose(axis, *dims)
    if c.dtype != target:
        c = c.astype(target)
    elif not c._contiguous():
        c = c.copy()
    return c, axis


def _raw(a):
    if a._contiguous() and not a._offset and a.size == len(a._data):
        return a._data
    return list(a._flat())


class BSpline:
    """A spline in the B-spline basis with a nondecreasing knot vector."""

    def __init__(self, t, c, k, extrapolate=True, axis=0):
        """Construct from knots, coefficients and a nonnegative degree."""
        t = _knots(t)
        self.k = operator.index(k)
        n = _validate(t, self.k)
        self.c, self.axis = _coefficients(numeric_array(c), axis)
        if self.c.shape[0] < n:
            raise ValueError("Too few coefficients for the knot vector")
        self.t = floats(t, (len(t),))
        self.extrapolate = (
            extrapolate if extrapolate == "periodic" else bool(extrapolate)
        )

    @classmethod
    def construct_fast(cls, t, c, k, extrapolate=True, axis=0):
        """Wrap validated arrays with the coefficient dimension already first."""
        obj = object.__new__(cls)
        obj.t = t
        obj.c = c
        obj.k = k
        obj.axis = axis
        obj.extrapolate = extrapolate
        return obj

    @property
    def tck(self):
        """Return the knots, coefficients and degree."""
        return self.t, self.c, self.k

    @classmethod
    def basis_element(cls, t, extrapolate=True):
        """Construct one basis function supported on the given knots."""
        knots = _knots(t)
        k = len(knots) - 2
        t = [knots[0] - 1.0] * k + knots + [knots[-1] + 1.0] * k
        c = [0.0] * len(t)
        c[k] = 1.0
        return cls(t, c, k, extrapolate)

    @classmethod
    def design_matrix(cls, x, t, k, extrapolate=False):
        """Return a CSR matrix containing the k+1 local weights per point."""
        from piko.science.sparse._arrays import _make
        from piko.science.sparse._storage import index_dtype

        t = _knots(t)
        k = operator.index(k)
        n = _validate(t, k)
        x = real_array(x)
        if x.ndim != 1:
            raise ValueError("Expected a query vector")
        values, indices = [], []
        for start, row in _rows(x._flat(), t, k, extrapolate):
            if start < 0:
                raise ValueError("Query outside spline base interval")
            values.extend(row)
            indices.extend(range(start, start + k + 1))
        shape = (x.size, n)
        size = (len(values),)
        dtype = index_dtype(shape, nnz=len(values))
        ptr = list(range(0, len(values) + 1, k + 1))
        parts = _view(indices, size, dtype), _view(ptr, (x.size + 1,), dtype)
        return _make("csr", shape, _view(values, size, "float64"), parts)

    def __call__(self, x, nu=0, extrapolate=None):
        """Evaluate the spline or a nonnegative derivative at arbitrary points."""
        nu = operator.index(nu)
        if nu < 0:
            raise ValueError("Expected a nonnegative derivative order")
        mode = self.extrapolate if extrapolate is None else extrapolate
        points = real_array(x)
        c = _raw(self.c)
        outer = self.c.shape[1:]
        width = math.prod(outer)
        output = []
        rows = _rows(points._flat(), _raw(self.t), self.k, mode, nu)
        nan = (
            complex(math.nan, math.nan)
            if self.c.dtype.kind == "c"
            else math.nan
        )
        if width == 1:
            count = self.k + 1
            for i, weights in rows:
                output.append(
                    nan if i < 0 else math.sumprod(weights, c[i : i + count])
                )
        else:
            for i, weights in rows:
                if i < 0:
                    output.extend([nan] * width)
                    continue
                result = [0.0] * width
                for j, w in enumerate(weights, i):
                    base = j * width
                    for r in range(width):
                        result[r] += w * c[base + r]
                output.extend(result)
        out = _view(output, points.shape + outer, self.c.dtype)
        if self.axis and points.ndim:
            dims = list(range(points.ndim, out.ndim))
            return out.transpose(
                dims[: self.axis]
                + list(range(points.ndim))
                + dims[self.axis :]
            )
        return out

    def _new(self, t, values, k, mode):
        c = _view(values, (len(t),) + self.c.shape[1:], self.c.dtype)
        return self.construct_fast(floats(t, (len(t),)), c, k, mode, self.axis)

    def derivative(self, nu=1):
        """Differentiate coefficients, reducing the degree by nu."""
        nu = operator.index(nu)
        if nu < 0:
            return self.antiderivative(-nu)
        if nu > self.k:
            raise ValueError("Derivative order exceeds spline degree")
        t, c, k = _raw(self.t), _raw(self.c), self.k
        width = math.prod(self.c.shape[1:])
        for _ in range(nu):
            diff = []
            for i in range(len(t) - k - 2):
                den = t[i + k + 1] - t[i + 1]
                if not den:
                    raise ValueError(
                        "Repeated internal knots prevent differentiation"
                    )
                for j in range(i * width, (i + 1) * width):
                    diff.append((c[j + width] - c[j]) * k / den)
            c, t, k = diff, t[1:-1], k - 1
        size = (len(t) - k - 1) * width
        c = c[:size] + [0j if self.c.dtype.kind == "c" else 0.0] * (
            width * (k + 1)
        )
        return self._new(t.copy(), c, k, self.extrapolate)

    def antiderivative(self, nu=1):
        """Integrate coefficients and raise the degree by nu."""
        nu = operator.index(nu)
        if nu < 0:
            return self.derivative(-nu)
        if nu == 0:
            result = self.derivative(0)
            if self.extrapolate == "periodic":
                result.extrapolate = False
            return result
        t, c, k = _raw(self.t), _raw(self.c), self.k
        width = math.prod(self.c.shape[1:])
        for _ in range(nu):
            values = [0j if self.c.dtype.kind == "c" else 0.0] * width
            for i in range(len(t) - k - 1):
                scale = (t[i + k + 1] - t[i]) / (k + 1)
                for j in range(i * width, (i + 1) * width):
                    values.append(values[j] + scale * c[j])
            c, t, k = values, [t[0], *t, t[-1]], k + 1
        c.extend(c[-width:] * (k + 1))
        mode = False if self.extrapolate == "periodic" else self.extrapolate
        return self._new(t, c, k, mode)

    def integrate(self, a, b, extrapolate=None):
        """Integrate over an interval, respecting periodic or zero extension."""
        mode = self.extrapolate if extrapolate is None else extrapolate
        a, b = float(a), float(b)
        knots = _raw(self.t)
        left, right = knots[self.k], knots[-self.k - 1]
        primitive = self.antiderivative()
        if mode == "periodic":
            period = right - left
            ca, ra = divmod(a - left, period)
            cb, rb = divmod(b - left, period)
            values = primitive(
                [left, right, left + ra, left + rb], extrapolate=True
            )
            result = _difference(values, self.axis, 0, 1) * (
                cb - ca
            ) + _difference(values, self.axis, 2, 3)
        else:
            if not mode:
                # The scalar integral is zero on a disjoint interval. SciPy's
                # vector-valued path reports an out-of-domain primitive.
                if self.c.ndim > 1 and (max(a, b) < left or min(a, b) > right):
                    return numeric_array(primitive(a, extrapolate=False))
                a = min(right, max(left, a))
                b = min(right, max(left, b))
            result = _difference(
                primitive([a, b], extrapolate=True), self.axis, 0, 1
            )
        return numeric_array(result)

    def insert_knot(self, x, m=1):
        """Insert a knot m times while preserving the represented curve."""
        x, m = float(x), operator.index(m)
        t, c, k = _raw(self.t), _raw(self.c), self.k
        if m < 1 or not t[k] <= x <= t[-k - 1]:
            raise ValueError(
                "Expected a positive multiplicity and knot inside the base interval"
            )
        if self.extrapolate == "periodic":
            raise NotImplementedError("Periodic knot insertion is unsupported")
        width = math.prod(self.c.shape[1:])
        for _ in range(m):
            i = bisect_right(t, x, k + 1, len(t) - k - 1) - 1
            values = c[: (i - k + 1) * width]
            for j in range(i - k + 1, i + 1):
                denom = t[j + k] - t[j]
                alpha = (x - t[j]) / denom if denom else 0.0
                for p in range(j * width, (j + 1) * width):
                    values.append((1.0 - alpha) * c[p - width] + alpha * c[p])
            values.extend(c[i * width :])
            c, t = values, [*t[: i + 1], x, *t[i + 1 :]]
        shape = (self.c.shape[0] + m,) + self.c.shape[1:]
        return self.construct_fast(
            floats(t, (len(t),)),
            _view(c, shape, self.c.dtype),
            k,
            self.extrapolate,
            self.axis,
        )


def _difference(values, axis, i, j):
    key = (slice(None),) * axis
    return values[(*key, j)] - values[(*key, i)]
