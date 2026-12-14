"""One-dimensional interpolation with configurable out-of-bounds values."""

import math
from bisect import bisect_left, bisect_right
from itertools import pairwise

from piko.np._array import _offsets
from piko.science._axis import Vectors, floats, numeric_array, real_array
from piko.science.interpolate._polynomial import _knots, _restore, _steps
from piko.science.interpolate._splines import CubicSpline


class interp1d:
    """Interpolate data along a single axis, sorting the knots by default."""

    def __init__(
        self,
        x,
        y,
        kind="linear",
        axis=-1,
        copy=True,
        bounds_error=None,
        fill_value=math.nan,
        assume_sorted=False,
    ):
        """Construct a linear, nearest, stepwise or cubic interpolator."""
        kind = {0: "zero", 1: "slinear", 3: "cubic"}.get(kind, kind)
        if kind not in (
            "linear",
            "slinear",
            "nearest",
            "nearest-up",
            "previous",
            "next",
            "zero",
            "cubic",
        ):
            raise NotImplementedError(
                f"Unsupported interpolation kind {kind!r}"
            )
        knots = _knots(x)
        a = numeric_array(y)
        if a.dtype.kind not in "fc":
            a = a.astype("float64")
        vectors = Vectors.along(a, axis)
        if vectors.length != len(knots):
            raise ValueError(
                "x and y arrays must be equal in length along interpolation axis"
            )
        if not assume_sorted and any(u > v for u, v in pairwise(knots)):
            order = sorted(range(len(knots)), key=knots.__getitem__)
            knots = [knots[i] for i in order]
            data = [row[i] for row in vectors for i in order]
            a = vectors.restore(data, len(knots), dtype=a.dtype)
        elif copy:
            a = a.copy()
        _steps(knots)
        self.x = floats(knots, (len(knots),))
        self.y = a
        self.axis = vectors.axis
        self._outer = vectors.outer
        self._kind = kind
        if kind in ("nearest", "nearest-up"):
            self._midpoints = [a / 2 + b / 2 for a, b in pairwise(knots)]
        if kind == "cubic":
            if len(knots) < 4:
                raise ValueError(
                    "Cubic interpolation requires at least four points"
                )
            self._spline = CubicSpline(knots, a, axis=self.axis)
        self.bounds_error = bounds_error
        self.fill_value = fill_value

    @property
    def fill_value(self):
        """Value or (below, above) pair used outside the knot range."""
        return self._fill

    @fill_value.setter
    def fill_value(self, value):
        if isinstance(value, str) and value == "extrapolate":
            if self.bounds_error:
                raise ValueError(
                    "Cannot extrapolate and raise at the same time"
                )
            self.bounds_error = False
            self._outside = None
        else:
            lo, hi = (
                value
                if isinstance(value, tuple) and len(value) == 2
                else (value, value)
            )
            # Each side broadcasts across all non-interpolated axes.
            cast = complex if self.y.dtype.kind == "c" else float
            self._outside = tuple(
                list(map(cast, numeric_array(side)._broadcast(self._outer)))
                for side in (lo, hi)
            )
            if self.bounds_error is None:
                self.bounds_error = True
        self._fill = value

    def __call__(self, x):
        """Evaluate at new coordinates, preserving all other dimensions."""
        points = real_array(x)
        knots = self.x._data
        kind = self._kind
        last = len(knots) - 1
        if kind in ("nearest", "nearest-up"):
            search = bisect_left if kind == "nearest" else bisect_right
        indices, weights, overrides = [], [], []
        for j, t in enumerate(points._flat()):
            below, above = t < knots[0], t > knots[-1]
            if below or above:
                if self.bounds_error:
                    raise ValueError(
                        "A value in x_new is outside the interpolation range"
                    )
                if self._outside is not None:
                    overrides.append((j, self._outside[int(above)]))
                elif (below and kind == "previous") or (
                    above and kind == "next"
                ):
                    overrides.append((j, None))
            if kind in ("linear", "slinear"):
                i = bisect_right(knots, t, 1, last) - 1
                indices.append(i)
                left, right = knots[i], knots[i + 1]
                width = right - left
                if math.isinf(width):
                    weights.append((t / 2 - left / 2) / (right / 2 - left / 2))
                else:
                    weights.append((t - left) / width)
            elif kind in ("nearest", "nearest-up"):
                indices.append(search(self._midpoints, t))
            elif kind == "next":
                indices.append(min(last, bisect_left(knots, t)))
            elif kind != "cubic":
                indices.append(max(0, bisect_right(knots, t) - 1))

        if kind == "cubic":
            result = self._spline(points)
            if not overrides:
                return result
            # PPoly evaluates whole query blocks before restoring axis order.
            outer = self.y.size // len(knots)
            for i in range(outer):
                for j, value in overrides:
                    result._data[i * points.size + j] = value[i]
            return result
        data = []
        vectors = Vectors.along(self.y, self.axis)
        # Gather only the selected samples. Iterating over entire rows
        # would copy every knot even for a single query.
        source = vectors.array
        samples = source._data
        stride = source._strides[-1]
        offsets = _offsets(vectors.outer, source._strides[:-1], source._offset)
        for column, offset in enumerate(offsets):
            if kind in ("linear", "slinear"):
                values = []
                for i, w in zip(indices, weights):
                    pos = offset + i * stride
                    a, b = samples[pos], samples[pos + stride]
                    if w == 0:
                        values.append(a)
                    elif w == 1:
                        values.append(b)
                    elif 0 < w < 1:
                        values.append((1 - w) * a + w * b)
                    else:
                        values.append(a + w * (b - a))
            else:
                values = [samples[offset + i * stride] for i in indices]
            for j, value in overrides:
                values[j] = math.nan if value is None else value[column]
            data.extend(values)
        dtype = self.y.dtype
        if kind in ("linear", "slinear", "zero"):
            dtype = "complex128" if dtype.kind == "c" else "float64"
        return _restore(data, vectors.outer, self.axis, points.shape, dtype)
