"""Multilinear and nearest-neighbor interpolation on rectilinear grids."""

import math
from bisect import bisect_right
from itertools import pairwise

from piko.np._array import _broadcast_shape
from piko.science._axis import Vectors, numeric_array, real_array

from piko import np


def coordinates(xi, ndim):
    """Visit query points from a final coordinate axis or broadcast tuple."""
    if isinstance(xi, tuple) and len(xi) == ndim:
        arrays = [real_array(a) for a in xi]
        shape = _broadcast_shape(*arrays)
        return shape, zip(*(a._broadcast(shape) for a in arrays), strict=True)
    a = real_array(xi)
    if a.ndim == 1 and ndim == 1:
        return a.shape, zip(a._flat())
    if not a.ndim or a.shape[-1] != ndim:
        raise ValueError(
            "The last dimension must match the number of grid axes"
        )
    return a.shape[:-1] or (1,), Vectors(a, -1)


def _grid(points, values):
    if not points or len(points) > values.ndim:
        raise ValueError("Expected one grid per leading dimension of values")
    axes = []
    slices = []
    for i, axis in enumerate(points):
        a = real_array(axis)
        if a.ndim != 1 or not a.size or a.size != values.shape[i]:
            raise ValueError(
                "Each grid must be a nonempty vector matching values"
            )
        row = tuple(map(float, a._flat()))
        if not all(map(math.isfinite, row)):
            raise ValueError("Grid coordinates must be finite")
        descending = row[-1] < row[0]
        if descending:
            row = row[::-1]
        if any(x >= y for x, y in pairwise(row)):
            raise ValueError("Grid coordinates must be strictly monotone")
        axes.append(row)
        slices.append(slice(None, None, -1 if descending else 1))
    # Pack once so each payload occupies a single contiguous block.
    if values.dtype.kind not in "fc":
        values = values.astype("float64")
    return tuple(axes), values[tuple(slices)].copy()


def _method(method):
    if method not in ("linear", "nearest"):
        raise ValueError("Expected method='linear' or 'nearest'")
    return method


def _locate(grid, point, strides, nearest):
    base = 0
    steps = []
    for knots, x, stride in zip(grid, point, strides):
        if len(knots) == 1:
            continue
        # Searching only interior knots selects the outermost interval
        # on either side for extrapolation.
        i = bisect_right(knots, x, 1, len(knots) - 1) - 1
        fraction = (x - knots[i]) / (knots[i + 1] - knots[i])
        if nearest:
            i += fraction > 0.5
        else:
            steps.append((stride, fraction))
        base += i * stride
    return base, steps


def _scalar(data, base, steps):
    # Avoid building a corner list for scalar line, image and volume data.
    stride, t = steps[0]
    if len(steps) == 1:
        return (1 - t) * data[base] + t * data[base + stride]
    other, u = steps[1]
    if len(steps) == 2:
        low = (1 - u) * data[base] + u * data[base + other]
        high = (1 - u) * data[base + stride] + u * data[base + stride + other]
        return (1 - t) * low + t * high
    rest = steps[1:]
    return (1 - t) * _scalar(data, base, rest) + t * _scalar(
        data, base + stride, rest
    )


def _linear(data, base, steps, width):
    # Compute weights once per corner, reusing them across output channels.
    corners = [(base, 1.0)]
    for stride, t in steps:
        corners = [
            pair
            for offset, w in corners
            for pair in ((offset, w * (1 - t)), (offset + stride, w * t))
        ]
    return [sum(data[i + j] * w for i, w in corners) for j in range(width)]


class RegularGridInterpolator:
    """Interpolate scalar or array samples on strictly monotone coordinate grids."""

    def __init__(
        self,
        points,
        values,
        method="linear",
        bounds_error=True,
        fill_value=math.nan,
        *,
        solver=None,
        solver_args=None,
    ):
        """Store ascending grids and values with any trailing sample dimensions."""
        self.method = _method(method)
        if solver is not None or solver_args is not None:
            raise ValueError(
                "Linear and nearest interpolation do not use a solver"
            )
        self._axes, self.values = _grid(tuple(points), numeric_array(values))
        self.grid = tuple(np.asarray(g) for g in self._axes)
        self.bounds_error = bounds_error
        self.fill_value = fill_value
        if fill_value is not None:
            fill = numeric_array(fill_value)
            if fill.ndim or (
                fill.dtype.kind == "c" and self.values.dtype.kind != "c"
            ):
                raise ValueError("Expected a compatible scalar fill value")
            self.fill_value = fill.item()

    def __call__(self, xi, method=None, *, nu=None):
        """Evaluate at points with coordinates on the last axis or in a tuple."""
        if nu is not None:
            raise ValueError("Derivatives require a spline method")
        nearest = (
            self.method if method is None else _method(method)
        ) == "nearest"
        grid = self._axes
        shape, rows = coordinates(xi, len(grid))
        a = self.values
        tail = a.shape[len(grid) :]
        width = math.prod(tail)
        data = a._data
        output = []
        for point in rows:
            if any(
                not axis[0] <= x <= axis[-1] for axis, x in zip(grid, point)
            ):
                if self.bounds_error:
                    raise ValueError("Query outside the interpolation grid")
                if any(map(math.isnan, point)):
                    output.extend([math.nan] * width)
                    continue
                if self.fill_value is not None:
                    output.extend([self.fill_value] * width)
                    continue
            base, steps = _locate(grid, point, a._strides, nearest)
            if nearest or not steps:
                output.extend(data[base : base + width])
            elif width == 1:
                output.append(_scalar(data, base, steps))
            else:
                output.extend(_linear(data, base, steps, width))
        dtype = "complex128" if a.dtype.kind == "c" else "float64"
        return np.asarray(output, dtype=a.dtype if nearest else dtype).reshape(
            shape + tail
        )


def interpn(
    points, values, xi, method="linear", bounds_error=True, fill_value=math.nan
):
    """Interpolate at xi on a rectilinear grid with linear or nearest weights."""
    return RegularGridInterpolator(
        points, values, method, bounds_error, fill_value
    )(xi)
