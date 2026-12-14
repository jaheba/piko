"""Linear-time moving means and extrema along selected axes."""

import operator
from collections import deque

from piko.science._axis import numeric_array, real_array
from piko.science.ndimage._core import (
    anchor,
    dimensions,
    expand,
    extension,
    index,
    mode_name,
    passes,
    target,
)
from piko.science.ndimage._region import ranked


def _long_average(n, size, left, mode, cval):
    # A very wide window need not allocate an equally wide padded row.
    # Count full periods in the first window and update just the two edges.
    right = size - left
    if mode in ("nearest", "constant"):

        def initial(row):
            a, b = (row[0], row[-1]) if mode == "nearest" else (cval, cval)
            return left * a + sum(row[:right]) + max(0, right - n) * b
    else:
        period = (
            n
            if mode == "wrap"
            else 2 * n
            if mode == "reflect"
            else max(1, 2 * n - 2)
        )
        cycles, tail = divmod(size, period)
        remaining = tuple(index(i - left, n, mode) for i in range(tail))

        def initial(row):
            total = sum(row)
            if mode == "reflect":
                total *= 2
            elif mode == "mirror" and n > 1:
                total += sum(row[1:-1])
            return cycles * total + sum(map(row.__getitem__, remaining))

    shifts = [
        (index(i - left, n, mode), index(i + right, n, mode))
        for i in range(n - 1)
    ]

    def average(row):
        total = initial(row)
        yield total / size
        for i, j in shifts:
            total += (row[j] if j is not None else cval) - (
                row[i] if i is not None else cval
            )
            yield total / size

    return average


def _window(length, size, origin, mode, cval, method):
    size = operator.index(size)
    left = anchor(size, origin)
    mode = mode_name(mode)
    if not length:
        return None
    if method == "mean" and size > 4 * length:
        return _long_average(length, size, left, mode, cval)
    right = size - left - 1
    if method != "mean" and size > 2 * length:
        if mode not in ("nearest", "constant"):
            reduce = max if method == "max" else min
            return lambda row: (reduce(row),) * length
        left, right = min(left, length), min(right, length)
        size = left + right + 1
    pad = extension(length, left, right, mode, cval)
    if method == "mean":

        def average(row):
            values = pad(row)
            total = sum(values[:size])
            yield total / size
            for i in range(length - 1):
                total += values[i + size] - values[i]
                yield total / size

        return average

    better = operator.ge if method == "max" else operator.le

    def extrema(row):
        values = pad(row)
        candidates = deque()
        for i, v in enumerate(values):
            if candidates and candidates[0] <= i - size:
                candidates.popleft()
            while candidates and better(v, values[candidates[-1]]):
                candidates.pop()
            candidates.append(i)
            if i >= size - 1:
                yield values[candidates[0]]

    return extrema


def _moving(a, size, axes, output, mode, cval, origin, method, one):
    data = numeric_array(a) if method == "mean" else real_array(a)
    dtype = target(data, output)
    selected = dimensions(axes, data.ndim)
    count = len(selected)
    kernels = []
    for axis, width, shift, border in zip(
        selected,
        expand(size, count),
        expand(origin, count),
        expand(mode, count),
    ):
        if not one and width <= 1:
            kernels.append(None)
        else:
            kernels.append(
                _window(data.shape[axis], width, shift, border, cval, method)
            )
    return passes(data, selected, dtype, output, kernels)


def uniform_filter1d(
    input, size, axis=-1, output=None, mode="reflect", cval=0.0, origin=0
):
    """Compute a moving mean along one axis."""
    return _moving(
        input, size, (axis,), output, mode, cval, origin, "mean", True
    )


def uniform_filter(
    input,
    size=3,
    output=None,
    mode="reflect",
    cval=0.0,
    origin=0,
    *,
    axes=None,
):
    """Average over a rectangular neighborhood by successive line filters."""
    return _moving(
        input, size, axes, output, mode, cval, origin, "mean", False
    )


def minimum_filter1d(
    input, size, axis=-1, output=None, mode="reflect", cval=0.0, origin=0
):
    """Return sliding minima in linear time along one axis."""
    return _moving(
        input, size, (axis,), output, mode, cval, origin, "min", True
    )


def maximum_filter1d(
    input, size, axis=-1, output=None, mode="reflect", cval=0.0, origin=0
):
    """Return sliding maxima in linear time along one axis."""
    return _moving(
        input, size, (axis,), output, mode, cval, origin, "max", True
    )


def _extreme(input, size, footprint, output, mode, cval, origin, axes, method):
    if footprint is not None:
        return ranked(
            input, size, footprint, output, mode, cval, origin, axes, method
        )
    if size is None:
        raise RuntimeError("No footprint or filter size provided")
    return _moving(
        input, size, axes, output, mode, cval, origin, method, False
    )


def minimum_filter(
    input,
    size=None,
    footprint=None,
    output=None,
    mode="reflect",
    cval=0.0,
    origin=0,
    *,
    axes=None,
):
    """Return minima over a neighborhood."""
    return _extreme(
        input, size, footprint, output, mode, cval, origin, axes, "min"
    )


def maximum_filter(
    input,
    size=None,
    footprint=None,
    output=None,
    mode="reflect",
    cval=0.0,
    origin=0,
    *,
    axes=None,
):
    """Return maxima over a neighborhood."""
    return _extreme(
        input, size, footprint, output, mode, cval, origin, axes, "max"
    )
