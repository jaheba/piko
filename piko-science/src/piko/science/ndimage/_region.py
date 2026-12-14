"""Multidimensional kernels with bounded caching of border offsets."""

import math
import operator
import warnings
from bisect import bisect_left, insort
from functools import lru_cache
from itertools import product

from piko.science._axis import numeric_array, real_array
from piko.science.ndimage._core import (
    anchor,
    cast,
    dimensions,
    expand,
    extension,
    finish,
    index,
    mode_name,
    passes,
    target,
)
from piko.science.ndimage._linear import kernel


def _neighborhoods(a, axes, shape, centers, positions, mode, cval):
    # Pixels away from a border have identical relative offsets, even in
    # transposed or reversed views. Cache just one such map for the interior
    # and a bounded number for the faces and corners.
    strides = [a._strides[i] for i in axes]
    lengths = [a.shape[i] for i in axes]
    coordinates = [(0,) * n for n in a.shape]
    for axis, n, width, left in zip(axes, lengths, shape, centers):
        stop = n - (width - left - 1)
        coordinates[axis] = tuple(
            left if left <= i < stop else i for i in range(n)
        )

    @lru_cache(maxsize=max(1, 8192 // max(1, len(positions))))
    def offsets(region):
        maps = []
        for axis, n, width, left, stride in zip(
            axes, lengths, shape, centers, strides
        ):
            i = region[axis]
            coords = (index(i + j - left, n, mode) for j in range(width))
            maps.append(
                [None if k is None else (k - i) * stride for k in coords]
            )
        result = []
        for pos in positions:
            delta = 0
            for values, k in zip(maps, pos):
                if values[k] is None:
                    delta = None
                    break
                delta += values[k]
            result.append(delta)
        return tuple(result)

    data = a._data
    for base, region in zip(a._indices(), product(*coordinates)):
        steps = offsets(region)
        if mode == "constant":
            yield [cval if d is None else data[base + d] for d in steps]
        else:
            yield [data[base + d] for d in steps]


def _grid(shape):
    return product(*(range(n) for n in shape))


def _layout(axes, shape, origin):
    # Footprint dimensions are stored in array order. Origin entries
    # follow the user's axis order.
    shifts = dict(zip(axes, expand(origin, len(axes))))
    ordered = tuple(sorted(axes))
    centers = tuple(anchor(n, shifts[axis]) for axis, n in zip(ordered, shape))
    return ordered, centers


def _weighted(input, weights, output, mode, cval, origin, axes, reverse):
    a = numeric_array(input)
    w = numeric_array(weights)
    selected = dimensions(axes, a.ndim)
    if w.ndim != len(selected) or not w.size:
        raise RuntimeError("Kernel dimensions must match the filtered axes")
    dtype = target(a, output, w.dtype.kind == "c")
    border = mode_name(mode)
    if w.ndim == 1:
        axis = selected[0]
        (shift,) = expand(origin, 1)
        fn = kernel(
            a.shape[axis], tuple(w._flat()), shift, border, cval, reverse
        )
        return passes(a, selected, dtype, output, [fn])
    ordered, centers = _layout(selected, w.shape, origin)
    values = tuple(w._flat())
    if reverse:
        values = values[::-1]
        centers = tuple(n - 1 - c for n, c in zip(w.shape, centers))
    elif w.dtype.kind == "c":
        values = tuple(v.conjugate() for v in values)
    positions, taps = [], []
    for pos, v in zip(_grid(w.shape), values):
        if v:
            positions.append(pos)
            taps.append(v)
    windows = _neighborhoods(
        a, ordered, w.shape, centers, positions, border, cval
    )
    result = cast((math.sumprod(row, taps) for row in windows), a.shape, dtype)
    return finish(result, output)


def convolve(
    input,
    weights,
    output=None,
    mode="reflect",
    cval=0.0,
    origin=0,
    *,
    axes=None,
):
    """Convolve selected axes with a multidimensional kernel."""
    return _weighted(input, weights, output, mode, cval, origin, axes, True)


def correlate(
    input,
    weights,
    output=None,
    mode="reflect",
    cval=0.0,
    origin=0,
    *,
    axes=None,
):
    """Correlate selected axes with a multidimensional kernel."""
    return _weighted(input, weights, output, mode, cval, origin, axes, False)


def _sliding_rank(length, width, center, rank, mode, cval):
    if not length:
        return None
    pad = extension(length, center, width - 1 - center, mode, cval)

    def select(row):
        values = pad(row)
        window = sorted(values[:width])
        yield window[rank]
        for i in range(length - 1):
            old, new = values[i], values[i + width]
            if old != new:
                window.pop(bisect_left(window, old))
                insort(window, new)
            yield window[rank]

    return select


def _order(method, requested, count):
    if method == "median":
        return count // 2
    if method == "min":
        return 0
    if method == "max":
        return count - 1
    if method == "percentile":
        if not -100 <= requested <= 100:
            raise RuntimeError("Invalid percentile")
        if requested < 0:
            requested += 100
        return min(count - 1, int(count * requested / 100))
    rank = operator.index(requested)
    if not -count <= rank < count:
        raise RuntimeError("Rank not within filter footprint size")
    return rank % count


def ranked(
    input,
    size,
    footprint,
    output,
    mode,
    cval,
    origin,
    axes,
    method,
    requested=None,
):
    a = real_array(input)
    selected = dimensions(axes, a.ndim)
    dtype = target(a, output)
    border = mode_name(mode)
    if footprint is not None:
        if size is not None:
            warnings.warn(
                "Ignoring size because footprint is set",
                UserWarning,
                stacklevel=3,
            )
        mask = real_array(footprint)
        if mask.ndim != len(selected):
            raise RuntimeError(
                "Footprint dimensions must match the filtered axes"
            )
        shape = mask.shape
        positions = [
            pos for pos, used in zip(_grid(shape), mask._flat()) if used
        ]
        count = len(positions)
    elif size is not None:
        shape = tuple(map(operator.index, expand(size, len(selected))))
        positions = None
        count = math.prod(shape)
    else:
        raise RuntimeError("No footprint or filter size provided")
    if not count:
        raise ValueError("Empty filter footprint")
    ordered, centers = _layout(selected, shape, origin)
    rank = _order(method, requested, count)
    if len(shape) == 1 and count == shape[0]:
        fn = _sliding_rank(
            a.shape[ordered[0]], count, centers[0], rank, border, cval
        )
        return passes(a, ordered, dtype, output, [fn])
    if positions is None:
        positions = list(_grid(shape))
    windows = _neighborhoods(
        a, ordered, shape, centers, positions, border, cval
    )
    if rank == 0:
        data = map(min, windows)
    elif rank == count - 1:
        data = map(max, windows)
    else:
        data = (sorted(row)[rank] for row in windows)
    return finish(cast(data, a.shape, dtype), output)


def rank_filter(
    input,
    rank,
    size=None,
    footprint=None,
    output=None,
    mode="reflect",
    cval=0.0,
    origin=0,
    *,
    axes=None,
):
    """Select a zero-based order statistic in each neighborhood."""
    return ranked(
        input, size, footprint, output, mode, cval, origin, axes, "rank", rank
    )


def median_filter(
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
    """Select the upper middle sample in each neighborhood."""
    return ranked(
        input, size, footprint, output, mode, cval, origin, axes, "median"
    )


def percentile_filter(
    input,
    percentile,
    size=None,
    footprint=None,
    output=None,
    mode="reflect",
    cval=0.0,
    origin=0,
    *,
    axes=None,
):
    """Select a neighborhood sample by percentile without interpolation."""
    return ranked(
        input,
        size,
        footprint,
        output,
        mode,
        cval,
        origin,
        axes,
        "percentile",
        percentile,
    )
