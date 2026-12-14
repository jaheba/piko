"""Coordinate, affine and plane transforms using separable B-spline bases."""

import math
import operator
from itertools import batched, product, repeat

from piko.np._array import _view
from piko.science._axis import Vectors, numeric_array, real_array
from piko.science.ndimage._core import (
    dimensions,
    expand,
    finish,
    mode_name,
    target,
)
from piko.science.ndimage._sample import (
    _PAD,
    _filtered,
    _separable,
    _taps,
    _weights,
    convert,
)
from piko.science.ndimage._spline import degree


def _prepare(a, order, mode, cval, pad):
    dtype = "complex128" if a.dtype.kind == "c" else "float64"
    for axis in range(a.ndim):
        rows = Vectors.along(a, axis)
        data = []
        for row in rows:
            data.extend(_filtered(row, order, mode, cval, pad))
        a = rows.restore(data, rows.length + 2 * pad, dtype=dtype)
    return a


def _evaluate(data, strides, plans, cval, axis, base):
    total = 0.0
    for i, w in plans[axis]:
        if i is None:
            total += cval * w
        else:
            position = base + i * strides[axis]
            if axis + 1 == len(strides):
                total += w * data[position]
            else:
                total += w * _evaluate(
                    data, strides, plans, cval, axis + 1, position
                )
    return total


def _cubic_image(a, point):
    # Interior pixels share the same 4-by-4 stencil. Work with strides
    # directly, leaving border mapping to the general sampler.
    y, x = point
    row, col = int(y), int(x)
    dy, dx = a._strides
    data = a._data
    offset = a._offset + (row - 1) * dy + (col - 1) * dx
    left, center, right, outer = _weights(x - col, 3)
    total = 0.0
    for weight in _weights(y - row, 3):
        value = (
            left * data[offset]
            + center * data[offset + dx]
            + right * data[offset + 2 * dx]
            + outer * data[offset + 3 * dx]
        )
        total += weight * value
        offset += dy
    return total


def _sample(a, points, shape, output, order, mode, cval, prefilter):
    dtype = target(a, output, shape=shape)
    if not math.prod(shape) or not a.size:
        return convert(repeat(cval, math.prod(shape)), shape, dtype, output)
    filtering = prefilter and order > 1
    pad = _PAD if filtering and mode in ("nearest", "grid-constant") else 0
    volume = math.prod(n + 2 * pad for n in a.shape)
    if max(volume, (order + 1) ** a.ndim) > max(1_000_000, 8 * a.size):
        # For many short axes the padded volume or stencil can grow
        # exponentially. Collapse axes for one point at a time instead.
        work = "complex128" if a.dtype.kind == "c" else "float64"

        def single(point):
            return _separable(
                a, [(x,) for x in point], work, order, mode, cval, prefilter
            ).item()

        return convert(map(single, points), shape, dtype, output)
    if filtering:
        a = _prepare(a, order, mode, cval, pad)

    cubic = order == 3 and a.ndim == 2

    def evaluate(point):
        if cubic:
            y, x = point[0] + pad, point[1] + pad
            if 1 <= y < a.shape[0] - 2 and 1 <= x < a.shape[1] - 2:
                return _cubic_image(a, (y, x))
        plans = []
        for x, n in zip(point, a.shape):
            taps = _taps(x + pad, n, order, mode)
            if not taps:
                return cval
            plans.append(taps)
        return _evaluate(a._data, a._strides, plans, cval, 0, a._offset)

    return convert(map(evaluate, points), shape, dtype, output)


def map_coordinates(
    input,
    coordinates,
    output=None,
    order=3,
    mode="constant",
    cval=0.0,
    prefilter=True,
):
    """Sample an image at coordinates in the leading coordinate dimension."""
    a = numeric_array(input)
    coords = real_array(coordinates)
    if not a.ndim or coords.ndim < 2 or coords.shape[0] != a.ndim:
        raise RuntimeError("Expected one coordinate array per input dimension")
    mode_name(mode)
    return _sample(
        a,
        Vectors.along(coords, 0),
        coords.shape[1:],
        output,
        degree(order),
        mode,
        cval,
        prefilter,
    )


def _shape(output_shape, a):
    if output_shape is None:
        return a.shape
    shape = tuple(map(operator.index, output_shape))
    if len(shape) != a.ndim or any(n < 0 for n in shape):
        raise ValueError("Invalid output shape")
    return shape


def _grid(shape, matrix, offset):
    # Accumulate from the translation first. At a half-pixel or the
    # edge of the image a one-ulp shift can select a different sample.
    if len(shape) == 2:
        (a, b), (c, d) = matrix
        for i in range(shape[0]):
            r = math.fma(a, i, offset[0])
            t = math.fma(c, i, offset[1])
            for j in range(shape[1]):
                yield math.fma(b, j, r), math.fma(d, j, t)
        return
    for pos in product(*(range(n) for n in shape)):
        coords = []
        for row, v in zip(matrix, offset):
            for coeff, j in zip(row, pos):
                v = math.fma(coeff, j, v)
            coords.append(v)
        yield coords


def affine_transform(
    input,
    matrix,
    offset=0.0,
    output_shape=None,
    output=None,
    order=3,
    mode="constant",
    cval=0.0,
    prefilter=True,
):
    """Sample through a diagonal, square or homogeneous output-to-input map."""
    a = numeric_array(input)
    transform = real_array(matrix)
    n = a.ndim
    if not n:
        raise RuntimeError("Input and output rank must be positive")
    mode_name(mode)
    order = degree(order)
    shape = _shape(output_shape, a)
    if transform.shape == (n,):
        locations = [
            [v + i * k for i in range(length)]
            for v, k, length in zip(
                expand(offset, n), transform._flat(), shape
            )
        ]
        return _separable(a, locations, output, order, mode, cval, prefilter)
    if transform.shape not in ((n, n), (n, n + 1), (n + 1, n + 1)):
        raise RuntimeError("Invalid transformation matrix shape")
    rows = transform.tolist()
    if len(rows) > n and rows.pop() != [0.0] * n + [1.0]:
        raise ValueError("Invalid final homogeneous coordinate")
    if len(rows[0]) > n:
        offset = [row.pop() for row in rows]
    else:
        offset = expand(offset, n)
    points = _grid(shape, rows, offset)
    return _sample(a, points, shape, output, order, mode, cval, prefilter)


def _rotation(angle):
    # Reduce to the nearest quadrant to preserve exact right angles.
    turns = math.floor(abs(angle) / 90 + 0.5) * (1 if angle >= 0 else -1)
    remainder = math.radians(angle - 90 * turns)
    c, s = math.cos(remainder), math.sin(remainder)
    return ((c, s), (-s, c), (-c, -s), (s, -c))[turns % 4]


def rotate(
    input,
    angle,
    axes=(1, 0),
    reshape=True,
    output=None,
    order=3,
    mode="constant",
    cval=0.0,
    prefilter=True,
):
    """Rotate independently in the plane specified by two axes."""
    a = numeric_array(input)
    if a.ndim < 2 or len(axes) != 2:
        raise ValueError("Expected an image with two rotation axes")
    mode_name(mode)
    order = degree(order)
    first, second = sorted(dimensions(tuple(axes), a.ndim))
    height, width = a.shape[first], a.shape[second]
    c, s = _rotation(angle)
    matrix = ((c, s), (-s, c))
    h, w = height, width
    if reshape:
        h = int(abs(c) * height + abs(s) * width + 0.5)
        w = int(abs(s) * height + abs(c) * width + 0.5)
    offset = (
        (height - 1 - (c * (h - 1) + s * (w - 1))) / 2,
        (width - 1 - (-s * (h - 1) + c * (w - 1))) / 2,
    )
    shape = list(a.shape)
    shape[first], shape[second] = h, w
    dtype = target(a, output, shape=tuple(shape))
    if not a.size:
        return convert(
            repeat(cval, math.prod(shape)), tuple(shape), dtype, output
        )
    # A full quarter-turn on an uncropped plane only permutes samples.
    if (prefilter or order < 2) and (
        not s or (not c and (reshape or height == width))
    ):
        order_axes = list(range(a.ndim))
        slices = [slice(None)] * a.ndim
        if not c:
            order_axes[first], order_axes[second] = second, first
        if c < 0 or s > 0:
            slices[first] = slice(None, None, -1)
        if c < 0 or s < 0:
            slices[second] = slice(None, None, -1)
        view = a.transpose(order_axes)[tuple(slices)]
        if dtype == a.dtype:
            return finish(view.copy(), output)
        return convert(view._flat(), tuple(shape), dtype, output)
    if a.ndim == 2:
        return _sample(
            a,
            _grid((h, w), matrix, offset),
            (h, w),
            output,
            order,
            mode,
            cval,
            prefilter,
        )

    permutation = tuple(
        i for i in range(a.ndim) if i not in (first, second)
    ) + (first, second)
    images = a.transpose(permutation)
    data = []
    for row in batched(images._flat(), height * width, strict=True):
        image = _view(row, (height, width), a.dtype)
        plane = _sample(
            image,
            _grid((h, w), matrix, offset),
            (h, w),
            dtype,
            order,
            mode,
            cval,
            prefilter,
        )
        data.extend(plane._flat())
    result = _view(data, images.shape[:-2] + (h, w), dtype)
    inverse = tuple(permutation.index(i) for i in range(a.ndim))
    return finish(result.transpose(inverse), output)
