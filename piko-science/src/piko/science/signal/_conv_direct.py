"""Sliding inner products for direct, integer-safe array convolution."""

import math
from itertools import batched, product

from piko.np._array import _result, _strides
from piko.science.signal._conv_shape import Window, inputs

from piko import np


def _direct(x, y, start, stop):
    if len(x) < len(y):
        x, y = y, x
    n, m = len(x), len(y)
    if m == 1:
        return [v * y[0] for v in x[start:stop]]
    kernel = y[::-1]
    dot = math.sumprod
    # In the interior the entire kernel participates at each position.
    # Split off both partial windows to avoid repeated bounds checks.
    result = [
        dot(x[: k + 1], kernel[m - 1 - k :])
        for k in range(start, min(stop, m - 1))
    ]
    result.extend(
        dot(x[k + 1 - m : k + 1], kernel)
        for k in range(max(start, m - 1), min(stop, n))
    )
    result.extend(
        dot(x[k + 1 - m :], kernel[: n + m - 1 - k])
        for k in range(max(n, start), stop)
    )
    return result


def _image(a, b, window, dtype, boundary, fill):
    # Reverse both kernel axes for convolution. Extend each input line
    # once, and use sumprod on native row slices in the inner loop.
    from piko.science.ndimage._core import extension, index

    h, w = a.shape
    m, n = b.shape
    y, x = window.start
    height, width = window.shape
    left = n - 1 - x
    right = width + x - w
    extend = extension(w, left, right, boundary, fill)
    rows = [extend(row) for row in batched(a._flat(), w)]
    outside = (fill,) * (width + n - 1)
    weights = list(batched(reversed(list(b._flat())), n))
    lines = [
        rows[j] if (j := index(i, h, boundary)) is not None else outside
        for i in range(y + 1 - m, y + height)
    ]
    data = []
    dot = math.sumprod
    for i in range(height):
        result = [0] * width
        for line, kernel in zip(lines[i : i + m], weights):
            if line is outside and not fill:
                continue
            for j in range(width):
                result[j] += dot(line[j : j + n], kernel)
        data.extend(result)
    return _result(data, window.shape, dtype)


def direct(a, b, window, dtype):
    # After swapping, the same-mode crop can be smaller than the
    # larger operand. The row extension kernel needs nonnegative
    # padding, so leave a centered crop inside that operand to the
    # general row-pair path.
    if a.size < b.size:
        a, b = b, a
    if a.ndim == 2 and all(
        n >= m and s < m and s + width >= n
        for n, m, s, width in zip(a.shape, b.shape, window.start, window.shape)
    ):
        return _image(a, b, window, dtype, "constant", 0)
    # Each outer-axis coordinate contributes a contiguous 1-D convolution
    # to one output row. Restrict the row pairs to the requested crop.

    n, m = a.shape[-1], b.shape[-1]
    x = list(batched(a._flat(), n))
    y = list(batched(b._flat(), m))
    rows = window.shape[:-1]
    a_strides = _strides(a.shape[:-1])
    b_strides = _strides(b.shape[:-1])
    start = window.start[-1]
    width = window.shape[-1]
    data = []
    for pos in product(*(range(v) for v in rows)):
        indices = [i + j for i, j in zip(pos, window.start)]
        ranges = [
            range(max(0, k + 1 - bn), min(k + 1, an))
            for k, an, bn in zip(indices, a.shape, b.shape)
        ]
        result = [0] * width
        base = math.sumprod(indices, b_strides)
        for coord in product(*ranges):
            left = math.sumprod(coord, a_strides)
            right = base - math.sumprod(coord, b_strides)
            row = _direct(x[left], y[right], start, start + width)
            for j, v in enumerate(row):
                result[j] += v
        data.extend(result)
    return _result(data, window.shape, dtype)


def _two(in1, in2, mode, boundary, fillvalue, correlation):
    a, b, dtype = inputs(in1, in2)
    if a.ndim != 2 or not a.size or not b.size:
        raise ValueError("Expected two nonempty matrices")
    mapping = {"fill": "constant", "symm": "reflect", "wrap": "wrap"}
    if boundary not in mapping:
        raise ValueError("Expected boundary 'fill', 'wrap' or 'symm'")
    window = Window(a.shape, b.shape, mode, shift=correlation)
    swapped = mode == "valid" and a.size < b.size
    if swapped:
        a, b = b, a
    if correlation:
        b = b[::-1, ::-1]
        if b.dtype.kind == "c":
            b = _result((v.conjugate() for v in b._flat()), b.shape, b.dtype)
    fill = (
        np.asarray(fillvalue, dtype=dtype).item() if boundary == "fill" else 0
    )
    values = _image(a, b, window, dtype, mapping[boundary], fill)
    return values[::-1, ::-1] if swapped and correlation else values


def convolve2d(in1, in2, mode="full", boundary="fill", fillvalue=0):
    """Convolve matrices with constant, periodic or symmetric boundaries."""
    return _two(in1, in2, mode, boundary, fillvalue, False)


def correlate2d(in1, in2, mode="full", boundary="fill", fillvalue=0):
    """Cross-correlate matrices with SciPy's 2-D even-kernel centering."""
    return _two(in1, in2, mode, boundary, fillvalue, True)
