"""FFT and overlap-add convolution over arbitrary signal axes."""

import math

from piko.np._array import _view
from piko.science._fft import forward, inverse, real_forward, real_inverse


def fft_dtype(a, b, dtype):
    if a.dtype.kind in "biu" or b.dtype.kind in "biu":
        return "complex128" if dtype.kind == "c" else "float64"
    return dtype


def _length(n, m, overlap):
    # Compare radix-two lengths by the total transform work for both
    # directions and a single transform of the shorter operand.
    full = 1 << (n + m - 2).bit_length()
    if not overlap or n < 2 * m:
        return full
    best = full
    cost = 3 * full * (full.bit_length() - 1)
    block = 1 << max(4, (m - 1).bit_length())
    while block < full:
        step = block - m + 1
        blocks = (n + step - 1) // step
        estimate = (2 * blocks + 1) * block * (block.bit_length() - 1)
        if estimate < cost:
            best, cost = block, estimate
        block *= 2
    return best


def vector(x, y, start, stop, is_complex, overlap):
    if len(x) < len(y):
        x, y = y, x
    n = _length(len(x), len(y), overlap)
    step = n - len(y) + 1
    transform = forward if is_complex else real_forward
    kernel = transform(y + [0.0] * (n - len(y)))
    result = [0.0] * (stop - start) if step < len(x) else []
    for base in range(0, len(x), step):
        block = x[base : base + step]
        begin = max(start - base, 0)
        end = min(stop - base, len(block) + len(y) - 1)
        if begin >= end:
            continue
        spectrum = transform(block + [0.0] * (n - len(block)))
        product = [a * b for a, b in zip(spectrum, kernel)]
        values = inverse(product) if is_complex else real_inverse(product, n)
        if step >= len(x):
            return [v / n for v in values[start:stop]]
        offset = base - start
        for j in range(begin, end):
            result[j + offset] += values[j] / n
    return result


def _plan(a, b, axes, overlap):
    # Block the most asymmetric axis, retaining the other transformed
    # dimensions in each slab. This keeps convolution seams on one axis.
    axis = max(
        axes,
        key=lambda i: (
            max(a.shape[i], b.shape[i]) / min(a.shape[i], b.shape[i])
        ),
    )
    if a.shape[axis] < b.shape[axis]:
        a, b = b, a
    sizes = tuple(
        _length(a.shape[i], b.shape[i], overlap and i == axis) for i in axes
    )
    return a, b, sizes, axis, sizes[axes.index(axis)] - b.shape[axis] + 1


def _add_slab(result, shape, axis, offset, values):
    # Add contiguous trailing runs without constructing output-sized
    # intermediate arrays for each block.
    inner = math.prod(shape[axis + 1 :])
    width = values.shape[axis] * inner
    stride = shape[axis] * inner
    out = offset * inner
    source = values._flat()
    for _ in range(math.prod(shape[:axis])):
        for j in range(out, out + width):
            result[j] += next(source)
        out += stride


def array(a, b, axes, window, dtype, overlap):
    from piko.science import fft

    if not axes:
        return (a * b)[window.crop].copy()
    a, b, sizes, axis, step = _plan(a, b, axes, overlap)
    if dtype.kind == "c":
        transform, back = fft.fftn, fft.ifftn
    else:
        transform, back = fft.rfftn, fft.irfftn
    # Keep double precision between transforms, including for integer
    # outputs that will be rounded only after overlap accumulation.
    kernel = transform(
        b.astype(
            "complex128" if b.dtype.kind == "c" else "float64", copy=False
        ),
        sizes,
        axes,
    )
    a = a.astype(
        "complex128" if a.dtype.kind == "c" else "float64", copy=False
    )
    if step >= a.shape[axis]:
        return back(transform(a, sizes, axes) * kernel, sizes, axes)[
            window.crop
        ]
    result = [0.0] * window.size
    start = window.start[axis]
    stop = start + window.shape[axis]
    indices = [slice(None)] * a.ndim
    crop = list(window.crop)
    for base in range(0, a.shape[axis], step):
        end = min(a.shape[axis], base + step)
        lo, hi = max(start, base), min(stop, end + b.shape[axis] - 1)
        if hi <= lo:
            continue
        indices[axis] = slice(base, end)
        crop[axis] = slice(lo - base, hi - base)
        slab = transform(a[tuple(indices)], sizes, axes)
        values = back(slab * kernel, sizes, axes)[tuple(crop)]
        _add_slab(result, window.shape, axis, lo - start, values)
    return _view(
        result, window.shape, "complex128" if dtype.kind == "c" else "float64"
    )
