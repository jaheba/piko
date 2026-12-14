"""FFT and overlap-add convolution over arbitrary signal axes."""

import math

from piko.np._array import _view
from piko.science._fft import (
    forward,
    input_scale,
    inverse,
    real_forward,
    real_inverse,
)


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


def _spectrum(values, n, transform):
    scale = input_scale(values)
    if scale != 1.0:
        values = [v * scale for v in values]
    if len(values) < n:
        values = values + [0.0] * (n - len(values))
    return transform(values), scale


def vector(x, y, start, stop, is_complex, overlap):
    if len(x) < len(y):
        x, y = y, x
    n = _length(len(x), len(y), overlap)
    step = n - len(y) + 1
    transform = forward if is_complex else real_forward
    kernel, kernel_scale = _spectrum(y, n, transform)
    result = [0.0] * (stop - start) if step < len(x) else []
    for base in range(0, len(x), step):
        block = x if step >= len(x) else x[base : base + step]
        begin = max(start - base, 0)
        end = min(stop - base, len(block) + len(y) - 1)
        if begin >= end:
            continue
        product, scale = _spectrum(block, n, transform)
        for k, factor in enumerate(kernel):
            product[k] *= factor
        values = inverse(product) if is_complex else real_inverse(product, n)
        normalization = 1.0 / (n * scale * kernel_scale)
        if step >= len(x):
            return [v * normalization for v in values[start:stop]]
        offset = base - start
        for j in range(begin, end):
            result[j + offset] += values[j] * normalization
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


def _scaled(a, axes, crop):
    from piko import np

    scale = input_scale(a._flat())
    if scale == 1.0:
        return a, None
    if len(axes) == a.ndim:
        return a * scale, 1.0 / scale
    # Independent batches may have opposite extremes. Scale only along
    # the transform axes and match any cropping of broadcast dimensions.
    peaks = np.max(abs(a), axis=axes, keepdims=True)
    factors = _view(
        [input_scale((v,)) for v in peaks._flat()], peaks.shape, "float64"
    )
    selection = tuple(
        s if n > 1 else slice(None) for s, n in zip(crop, peaks.shape)
    )
    return a * factors, 1.0 / factors[selection]


def array(a, b, axes, window, dtype, overlap):
    if not axes:
        return (a * b)[window.crop].copy()
    a, left = _scaled(a, axes, window.crop)
    b, right = _scaled(b, axes, window.crop)
    out = _convolve(a, b, axes, window, dtype, overlap)
    if left is not None and right is not None:
        return out * (left * right)
    if left is not None:
        return out * left
    return out if right is None else out * right


def _convolve(a, b, axes, window, dtype, overlap):
    from piko.science import fft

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
