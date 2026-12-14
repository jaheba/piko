"""One-dimensional correlations and separable Gaussian derivatives."""

import math
import operator

from piko.science._axis import numeric_array
from piko.science.ndimage._core import (
    anchor,
    dimensions,
    expand,
    extension,
    mode_name,
    passes,
    target,
)


def kernel(length, weights, origin, mode, cval, convolution=False):
    mode = mode_name(mode)
    size = len(weights)
    left = anchor(size, origin)
    if convolution:
        left = size - 1 - left
        weights = weights[::-1]
    elif any(isinstance(v, complex) for v in weights):
        weights = tuple(v.conjugate() for v in weights)
    if not length:
        return None
    pad = extension(length, left, size - 1 - left, mode, cval)

    def correlate(row):
        values = pad(row)
        return (
            math.sumprod(values[i : i + size], weights) for i in range(length)
        )

    return correlate


def _filter(input, weights, axis, output, mode, cval, origin, convolution):
    a = numeric_array(input)
    w = numeric_array(weights)
    if w.ndim != 1 or not w.size:
        raise RuntimeError("Expected a nonempty vector of weights")
    dtype = target(a, output, w.dtype.kind == "c")
    selected = dimensions((axis,), a.ndim)
    taps = tuple(w._flat())
    fn = kernel(a.shape[selected[0]], taps, origin, mode, cval, convolution)
    return passes(a, selected, dtype, output, [fn])


def correlate1d(
    input, weights, axis=-1, output=None, mode="reflect", cval=0.0, origin=0
):
    """Correlate with a one-dimensional kernel along an axis."""
    return _filter(input, weights, axis, output, mode, cval, origin, False)


def convolve1d(
    input, weights, axis=-1, output=None, mode="reflect", cval=0.0, origin=0
):
    """Convolve with a one-dimensional kernel along an axis."""
    return _filter(input, weights, axis, output, mode, cval, origin, True)


def _weight_sum(weights):
    # Accumulate in eight lanes before reducing in pairs. A difference of
    # one ulp in the normalization can change a truncated integer pixel.
    count = len(weights)
    if count > 128:
        split = (count // 16) * 8
        return _weight_sum(weights[:split]) + _weight_sum(weights[split:])
    end = count - count % 8
    total = 0.0
    if end:
        lanes = weights[:8]
        for i in range(8, end):
            lanes[i % 8] += weights[i]
        a, b, c, d, e, f, g, h = lanes
        total = ((a + b) + (c + d)) + ((e + f) + (g + h))
    for value in weights[end:]:
        total += value
    return total


def _integer_gaussian(length, weights, mode, cval):
    radius = len(weights) // 2
    border = mode_name(mode)
    if not length:
        return None
    pad = extension(length, radius, radius, border, cval)
    pairs = tuple((j, 2 * radius - j, weights[j]) for j in range(radius))

    # Keep full blocks as ordinary multiply-adds and fuse the scalar tail.
    # Platform-specific arithmetic can still affect a final integer cast.
    split = radius - radius % 8 if radius >= 10 else 0
    block, tail = pairs[:split], pairs[split:]

    def apply(row):
        values = pad(row)
        for i in range(length):
            total = values[i + radius] * weights[radius]
            for j, k, w in block:
                total += (values[i + j] + values[i + k]) * w
            for j, k, w in tail:
                total = math.fma(values[i + j] + values[i + k], w, total)
            yield total

    return apply


def _gaussian(sigma, order, truncate, radius):
    sigma = float(sigma)
    order = operator.index(order)
    if sigma <= 0 or not math.isfinite(sigma) or order < 0:
        raise ValueError(
            "Expected a positive finite sigma and nonnegative order"
        )
    radius = (
        int(truncate * sigma + 0.5)
        if radius is None
        else operator.index(radius)
    )
    if radius < 0:
        raise ValueError("Radius must be nonnegative")
    grid = range(-radius, radius + 1)
    factor = -0.5 / (sigma * sigma) if radius else 0.0
    weights = [math.exp(factor * (x * x)) for x in grid]
    total = _weight_sum(weights)
    weights = [v / total for v in weights]
    if order:
        # Successive Gaussian derivatives obey the Hermite recurrence.
        # Apply the polynomial to each tap without forming a dense matrix.
        variance = sigma * sigma
        for i, x in enumerate(grid):
            previous, current = 0.0, weights[i]
            for k in range(order):
                previous, current = (
                    current,
                    -(x * current + k * previous) / variance,
                )
            weights[i] = current
    return tuple(weights)


def gaussian_filter1d(
    input,
    sigma,
    axis=-1,
    order=0,
    output=None,
    mode="reflect",
    cval=0.0,
    truncate=4.0,
    *,
    radius=None,
):
    """Smooth or differentiate along one axis with a Gaussian kernel."""
    a = numeric_array(input)
    selected = dimensions((axis,), a.ndim)
    weights = _gaussian(sigma, order, truncate, radius)
    dtype = target(a, output)
    length = a.shape[selected[0]]
    if not order and dtype.kind in "biu":
        fn = _integer_gaussian(length, weights, mode, cval)
    else:
        fn = kernel(length, weights, 0, mode, cval, True)
    return passes(a, selected, dtype, output, [fn])


def gaussian_filter(
    input,
    sigma,
    order=0,
    output=None,
    mode="reflect",
    cval=0.0,
    truncate=4.0,
    *,
    radius=None,
    axes=None,
):
    """Apply separable Gaussian smoothing or derivatives on selected axes."""
    a = numeric_array(input)
    selected = dimensions(axes, a.ndim)
    count = len(selected)
    dtype = target(a, output)
    kernels = []
    for axis, s, k, border, r in zip(
        selected,
        expand(sigma, count),
        expand(order, count),
        expand(mode, count),
        expand(radius, count),
    ):
        if s > 1e-15:
            weights = _gaussian(s, k, truncate, r)
            if not k and dtype.kind in "biu":
                kernels.append(
                    _integer_gaussian(a.shape[axis], weights, border, cval)
                )
            else:
                kernels.append(
                    kernel(a.shape[axis], weights, 0, border, cval, True)
                )
        else:
            kernels.append(None)
    return passes(a, selected, dtype, output, kernels)
