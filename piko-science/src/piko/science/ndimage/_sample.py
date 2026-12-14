"""Cardinal spline interpolation and separable coordinate transforms."""

import math
import warnings

from piko.np._array import _view
from piko.science._axis import Vectors, numeric_array
from piko.science.ndimage._core import (
    cast,
    expand,
    finish,
    index,
    mode_name,
    target,
)
from piko.science.ndimage._spline import _coefficients, degree

# Match the finite extension used before filtering nonperiodic data.
_PAD = 12


def _weights(t, order):
    if order == 0:
        return (1.0,)
    if order == 1:
        return (1 - t, t)
    if order == 3:
        u = 1 - t
        return (
            u * u * u / 6,
            (4 - 3 * t * t * (2 - t)) / 6,
            (4 - 3 * u * u * (2 - u)) / 6,
            t * t * t / 6,
        )
    # Build the nonzero basis functions by the uniform Cox-de Boor
    # recurrence. The fractional coordinate is centered for even orders.
    weights = [1.0]
    for k in range(1, order + 1):
        weights.append(0.0)
        for i in range(k, 0, -1):
            weights[i] = (
                (t + k - i) * weights[i - 1] + (1 + i - t) * weights[i]
            ) / k
        weights[0] *= (1 - t) / k
    return weights


def _taps(x, n, order, mode):
    if not n or not math.isfinite(x):
        return ()
    if mode == "constant":
        if x < 0 or x > n - 1:
            return ()
        edge = "mirror"
    elif mode == "wrap":
        if n == 1:
            x = 0.0
        elif x < 0:
            x = (x % (n - 1)) or n - 1
        elif x > n - 1:
            x %= n - 1
        edge = "mirror"
    elif mode == "mirror":
        if n == 1:
            x = 0.0
        elif x < 0 or x > n - 1:
            period = 2 * (n - 1)
            if x < 0:
                x = abs(x) % period
                if x > n - 1:
                    x = period - x
            else:
                x %= period
                if x >= n:
                    x = period - x
        edge = mode
    elif mode in ("reflect", "grid-mirror"):
        if x < 0 or x > n - 1:
            x %= 2 * n
            if x >= n:
                x = 2 * n - 1 - x
        edge = "reflect"
    else:
        edge = mode_name(mode)
    shifted = x if order % 2 else x + 0.5
    base = math.floor(shifted)
    start = base - order // 2
    weights = _weights(shifted - base, order)
    return tuple(
        (index(start + k, n, edge), w) for k, w in enumerate(weights) if w
    )


def _filtered(row, order, mode, cval, padded):
    if padded:
        left, right = (row[0], row[-1]) if mode == "nearest" else (cval, cval)
        row = (left,) * padded + row + (right,) * padded
    if mode in ("nearest", "grid-mirror"):
        mode = "reflect"
    return _coefficients(row, order, mode)


def _resample_axis(a, axis, locations, order, mode, cval, prefilter):
    vectors = Vectors.along(a, axis)
    filtering = prefilter and order > 1
    pad = _PAD if filtering and mode in ("nearest", "grid-constant") else 0
    plans = [
        _taps(x + pad, vectors.length + 2 * pad, order, mode)
        for x in locations
    ]
    values = []
    for row in vectors:
        data = _filtered(row, order, mode, cval, pad) if filtering else row
        for plan in plans:
            if not plan:
                values.append(cval)
            elif order == 0:
                i = plan[0][0]
                values.append(cval if i is None else data[i])
            else:
                value = 0.0
                for i, w in plan:
                    value += (data[i] if i is not None else cval) * w
                values.append(value)
    dtype = "complex128" if a.dtype.kind == "c" else "float64"
    return vectors.restore(values, len(plans), dtype=dtype)


def convert(values, shape, dtype, output):
    if dtype.kind in "iu":
        # Interpolation rounds to the nearest integer and saturates.
        bits = 8 * dtype.itemsize
        lower = -(1 << (bits - 1)) if dtype.kind == "i" else 0
        upper = lower + (1 << bits) - 1
        data = [
            max(lower, min(upper, int(v + 0.5 if v > 0 else v - 0.5)))
            for v in values
        ]
        result = _view(data, shape, dtype)
    else:
        result = cast(values, shape, dtype)
    return finish(result, output)


def _separable(a, locations, output, order, mode, cval, prefilter):
    if not a.ndim:
        raise RuntimeError("Input and output rank must be positive")
    degree(order)
    mode_name(mode)
    shape = tuple(map(len, locations))
    dtype = target(a, output, shape=shape)
    if not math.prod(shape):
        return finish(_view([], shape, dtype), output)
    if not a.size:
        return convert([cval] * math.prod(shape), shape, dtype, output)
    # Resample shrinking axes first to minimize the largest intermediate.
    axes = sorted(range(a.ndim), key=lambda i: shape[i] / a.shape[i])
    for axis in axes:
        a = _resample_axis(
            a, axis, locations[axis], order, mode, cval, prefilter
        )
    return convert(a._flat(), shape, dtype, output)


def shift(
    input,
    shift,
    output=None,
    order=3,
    mode="constant",
    cval=0.0,
    prefilter=True,
):
    """Shift an image by scalar or per-axis offsets with spline interpolation."""
    a = numeric_array(input)
    offsets = expand(shift, a.ndim)
    locations = [[i - v for i in range(n)] for n, v in zip(a.shape, offsets)]
    return _separable(a, locations, output, order, mode, cval, prefilter)


def zoom(
    input,
    zoom,
    output=None,
    order=3,
    mode="constant",
    cval=0.0,
    prefilter=True,
    *,
    grid_mode=False,
):
    """Resize each axis using center-to-center or full-pixel grid distances."""
    a = numeric_array(input)
    factors = expand(zoom, a.ndim)
    if grid_mode and mode in ("constant", "wrap"):
        warnings.warn(
            f"Use grid-{mode} for full-pixel grid distances",
            UserWarning,
            stacklevel=2,
        )
    locations = []
    for n, f in zip(a.shape, factors):
        size = round(n * f)
        if size < 0:
            raise ValueError("Invalid output length")
        if grid_mode:
            scale = n / size if size else 1.0
            locations.append([(i + 0.5) * scale - 0.5 for i in range(size)])
        else:
            scale = (n - 1) / (size - 1) if size > 1 else 1.0
            locations.append([i * scale for i in range(size)])
    return _separable(a, locations, output, order, mode, cval, prefilter)
