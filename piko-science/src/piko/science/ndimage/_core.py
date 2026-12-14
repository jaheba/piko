"""Shared axes, boundary rules and output handling for image operations."""

import operator
import warnings

from piko.np._array import _axes, _is_masked, _view
from piko.np._dtype import _cast, _promote
from piko.science._axis import Vectors

from piko import np

_MODES = {
    "reflect": "reflect",
    "grid-mirror": "reflect",
    "mirror": "mirror",
    "nearest": "nearest",
    "wrap": "wrap",
    "grid-wrap": "wrap",
    "constant": "constant",
    "grid-constant": "constant",
}


def dimensions(axes, ndim):
    if axes is None:
        return tuple(range(ndim))
    if isinstance(axes, list):
        axes = tuple(axes)
    return _axes(axes, ndim)


def expand(value, count):
    if isinstance(value, str):
        return (value,) * count
    try:
        values = tuple(value)
    except TypeError:
        return (value,) * count
    if len(values) != count:
        raise RuntimeError("Expected one entry per filtered axis")
    return values


def mode_name(mode):
    if not isinstance(mode, str) or mode not in _MODES:
        raise RuntimeError("Boundary mode not supported")
    return _MODES[mode]


def anchor(size, origin):
    if size < 1:
        raise RuntimeError("Incorrect filter size")
    center = size // 2 + operator.index(origin)
    if not 0 <= center < size:
        raise ValueError("Invalid origin")
    return center


def index(i, n, mode):
    """Map a possibly distant coordinate into one nonempty axis."""
    if 0 <= i < n:
        return i
    if mode == "constant":
        return None
    if mode == "nearest" or n == 1:
        return 0 if i < 0 else n - 1
    if mode == "wrap":
        return i % n
    # Reflect repeats the endpoint. Mirror reflects around its center.
    period = 2 * n if mode == "reflect" else 2 * n - 2
    i %= period
    return i if i < n else period - i - (mode == "reflect")


def extension(length, left, right, mode, cval):
    """Precompute the two border maps once for every line of an axis."""
    if mode == "constant":
        prefix, suffix = (cval,) * left, (cval,) * right
        return lambda row: prefix + row + suffix
    if mode == "nearest":
        return lambda row: (row[0],) * left + row + (row[-1],) * right
    before = tuple(index(i, length, mode) for i in range(-left, 0))
    after = tuple(
        index(i, length, mode) for i in range(length, length + right)
    )

    def extend(row):
        return (
            tuple(map(row.__getitem__, before))
            + row
            + tuple(map(row.__getitem__, after))
        )

    return extend


def target(a, output, complex_required=False, *, shape=None):
    if output is None:
        dtype = a.dtype
    elif isinstance(output, np.ndarray):
        if _is_masked(output):
            raise TypeError("Masked output arrays are unsupported")
        if output.shape != (a.shape if shape is None else shape):
            raise RuntimeError("Output shape is incorrect")
        dtype = output.dtype
    else:
        dtype = np.dtype(output)
    if dtype.kind not in "biufc":
        raise RuntimeError("Output must have numeric dtype")
    if (complex_required or a.dtype.kind == "c") and dtype.kind != "c":
        if isinstance(output, (np.ndarray, str)):
            raise RuntimeError("Output must have complex dtype")
        if output is not None:
            warnings.warn(
                "Promoting specified output dtype to complex",
                UserWarning,
                stacklevel=3,
            )
        dtype = np.dtype(_promote(dtype, "complex64"))
    return dtype


def cast(data, shape, dtype):
    if dtype.kind == "b":
        # The filter accumulator is truncated to an integer before storage.
        values = [bool(int(v)) for v in data]
    else:
        values = list(map(_cast(dtype, wrap=True), data))
    return _view(values, shape, dtype)


def finish(result, output):
    if isinstance(output, np.ndarray):
        # Defer all writes until after the final pass, including for overlapping views.
        output[...] = result
        return output
    return result


def line(a, axis, dtype, kernel):
    vectors = Vectors.along(a, axis)
    data = (v for row in vectors for v in kernel(row))
    result = cast(data, vectors.array.shape, dtype)
    order = list(range(a.ndim))
    order.insert(vectors.axis, order.pop())
    return result.transpose(order)


def passes(a, axes, dtype, output, kernels):
    # Each intermediate pass is stored at the requested precision.
    result = a
    for axis, kernel in zip(axes, kernels, strict=True):
        if kernel is not None and a.size:
            result = line(result, axis, dtype, kernel)
    if result is a:
        result = a.astype(dtype)
    return finish(result, output)
