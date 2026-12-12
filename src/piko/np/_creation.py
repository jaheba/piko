"""Array constructors and shape transformations."""

import math
import operator

from piko.np._array import _shape, _view, asarray, ndarray
from piko.np._dtype import _cast, _infer, _promote
from piko.np._dtype import dtype as _dtype


def full(shape, fill_value, dtype=None):
    shape = _shape(shape)
    target = _infer([fill_value]) if dtype is None else _dtype(dtype)
    return _view([_cast(target)(fill_value)] * math.prod(shape), shape, target)


def zeros(shape, dtype=float):
    return ndarray(shape, dtype)


def ones(shape, dtype=float):
    return full(shape, 1, dtype)


def eye(N, M=None, k=0, dtype=float):
    result = zeros((N, N if M is None else M), dtype)
    for i in range(max(0, -k), min(N, result.shape[1] - k)):
        result[i, i + k] = 1
    return result


def arange(start, stop=None, step=1, dtype=None):
    if stop is None:
        start, stop = 0, start
    if step == 0:
        raise ZeroDivisionError("step cannot be zero")
    if _infer((start, stop, step)) == "float64":
        size = max(0, math.ceil((stop - start) / step))
        values = (start + i * step for i in range(size))
        target = "float64"
    else:
        values = range(start, stop, step)
        target = "int64"
    if dtype is not None:
        target = _dtype(dtype)
    data = list(map(_cast(target, wrap=True), values))
    return _view(data, (len(data),), target)


def linspace(start, stop, num=50, endpoint=True, *, dtype=None):
    num = operator.index(num)
    if num < 0:
        raise ValueError("number of samples must be nonnegative")
    step = (stop - start) / max(1, num - int(endpoint))
    values = [start + i * step for i in range(num)]
    if endpoint and num > 1:
        values[-1] = stop
    target = "float64" if dtype is None else _dtype(dtype)
    if target.startswith(("int", "uint")):
        values = [math.floor(x) for x in values]
    return asarray(values, target)


def reshape(a, shape):
    return asarray(a).reshape(shape)


def ravel(a):
    return asarray(a).ravel()


def transpose(a, axes=None):
    a = asarray(a)
    return a.T if axes is None else a.transpose(axes)


def squeeze(a, axis=None):
    return asarray(a).squeeze(axis)


def concatenate(arrays, axis=0):
    arrays = [asarray(a) for a in arrays]
    if not arrays:
        raise ValueError("need at least one array to concatenate")
    if axis is None:
        arrays = [a.ravel() for a in arrays]
        axis = 0
    first = arrays[0]
    axis = first._axis(axis)
    target = first.dtype
    shape = list(first.shape)
    shape[axis] = 0
    for a in arrays:
        if (
            a.shape[:axis] + a.shape[axis + 1 :]
            != first.shape[:axis] + first.shape[axis + 1 :]
            or a.ndim != first.ndim
        ):
            raise ValueError("incompatible dimensions for concatenation")
        target = _promote(target, a.dtype)
        shape[axis] += a.shape[axis]

    result = zeros(shape, target)
    start = 0
    for a in arrays:
        stop = start + a.shape[axis]
        result[(slice(None),) * axis + (slice(start, stop),)] = a
        start = stop
    return result


def stack(arrays, axis=0):
    arrays = [asarray(a) for a in arrays]
    if not arrays or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("stack requires arrays with the same shape")
    ndim = arrays[0].ndim + 1
    if not -ndim <= axis < ndim:
        raise IndexError("axis out of bounds")
    axis %= ndim
    key = (slice(None),) * axis + (None,)
    return concatenate([a[key] for a in arrays], axis)


def vstack(tup):
    arrays = [asarray(a) for a in tup]
    return concatenate([a.reshape(1, -1) if a.ndim < 2 else a for a in arrays])


def hstack(tup):
    arrays = [asarray(a) for a in tup]
    arrays = [a if a.ndim else a.reshape(1) for a in arrays]
    return concatenate(arrays, axis=1 if arrays and arrays[0].ndim > 1 else 0)
