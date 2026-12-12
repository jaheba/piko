"""Array constructors and shape transformations."""

import math
import operator

from piko.np._array import _asanyarray, _shape, _view, asarray, ndarray
from piko.np._dtype import _cast, _infer, _promote
from piko.np._dtype import dtype as _dtype


def full(shape, fill_value, dtype=None):
    shape = _shape(shape)
    if hasattr(fill_value, "dtype") and hasattr(fill_value, "item"):
        scalar = asarray(fill_value)
        dtype = dtype or scalar.dtype
        fill_value = scalar.item()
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
    if _infer((start, stop, step)).startswith("float"):
        size = max(0, math.ceil((stop - start) / step))
        values = (start + i * step for i in range(size))
        target = "float64"
    else:
        values = range(start, stop, step)
        target = "int64"
    if dtype is not None:
        target = _dtype(dtype)
    if (
        isinstance(values, range)
        and target == "int64"
        and values
        and -(1 << 63) <= values[0] < (1 << 63)
        and -(1 << 63) <= values[-1] < (1 << 63)
    ):
        # A monotonic range fits when its endpoints fit.
        data = list(values)
    else:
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
    return _asanyarray(a).reshape(shape)


def ravel(a):
    return _asanyarray(a).ravel()


def transpose(a, axes=None):
    a = _asanyarray(a)
    return a.T if axes is None else a.transpose(axes)


def squeeze(a, axis=None):
    return _asanyarray(a).squeeze(axis)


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


def zeros_like(a, dtype=None):
    a = asarray(a)
    return full(a.shape, 0, dtype or a.dtype)


def ones_like(a, dtype=None):
    a = asarray(a)
    return full(a.shape, 1, dtype or a.dtype)


def expand_dims(a, axis):
    a = _asanyarray(a)
    ndim = a.ndim + 1
    if not -ndim <= axis < ndim:
        raise IndexError("axis out of bounds")
    return a[(slice(None),) * (axis % ndim) + (None,)]


def tile(A, reps):
    a = asarray(A)
    reps = _shape(reps)
    ndim = max(len(reps), a.ndim)
    reps = (1,) * (ndim - len(reps)) + reps
    shape = (1,) * (ndim - a.ndim) + a.shape
    result_shape = tuple(n * r for n, r in zip(shape, reps))
    data = list(a._flat())
    for i in reversed(range(ndim)):
        if reps[i] != 1:
            block = math.prod(shape[i:]) * math.prod(reps[i + 1 :])
            if not block:
                break
            data = [
                x
                for j in range(0, len(data), block)
                for x in data[j : j + block] * reps[i]
            ]
    return _view(data, result_shape, a.dtype)


def pad(array, pad_width, mode="constant", *, constant_values=0):
    a = asarray(array)
    if mode != "constant":
        raise NotImplementedError(mode)
    if isinstance(pad_width, int):
        pad_width = (pad_width, pad_width)
    if len(pad_width) == 2 and isinstance(pad_width[0], int):
        pad_width = [pad_width] * a.ndim
    if any(l < 0 or r < 0 for l, r in pad_width):
        raise ValueError("pad widths must be nonnegative")
    dims = tuple(
        n + l + r for n, (l, r) in zip(a.shape, pad_width, strict=True)
    )
    out = full(dims, constant_values, dtype=a.dtype)
    out[tuple(slice(l, n - r) for n, (l, r) in zip(dims, pad_width))] = a
    return out


def empty(shape, dtype=float):
    """List storage must initialize every element, so use zero fill."""
    return zeros(shape, dtype)


def repeat(a, repeats, axis=None):
    from piko.np._indexing import take

    a = asarray(a)
    if axis is None:
        a, axis = a.ravel(), 0
    size = a.shape[a._axis(axis)]
    counts = asarray(repeats)
    if counts.dtype.kind not in ("i", "u"):
        raise TypeError("repeat counts must be integers")

    indices = []
    for i, count in enumerate(counts._broadcast((size,))):
        if count < 0:
            raise ValueError("negative repeat count")
        indices.extend([i] * count)
    return take(a, indices, axis)


def append(arr, values, axis=None):
    return concatenate((arr, values), axis=axis)


class _RowConcatenator:
    def __getitem__(self, key):
        # The numeric form of r_ joins vectors and promotes scalars to length one.
        items = key if isinstance(key, tuple) else (key,)
        arrays = []
        for item in items:
            if isinstance(item, slice):
                if item.stop is None:
                    raise ValueError("slice requires a stop")
                step = 1 if item.step is None else item.step
                item = arange(item.start or 0, item.stop, step)
            a = asarray(item)
            arrays.append(a if a.ndim else a.reshape(1))
        return concatenate(arrays)


r_ = _RowConcatenator()
