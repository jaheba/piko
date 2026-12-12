"""Array constructors and shape transformations."""

import math
import operator

from piko.np._array import (
    _asanyarray,
    _axes,
    _axis_index,
    _broadcast_shape,
    _result,
    _shape,
    _view,
    asarray,
    ndarray,
)
from piko.np._dtype import _cast, _infer, _promote
from piko.np._dtype import dtype as _dtype


def full(shape, fill_value, dtype=None):
    """Create an array filled with a single scalar value."""
    shape = _shape(shape)
    if hasattr(fill_value, "dtype") and hasattr(fill_value, "item"):
        scalar = asarray(fill_value)
        dtype = dtype or scalar.dtype
        fill_value = scalar.item()
    target = _infer([fill_value]) if dtype is None else _dtype(dtype)
    return _view([_cast(target)(fill_value)] * math.prod(shape), shape, target)


def zeros(shape, dtype=float):
    """Create a zero-filled array of the requested shape and dtype."""
    return ndarray(shape, dtype)


def ones(shape, dtype=float):
    """Create an array of ones of the requested shape and dtype."""
    return full(shape, 1, dtype)


def eye(N, M=None, k=0, dtype=float, order="C"):
    """Create an N by M array with ones on diagonal k and zeros elsewhere.

    M defaults to N. Positive k selects a diagonal above the main one. Use
    order="F" for contiguous columns.
    """
    n, m = _shape((N, N if M is None else M))
    k = operator.index(k)
    if order not in ("C", "F"):
        raise ValueError("order must be 'C' or 'F'")
    result = zeros((m, n), dtype).T if order == "F" else zeros((n, m), dtype)
    for i in range(max(0, -k), min(n, m - k)):
        result[i, i + k] = 1
    return result


def arange(start, stop=None, step=1, dtype=None):
    """Return evenly spaced values from start up to but excluding stop.

    With one argument, start at zero and use the argument as stop.
    """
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


def linspace(
    start, stop, num=50, endpoint=True, retstep=False, dtype=None, axis=0
):
    """Sample num evenly spaced points between broadcastable endpoints.

    Set endpoint=False to exclude stop. The axis argument places the new
    sample dimension. Use retstep=True to also return the spacing.
    """
    from piko.np._ops import _common_dtype

    num = operator.index(num)
    if num < 0:
        raise ValueError("number of samples must be nonnegative")

    a, b = asarray(start), asarray(stop)
    shape = _broadcast_shape(a, b)
    axis = _axis_index(axis, len(shape) + 1)
    work = _dtype(_common_dtype(start, stop, a, b))
    if work.kind not in "fc":
        work = _dtype(float)
    target = work if dtype is None else _dtype(dtype)

    # Convert before subtraction so small integer endpoints cannot wrap.
    begin = list(map(_cast(work), a._broadcast(shape)))
    end = list(map(_cast(work), b._broadcast(shape)))
    spans = [y - x for x, y in zip(begin, end)]
    divisor = num - int(endpoint)
    steps = [span / divisor for span in spans] if divisor > 0 else None

    def samples():
        for i in range(num):
            if endpoint and i == num - 1 and num > 1:
                yield from end
            elif steps is None:
                yield from begin
            else:
                for x, span, step in zip(begin, spans, steps):
                    # Dividing a subnormal interval can underflow to zero.
                    yield x + (i * step if step else (i / divisor) * span)

    values = samples()
    if target.kind in "iu":
        values = map(math.floor, values)
    result = _view(
        list(map(_cast(target, wrap=True), values)), (num, *shape), target
    )
    if axis:
        order = list(range(1, result.ndim))
        order.insert(axis, 0)
        result = result.transpose(order)
    if retstep:
        return result, math.nan if steps is None else _result(
            steps, shape, work
        )
    return result


def reshape(a, shape):
    """Return the requested shape, inferring one dimension marked -1.

    Contiguous inputs share storage with the result. Changing the shape of a
    strided view can require a copy.
    """
    return _asanyarray(a).reshape(shape)


def ravel(a):
    """Flatten in row-major order, sharing storage when contiguous."""
    return _asanyarray(a).ravel()


def transpose(a, axes=None):
    """Return a view with permuted axes, reversing their order by default."""
    a = _asanyarray(a)
    return a.T if axes is None else a.transpose(axes)


def squeeze(a, axis=None):
    """Remove all length-one axes or just those specified by axis.

    Selecting an axis whose length differs from one raises ValueError.
    """
    return _asanyarray(a).squeeze(axis)


def concatenate(arrays, axis=0):
    """Join arrays along an axis. Use axis=None to flatten first."""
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
    """Combine arrays of equal shape along a new axis."""
    arrays = [asarray(a) for a in arrays]
    if not arrays or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("stack requires arrays with the same shape")
    axis = _axis_index(axis, arrays[0].ndim + 1)
    key = (slice(None),) * axis + (None,)
    return concatenate([a[key] for a in arrays], axis)


def _stack_inputs(tup, dtype, casting):
    if not hasattr(tup, "__getitem__"):
        raise TypeError("arrays to stack must be passed as a sequence")
    if casting not in ("no", "equiv", "safe", "same_kind", "unsafe"):
        raise ValueError("invalid casting rule")
    arrays = [asarray(a) for a in tup]
    if not arrays:
        raise ValueError("need at least one array to stack")
    target = _dtype(dtype) if dtype is not None else arrays[0].dtype
    if dtype is None:
        for a in arrays[1:]:
            target = _dtype(_promote(target, a.dtype))

    # Casting is checked against each source, before concatenation can
    # coerce large integers to a floating-point common type.
    kinds = "buifcO"
    for a in arrays:
        if a.dtype == target or casting == "unsafe":
            continue
        if casting == "same_kind":
            if a.dtype.kind == target.kind or target.kind == "O":
                continue
            if (
                a.dtype.kind in kinds
                and target.kind in kinds
                and kinds.index(a.dtype.kind) <= kinds.index(target.kind)
            ):
                continue
            if a.dtype.kind == "S" and target.kind == "U":
                continue
        if casting == "safe" and _promote(a.dtype, target) == target:
            continue
        raise TypeError(
            f"cannot cast {a.dtype} to {target} with rule {casting}"
        )
    return [a.astype(target, copy=False) for a in arrays]


def vstack(tup, *, dtype=None, casting="same_kind"):
    """Join arrays along the first axis, treating vectors as single rows."""
    arrays = _stack_inputs(tup, dtype, casting)
    return concatenate([a.reshape(1, -1) if a.ndim < 2 else a for a in arrays])


def hstack(tup, *, dtype=None, casting="same_kind"):
    """Join vectors end to end or join matrices column by column."""
    arrays = _stack_inputs(tup, dtype, casting)
    arrays = [a if a.ndim else a.reshape(1) for a in arrays]
    return concatenate(arrays, axis=1 if arrays[0].ndim > 1 else 0)


def zeros_like(a, dtype=None):
    """Create zeros with the input shape and, by default, its dtype."""
    a = asarray(a)
    return full(a.shape, 0, dtype or a.dtype)


def ones_like(a, dtype=None):
    """Create ones with the input shape and, by default, its dtype."""
    a = asarray(a)
    return full(a.shape, 1, dtype or a.dtype)


def expand_dims(a, axis):
    """Insert axes of length one at the specified positions in the result."""
    # Direct slicing preserves storage and masks on external arrays too.
    if not (
        hasattr(a, "ndim")
        and hasattr(a, "dtype")
        and hasattr(a, "__getitem__")
    ):
        a = _asanyarray(a)
    if isinstance(axis, list):
        axis = tuple(axis)
    ndim = a.ndim + (len(axis) if isinstance(axis, tuple) else 1)
    axes = _axes(axis, ndim)
    if not axes:
        return a
    return a[tuple(None if i in axes else slice(None) for i in range(ndim))]


def tile(A, reps):
    """Repeat the input as a block along each axis according to reps."""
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


def _pairs(values, ndim, dtype=None):
    # A scalar or a pair applies to every axis. Per-axis singletons
    # broadcast to both the leading and trailing edge.
    data = asarray(values, dtype)._broadcast((ndim, 2))
    return list(zip(data, data, strict=True))


def pad(array, pad_width, mode="constant", *, constant_values=0):
    """Pad the edges of an array with constant values, defaulting to zero.

    Use a single width, a before-and-after pair, or one pair per axis. Later
    axes determine the corner values.
    """
    a = asarray(array)
    if mode != "constant":
        raise NotImplementedError(mode)
    widths = [
        (operator.index(l), operator.index(r))
        for l, r in _pairs(pad_width, a.ndim)
    ]
    if any(l < 0 or r < 0 for l, r in widths):
        raise ValueError("pad widths must be nonnegative")
    dims = tuple(n + l + r for n, (l, r) in zip(a.shape, widths))
    out = zeros(dims, dtype=a.dtype)
    out[tuple(slice(l, n - r) for n, (l, r) in zip(dims, widths))] = a

    # Later axes own the corners when adjoining edges have different fills.
    for i, ((l, r), (before, after)) in enumerate(
        zip(widths, _pairs(constant_values, a.ndim, a.dtype))
    ):
        prefix = (slice(None),) * i
        if l:
            out[prefix + (slice(None, l),)] = asarray(before, a.dtype)
        if r:
            out[prefix + (slice(-r, None),)] = asarray(after, a.dtype)
    return out


def empty(shape, dtype=float):
    """Allocate an initialized array with the requested shape and dtype.

    Numeric arrays start at zero and object arrays start with None.
    """
    if _dtype(dtype) == "object":
        return full(shape, None, dtype)
    return zeros(shape, dtype)


def repeat(a, repeats, axis=None):
    """Repeat individual elements or slices according to the given counts.

    Omitting axis flattens the input before repetition.
    """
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
    """Return a new array with values appended along an axis.

    By default, flatten both inputs before joining them.
    """
    return concatenate((arr, values), axis=axis)


class _RowConcatenator:
    """Join numeric inputs along the first axis, as in r_[0:3, 5]."""

    def __getitem__(self, key):
        """Expand slices into ranges and promote scalars to vectors."""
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
