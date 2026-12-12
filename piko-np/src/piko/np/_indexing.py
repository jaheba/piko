"""Selection and search in logical array order."""

import math
from bisect import bisect_left, bisect_right

from piko.np._array import (
    _axes,
    _offsets,
    _result,
    _strides,
    _view,
    asarray,
    ndarray,
)
from piko.np._creation import stack


def flatnonzero(a):
    """Return the flat indices of nonzero elements in row-major order."""
    indices = [i for i, x in enumerate(asarray(a)._flat()) if x]
    return _view(indices, (len(indices),), "int64")


def nonzero(a):
    """Return one index array per axis for nonzero elements."""
    a = asarray(a)
    if not a.ndim:
        raise ValueError("nonzero requires at least one dimension")
    idx = flatnonzero(a).tolist()
    return tuple(
        asarray([(i // s) % n for i in idx], dtype=int)
        for s, n in zip(_strides(a.shape), a.shape)
    )


def argwhere(a):
    """Return one row of coordinates per nonzero element."""
    a = asarray(a)

    if not a.ndim:
        return _view([], (int(bool(a)), 0), "int64")
    return stack(nonzero(a), axis=1)


def trim_zeros(filt, trim="fb", axis=None):
    """Slice away all-zero borders on the requested axes."""
    trim = trim.lower()
    if trim not in ("f", "b", "fb", "bf"):
        raise ValueError("unexpected character(s) in `trim`")

    # Slice the original input so lists keep their type and array views
    # retain their storage, including external arrays with nonnumeric dtypes.
    if isinstance(filt, (list, tuple, range)):
        shape = (len(filt),)
    elif hasattr(filt, "shape"):
        shape = filt.shape
    else:
        shape = ()

    axes = (
        tuple(range(len(shape))) if axis is None else _axes(axis, len(shape))
    )
    if not axes:
        return filt
    if len(shape) == 1:
        start, stop = 0, shape[0]
        if "f" in trim:
            while start < stop and filt[start] == 0:
                start += 1
        if "b" in trim:
            while start < stop and filt[stop - 1] == 0:
                stop -= 1
        return filt[start:stop]

    # Only track the bounding box, avoiding a full coordinate array.
    starts = list(shape)
    stops = [0] * len(shape)
    strides = _strides(shape)
    values = filt._flat() if isinstance(filt, ndarray) else filt.flat
    for i, value in enumerate(values):
        if value == 0:
            continue
        for dim in axes:
            pos = (i // strides[dim]) % shape[dim]
            starts[dim] = min(starts[dim], pos)
            stops[dim] = max(stops[dim], pos + 1)

    key = [slice(None)] * len(shape)
    for dim in axes:
        key[dim] = slice(
            starts[dim] if "f" in trim else None,
            stops[dim] if "b" in trim else None,
        )
    return filt[tuple(key)]


def take(a, indices, axis=None):
    """Gather positions along an axis or from the flattened input by default.

    Negative positions count from the end. Repeated indices repeat the selected
    values.
    """
    a = asarray(a)
    if axis is None:
        a, axis = a.ravel(), 0
    axis = a._axis(axis)
    idx = asarray(indices, dtype=int)
    dims, offsets = _take_offsets(a, idx, axis)
    data = [a._data[i] for i in offsets]
    if dims:
        return _view(data, dims, a.dtype)
    return data[0] if a.dtype.kind in "OmM" else a.dtype.type(data[0])


def _take_offsets(a, idx, axis):
    """Share the address calculation between take, gathers and assignment."""
    n = a.shape[axis]
    positions = list(idx._flat())
    if any(not -n <= j < n for j in positions):
        raise IndexError("index out of range")
    tail = a.shape[axis + 1 :]
    dims = a.shape[:axis] + idx.shape + tail
    if a.ndim == 1:
        return dims, (a._offset + (j % n) * a._strides[0] for j in positions)
    return dims, (
        i
        for start in _offsets(a.shape[:axis], a._strides[:axis], a._offset)
        for j in positions
        for i in _offsets(
            tail, a._strides[axis + 1 :], start + (j % n) * a._strides[axis]
        )
    )


def searchsorted(a, v, side="left"):
    """Find insertion positions in a sorted vector.

    Use side="left" to insert before equal values or "right" to insert after
    them.
    """
    a, v = asarray(a), asarray(v)
    if a.ndim != 1:
        raise ValueError("expected a sorted vector")
    a = a.tolist()
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    search = bisect_left if side == "left" else bisect_right
    # NumPy orders NaNs after all numbers, including positive infinity.
    end = len(a)
    while end and math.isnan(a[end - 1]):
        end -= 1

    def position(x):
        if math.isnan(x):
            return end if side == "left" else len(a)
        return search(a, x, hi=end)

    return _result(map(position, v._flat()), v.shape, "int64")
