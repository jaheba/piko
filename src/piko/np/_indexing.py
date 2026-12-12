"""Selection and search in logical array order."""

import math
from bisect import bisect_left, bisect_right

from piko.np._array import _offsets, _result, _strides, _view, asarray
from piko.np._creation import stack


def flatnonzero(a):
    indices = [i for i, x in enumerate(asarray(a)._flat()) if x]
    return _view(indices, (len(indices),), "int64")


def nonzero(a):
    a = asarray(a)
    if not a.ndim:
        raise ValueError("nonzero requires at least one dimension")
    idx = flatnonzero(a).tolist()
    return tuple(
        asarray([(i // s) % n for i in idx], dtype=int)
        for s, n in zip(_strides(a.shape), a.shape)
    )


def argwhere(a):
    a = asarray(a)

    if not a.ndim:
        return _view([], (int(bool(a)), 0), "int64")
    return stack(nonzero(a), axis=1)


def trim_zeros(filt, trim="fb"):
    a = asarray(filt)
    if a.ndim != 1:
        raise ValueError("expected vector")
    start, stop = 0, len(a)
    if "f" in trim.lower():
        while start < stop and a[start] == 0:
            start += 1
    if "b" in trim.lower():
        while start < stop and a[stop - 1] == 0:
            stop -= 1
    return a[start:stop]


def take(a, indices, axis=None):
    a = asarray(a)
    if axis is None:
        a, axis = a.ravel(), 0
    axis = a._axis(axis)
    idx = asarray(indices, dtype=int)
    dims, offsets = _take_offsets(a, idx, axis)
    data = [a._data[i] for i in offsets]
    return _view(data, dims, a.dtype) if dims else a.dtype.type(data[0])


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
