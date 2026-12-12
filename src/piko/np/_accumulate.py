"""Cumulative operations along a single axis."""

import math
import operator
from itertools import accumulate, chain

from piko.np._array import _result, _view, _write_out, asarray
from piko.np._creation import concatenate, full
from piko.np._dtype import dtype as _dtype
from piko.np._ops import _apply
from piko.np._reduce import _groups


def diff(a, n=1, axis=-1, prepend=None):
    a = asarray(a)
    axis = a._axis(axis)
    if n < 0:
        raise ValueError("order must be nonnegative")
    if n == 0:
        return a
    if prepend is not None:
        p = asarray(prepend)
        if p.ndim == 0:
            p = full(a.shape[:axis] + (1,) + a.shape[axis + 1 :], p.item())
        a = concatenate((p, a), axis=axis)
    head = (slice(None),) * axis
    for _ in range(n):
        left = a[head + (slice(1, None),)]
        right = a[head + (slice(None, -1),)]
        a = left != right if a.dtype == "bool" else left - right
    return a


def cumsum(a, axis=None, dtype=None):
    a = asarray(a)
    if axis is None:
        a, axis = a.ravel(), 0
    target = (
        a.dtype
        if a.dtype.startswith("float")
        else ("uint64" if a.dtype.startswith("uint") else "int64")
    )
    if dtype is not None:
        target = _dtype(dtype)
        a = a.astype(target, copy=False)
    return _accumulate(a, axis, operator.add, target)


def _accumulate(a, axis, op, target):
    axis = a._axis(axis)
    _, groups = _groups(a, axis, False)
    order = list(range(a.ndim))
    order.append(order.pop(axis))
    shape = tuple(a.shape[i] for i in order)
    data = chain.from_iterable(accumulate(group, op) for group in groups)
    # Extrema always select an existing value. Only sums can overflow.
    if op is operator.add:
        result = _result(data, shape, target)
    else:
        result = _view(list(data), shape, target)
    return result.transpose([order.index(i) for i in range(a.ndim)])


def _minimum(a, b):
    return b if math.isnan(b) else min(a, b)


def _maximum(a, b):
    # A NaN in either position must propagate through the entire prefix.
    return b if math.isnan(b) else max(a, b)


class _Extremum:
    def __init__(self, op):
        self._op = op

    def __call__(self, a, b):
        return _apply(self._op, a, b)

    def accumulate(self, a, axis=0, out=None):
        a = asarray(a)
        op = self._op
        if a.dtype.kind != "f":
            op = min if op is _minimum else max
        result = _accumulate(a, axis, op, a.dtype)
        return _write_out(result, out)


maximum = _Extremum(_maximum)
minimum = _Extremum(_minimum)
