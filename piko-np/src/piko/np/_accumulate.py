"""Cumulative operations along a single axis."""

import cmath
import math
import operator
from itertools import accumulate, chain

from piko.np._array import _asanyarray, _result, _view, _write_out, asarray
from piko.np._creation import concatenate, full
from piko.np._dtype import dtype as _dtype
from piko.np._ops import _apply
from piko.np._reduce import _groups, _order_key


def diff(a, n=1, axis=-1, prepend=None, append=None):
    """Compute successive differences with optional boundary values.

    For Boolean inputs, mark changes between neighbors. Date differences
    produce durations.
    """
    n = operator.index(n)
    if n < 0:
        raise ValueError("order must be nonnegative")
    if n == 0:
        return a
    a = _asanyarray(a)
    if not a.ndim:
        raise ValueError("diff requires at least one dimension")
    axis = a._axis(axis)

    def edge(values):
        part = _asanyarray(values)
        if part.ndim:
            return part
        return full(
            a.shape[:axis] + (1,) + a.shape[axis + 1 :],
            part.item(),
            part.dtype,
        )

    if prepend is not None or append is not None:
        parts = [a]
        if prepend is not None:
            parts.insert(0, edge(prepend))
        if append is not None:
            parts.append(edge(append))
        from piko.np import ma

        a = concatenate(parts, axis=axis)
        if any(ma.isMaskedArray(part) for part in parts):
            mask = concatenate(
                [ma.getmaskarray(part) for part in parts], axis=axis
            )
            a = ma.MaskedArray(a, mask)

    head = (slice(None),) * axis
    # Even an empty datetime array becomes a duration on its first diff.
    for _ in range(min(n, max(1, a.shape[axis]))):
        left = a[head + (slice(1, None),)]
        right = a[head + (slice(None, -1),)]
        a = left != right if a.dtype == "bool" else left - right
    return a


def cumsum(a, axis=None, dtype=None):
    """Return cumulative sums along one axis or over the flattened input."""
    a = asarray(a)
    if axis is None:
        a, axis = a.ravel(), 0
    target = (
        a.dtype
        if a.dtype.kind in "fc"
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
    if isinstance(a, complex) or isinstance(b, complex):
        return _complex_extremum(a, b, min)
    return b if math.isnan(b) else min(a, b)


def _maximum(a, b):
    # A NaN in either position must propagate through the entire prefix.
    if isinstance(a, complex) or isinstance(b, complex):
        return _complex_extremum(a, b, max)
    return b if math.isnan(b) else max(a, b)


def _complex_extremum(a, b, op):
    if cmath.isnan(a):
        return a
    return b if cmath.isnan(b) else op(complex(a), complex(b), key=_order_key)


class _Extremum:
    """Compare two inputs elementwise or compute running extrema.

    minimum selects the smaller value and maximum selects the larger.
    For example, maximum.accumulate([2, 1, 4]) gives [2, 2, 4].
    """

    def __init__(self, op):
        """Use the supplied comparison to select minima or maxima."""
        self._op = op

    def __call__(self, a, b):
        """Compare broadcastable inputs elementwise, propagating NaNs."""
        return _apply(self._op, a, b)

    def accumulate(self, a, axis=0, out=None):
        """Compute running extrema along an axis, optionally writing to out."""
        a = asarray(a)
        op = self._op
        if a.dtype.kind not in "fc":
            op = min if op is _minimum else max
        result = _accumulate(a, axis, op, a.dtype)
        return _write_out(result, out)


maximum = _Extremum(_maximum)
minimum = _Extremum(_minimum)
