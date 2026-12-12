"""Reductions in logical array order."""

import builtins
import math

from piko.np._array import _is_masked, _offsets, _result, _view, asarray
from piko.np._dtype import dtype as _dtype


def _groups(a, axis, keepdims):
    """Walk a logical reduction group using only the selected axis strides."""
    if axis is None:
        return (1,) * a.ndim if keepdims else (), iter((list(a._flat()),))

    axes = axis if isinstance(axis, tuple) else (axis,)
    axes = tuple(a._axis(i) for i in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("duplicate reduction axis")
    outer = tuple(i for i in range(a.ndim) if i not in axes)
    shape = tuple(a.shape[i] for i in outer)
    starts = _offsets(shape, tuple(a._strides[i] for i in outer), a._offset)
    inner = tuple(a.shape[i] for i in axes)
    steps = tuple(a._strides[i] for i in axes)
    if len(axes) == 1 and steps[0] > 0:
        # A positive single stride maps directly to a Python list slice,
        # including a column in row-major storage.
        step = steps[0]
        span = inner[0] * step
        groups = (a._data[start : start + span : step] for start in starts)
    else:
        groups = (
            [a._data[i] for i in _offsets(inner, steps, start)]
            for start in starts
        )
    if keepdims:
        shape = tuple(1 if i in axes else n for i, n in enumerate(a.shape))
    return shape, groups


def _reduction_dtype(op, dtype):
    if op in (builtins.all, builtins.any):
        return "bool"
    if op in (_argmin, _argmax):
        return "int64"
    if op is builtins.sum:
        if dtype.kind == "u":
            return "uint64"
        if dtype.kind != "f":
            return "int64"
    if op in (builtins.min, builtins.max, builtins.sum) or dtype.kind == "f":
        return dtype
    return "float64"


def _reduce(a, op, axis, keepdims, *, skip_nan=False, dtype=None):
    from piko.np import ma

    data = asarray(a)
    target = (
        _reduction_dtype(op, data.dtype) if dtype is None else _dtype(dtype)
    )
    shape, groups = _groups(data, axis, keepdims)
    masks = None
    if ma.isMaskedArray(a):
        _, masks = _groups(ma.getmaskarray(a), axis, keepdims)
        # A masked mean divides by an int64 count. Half precision rounds back.
        if (
            op is _mean
            and dtype is None
            and not skip_nan
            and target == "float32"
        ):
            target = "float64"
    missing = []

    def reduce_group(values):
        if masks is not None:
            mask = next(masks)
            if op in (_argmin, _argmax):
                valid = [i for i, hidden in enumerate(mask) if not hidden]
                return valid[op([values[i] for i in valid])] if valid else 0
            values = [x for x, hidden in zip(values, mask) if not hidden]
            missing.append(not values)
            if not values:
                return (
                    math.nan
                    if op is _mean and target.startswith("float")
                    else 0
                )
        if skip_nan:
            values = [x for x in values if not math.isnan(x)]
        if op in (builtins.min, builtins.max):
            if skip_nan and not values and data.dtype.kind == "f":
                return math.nan
            if builtins.any(map(math.isnan, values)):
                return math.nan
        return op(values)

    result = _result(map(reduce_group, groups), shape, target)
    if masks is None or op in (_argmin, _argmax):
        return result
    if not shape:
        return ma.masked if missing[0] else result
    return ma.MaskedArray(result, _view(missing, shape, "bool"))


def sum(a, axis=None, dtype=None, *, keepdims=False):
    return _reduce(a, builtins.sum, axis, keepdims, dtype=dtype)


def nansum(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.sum, axis, keepdims, skip_nan=True)


def min(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.min, axis, keepdims)


def max(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.max, axis, keepdims)


def _mean(values):
    return builtins.sum(values) / len(values) if values else math.nan


def mean(a, axis=None, dtype=None, *, keepdims=False):
    return _reduce(a, _mean, axis, keepdims, dtype=dtype)


def nanmean(a, axis=None, *, keepdims=False):
    return _reduce(a, _mean, axis, keepdims, skip_nan=True)


def _variance(values, ddof):
    if not values:
        return math.nan
    center = _mean(values)
    total = builtins.sum((x - center) * (x - center) for x in values)
    if len(values) <= ddof:
        return math.inf if total > 0 else math.nan
    return total / (len(values) - ddof)


def _variance_dtype(a):
    return "float64" if _is_masked(a) else None


def var(a, axis=None, ddof=0, *, keepdims=False):
    return _reduce(
        a,
        lambda values: _variance(values, ddof),
        axis,
        keepdims,
        dtype=_variance_dtype(a),
    )


def std(a, axis=None, ddof=0, *, keepdims=False):
    return _reduce(
        a,
        lambda values: math.sqrt(_variance(values, ddof)),
        axis,
        keepdims,
        dtype=_variance_dtype(a),
    )


def percentile(a, q, axis=None, *, keepdims=False):
    if not 0 <= q <= 100:
        raise ValueError("percentile must be between 0 and 100")

    def quantile(values):
        if not values or builtins.any(map(math.isnan, values)):
            return math.nan
        values.sort()
        pos = (len(values) - 1) * q / 100
        lower = math.floor(pos)
        upper = math.ceil(pos)
        return values[lower] + (pos - lower) * (values[upper] - values[lower])

    return _reduce(a, quantile, axis, keepdims)


def median(a, axis=None, *, keepdims=False):
    return percentile(a, 50, axis, keepdims=keepdims)


def _argmin(values):
    return builtins.min(
        range(len(values)),
        key=lambda i: (not math.isnan(values[i]), values[i]),
    )


def _argmax(values):
    return builtins.max(
        range(len(values)), key=lambda i: (math.isnan(values[i]), values[i])
    )


def argmin(a, axis=None, *, keepdims=False):
    return _reduce(a, _argmin, axis, keepdims)


def argmax(a, axis=None, *, keepdims=False):
    return _reduce(a, _argmax, axis, keepdims)


def _sorted(a, axis, indices):
    a = asarray(a)
    if axis is None:
        a = a.ravel()
        axis = 0
    axis = a._axis(axis)
    _, groups = _groups(a, axis, False)
    data = []
    for values in groups:
        order = sorted(
            range(len(values)),
            key=lambda i: (math.isnan(values[i]), values[i]),
        )
        data.extend(order if indices else (values[i] for i in order))

    # Each sorted group is contiguous here. Restore the original axis order.
    axes = list(range(a.ndim))
    axes.append(axes.pop(axis))
    result = _view(
        data, tuple(a.shape[i] for i in axes), "int64" if indices else a.dtype
    )
    return result.transpose([axes.index(i) for i in range(a.ndim)])


def sort(a, axis=-1):
    return _sorted(a, axis, False)


def argsort(a, axis=-1):
    return _sorted(a, axis, True)


def unique(a):
    a = asarray(a)
    values = set()
    has_nan = False
    for value in a._flat():
        if math.isnan(value):
            has_nan = True
        else:
            values.add(value)
    data = sorted(values)
    if has_nan:
        data.append(math.nan)
    return _view(data, (len(data),), a.dtype)


def nanmin(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.min, axis, keepdims, skip_nan=True)


def nanmax(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.max, axis, keepdims, skip_nan=True)


def nanmedian(a, axis=None, *, keepdims=False):
    from statistics import median

    return _reduce(
        a,
        lambda g: median(g) if g else math.nan,
        axis,
        keepdims,
        skip_nan=True,
    )


def all(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.all, axis, keepdims)


def any(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.any, axis, keepdims)
