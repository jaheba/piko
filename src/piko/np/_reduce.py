"""One-axis reductions in logical array order."""

import builtins
import math

from piko.np._array import _offsets, _result, _view, asarray


def _groups(a, axis, keepdims):
    if axis is None:
        shape = (1,) * a.ndim if keepdims else ()
        return shape, (list(a._flat()),)

    axis = a._axis(axis)
    shape = a.shape[:axis] + a.shape[axis + 1 :]
    strides = a._strides[:axis] + a._strides[axis + 1 :]
    starts = _offsets(shape, strides, a._offset)
    groups = (
        [a._data[start + i * a._strides[axis]] for i in range(a.shape[axis])]
        for start in starts
    )
    if keepdims:
        shape = shape[:axis] + (1,) + shape[axis:]
    return shape, groups


def _reduce(a, op, axis, keepdims, *, skip_nan=False):
    a = asarray(a)
    shape, groups = _groups(a, axis, keepdims)
    if skip_nan:
        groups = ([x for x in group if not math.isnan(x)] for group in groups)

    target = a.dtype
    if op is builtins.sum:
        if target.startswith("uint"):
            target = "uint64"
        elif not target.startswith("float"):
            target = "int64"
    elif op in (builtins.min, builtins.max):
        if a.dtype.startswith("float"):
            extreme = op

            def op(values):
                return (
                    math.nan
                    if any(map(math.isnan, values))
                    else extreme(values)
                )
    elif op in (_argmin, _argmax):
        target = "int64"
    elif not target.startswith("float"):
        target = "float64"
    return _result(map(op, groups), shape, target)


def sum(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.sum, axis, keepdims)


def nansum(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.sum, axis, keepdims, skip_nan=True)


def min(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.min, axis, keepdims)


def max(a, axis=None, *, keepdims=False):
    return _reduce(a, builtins.max, axis, keepdims)


def _mean(values):
    return builtins.sum(values) / len(values) if values else math.nan


def mean(a, axis=None, *, keepdims=False):
    return _reduce(a, _mean, axis, keepdims)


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


def var(a, axis=None, ddof=0, *, keepdims=False):
    return _reduce(a, lambda values: _variance(values, ddof), axis, keepdims)


def std(a, axis=None, ddof=0, *, keepdims=False):
    return _reduce(
        a, lambda values: math.sqrt(_variance(values, ddof)), axis, keepdims
    )


def percentile(a, q, axis=None, *, keepdims=False):
    if not 0 <= q <= 100:
        raise ValueError("percentile must be between 0 and 100")

    def quantile(values):
        if not values or any(map(math.isnan, values)):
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
