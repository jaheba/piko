"""Reductions in logical array order."""

import builtins
import cmath
import math
import warnings

from piko.np._array import (
    _axes,
    _is_masked,
    _offsets,
    _result,
    _view,
    _write_out,
    asarray,
)
from piko.np._dtype import dtype as _dtype


def _groups(a, axis, keepdims):
    """Walk a logical reduction group using only the selected axis strides."""
    if axis is None:
        return (1,) * a.ndim if keepdims else (), iter((list(a._flat()),))

    axes = _axes(axis, a.ndim)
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


def _order_key(x):
    # Complex values sort lexicographically by real and imaginary component.
    return (x.real, x.imag) if isinstance(x, complex) else x


def _reduction_dtype(op, dtype):
    if op in (builtins.all, builtins.any):
        return "bool"
    if op in (_argmin, _argmax):
        return "int64"
    if op is builtins.sum:
        if dtype.kind == "u":
            return "uint64"
        if dtype.kind not in "fcO":
            return "int64"
    if op in (builtins.min, builtins.max, builtins.sum) or dtype.kind in "fcO":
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
            values = [x for x in values if not cmath.isnan(x)]
        if op in (builtins.min, builtins.max):
            if skip_nan and not values and data.dtype.kind in "fc":
                return math.nan
            if data.dtype.kind == "c":
                for value in values:
                    if cmath.isnan(value):
                        return value
                return op(values, key=_order_key)
            if data.dtype.kind == "f" and builtins.any(
                map(math.isnan, values)
            ):
                return math.nan
        return op(values)

    result = _result(map(reduce_group, groups), shape, target)
    if masks is None or op in (_argmin, _argmax):
        return result
    if not shape:
        return ma.masked if missing[0] else result
    return ma.MaskedArray(result, _view(missing, shape, "bool"))


def sum(a, axis=None, dtype=None, *, keepdims=False):
    """Sum values over the selected axes or the entire array by default.

    Use keepdims=True to retain the reduced axes with length one.
    """
    return _reduce(a, builtins.sum, axis, keepdims, dtype=dtype)


def nansum(a, axis=None, *, keepdims=False):
    """Sum values along the selected axes, treating NaNs as zero."""
    return _reduce(a, builtins.sum, axis, keepdims, skip_nan=True)


def min(a, axis=None, *, keepdims=False):
    """Return the minimum over the selected axes, propagating NaNs."""
    return _reduce(a, builtins.min, axis, keepdims)


def max(a, axis=None, *, keepdims=False):
    """Return the maximum over the selected axes, propagating NaNs."""
    return _reduce(a, builtins.max, axis, keepdims)


def _mean(values):
    return builtins.sum(values) / len(values) if values else math.nan


def mean(a, axis=None, dtype=None, *, keepdims=False):
    """Average unmasked values over the selected axes."""
    return _reduce(a, _mean, axis, keepdims, dtype=dtype)


def nanmean(a, axis=None, *, keepdims=False):
    """Compute the mean excluding NaNs, yielding NaN for an all-NaN slice."""
    return _reduce(a, _mean, axis, keepdims, skip_nan=True)


def _group_variance(values, ddof):
    if not values:
        return math.nan
    center = _mean(values)
    if isinstance(center, complex):
        total = builtins.sum(abs(x - center) ** 2 for x in values)
    else:
        total = builtins.sum((x - center) * (x - center) for x in values)
    if len(values) <= ddof:
        return math.inf if total > 0 else math.nan
    return total / (len(values) - ddof)


def _variance(a, axis, ddof, keepdims, *, root=False):
    from piko.np._array import _asanyarray

    a = _asanyarray(a)
    target = {"complex64": "float32", "complex128": "float64"}.get(a.dtype)
    if _is_masked(a):
        target = "float64"

    def variance(values):
        value = _group_variance(values, ddof)
        return math.sqrt(value) if root else value

    return _reduce(a, variance, axis, keepdims, dtype=target)


def var(a, axis=None, ddof=0, *, keepdims=False):
    """Compute the variance over the selected axes.

    The divisor is the observation count minus ddof. The default ddof=0 gives
    the population variance.
    """
    return _variance(a, axis, ddof, keepdims)


def std(a, axis=None, ddof=0, *, keepdims=False):
    """Compute the standard deviation over the selected axes.

    The divisor is the observation count minus ddof. The default ddof=0 gives
    the population standard deviation.
    """
    return _variance(a, axis, ddof, keepdims, root=True)


def percentile(a, q, axis=None, *, keepdims=False):
    """Compute a single percentile from 0 to 100 by linear interpolation."""
    if not 0 <= q <= 100:
        raise ValueError("percentile must be between 0 and 100")

    def quantile(values):
        if not values or builtins.any(map(cmath.isnan, values)):
            return math.nan
        values.sort()
        pos = (len(values) - 1) * q / 100
        lower = math.floor(pos)
        upper = math.ceil(pos)
        return values[lower] + (pos - lower) * (values[upper] - values[lower])

    return _reduce(a, quantile, axis, keepdims)


def _middle(values):
    values.sort(key=_order_key if isinstance(values[0], complex) else None)
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    """Return the median along the selected axes, optionally writing into out.

    The calculation uses private copies even when overwrite_input=True.
    """
    from piko.np._array import _asanyarray
    from piko.np._temporal import _duration_median

    a = _asanyarray(a)
    if a.dtype.kind == "m":
        value = _reduce(
            a,
            lambda values: _duration_median(values, a.dtype),
            axis,
            keepdims,
            dtype=a.dtype,
        )
        return _write_out(value, out)

    # Reduction groups are already private copies, even when the caller
    # permits mutation of the input.
    def middle(values):
        if not values:
            warnings.warn("Mean of empty slice.", RuntimeWarning, stacklevel=3)
            warnings.warn(
                "invalid value encountered in divide",
                RuntimeWarning,
                stacklevel=3,
            )
            return math.nan
        for x in values:
            if isinstance(x, (float, complex)) and cmath.isnan(x):
                return x
        return _middle(values)

    return _write_out(_reduce(a, middle, axis, keepdims), out)


def _argmin(values):
    return builtins.min(
        range(len(values)),
        key=lambda i: (not cmath.isnan(values[i]), _order_key(values[i])),
    )


def _argmax(values):
    return builtins.max(
        range(len(values)),
        key=lambda i: (cmath.isnan(values[i]), _order_key(values[i])),
    )


def argmin(a, axis=None, *, keepdims=False):
    """Return the index of the first minimum along an axis.

    With axis=None, return a flat index. If a slice contains NaNs, return the
    first NaN's index.
    """
    return _reduce(a, _argmin, axis, keepdims)


def argmax(a, axis=None, *, keepdims=False):
    """Return the index of the first maximum along an axis.

    With axis=None, return a flat index. If a slice contains NaNs, return the
    first NaN's index.
    """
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
            key=lambda i: (cmath.isnan(values[i]), _order_key(values[i])),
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
    """Return a sorted copy along the last axis by default.

    Use axis=None to flatten first.
    """
    return _sorted(a, axis, False)


def argsort(a, axis=-1):
    """Return indices that sort values along an axis.

    Use axis=None for flat indices.
    """
    return _sorted(a, axis, True)


def unique(a):
    """Return sorted distinct values in a vector, keeping at most one NaN."""
    a = asarray(a)
    values = set()
    has_nan = False
    for value in a._flat():
        if cmath.isnan(value):
            has_nan = True
        else:
            values.add(value)
    data = sorted(values, key=_order_key)
    if has_nan:
        data.append(math.nan)
    return _view(data, (len(data),), a.dtype)


def nanmin(a, axis=None, *, keepdims=False):
    """Find the minimum, ignoring NaNs unless all values are NaN."""
    return _reduce(a, builtins.min, axis, keepdims, skip_nan=True)


def nanmax(a, axis=None, *, keepdims=False):
    """Find the maximum, ignoring NaNs unless all values are NaN."""
    return _reduce(a, builtins.max, axis, keepdims, skip_nan=True)


def nanmedian(a, axis=None, *, keepdims=False):
    """Find the median excluding NaNs, yielding NaN for an all-NaN slice."""
    return _reduce(
        a,
        lambda g: _middle(g) if g else math.nan,
        axis,
        keepdims,
        skip_nan=True,
    )


def all(a, axis=None, *, keepdims=False):
    """Test whether every visible value is true along the selected axes."""
    return _reduce(a, builtins.all, axis, keepdims)


def any(a, axis=None, *, keepdims=False):
    """Test whether any visible value is true along the selected axes."""
    return _reduce(a, builtins.any, axis, keepdims)
