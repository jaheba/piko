"""Copy numeric columns across the boundary between Piko and mutable arrays."""

import math

from piko.np._array import _asanyarray, _view
from piko.np._dtype import _NAMES, _cast, _promote
from piko.np._dtype import dtype as _dtype

from piko._schema import Boolean, Null


def _column_type(series):
    if series.dtype == Null:
        return "float64"
    name = "bool" if series.dtype == Boolean else series.dtype.lower()
    if name not in _NAMES:
        raise TypeError(f"cannot export {series.dtype} to a numeric array")
    if None in series._values and not name.startswith("float"):
        return "float64"
    return name


def _export(columns, shape, dtype):
    target = None
    for series in columns:
        name = _column_type(series)
        target = name if target is None else _promote(target, name)
    target = _dtype(dtype) if dtype is not None else target or "float64"
    cast = _cast(target)

    def convert(value):
        if value is None:
            if not target.startswith("float"):
                raise ValueError("nulls require a floating-point array dtype")
            return math.nan
        return cast(value)

    if len(shape) == 1:
        data = [convert(value) for value in columns[0]._values]
    else:
        rows = zip(*(series._values for series in columns))
        data = [convert(value) for row in rows for value in row]
    return _view(data, shape, target)


def _column_dtype(dtype):
    if dtype not in _NAMES:
        raise TypeError(f"cannot import {dtype} into a Piko column")
    return _NAMES[dtype]


def _series_input(values):
    a = _asanyarray(values)
    if a.ndim != 1:
        raise ValueError("Series requires a one-dimensional array")
    return _column_dtype(a.dtype), a.tolist()


def _frame_input(data, names, orient):
    from piko._construct import _constructor_names
    from piko._series import _series

    a = _asanyarray(data)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    elif a.ndim != 2:
        raise ValueError("DataFrame requires a one- or two-dimensional array")
    elif orient == "col" or (
        orient is None and names and len(names) == a.shape[0] != a.shape[1]
    ):
        a = a.T

    height, width = a.shape
    names = _constructor_names(names, width)
    columns = {
        name: _series(name, _column_dtype(a.dtype), column.tolist())
        for name, column in zip(names, a.T)
    }
    return columns, height
