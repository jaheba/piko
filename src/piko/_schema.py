"""Validation for column names and values."""

from datetime import date, datetime, timedelta
from math import isnan
from typing import cast

# Monty supports assignment-style aliases.
Scalar = bool | int | float | str | date | datetime | timedelta | None
# List values are immutable internally so frames can share columns.
Cell = Scalar | tuple[Scalar, ...]
Value = Scalar | list[Scalar]
Columns = dict[str, list[Cell]]
_KeyScalar = Scalar | tuple[()]
_CellKey = Scalar | tuple[_KeyScalar, ...]
_RowKey = tuple[_CellKey, ...]

Boolean = "Boolean"
Int64 = "Int64"
Float64 = "Float64"
String = "String"
Null = "Null"
Date = "Date"
Datetime = "Datetime"
Duration = "Duration"

_DTYPES = (Boolean, Int64, Float64, String, Null, Date, Datetime, Duration)
_LIST_DTYPES = tuple(f"List({dtype})" for dtype in _DTYPES)
_ListOrderKey = tuple[tuple[int, Scalar], ...]
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def _export_cell(value: Cell) -> Value:
    return list(value) if isinstance(value, tuple) else value


def _scalar_order_key(value: Scalar) -> tuple[int, Scalar]:
    # Null precedes ordinary values and all NaNs tie after them.
    if value is None:
        return (0, None)
    if isinstance(value, float) and isnan(value):
        return (2, None)
    return (1, value)


def _list_order_key(value: tuple[Scalar, ...]) -> _ListOrderKey:
    return tuple(_scalar_order_key(item) for item in value)


def _key_scalar(value: Scalar) -> _KeyScalar:
    # An empty tuple cannot be a scalar value and gives all NaNs the same key.
    return () if isinstance(value, float) and isnan(value) else value


def _cell_key(value: Cell) -> _CellKey:
    """Canonicalize NaNs in both scalar and list values for hashing."""
    if isinstance(value, tuple):
        return tuple(_key_scalar(item) for item in value)
    return _key_scalar(value)


def _row_key(columns: list[list[Cell]], row: int) -> _RowKey:
    """Build a hashable row key, preserving nulls for the caller to handle."""
    key: list[_CellKey] = []
    for column in columns:
        key.append(_cell_key(column[row]))
    return tuple(key)


def _name(value: object) -> str:
    """Validate a column name and return it unchanged."""
    if not isinstance(value, str) or not value:
        raise ValueError("column names must be non-empty strings")
    return value


def _check_int(value: int) -> int:
    """Return an integer that fits in signed 64 bits or raise OverflowError."""
    if not _INT64_MIN <= value <= _INT64_MAX:
        raise OverflowError("Piko integers must fit in signed 64 bits")
    return value


def _scalar_type(value: object) -> str:
    """Return the dtype name for a supported scalar and validate integer range."""
    if value is None:
        return Null
    if type(value) is bool:
        return Boolean
    if type(value) is int:
        _check_int(value)
        return Int64
    if type(value) is float:
        return Float64
    if type(value) is str:
        return String
    if type(value) is datetime:
        return Datetime
    if type(value) is date:
        return Date
    if type(value) is timedelta:
        return Duration
    raise TypeError(
        "expected a bool, int, float, str, or None, or a temporal value"
    )


def _column_type(name: str, values: list[Scalar] | tuple[Scalar, ...]) -> str:
    """Infer a column type and reject mixed non-null values."""
    remaining = iter(values)
    for first in remaining:
        if first is not None:
            break
    else:
        return Null

    dtype = _scalar_type(first)
    expected_type = type(first)
    if expected_type is int:
        # Only integer columns need a range check on each matching value.
        for value in remaining:
            if type(value) is int:
                if not _INT64_MIN <= value <= _INT64_MAX:
                    _check_int(value)
            elif value is not None:
                break
        else:
            return dtype
    else:
        for value in remaining:
            if type(value) is not expected_type and value is not None:
                break
        else:
            return dtype

    # Preserve unsupported-type and overflow errors before reporting mixed types.
    _scalar_type(value)
    raise ValueError(f"column {name!r} contains mixed types")


def _input_column(
    name: str, values: list[Value] | tuple[Value, ...]
) -> tuple[str, list[Cell]]:
    """Infer an input column's type and copy its values into frame storage."""
    first = None
    for value in values:
        if value is not None:
            first = value
            break
    if not isinstance(first, list):
        scalars = cast("list[Scalar] | tuple[Scalar, ...]", values)
        return _column_type(name, scalars), list(scalars)

    inner_dtype = Null
    cells: list[Cell] = []
    for value in values:
        if value is None:
            cells.append(None)
            continue
        if not isinstance(value, list):
            raise TypeError(f"column {name!r} expects lists or None")
        # Empty and all-null lists let other rows determine the element type.
        current = _column_type(name, value)
        if current != Null:
            if inner_dtype != Null and current != inner_dtype:
                raise ValueError(f"column {name!r} contains mixed types")
            inner_dtype = current
        cells.append(tuple(value))
    return f"List({inner_dtype})", cells


_NUMERIC_TYPES = (Boolean, Int64, Float64)


def _relaxed_type(left: str, right: str) -> str | None:
    if left == right or right == Null:
        return left
    if left == Null:
        return right
    if left in _NUMERIC_TYPES and right in _NUMERIC_TYPES:
        return _NUMERIC_TYPES[
            max(_NUMERIC_TYPES.index(left), _NUMERIC_TYPES.index(right))
        ]
    if left.startswith("List(") and right.startswith("List("):
        inner = _relaxed_type(left[5:-1], right[5:-1])
        if inner is not None:
            return f"List({inner})"
    return None


def _promote_cell(value: Cell, dtype: str) -> Cell:
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(
            cast("Scalar", _promote_cell(item, dtype[5:-1])) for item in value
        )
    if dtype == Float64:
        return float(value)
    if dtype == Int64:
        return int(value)
    return value


def _common(types):
    dtype = "Null"
    for other in types:
        common = _relaxed_type(dtype, other)
        if common is None:
            raise TypeError(
                f"incompatible expression types {dtype} and {other}"
            )
        dtype = common
    return dtype


def _order_key(value):
    return (
        _list_order_key(value)
        if isinstance(value, tuple)
        else _scalar_order_key(value)
    )
