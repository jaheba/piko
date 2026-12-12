"""Validation for column names and values."""

import json
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from itertools import repeat, zip_longest
from math import isnan
from typing import cast

# Monty supports assignment-style aliases.
Scalar = bool | int | float | str | date | datetime | timedelta | None
# Columns own nested dictionaries and tuples, and export recursive copies.
Cell = Scalar | tuple["Cell", ...] | dict[str, "Cell"]
Value = Scalar | list["Value"] | dict[str, "Value"]
Columns = dict[str, list[Cell]]
_KeyScalar = Scalar | tuple[()]
_CellKey = Scalar | tuple

Boolean = "Boolean"
Int64 = "Int64"
Float64 = "Float64"
String = "String"
Null = "Null"
Date = "Date"
Datetime = "Datetime"
Duration = "Duration"

_DIRECT_KEY_TYPES = (Boolean, Int64, String, Null, Date, Duration)
_DTYPES = (Boolean, Int64, Float64, String, Null, Date, Datetime, Duration)
_TEXT_TYPES = (Boolean, Int64, Float64, String, Date, Datetime, Null)
_ListOrderKey = tuple[tuple[int, Scalar | tuple], ...]
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def _is_list(dtype: str) -> bool:
    return dtype.startswith("List(") and dtype.endswith(")")


def _is_struct(dtype: str) -> bool:
    return dtype.startswith("Struct(") and dtype.endswith(")")


@lru_cache(maxsize=128)
def _struct_fields(dtype: str) -> dict[str, str]:
    """Share decoded fields across cells. Copy before modifying a schema."""
    return json.loads(dtype[7:-1])


def _valid_dtype(dtype: object) -> bool:
    if not isinstance(dtype, str):
        return False
    if dtype in _DTYPES:
        return True
    if _is_list(dtype):
        return _valid_dtype(dtype[5:-1])
    if not _is_struct(dtype):
        return False
    try:
        fields = _struct_fields(dtype)
    except ValueError:
        return False
    return isinstance(fields, dict) and all(
        isinstance(name, str) and name and _valid_dtype(field)
        for name, field in fields.items()
    )


def List(inner: str) -> str:
    """Return a list dtype with the given element type."""
    if not _valid_dtype(inner):
        raise ValueError(f"unknown list element type {inner!r}")
    return f"List({inner})"


def Struct(fields: dict[str, str]) -> str:
    """Return a struct dtype from an ordered mapping of field types."""
    if not isinstance(fields, dict):
        raise TypeError("Struct expects a mapping of field names to types")
    for name, dtype in fields.items():
        _name(name)
        if not _valid_dtype(dtype):
            raise ValueError(f"unknown type {dtype!r} for field {name!r}")
    return (
        "Struct("
        + json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
        + ")"
    )


def _iter_column_rows(columns, height):
    # All columns have the same height. zip_longest stays lazy on Monty,
    # whose built-in zip materializes the entire set of row tuples.
    return zip_longest(*columns) if columns else repeat((), height)


def _export_cell(value: Cell) -> Value:
    if isinstance(value, tuple):
        return [_export_cell(item) for item in value]
    if isinstance(value, dict):
        return {name: _export_cell(item) for name, item in value.items()}
    return value


def _export_values(dtype, values):
    # Scalar cells are immutable. Copy nested cells only as the caller consumes them.
    return (
        map(_export_cell, values)
        if dtype.startswith(("List(", "Struct("))
        else values
    )


def _direct_datetime_order(columns):
    """Fixed-offset datetimes can be ordered directly when awareness agrees."""
    aware = None
    for column in columns:
        for value in column:
            if value is None:
                continue
            zone = value.tzinfo
            if zone is not None and not isinstance(zone, timezone):
                return False
            if aware is not None and aware != (zone is not None):
                return False
            aware = zone is not None
    return True


def _datetime_key(value: datetime) -> datetime:
    if value.tzinfo is None or isinstance(value.tzinfo, timezone):
        return value

    # Freeze the observed offset. Python ignores fold when two datetimes
    # share a zone, even when they represent instants an hour apart.
    offset = value.utcoffset()
    return value.replace(tzinfo=None if offset is None else timezone(offset))


def _scalar_order_key(value: Scalar) -> tuple[int, Scalar]:
    # Null precedes ordinary values and all NaNs tie after them.
    if value is None:
        return (0, None)
    if isinstance(value, float) and isnan(value):
        return (2, None)
    if isinstance(value, datetime):
        return (1, _datetime_key(value))
    return (1, value)


def _nested_order_key(value: Cell) -> tuple[int, Scalar | tuple]:
    if isinstance(value, tuple):
        return (1, _list_order_key(value))
    if isinstance(value, dict):
        return (1, _list_order_key(tuple(value.values())))
    return _scalar_order_key(value)


def _list_order_key(value: tuple[Cell, ...]) -> _ListOrderKey:
    return tuple(_nested_order_key(item) for item in value)


def _key_scalar(value: Scalar) -> _KeyScalar:
    if isinstance(value, datetime):
        return _datetime_key(value)
    # An empty tuple cannot be a scalar value and gives all NaNs the same key.
    return () if isinstance(value, float) and isnan(value) else value


def _cell_key(value: Cell) -> _CellKey:
    """Canonicalize NaNs and nested values for hashing."""
    if isinstance(value, tuple):
        return tuple(_cell_key(item) for item in value)
    if isinstance(value, dict):
        return (
            "struct",
            tuple((name, _cell_key(item)) for name, item in value.items()),
        )
    return _key_scalar(value)


def _column_keys(dtype, values):
    return values if dtype in _DIRECT_KEY_TYPES else map(_cell_key, values)


def _list_contains(dtype, choices, value):
    if dtype in _DIRECT_KEY_TYPES:
        return value in choices
    return _cell_key(value) in _column_keys(dtype, choices)


def _row_keys(key_data, height, reverse=False):
    """Iterate hash keys in row order, normalizing only columns that need it."""
    columns = []
    for dtype, values in key_data:
        if reverse:
            values = reversed(values)
        columns.append(_column_keys(dtype, values))
    if len(columns) == 1:
        return columns[0]
    return _iter_column_rows(columns, height)


def _enumerate_rows(values, height):
    # Monty materializes enumerate. The index and value streams have equal length.
    return zip_longest(range(height), values)


def _group_rows(key_data, height):
    """Partition row indices in first-seen order using typed key columns."""
    if not key_data:
        return [list(range(height))] if height else []

    return _group_indices(key_data, height).values()


def _group_indices(key_data, height, rows=None):
    """Keep normalized keys so a later CSV batch can resume each group."""
    if rows is None:
        pairs = _enumerate_rows(_row_keys(key_data, height), height)
    else:
        # Keep original row indices for reductions. Gather only group keys.
        keys = [
            (dtype, [values[i] for i in rows]) for dtype, values in key_data
        ]
        pairs = zip_longest(rows, _row_keys(keys, len(rows)))
    groups = {}
    for i, key in pairs:
        group = groups.get(key)
        if group is None:
            groups[key] = [i]
        else:
            group.append(i)
    return groups


def _validate_filter_dtype(dtype: str) -> None:
    if dtype not in (Boolean, Null):
        raise TypeError("filter expects a Boolean expression")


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


def _column_type(
    name: str, values: list[Scalar] | tuple[Scalar, ...] | range
) -> str:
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
    name: str,
    values: list[Value] | tuple[Value, ...] | range,
    declared: str | None = None,
    *,
    promote_numeric: bool = False,
) -> tuple[str, list[Cell]]:
    """Infer or validate the dtype and copy the column into frame storage."""
    if isinstance(values, range) and values and declared in (None, Int64):
        # Every range element lies between the two endpoints, even for negative steps.
        _check_int(values[0])
        _check_int(values[-1])
        return Int64, list(values)
    first = None
    for value in values:
        if value is not None:
            first = value
            break
    if isinstance(first, list) or (
        first is None and declared is not None and _is_list(declared)
    ):
        if declared is not None and not _is_list(declared):
            raise TypeError(
                f"column {name!r} contains lists, expected {declared}"
            )
        flattened = []
        for value in values:
            if value is None:
                continue
            if not isinstance(value, list):
                raise TypeError(f"column {name!r} expects lists or None")
            flattened.extend(value)
        try:
            inner, packed = _input_column(
                name,
                flattened,
                None if declared is None else declared[5:-1],
                promote_numeric=promote_numeric,
            )
        except TypeError as error:
            if declared is None:
                raise
            raise TypeError(
                f"column {name!r} expected {declared} ({error})"
            ) from error
        offset = 0
        cells = []
        for value in values:
            if value is None:
                cells.append(None)
            else:
                end = offset + len(value)
                cells.append(tuple(packed[offset:end]))
                offset = end
        return f"List({inner})", cells

    if isinstance(first, dict) or (
        first is None and declared is not None and _is_struct(declared)
    ):
        if declared is not None and not _is_struct(declared):
            raise TypeError(
                f"column {name!r} contains structs, expected {declared}"
            )
        fields = {} if declared is None else _struct_fields(declared).copy()
        for value in values:
            if value is None:
                continue
            if not isinstance(value, dict):
                raise TypeError(
                    f"column {name!r} expects dictionaries or None"
                )
            for field in value:
                _name(field)
                if declared is None:
                    fields.setdefault(field, None)
                elif field not in fields:
                    raise ValueError(
                        f"unknown field {field!r} in column {name!r}"
                    )

        field_columns = {}
        for field, dtype in fields.items():
            fields[field], field_columns[field] = _input_column(
                f"{name}.{field}",
                [
                    None if value is None else value.get(field)
                    for value in values
                ],
                dtype,
                promote_numeric=promote_numeric,
            )
        return Struct(fields), [
            None
            if value is None
            else {field: column[i] for field, column in field_columns.items()}
            for i, value in enumerate(values)
        ]

    if promote_numeric and declared in (Int64, Float64):
        # A numeric schema can widen Python values without parsing strings
        # or truncating floats to integers.
        allowed = (bool, int, float) if declared == Float64 else (bool, int)
        cells = []
        for value in values:
            if value is None:
                cells.append(None)
            elif type(value) in allowed:
                cells.append(
                    float(value)
                    if declared == Float64
                    else _check_int(int(value))
                )
            else:
                raise TypeError(f"column {name!r} expected {declared}")
        return declared, cells

    scalars = cast("list[Scalar] | tuple[Scalar, ...] | range", values)
    dtype = _column_type(name, scalars)
    if declared is not None and dtype not in (Null, declared):
        raise TypeError(
            f"column {name!r} has type {dtype}, expected {declared}"
        )
    return declared if declared is not None else dtype, list(scalars)


_NUMERIC_TYPES = (Boolean, Int64, Float64)


def _relaxed_type(left: str, right: str, *, widen_scalars=False) -> str | None:
    if left == right or right == Null:
        return left
    if left == Null:
        return right
    if left in _NUMERIC_TYPES and right in _NUMERIC_TYPES:
        return _NUMERIC_TYPES[
            max(_NUMERIC_TYPES.index(left), _NUMERIC_TYPES.index(right))
        ]
    if widen_scalars:
        if (
            String in (left, right)
            and left in _TEXT_TYPES
            and right in _TEXT_TYPES
        ):
            return String
        if (left, right) in ((Date, Datetime), (Datetime, Date)):
            return Datetime
    if _is_list(left) and _is_list(right):
        inner = _relaxed_type(
            left[5:-1], right[5:-1], widen_scalars=widen_scalars
        )
        if inner is not None:
            return f"List({inner})"
    if _is_struct(left) and _is_struct(right):
        fields, other = _struct_fields(left), _struct_fields(right)
        # Polars keeps the field order of the wider struct, favoring the left on ties.
        if len(other) > len(fields):
            fields, other = other, fields
        fields = fields.copy()
        for name, dtype in other.items():
            common = _relaxed_type(
                fields.get(name, Null), dtype, widen_scalars=widen_scalars
            )
            if common is None:
                return None
            fields[name] = common
        return Struct(fields)
    return None


def _text_value(value):
    if isinstance(value, datetime):
        return value.isoformat(" ", "microseconds")
    if isinstance(value, float):
        if isnan(value):
            return "NaN"
        mantissa, marker, exponent = str(value).partition("e")
        # Match the exponent spelling used when Polars casts a float to text.
        if marker:
            if int(exponent) == -5:
                sign = "-" if mantissa.startswith("-") else ""
                return sign + "0.0000" + mantissa.lstrip("-").replace(".", "")
            return (
                mantissa
                + "e"
                + ("+" if exponent.startswith("+") else "")
                + str(int(exponent))
            )
    return str(value).lower() if isinstance(value, bool) else str(value)


def _promote_cell(value: Cell, dtype: str) -> Cell:
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_promote_cell(item, dtype[5:-1]) for item in value)
    if isinstance(value, dict):
        return {
            name: _promote_cell(value.get(name), field)
            for name, field in _struct_fields(dtype).items()
        }
    if dtype == Float64:
        return float(value)
    if dtype == Int64:
        return int(value)
    if (
        dtype == Datetime
        and isinstance(value, date)
        and not isinstance(value, datetime)
    ):
        return datetime(value.year, value.month, value.day)
    if dtype == String and not isinstance(value, str):
        return _text_value(value)
    return value


def _common(types, *, widen_scalars=False):
    dtype = "Null"
    for other in types:
        common = _relaxed_type(dtype, other, widen_scalars=widen_scalars)
        if common is None:
            raise TypeError(
                f"incompatible expression types {dtype} and {other}"
            )
        dtype = common
    return dtype


def _order_key(value):
    return _nested_order_key(value)
