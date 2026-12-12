"""Validation for column names and values."""

import json
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from itertools import repeat, zip_longest
from math import copysign, frexp, isfinite, isnan, ldexp
from typing import cast

from piko._decimal import DecimalValue, _decimal_spec, _fixed, _infer_decimal

# Monty supports assignment-style aliases.
Scalar = (
    bool
    | int
    | float
    | str
    | bytes
    | DecimalValue
    | date
    | datetime
    | timedelta
    | None
)
# Columns own nested dictionaries and tuples, and export recursive copies.
Cell = Scalar | tuple["Cell", ...] | dict[str, "Cell"]
Value = Scalar | list["Value"] | dict[str, "Value"]
Columns = dict[str, list[Cell]]
_KeyScalar = Scalar | tuple[()]
_CellKey = Scalar | tuple

Binary = "Binary"
Boolean = "Boolean"
Int8 = "Int8"
Int16 = "Int16"
Int32 = "Int32"
Int64 = "Int64"
Int128 = "Int128"
UInt8 = "UInt8"
UInt16 = "UInt16"
UInt32 = "UInt32"
UInt64 = "UInt64"
UInt128 = "UInt128"
Float16 = "Float16"
Float32 = "Float32"
Float64 = "Float64"
String = "String"
Null = "Null"
Date = "Date"
Datetime = "Datetime"
DatetimeNs = "DatetimeNs"
DatetimeNsUTC = "DatetimeNsUTC"
TimeNs = "TimeNs"
Duration = "Duration"

_SIGNED = (Int8, Int16, Int32, Int64, Int128)
_UNSIGNED = (UInt8, UInt16, UInt32, UInt64, UInt128)
_INTEGERS = _SIGNED + _UNSIGNED
_FLOATS = (Float16, Float32, Float64)
_NUMBERS = _INTEGERS + _FLOATS
_NUMERIC_TYPES = (Boolean, *_NUMBERS)
_WIDTHS = (8, 16, 32, 64, 128)
_BOUNDS = {}
for _width, _signed, _unsigned in zip(_WIDTHS, _SIGNED, _UNSIGNED):
    _half = 1 << (_width - 1)
    _BOUNDS[_signed] = (-_half, _half - 1)
    _BOUNDS[_unsigned] = (0, (1 << _width) - 1)

_DIRECT_KEY_TYPES = (Boolean, *_INTEGERS, String, Null, Date, Duration)
_DTYPES = (
    *_NUMERIC_TYPES,
    Binary,
    String,
    Null,
    Date,
    Datetime,
    Duration,
    DatetimeNs,
    DatetimeNsUTC,
    TimeNs,
)
_TEXT_TYPES = (*_NUMERIC_TYPES, String, Date, Datetime, Null)
_ListOrderKey = tuple[tuple[int, Scalar | tuple], ...]
_INT64_MIN, _INT64_MAX = _BOUNDS[Int64]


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
    if dtype.startswith("Decimal("):
        try:
            _decimal_spec(dtype)
        except ValueError:
            return False
        return True
    if dtype.startswith("Map(") and dtype.endswith(")"):
        inner = dtype[4:-1]
        return (
            _is_struct(inner)
            and _valid_dtype(inner)
            and list(_struct_fields(inner)) == ["key", "value"]
        )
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


def Map(key: str, value: str) -> str:
    """Ordered key/value entries with required keys and nullable values."""
    return "Map(" + Struct({"key": key, "value": value}) + ")"


def _map_entries(value):
    if value is None:
        return None
    if isinstance(value, dict):
        value = list(value.items())
    if not isinstance(value, (list, tuple)):
        raise TypeError("Map expects a mapping or a sequence of entries")
    result = []
    for entry in value:
        if isinstance(entry, dict):
            if set(entry) != {"key", "value"}:
                raise ValueError("Map entries require key and value fields")
            key, item = entry["key"], entry["value"]
        elif isinstance(entry, (tuple, list)) and len(entry) == 2:
            key, item = entry
        else:
            raise TypeError("expected a key/value pair")
        if key is None:
            raise ValueError("Map keys cannot be null")
        result.append({"key": key, "value": item})
    return result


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
        if dtype.startswith(("List(", "Struct(", "Map("))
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


def _check_int(value: int, dtype: str = Int64) -> int:
    lower, upper = _BOUNDS[dtype]
    if not lower <= value <= upper:
        sign = "unsigned" if lower == 0 else "signed"
        width = dtype.split("Int")[1]
        raise OverflowError(f"Piko integers must fit in {sign} {width} bits")
    return value


def _float_value(value, dtype):
    number = float(value)
    if dtype == Float64 or not isfinite(number) or number == 0:
        return number

    # Monty lacks struct. Round in units of the target format's last bit,
    # keeping the spacing fixed below the smallest normal exponent.
    precision, limit = (11, 16) if dtype == Float16 else (24, 128)
    exponent = frexp(number)[1]
    if exponent > limit:
        return copysign(float("inf"), number)
    # frexp uses a mantissa in [0.5, 1), one exponent above IEEE.
    shift = precision - max(exponent, 3 - limit)
    rounded = round(ldexp(abs(number), shift))
    if exponent == limit and rounded == 1 << precision:
        return copysign(float("inf"), number)
    return copysign(ldexp(float(rounded), -shift), number)


def _number(value, dtype):
    if dtype in _FLOATS:
        return _float_value(value, dtype)
    return _check_int(int(value), dtype)


def _sum_type(dtype):
    if dtype == Boolean:
        return UInt32
    if dtype in (Int8, Int16, UInt8, UInt16, Null):
        return Int64
    return dtype


def _float_type(dtype):
    return dtype if dtype in _FLOATS else Float64


def _integer_literal(value):
    # Polars uses Int32 for ordinary literal expressions, Int64 for columns.
    for dtype in (Int32, Int64, UInt64, Int128, UInt128):
        lower, upper = _BOUNDS[dtype]
        if lower <= value <= upper:
            return dtype
    raise OverflowError("integer literal exceeds 128 bits")


def _literal_type(value, other=None):
    if type(value) is int:
        if other in _INTEGERS:
            # Prefer the same signedness so a small positive scalar does
            # not force an unsigned column into a wider signed result.
            candidates = (
                _UNSIGNED if other in _UNSIGNED and value >= 0 else _SIGNED
            )
            for dtype in candidates:
                lower, upper = _BOUNDS[dtype]
                if lower <= value <= upper:
                    return dtype
            return _integer_literal(value)
        if other in _FLOATS:
            return other
        return _integer_literal(value)
    if type(value) is float and other in _FLOATS:
        return other
    return _scalar_type(value)


def _literal_operand(value, other):
    """Adapt an untyped scalar to the column, including float comparisons."""
    dtype = _literal_type(value, other)
    if dtype in _FLOATS:
        value = _float_value(value, dtype)
    return dtype, value


def _signed_target(dtype, other, *, literal=False):
    """Return the signed cast needed when the common type loses a sign bit."""
    if dtype == UInt128 and other in _SIGNED:
        return Int128
    # A negative scalar fitting i64 promotes UInt64 to Int64 in Polars.
    # An explicitly typed signed column instead promotes the pair to Int128.
    if literal and dtype == UInt64 and other in (Int8, Int16, Int32, Int64):
        return Int64
    return None


def _signed_values(values, target, *, strict=False):
    """Apply a potentially lossy unsigned-to-signed conversion."""
    upper = _BOUNDS[target][1]
    result = []
    for value in values:
        if value is not None and value > upper:
            if strict:
                _check_int(value, target)
            value = None
        result.append(value)
    return result


def _numeric_supertype(left, right):
    if left == right or right == Boolean:
        return left
    if left == Boolean:
        return right
    if left in _FLOATS or right in _FLOATS:
        # Float16 and Float32 represent every 8- and 16-bit integer,
        # respectively. Larger integer operands promote to Float64.
        if right in _FLOATS:
            left, right = right, left
        if right in _FLOATS:
            return _FLOATS[max(_FLOATS.index(left), _FLOATS.index(right))]
        if right in (Int8, UInt8):
            return left
        if right in (Int16, UInt16) and left != Float64:
            return Float32
        return Float64

    if left in _UNSIGNED and right in _UNSIGNED:
        return _UNSIGNED[max(_UNSIGNED.index(left), _UNSIGNED.index(right))]
    if left in _UNSIGNED:
        left, right = right, left
    if right in _SIGNED:
        return _SIGNED[max(_SIGNED.index(left), _SIGNED.index(right))]
    # Mixed signs need one more bit for the unsigned operand. Polars
    # caps the common width at Int128 even when one side is UInt128.
    index = max(_SIGNED.index(left), _UNSIGNED.index(right) + 1)
    return _SIGNED[min(index, len(_SIGNED) - 1)]


def _scalar_type(value: object) -> str:
    """Return the dtype name for a supported scalar and validate integer range."""
    if value is None:
        return Null
    if type(value) is bool:
        return Boolean
    if type(value) is int:
        if _INT64_MIN <= value <= _INT64_MAX:
            return Int64
        return _integer_literal(value)
    if type(value) is float:
        return Float64
    if type(value) is str:
        return String
    if type(value) is bytes:
        return Binary
    if isinstance(value, DecimalValue):
        return _infer_decimal([value])
    if type(value) is datetime:
        return Datetime
    if type(value) is date:
        return Date
    if type(value) is timedelta:
        return Duration
    raise TypeError(
        "expected a bool, int, float, str, or None, or a temporal value"
    )


def _wide_integer_type(name, values):
    # Revisit the column only when an integer exceeds Int64. Its sign can
    # rule out an unsigned type even if the first wide value was positive.
    low = high = 0
    for value in values:
        if value is None:
            continue
        if type(value) is not int:
            _scalar_type(value)
            raise ValueError(f"column {name!r} contains mixed types")
        low = min(low, value)
        high = max(high, value)

    for dtype in (UInt64, Int128, UInt128):
        lower, upper = _BOUNDS[dtype]
        if lower <= low and high <= upper:
            return dtype
    raise OverflowError(f"column {name!r} has no common 128-bit integer type")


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
        if dtype != Int64:
            return _wide_integer_type(name, values)
        # Only integer columns need a range check on each matching value.
        for value in remaining:
            if type(value) is int:
                if not _INT64_MIN <= value <= _INT64_MAX:
                    return _wide_integer_type(name, values)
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

    # Preserve unsupported-type errors before reporting mixed types.
    _scalar_type(value)
    raise ValueError(f"column {name!r} contains mixed types")


def _nanoseconds(value, dtype):
    if type(value) is not int:
        raise TypeError("expected an integer nanosecond count")
    if dtype == TimeNs and not 0 <= value < 86_400_000_000_000:
        raise ValueError("time outside one day")
    return _check_int(value)


def _input_column(
    name: str,
    values: list[Value] | tuple[Value, ...] | range,
    declared: str | None = None,
    *,
    promote_numeric: bool = False,
) -> tuple[str, list[Cell]]:
    """Infer or validate the dtype and copy the column into frame storage."""
    if (
        isinstance(values, range)
        and values
        and (declared is None or declared in _INTEGERS)
    ):
        # Both endpoints bound the range, including for descending steps.
        first, last = values[0], values[-1]
        if declared is not None:
            _check_int(first, declared)
            _check_int(last, declared)
        elif (
            _INT64_MIN <= first <= _INT64_MAX
            and _INT64_MIN <= last <= _INT64_MAX
        ):
            declared = Int64
        else:
            declared = _wide_integer_type(name, (first, last))
        return declared, list(values)
    first = None
    for value in values:
        if value is not None:
            first = value
            break
    if declared in (DatetimeNs, DatetimeNsUTC, TimeNs):
        for v in values:
            if v is not None:
                _nanoseconds(v, declared)
        return declared, list(values)

    if declared is not None and declared.startswith("Map("):
        # Keep duplicate keys and insertion order in the existing list/struct storage.
        entries = [_map_entries(value) for value in values]
        _, cells = _input_column(
            name,
            entries,
            List(declared[4:-1]),
            promote_numeric=promote_numeric,
        )
        return declared, cells

    if declared is None and isinstance(first, DecimalValue):
        declared = _infer_decimal(values)
    if declared is not None and declared.startswith("Decimal("):
        return declared, [
            None if v is None else _fixed(v, declared) for v in values
        ]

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

    if declared in _NUMBERS:
        # from_dicts requires exact Python types. Frame schemas also allow
        # booleans as numbers and integer inputs for floating-point columns.
        allowed = (float,) if declared in _FLOATS else (int,)
        if promote_numeric:
            allowed = (
                (bool, int, float) if declared in _FLOATS else (bool, int)
            )
        cells = []
        for value in values:
            if value is None:
                cells.append(None)
            elif type(value) in allowed:
                cells.append(_number(value, declared))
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


def _relaxed_type(left: str, right: str, *, widen_scalars=False) -> str | None:
    if left == right or right == Null:
        return left
    if left == Null:
        return right
    if left in _NUMERIC_TYPES and right in _NUMERIC_TYPES:
        return _numeric_supertype(left, right)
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


def _float32_text(value):
    """Render a finite nonzero Float32 using the shortest round-trip decimal."""
    if value < 0:
        return "-" + _float32_text(-value)

    # Nine significant digits suffice for binary32. Remove digits until
    # parsing the rounded decimal would change the stored value.
    shortest = f"{value:.8e}"
    power_of_two = frexp(value)[0] == 0.5
    for places in range(7, -1, -1):
        candidate = f"{value:.{places}e}"
        if _float_value(candidate, Float32) != value:
            if not power_of_two or float(candidate) >= value:
                break
            # At powers of two the upper spacing doubles. The next decimal
            # can round back to the value even when the nearer one falls below.
            coefficient, exponent = candidate.split("e")
            higher = int(coefficient.replace(".", "")) + 1
            candidate = f"{higher}e{int(exponent) - places}"
            if _float_value(candidate, Float32) != value:
                break
        shortest = candidate

    # Polars uses fixed notation for decimal exponents -6 through 12.
    mantissa, exponent = f"{float(shortest):.8e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    power = int(exponent)
    if power < -6 or power > 12:
        return f"{mantissa}e{power:+d}"
    digits = mantissa.replace(".", "")
    point = power + 1
    if point <= 0:
        return "0." + "0" * -point + digits
    if point >= len(digits):
        return digits + "0" * (point - len(digits)) + ".0"
    return digits[:point] + "." + digits[point:]


def _text_value(value, source=None):
    if isinstance(value, datetime):
        return value.isoformat(" ", "microseconds")
    if isinstance(value, float):
        if isnan(value):
            return "NaN"
        # Polars formats Float16 through Float32, using the stored value.
        if source in (Float16, Float32) and isfinite(value) and value != 0:
            return _float32_text(value)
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


def _promote_cell(
    value: Cell, dtype: str, *, source=None, strict=True
) -> Cell:
    if value is None:
        return None
    if isinstance(value, tuple):
        start = 4 if dtype.startswith("Map(") else 5
        inner = dtype[start:-1]
        child = source[start:-1] if source else None
        return tuple(
            _promote_cell(item, inner, source=child, strict=strict)
            for item in value
        )
    if isinstance(value, dict):
        fields = _struct_fields(source) if source else {}
        return {
            name: _promote_cell(
                value.get(name), field, source=fields.get(name), strict=strict
            )
            for name, field in _struct_fields(dtype).items()
        }
    if dtype in _NUMBERS:
        # A mixed signed and UInt128 column can exceed the Int128 range.
        try:
            return _number(value, dtype)
        except OverflowError:
            if strict:
                raise
            return None
    if (
        dtype == Datetime
        and isinstance(value, date)
        and not isinstance(value, datetime)
    ):
        return datetime(value.year, value.month, value.day)
    if dtype == String and not isinstance(value, str):
        return _text_value(value, source)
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
