"""Validation for column names and scalar values."""

# Monty supports assignment-style aliases.
Scalar = bool | int | float | str | None
Columns = dict[str, list[Scalar]]

Boolean = "Boolean"
Int64 = "Int64"
Float64 = "Float64"
String = "String"
Null = "Null"

_DTYPES = (Boolean, Int64, Float64, String, Null)
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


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
    raise TypeError("expected a bool, int, float, str, or None")


def _column_type(name: str, values: list[Scalar] | tuple[Scalar, ...]) -> str:
    """Infer a column type and reject mixed non-null values."""
    dtype = Null
    for value in values:
        current = _scalar_type(value)
        if current == Null:
            continue
        if dtype != Null and dtype != current:
            raise ValueError(f"column {name!r} contains mixed types")
        dtype = current
    return dtype
