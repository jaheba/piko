"""Logical equality for eager columns, including nested nulls and NaNs."""

from datetime import date, datetime

from piko._schema import (
    _DIRECT_KEY_TYPES,
    _NUMERIC_TYPES,
    Date,
    Datetime,
    Null,
    _is_list,
    _is_struct,
    _key_scalar,
    _struct_fields,
)


def _equal_types(left, right):
    if left == right or Null in (left, right):
        return True
    if left in _NUMERIC_TYPES and right in _NUMERIC_TYPES:
        return True
    if left in (Date, Datetime) and right in (Date, Datetime):
        return True
    if _is_list(left) and _is_list(right):
        return _equal_types(left[5:-1], right[5:-1])
    if _is_struct(left) and _is_struct(right):
        fields, other = _struct_fields(left), _struct_fields(right)
        return set(fields) == set(other) and all(
            _equal_types(dtype, other[name]) for name, dtype in fields.items()
        )
    return False


def _equal_value(left, right):
    if isinstance(left, tuple) or isinstance(right, tuple):
        return (
            isinstance(left, tuple)
            and isinstance(right, tuple)
            and len(left) == len(right)
            and all(_equal_value(a, b) for a, b in zip(left, right))
        )
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and set(left) == set(right)
            and all(
                _equal_value(value, right[name])
                for name, value in left.items()
            )
        )
    if type(left) is date and isinstance(right, datetime):
        left = datetime(left.year, left.month, left.day)
    if type(right) is date and isinstance(left, datetime):
        right = datetime(right.year, right.month, right.day)
    return _key_scalar(left) == _key_scalar(right)


def _equal_columns(left, right, left_type, right_type, null_equal):
    if len(left) != len(right) or not _equal_types(left_type, right_type):
        return False
    if left_type in _DIRECT_KEY_TYPES and right_type in _DIRECT_KEY_TYPES:
        return left == right and (null_equal or None not in left)
    # The null option governs whole cells. Nulls inside lists and structs compare equal.
    return all(
        (null_equal or (a is not None and b is not None))
        and _equal_value(a, b)
        for a, b in zip(left, right)
    )
