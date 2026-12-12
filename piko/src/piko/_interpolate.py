"""Positional and coordinate-based interpolation for eager columns."""

from datetime import timedelta
from math import isfinite

from piko._schema import (
    _FLOATS,
    _NUMBERS,
    _datetime_key,
    _float_type,
    _float_value,
)
from piko._time import _micros, _temporal_number

_TEMPORAL = ("Date", "Datetime", "Duration")


def _temporal_step(left, right, dtype, gap, width):
    zone = None
    if dtype == "Datetime":
        zone = left.tzinfo
        left, right = _datetime_key(left), _datetime_key(right)
    elapsed = right - left
    delta = (elapsed.days if dtype == "Date" else _micros(elapsed)) * gap
    # Match the underlying integer time units by truncating the added offset.
    units = (abs(delta) // width) * (-1 if delta < 0 else 1)
    value = left + (
        timedelta(days=units)
        if dtype == "Date"
        else timedelta(microseconds=units)
    )
    return value.astimezone(zone) if zone is not None else value


def _linear_step(left, right, gap, width=1):
    if isinstance(left, int) and isinstance(right, int):
        # Combine exact integer endpoints before rounding the result to Float64.
        if not (isinstance(gap, int) and isinstance(width, int)):
            gap, width = (gap / width).as_integer_ratio()
        return (left * (width - gap) + right * gap) / width

    weight = gap / width
    difference = right - left
    if isfinite(difference) or not (isfinite(left) and isfinite(right)):
        return left + weight * difference
    # Opposite-sign finite endpoints can span more than the largest float.
    return (1 - weight) * left + weight * right


def _interpolate_values(
    dtype, values, method="linear", coordinates=None, coordinate_dtype=None
):
    if coordinates is not None:
        if dtype not in _NUMBERS or coordinate_dtype not in (
            *_NUMBERS,
            "Date",
            "Datetime",
        ):
            raise TypeError(
                "interpolate_by requires numeric values and numeric or temporal coordinates"
            )
        if len(values) != len(coordinates):
            raise ValueError(
                "interpolate_by coordinates must match the column length"
            )
        if any(value is None for value in coordinates):
            raise ValueError("interpolate_by coordinates cannot contain nulls")
        if coordinate_dtype in ("Date", "Datetime"):
            coordinates = [
                _temporal_number(value, coordinate_dtype)
                for value in coordinates
            ]
        elif any(not isfinite(value) for value in coordinates):
            raise ValueError("interpolate_by coordinates must be finite")
        order = sorted(range(len(values)), key=lambda row: coordinates[row])
    else:
        if dtype not in (*_NUMBERS, *_TEMPORAL):
            if method == "linear":
                return dtype, values
            raise TypeError(f"nearest interpolation does not accept {dtype}")
        order = range(len(values))
        coordinates = order

    output = (
        _float_type(dtype)
        if dtype in _NUMBERS and method == "linear"
        else dtype
    )
    numeric = output in _FLOATS
    result = (
        [None if value is None else float(value) for value in values]
        if numeric
        else values.copy()
    )
    previous = None
    for i, row in enumerate(order):
        if values[row] is None:
            continue
        if previous is not None and i - previous > 1:
            left_row = order[previous]
            a, b = values[left_row], values[row]
            start, end = coordinates[left_row], coordinates[row]
            width = end - start
            scaled = not isfinite(width)
            if scaled:
                # Halving finite coordinates keeps their differences representable.
                start = start / 2
                width = end / 2 - start
            for index in range(previous + 1, i):
                missing_row = order[index]
                point = coordinates[missing_row]
                gap = (point / 2 if scaled else point) - start
                if method == "nearest":
                    value = a if gap < width - gap else b
                elif numeric and width == 0:
                    value = float("nan")
                elif numeric:
                    value = _float_value(
                        _linear_step(a, b, gap, width), output
                    )
                else:
                    value = _temporal_step(a, b, dtype, gap, width)
                result[missing_row] = value
        previous = i
    return output, result
