"""Positional and coordinate-based interpolation for eager columns."""

from datetime import timedelta
from math import isfinite

from piko._order import _temporal_number
from piko._time import _micros

_NUMBERS = ("Int64", "Float64")
_TEMPORAL = ("Date", "Datetime", "Duration")


def _temporal_step(left, right, dtype, gap, width):
    elapsed = right - left
    delta = (elapsed.days if dtype == "Date" else _micros(elapsed)) * gap
    # Match the underlying integer time units by truncating the added offset.
    units = (abs(delta) // width) * (-1 if delta < 0 else 1)
    return left + (
        timedelta(days=units)
        if dtype == "Date"
        else timedelta(microseconds=units)
    )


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

    output = "Float64" if dtype in _NUMBERS and method == "linear" else dtype
    numeric = output == "Float64"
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
            for index in range(previous + 1, i):
                missing_row = order[index]
                gap = coordinates[missing_row] - start
                if method == "nearest":
                    value = a if gap < width - gap else b
                elif numeric:
                    value = (
                        float("nan")
                        if width == 0
                        else a + (b - a) * (gap / width)
                    )
                else:
                    value = _temporal_step(a, b, dtype, gap, width)
                result[missing_row] = value
        previous = i
    return output, result
