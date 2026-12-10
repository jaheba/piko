"""Stable ordering of row indices for frames, expressions, and windows."""

from datetime import date, datetime, timedelta
from typing import Callable, cast  # noqa: UP035

from piko._schema import (
    _LIST_DTYPES,
    _NUMERIC_TYPES,
    Cell,
    Float64,
    Scalar,
    _cell_key,
    _check_int,
    _list_order_key,
    _ListOrderKey,
    _order_key,
    _scalar_order_key,
)


def _sort_key(
    values: list[Cell], dtype: str
) -> Callable[[int], Cell | _ListOrderKey]:
    # Top-level nulls are partitioned separately so nulls_last works in either direction.
    if dtype == Float64:
        return lambda row: _scalar_order_key(cast(float, values[row]))
    if dtype in _LIST_DTYPES:
        return lambda row: _list_order_key(
            cast("tuple[Scalar, ...]", values[row])
        )

    # Ordinary indexing works on Monty versions without a bound getter.
    return getattr(values, "__getitem__", lambda row: values[row])


def _sort_flags(
    name: str, flags: bool | list[bool] | tuple[bool, ...], count: int
) -> tuple[bool, ...]:
    """Broadcast a scalar sort option or validate its per-key values."""
    if isinstance(flags, bool):
        return (flags,) * count
    if not isinstance(flags, (list, tuple)) or any(
        not isinstance(flag, bool) for flag in flags
    ):
        raise TypeError(f"{name} must be a bool or a list or tuple of bools")
    if len(flags) != count:
        raise ValueError(f"{name} must have one value per sort key")
    return tuple(flags)


def _sort_indices(rows, sort_keys, descending=False, nulls_last=False):
    directions = _sort_flags("descending", descending, len(sort_keys))
    null_placements = _sort_flags("nulls_last", nulls_last, len(sort_keys))
    # Stable passes from the last key to the first preserve secondary order.
    for key_index in range(len(sort_keys) - 1, -1, -1):
        dtype, values = sort_keys[key_index]
        reverse = directions[key_index]
        key = _sort_key(values, dtype)
        if None not in values:
            rows.sort(key=key, reverse=reverse)
            continue

        present = []
        missing = []
        for row in rows:
            if values[row] is None:
                missing.append(row)
            else:
                present.append(row)
        present.sort(key=key, reverse=reverse)
        rows = (
            present + missing
            if null_placements[key_index]
            else missing + present
        )
    return rows


def _fill_strategy(dtype, values, strategy, limit):
    if strategy in ("forward", "backward"):
        result = values.copy()
        indices = range(len(values))
        if strategy == "backward":
            indices = reversed(indices)
        previous = None
        missing = 0
        for i in indices:
            value = values[i]
            if value is not None:
                previous, missing = value, 0
            else:
                missing += 1
                if limit is None or missing <= limit:
                    result[i] = previous
        return dtype, result

    if strategy in ("zero", "one"):
        unit = int(strategy == "one")
        if dtype in _NUMERIC_TYPES:
            from piko._values import _cast

            fill = _cast(unit, dtype)
        elif dtype == "String" and unit == 0:
            fill = ""
        elif dtype == "Date":
            fill = date(1970, 1, 1) + timedelta(days=unit)
        elif dtype == "Datetime":
            fill = datetime(1970, 1, 1) + timedelta(microseconds=unit)
        elif dtype == "Duration":
            fill = timedelta(microseconds=unit)
        else:
            raise TypeError(
                f"fill_null strategy {strategy!r} does not accept {dtype}"
            )
    else:
        if dtype in _LIST_DTYPES or (
            strategy == "mean" and dtype not in ("Int64", "Float64", "Null")
        ):
            raise TypeError(
                f"fill_null strategy {strategy!r} does not accept {dtype}"
            )
        # Like min()/max(), skip NaNs if any ordinary values are present.
        from math import isnan

        present = [value for value in values if value is not None]
        fill = None
        if present:
            if strategy == "mean":
                if dtype == "Int64":
                    total = sum(present)
                    fill = (abs(total) // len(present)) * (
                        -1 if total < 0 else 1
                    )
                else:
                    fill = sum(present) / len(present)
            else:
                ordered = [
                    v
                    for v in present
                    if not isinstance(v, float) or not isnan(v)
                ]
                choose = min if strategy == "min" else max
                fill = choose(ordered or present, key=_order_key)
    return dtype, [fill if value is None else value for value in values]


def _ordered(expr, operands, arrays):
    dtype = operands[0][0]
    op, args = expr._op, expr._args
    values = arrays[0]
    if op == "fill_strategy":
        return _fill_strategy(dtype, values, *args[1:])
    if op == "sort_values":
        sort_keys = [
            (dtype, keys)
            for (dtype, _, _), keys in zip(operands[1:], arrays[1:])
        ]
        rows = _sort_indices(
            list(range(len(values))), sort_keys, args[-2], args[-1]
        )
        return dtype, [values[i] for i in rows]
    if op == "shift":
        from piko._values import _cast

        n = args[1]
        return dtype, [
            values[i - n]
            if 0 <= i - n < len(values)
            else _cast(arrays[1][i], dtype)
            for i in range(len(values))
        ]
    if op == "rank":
        method, descending = args[1:]
        if method not in ("average", "min", "max", "ordinal", "dense"):
            raise ValueError(f"unsupported rank method {method!r}")
        order = sorted(
            (i for i, v in enumerate(values) if v is not None),
            key=lambda i: _order_key(values[i]),
            reverse=descending,
        )
        result = [None] * len(values)
        start = dense = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and _cell_key(
                values[order[end]]
            ) == _cell_key(values[order[start]]):
                end += 1
            dense += 1
            for i in range(start, end):
                result[order[i]] = {
                    "ordinal": i + 1,
                    "min": start + 1,
                    "max": end,
                    "dense": dense,
                    "average": (start + 1 + end) / 2,
                }[method]
            start = end
        return ("Float64" if method == "average" else "Int64"), result
    if dtype not in ("Int64", "Float64", "Null", "Boolean"):
        raise TypeError(f"{op} requires numeric values")
    if op == "cum_sum":
        total = 0
        result = [None] * len(values)
        for i in (
            reversed(range(len(values))) if args[1] else range(len(values))
        ):
            if values[i] is not None:
                total += values[i]
                result[i] = (
                    _check_int(total) if isinstance(total, int) else total
                )
        return ("Int64" if dtype == "Boolean" else dtype), result
    window, minimum, center = args[1:]
    minimum = window if minimum is None else minimum
    if not isinstance(window, int) or window < 1 or not 0 <= minimum <= window:
        raise ValueError("invalid rolling window or min_samples")
    result = []
    for i in range(len(values)):
        end = i + 1 + ((window - 1) // 2 if center else 0)
        observed = [
            v for v in values[max(0, end - window) : end] if v is not None
        ]
        result.append(
            sum(observed) / len(observed)
            if observed and len(observed) >= minimum
            else None
        )
    return "Float64", result
