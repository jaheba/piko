"""Stable ordering of row indices for frames, expressions, and windows."""

from datetime import date, datetime, timedelta, timezone
from math import isnan, sqrt
from typing import Callable, cast  # noqa: UP035

from piko._expr import _ROLLING
from piko._schema import (
    _NUMERIC_TYPES,
    Cell,
    Float64,
    _cell_key,
    _check_int,
    _is_list,
    _is_struct,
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
    if _is_list(dtype) or _is_struct(dtype):
        return lambda row: _order_key(values[row])[1]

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


def _extreme_indices(size, keys, k, top, reverse=False):
    if type(k) is not int or k < 0:
        raise ValueError("top_k and bottom_k require a non-negative integer k")
    if not keys:
        raise ValueError("at least one sort key is required")
    flags = _sort_flags("reverse", reverse, len(keys))
    if not k or not size:
        return []

    # Null keys are least preferred on both ends. Stable sorting resolves ties.
    descending = tuple(top != flag for flag in flags)
    return _sort_indices(list(range(size)), keys, descending, True)[:k]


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
        if (_is_list(dtype) or _is_struct(dtype)) or (
            strategy == "mean" and dtype not in ("Int64", "Float64", "Null")
        ):
            raise TypeError(
                f"fill_null strategy {strategy!r} does not accept {dtype}"
            )
        # Like min()/max(), skip NaNs if any ordinary values are present.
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


def _temporal_number(value, dtype):
    if dtype == "Date":
        return (value - date(1970, 1, 1)).days
    if dtype == "Datetime":
        tz = None if value.tzinfo is None else timezone(timedelta(0))
        value = value - datetime(1970, 1, 1, tzinfo=tz)
    return (
        value.days * 86_400 + value.seconds
    ) * 1_000_000 + value.microseconds


def _changes(expr, dtype, values, offsets, *, schema_only):
    from piko._eval import _binary_type, _eager_arithmetic

    op, args = expr._op, expr._args
    difference = op == "diff"
    if difference:
        output = _binary_type("sub", dtype, dtype)
    else:
        if dtype not in (
            *_NUMERIC_TYPES,
            "Null",
            "Date",
            "Datetime",
            "Duration",
        ):
            raise TypeError(f"pct_change does not accept {dtype}")
        output = "Float64"
    if schema_only:
        return output, []
    if len(offsets) != 1:
        raise ValueError(f"{op} requires a single offset")
    n = offsets[0]
    if n is None and not difference:
        return output, [None] * len(values)
    if type(n) is not int:
        raise TypeError(f"{op} requires an integer offset")

    drop = difference and args[2] == "drop"
    rows = (
        range(max(0, n), len(values) + min(0, n))
        if drop
        else range(len(values))
    )
    result = []
    for i in rows:
        current = values[i]
        previous = values[i - n] if 0 <= i - n < len(values) else None
        if current is None or previous is None:
            result.append(None)
        elif difference:
            result.append(_eager_arithmetic("sub", current, previous, output))
        else:
            if dtype in ("Date", "Datetime", "Duration"):
                current = _temporal_number(current, dtype)
                previous = _temporal_number(previous, dtype)
            # Use IEEE division so a zero denominator yields a signed infinity
            # or NaN, including when both observations are zero.
            result.append(
                _eager_arithmetic("div", current - previous, previous, output)
            )
    return output, result


def _rolling_values(op, dtype, values, window, minimum, center, ddof):
    from piko._eval import _extra_reduce, _variance

    extrema = op in ("rolling_min", "rolling_max")
    valid_types = (*_NUMERIC_TYPES, "Null")
    if extrema:
        valid_types += ("Date", "Datetime", "Duration")
    if dtype not in valid_types:
        raise TypeError(f"{op} does not accept {dtype}")
    output = "Float64" if op in ("rolling_mean", "rolling_std") else dtype
    if op == "rolling_sum" and dtype == "Boolean":
        output = "Int64"

    def read(_columns, position):
        return values[position]

    result = []
    # In a centered even window, the extra row is on the preceding side.
    offset = 1 + ((window - 1) // 2 if center else 0)
    for i in range(len(values)):
        end = i + offset
        start = max(0, end - window)
        observed = [v for v in values[start:end] if v is not None]

        if len(observed) < minimum or (
            not observed and (op != "rolling_sum" or output == "Null")
        ):
            value = None
        elif op == "rolling_sum":
            if output == "Float64":
                value = sum(observed, 0.0)
            else:
                value = _check_int(sum(observed))
        elif op == "rolling_mean":
            value = sum(observed) / len(observed)
        elif op == "rolling_std":
            variance = _variance(
                read, {}, range(start, min(end, len(values))), ddof
            )
            value = None if variance is None else sqrt(variance)
        else:
            # Rolling extrema propagate NaN like nan_min()/nan_max().
            _, value = _extra_reduce(
                "nan_min" if op == "rolling_min" else "nan_max",
                dtype,
                observed,
            )
        result.append(value)
    return output, result


def _ordered(expr, operands, arrays):
    dtype = operands[0][0]
    op, args = expr._op, expr._args
    values = arrays[0]
    if op in _ROLLING:
        return _rolling_values(op, dtype, values, *args[1:])
    if op == "fill_strategy":
        return _fill_strategy(dtype, values, *args[1:])
    if op in ("sort", "arg_sort"):
        rows = _sort_indices(
            list(range(len(values))), [(dtype, values)], args[1], args[2]
        )
        return (
            ("Int64", rows)
            if op == "arg_sort"
            else (
                dtype,
                [values[i] for i in rows],
            )
        )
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
    total = 0
    result = [None] * len(values)
    for i in reversed(range(len(values))) if args[1] else range(len(values)):
        if values[i] is not None:
            total += values[i]
            result[i] = _check_int(total) if isinstance(total, int) else total
    return ("Int64" if dtype == "Boolean" else dtype), result
