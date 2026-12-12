"""Stable ordering of row indices for frames, expressions, and windows."""

from collections import deque
from datetime import date, datetime, timedelta
from itertools import chain
from math import isfinite, isnan, sqrt
from typing import Callable, cast  # noqa: UP035

from piko._expr import _ROLLING
from piko._schema import (
    _FLOATS,
    _INTEGERS,
    _NUMBERS,
    _NUMERIC_TYPES,
    Cell,
    _check_int,
    _column_keys,
    _datetime_key,
    _direct_datetime_order,
    _enumerate_rows,
    _float_type,
    _float_value,
    _is_list,
    _is_struct,
    _ListOrderKey,
    _number,
    _order_key,
    _promote_cell,
    _relaxed_type,
    _row_keys,
    _sum_type,
)
from piko._time import _UTC, _temporal_number


def _sort_key(
    values: list[Cell], dtype: str
) -> Callable[[int], Cell | _ListOrderKey]:
    # Top-level nulls are partitioned separately so nulls_last works in either direction.
    if dtype == "Datetime":
        return lambda row: _datetime_key(cast(datetime, values[row]))
    if _is_list(dtype) or _is_struct(dtype):
        return lambda row: _order_key(values[row])[1]

    return _row_value(values)


def _row_value(values):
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


def _sort_passes(sort_keys, descending, nulls_last):
    directions = _sort_flags("descending", descending, len(sort_keys))
    placements = _sort_flags("nulls_last", nulls_last, len(sort_keys))
    passes = []
    # Stable passes from the last key to the first preserve secondary order.
    # Inspect nullability once even when many partitions share the sort keys.
    for i in reversed(range(len(sort_keys))):
        dtype, values = sort_keys[i]
        floats = dtype in _FLOATS
        partition_values = values if floats or None in values else None
        passes.append(
            (
                _sort_key(values, dtype),
                directions[i],
                placements[i],
                partition_values,
                floats,
            )
        )
    return passes


def _sort_rows(rows, passes):
    for key, reverse, nulls_last, values, floats in passes:
        if values is None:
            rows.sort(key=key, reverse=reverse)
            continue

        present, missing, nans = [], [], []
        for row in rows:
            value = values[row]
            if value is None:
                missing.append(row)
            elif floats and isnan(value):
                nans.append(row)
            else:
                present.append(row)
        present.sort(key=key, reverse=reverse)
        if nans:
            # NaNs tie above every number, preserving secondary sort order.
            present = nans + present if reverse else present + nans
        rows = present + missing if nulls_last else missing + present
    return rows


def _sort_indices(rows, sort_keys, descending=False, nulls_last=False):
    return _sort_rows(rows, _sort_passes(sort_keys, descending, nulls_last))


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
    return _first_indices(size, _sort_passes(keys, descending, True), k)


def _first_indices(size, passes, k):
    """Select a stable sorted prefix with the caller's null placement."""
    if not k or not size:
        return []
    # Once k earlier rows outrank a row, later batches cannot bring it back.
    # Place survivors first so ties retain their original order across batches.
    # Keep survivors a small fraction of each batch to limit repeated sorting.
    batch = max(1024, 16 * k)
    winners = []
    for start in range(0, size, batch):
        winners.extend(range(start, min(start + batch, size)))
        winners = _sort_rows(winners, passes)[:k]
    return winners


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
            for value in values:
                if value is not None:
                    # Preserve the input zone when representing the Unix epoch.
                    if value.tzinfo is not None:
                        fill = fill.replace(tzinfo=_UTC).astimezone(
                            value.tzinfo
                        )
                    break
        elif dtype == "Duration":
            fill = timedelta(microseconds=unit)
        else:
            raise TypeError(
                f"fill_null strategy {strategy!r} does not accept {dtype}"
            )
    else:
        if (_is_list(dtype) or _is_struct(dtype)) or (
            strategy == "mean" and dtype not in (*_NUMBERS, "Null")
        ):
            raise TypeError(
                f"fill_null strategy {strategy!r} does not accept {dtype}"
            )
        # Like min()/max(), skip NaNs if any ordinary values are present.
        present = [value for value in values if value is not None]
        fill = None
        if present:
            if strategy == "mean":
                if dtype in _INTEGERS:
                    total = sum(present)
                    fill = (abs(total) // len(present)) * (
                        -1 if total < 0 else 1
                    )
                else:
                    fill = _float_value(sum(present) / len(present), dtype)
            else:
                ordered = [
                    v
                    for v in present
                    if not isinstance(v, float) or not isnan(v)
                ]
                choose = min if strategy == "min" else max
                fill = choose(ordered or present, key=_order_key)
    return dtype, [fill if value is None else value for value in values]


def _changes(expr, dtype, values, offsets, *, schema_only):
    from piko._eval import _binary_type, _eager_arithmetic

    op, args = expr._op, expr._args
    difference = op == "diff"
    if difference:
        # Unsigned counter differences can be negative. Polars uses
        # Int64 for both UInt32 and UInt64 and retains UInt128.
        output = {
            "UInt8": "Int16",
            "UInt16": "Int32",
            "UInt32": "Int64",
            "UInt64": "Int64",
        }.get(dtype, _binary_type("sub", dtype, dtype))
    else:
        if dtype not in (
            *_NUMERIC_TYPES,
            "Null",
            "Date",
            "Datetime",
            "Duration",
        ):
            raise TypeError(f"pct_change does not accept {dtype}")
        output = _float_type(dtype)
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


def _rolling_integer_total(values, window, minimum, offset, mean, output):
    # Exact integer totals allow values to leave the window without rounding.
    # Seed the right half of the first centered window before sliding.
    total = count = 0
    for i in range(min(offset - 1, len(values))):
        if values[i] is not None:
            total += values[i]
            count += 1

    result = []
    for i in range(len(values)):
        incoming = i + offset - 1
        outgoing = incoming - window
        if incoming < len(values) and values[incoming] is not None:
            total += values[incoming]
            count += 1
        if outgoing >= 0 and values[outgoing] is not None:
            total -= values[outgoing]
            count -= 1

        if count < minimum or (mean and not count):
            result.append(None)
        elif mean:
            result.append(total / count)
        else:
            result.append(_check_int(total, output))
    return result


def _window_extremum_reader(values, smallest):
    candidates = deque()
    start = stop = 0

    def read(_columns, rows):
        nonlocal start, stop
        if not rows:
            return None
        first, end = rows[0], rows[-1] + 1
        if first < start or end < stop:
            # Calendar offsets can move a boundary backwards.
            candidates.clear()
            stop = first
        while candidates and candidates[0] < first:
            candidates.popleft()
        for row in range(max(first, stop), end):
            value = values[row]
            if value is None:
                continue
            # A NaN is a fallback when every non-null value is NaN.
            if not (isinstance(value, float) and isnan(value)):
                while candidates:
                    previous = values[candidates[-1]]
                    better = value < previous if smallest else value > previous
                    if not better and not (
                        isinstance(previous, float) and isnan(previous)
                    ):
                        break
                    candidates.pop()
            candidates.append(row)
        start, stop = first, end
        return values[candidates[0]] if candidates else None

    return read


def _rolling_extremum(values, dtype, window, minimum, offset, smallest):
    # Keep candidates in value order. A newer, strictly better value will
    # outlast any worse values it displaces. Retain the first of equal values.
    candidates = deque()
    result = []
    added = count = 0
    last_nan = -1
    for i in range(len(values)):
        start = max(0, i + offset - window)
        end = min(len(values), i + offset)
        if start and values[start - 1] is not None:
            count -= 1
        if candidates and candidates[0] < start:
            candidates.popleft()

        while added < end:
            value = values[added]
            if value is not None:
                count += 1
                if dtype in _FLOATS and isnan(value):
                    last_nan = added
                else:
                    while candidates:
                        previous = values[candidates[-1]]
                        better = (
                            value < previous if smallest else value > previous
                        )
                        if not better:
                            break
                        candidates.pop()
                    candidates.append(added)
            added += 1

        if count < minimum or not count:
            result.append(None)
        elif last_nan >= start:
            result.append(values[last_nan])
        else:
            result.append(values[candidates[0]])
    return result


def _rolling_float_total(values, window, minimum, offset, mean):
    total = 0.0
    # Incoming and outgoing values have independent rounding errors.
    corrections = [0.0, 0.0]
    count = positive_inf = negative_inf = nan = 0
    start = end = 0
    result = []
    for i in range(len(values)):
        stop = min(i + offset, len(values))
        first = max(0, i + offset - window)
        if first >= end:
            total = 0.0
            corrections = [0.0, 0.0]
            count = positive_inf = negative_inf = nan = 0
            start = end = first
        for direction, positions in (
            (-1, range(start, first)),
            (1, range(end, stop)),
        ):
            slot = int(direction > 0)
            for pos in positions:
                value = values[pos]
                if value is None:
                    continue
                count += direction
                if isfinite(value):
                    delta = direction * value - corrections[slot]
                    updated = total + delta
                    corrections[slot] = (updated - total) - delta
                    total = updated
                elif isnan(value):
                    nan += direction
                elif value > 0:
                    positive_inf += direction
                else:
                    negative_inf += direction
        start, end = first, stop
        if count < minimum or (mean and not count):
            value = None
        elif nan or (positive_inf and negative_inf):
            value = float("nan")
        elif positive_inf or negative_inf:
            value = float("inf") if positive_inf else -float("inf")
        else:
            value = total / count if mean else total
        result.append(value)
    return result


def _rolling_std(values, window, minimum, offset, ddof):
    # All finite binary floats are integer multiples of the smallest unit
    # present. Exact moments can remove old observations without cancellation.
    scale = 1
    units = []
    for value in values:
        if isinstance(value, float) and isfinite(value):
            numerator, denominator = value.as_integer_ratio()
            scale = max(scale, denominator)
            units.append((numerator, denominator))
        else:
            units.append(value)
    for i, unit in enumerate(units):
        if isinstance(unit, tuple):
            units[i] = unit[0] * (scale // unit[1])

    count = nonfinite = total = squares = end = 0
    result = []
    for i in range(len(values)):
        stop = min(len(values), i + offset)
        outgoing = i + offset - window - 1
        for direction, positions in (
            (-1, range(outgoing, outgoing + 1) if outgoing >= 0 else ()),
            (1, range(end, stop)),
        ):
            for pos in positions:
                unit = units[pos]
                if unit is None:
                    continue
                count += direction
                if isinstance(unit, float):
                    nonfinite += direction
                else:
                    total += direction * unit
                    squares += direction * unit * unit
        end = stop
        if count < minimum or count <= ddof:
            value = None
        elif nonfinite:
            value = float("nan")
        else:
            try:
                variance = (count * squares - total * total) / (
                    count * (count - ddof) * scale * scale
                )
            except OverflowError:
                variance = float("inf")
            value = sqrt(variance)
        result.append(value)
    return result


def _rolling_values(op, dtype, values, window, minimum, center, ddof):
    extrema = op in ("rolling_min", "rolling_max")
    valid_types = (*_NUMERIC_TYPES, "Null")
    if extrema:
        valid_types += ("Date", "Datetime", "Duration")
    if dtype not in valid_types:
        raise TypeError(f"{op} does not accept {dtype}")
    output = dtype
    if op in ("rolling_mean", "rolling_std"):
        # Polars widens Float16 for these rolling kernels. Use the actual
        # result width for schema-only and partitioned evaluation as well.
        output = "Float32" if dtype == "Float32" else "Float64"
    elif op == "rolling_sum" and dtype != "Null":
        output = _sum_type(dtype)
    if dtype == "Null":
        return output, [None] * len(values)
    # In a centered even window, the extra row is on the preceding side.
    offset = 1 + ((window - 1) // 2 if center else 0)
    # Datetime columns can mix aware and naive values. Only compare them
    # when a window meets min_samples, as in the general path below.
    if extrema and (dtype != "Datetime" or _direct_datetime_order((values,))):
        return output, _rolling_extremum(
            values, dtype, window, minimum, offset, op == "rolling_min"
        )
    if dtype in (*_INTEGERS, "Boolean") and op in (
        "rolling_sum",
        "rolling_mean",
    ):
        return output, _rolling_integer_total(
            values, window, minimum, offset, op == "rolling_mean", output
        )

    if op == "rolling_std":
        totals = _rolling_std(values, window, minimum, offset, ddof)
    elif not extrema:
        totals = _rolling_float_total(
            values, window, minimum, offset, op == "rolling_mean"
        )

    if not extrema:
        if output in ("Float16", "Float32"):
            totals = [
                None if v is None else _float_value(v, output) for v in totals
            ]
        return output, totals

    choose = min if op == "rolling_min" else max
    result = []
    for i in range(len(values)):
        end = i + offset
        start = max(0, end - window)
        observed = [v for v in values[start:end] if v is not None]
        result.append(
            choose(observed, key=_datetime_key)
            if observed and len(observed) >= minimum
            else None
        )
    return output, result


def _tie_rank(method, start, end, dense):
    if method == "dense":
        return dense
    if method == "min":
        return start + 1
    if method == "max":
        return end
    return (start + 1 + end) / 2


def _shift_fill(fill, dtype, fill_type, common):
    if common is None:
        # Preserve explicit conversions when there is no shared type.
        from piko._values import _cast

        return _cast(fill, dtype)
    return fill if fill_type == common else _promote_cell(fill, common)


def _grouped_lag(keys, history, lag, dtype, values, fill_type, fill):
    """Emit values in input order without building partition index lists."""
    common = _relaxed_type(dtype, fill_type, widen_scalars=True)
    output = common or dtype
    if not lag:
        return output, list(values) if output == dtype else [
            _promote_cell(v, output) for v in values
        ]
    fill = _shift_fill(fill, dtype, fill_type, common)
    result = []
    # Monty materializes zip, so iterate the normalized keys with row indices.
    for i, key in _enumerate_rows(_row_keys(keys, len(values)), len(values)):
        if lag == 1:
            if key in history:
                value = history[key]
            else:
                history[key] = values[i]
                result.append(fill)
                continue
            history[key] = values[i]
        else:
            queue = history.get(key)
            if queue is None:
                queue = deque()
                history[key] = queue
            queue.append(values[i])
            if len(queue) <= lag:
                result.append(fill)
                continue
            value = queue.popleft()
        result.append(
            value if output == dtype else _promote_cell(value, output)
        )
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
            ("UInt32", rows)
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
        n = args[1]
        fill_type = operands[1][0]
        common = _relaxed_type(dtype, fill_type, widen_scalars=True)
        output = common or dtype
        result = []
        for i, fill in enumerate(arrays[1]):
            old = i - n
            if 0 <= old < len(values):
                value = values[old]
                result.append(
                    value if output == dtype else _promote_cell(value, output)
                )
            else:
                result.append(_shift_fill(fill, dtype, fill_type, common))
        return output, result
    if op == "rank":
        method, descending = args[1:]
        if method not in ("average", "min", "max", "ordinal", "dense"):
            raise ValueError(f"unsupported rank method {method!r}")
        order = [i for i in range(len(values)) if values[i] is not None]
        if dtype in _FLOATS:
            # Sort NaNs separately so they tie above every other number.
            order = _sort_indices(order, [(dtype, values)], descending)
        else:
            order.sort(key=_sort_key(values, dtype), reverse=descending)
        result = [None] * len(values)
        if method == "ordinal":
            for i, row in _enumerate_rows(order, len(order)):
                result[row] = i + 1
            return "UInt32", result

        # Visit each normalized key once. Assign one rank to the whole tie.
        ordered_values = map(_row_value(values), order)
        keys = _column_keys(dtype, ordered_values)
        start = dense = 0
        # Null rows were excluded, so None also closes the final tie.
        previous = None
        for end, key in _enumerate_rows(chain(keys, (None,)), len(order) + 1):
            if end and key != previous:
                dense += 1
                rank = _tie_rank(method, start, end, dense)
                for i in range(start, end):
                    result[order[i]] = rank
                start = end
            previous = key
        return ("Float64" if method == "average" else "UInt32"), result
    if dtype not in (*_NUMERIC_TYPES, "Null"):
        raise TypeError(f"{op} requires numeric values")
    output = _sum_type(dtype) if dtype != "Null" else dtype
    total = 0
    result = [None] * len(values)
    for i in reversed(range(len(values))) if args[1] else range(len(values)):
        if values[i] is not None:
            # Round each emitted prefix without feeding that rounding error
            # into the next prefix for narrow floats.
            total += values[i]
            result[i] = _number(total, output)
    return output, result
