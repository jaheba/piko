"""Row indices for eager joins."""

from bisect import bisect_left, bisect_right
from datetime import timedelta
from math import isfinite, isnan
from typing import Literal

from piko._schema import (
    _FLOATS,
    _INTEGERS,
    _NUMBERS,
    Cell,
    UInt128,
    _direct_datetime_order,
    _enumerate_rows,
    _numeric_supertype,
    _row_keys,
    _scalar_order_key,
    _validate_filter_dtype,
)

JoinValidation = Literal["m:m", "1:1", "1:m", "m:1"]
JoinHow = Literal["inner", "left", "right", "full", "semi", "anti", "cross"]
JoinOrder = Literal["none", "left", "right", "left_right", "right_left"]
JoinKeys = str | list[str] | tuple[str, ...]


def _join_key_type(left, right):
    """Find a lossless common type for equality join keys."""
    if left == right:
        return left
    if left in _FLOATS and right in _FLOATS:
        return _numeric_supertype(left, right)
    if left not in _INTEGERS or right not in _INTEGERS:
        return None

    common = _numeric_supertype(left, right)
    # Arithmetic can null an out-of-range UInt128 when promoting to Int128.
    # A join must never turn a valid key into a null or a spurious match.
    if UInt128 in (left, right) and common != UInt128:
        return None
    return common


def _join_keys(keys: JoinKeys) -> tuple[str, ...]:
    if isinstance(keys, str):
        return (keys,)
    if not isinstance(keys, (list, tuple)):
        raise TypeError("join keys must be a name or a list or tuple of names")
    return tuple(keys)


def _join_row_keys(columns, nulls_equal, height=None):
    keys = _row_keys(columns, len(columns[0][1]) if height is None else height)
    if len(columns) > 1 and not nulls_equal:
        # map stays lazy in Monty when probing composite keys.
        return map(lambda key: None if None in key else key, keys)  # noqa: C417
    return keys


def _indexed_join_keys(columns, nulls_equal, height=None):
    if height is None:
        height = len(columns[0][1])
    return _enumerate_rows(
        _join_row_keys(columns, nulls_equal, height), height
    )


def _membership_join_rows(left, right, keep_matches, nulls_equal):
    # Semi and anti joins need only the distinct right keys, not their positions.
    keys = set(_join_row_keys(right, nulls_equal))
    if not nulls_equal:
        keys.discard(None)
    return [
        i
        for i, key in _indexed_join_keys(left, nulls_equal)
        if (key in keys) == keep_matches
    ]


def _matching_bounds(row, matches, bounds):
    for left, right, compare in bounds:
        value = left[row]
        if value is None:
            return []
        matches = [
            j
            for j in matches
            if right[j] is not None and compare(value, right[j])
        ]
    return matches


def _unique_join_indices(left, lookup, how, nulls_equal):
    """Probe a unique right index in left row order."""
    if how == "left":
        # Exactly one output per left row lets the frame reuse its columns.
        keys = _join_row_keys(left, nulls_equal)
        return range(len(left[0][1])), [lookup.get(key) for key in keys]

    left_rows, right_rows = [], []
    for row, key in _indexed_join_keys(left, nulls_equal):
        match = lookup.get(key)
        if match is not None:
            left_rows.append(row)
            right_rows.append(match)
    return left_rows, right_rows


def _duplicate_join_key(columns, row, side):
    values = tuple(column[row] for _, column in columns)
    return ValueError(f"duplicate {side} join key {values!r}")


def _join_indices(
    left: list[tuple[str, list[Cell]]],
    right: list[tuple[str, list[Cell]]],
    *,
    how: JoinHow,
    validate: JoinValidation,
    nulls_equal: bool,
    maintain_order: JoinOrder | None,
    bounds=(),
    sides=("left", "right"),
) -> tuple[range | list[int | None], list[int | None]]:
    """Pair rows, using None for an unmatched side."""
    right_height = len(right[0][1])
    right_keys = _indexed_join_keys(right, nulls_equal, right_height)
    right_index = {}
    unique_right = validate in ("1:1", "m:1")
    if (
        how in ("left", "inner")
        and maintain_order not in ("right", "right_left")
        and validate in ("m:m", "m:1")
        and not bounds
    ):
        # Keep one row per key until a duplicate actually needs a list.
        # Then widen the index and resume the same iterator without
        # recomputing composite keys or dropping the first match.
        lookup = {}
        for row, key in right_keys:
            if key is None and not nulls_equal:
                continue
            if lookup.setdefault(key, row) != row:
                if unique_right:
                    raise _duplicate_join_key(right, row, sides[1])
                right_index = {k: [i] for k, i in lookup.items()}
                right_index[key].append(row)
                lookup = None
                break
        else:
            return _unique_join_indices(left, lookup, how, nulls_equal)

    for row, key in right_keys:
        if not nulls_equal and key is None:
            continue
        matches = right_index.setdefault(key, [])
        if unique_right and matches:
            raise _duplicate_join_key(right, row, sides[1])
        matches.append(row)

    left_rows: list[int | None] = []
    right_rows: list[int | None] = []
    matched_right: set[int] = set()
    seen = set()
    unique_left = validate in ("1:1", "1:m")
    for row, key in _indexed_join_keys(left, nulls_equal):
        matches = None
        if nulls_equal or key is not None:
            if unique_left:
                if key in seen:
                    raise _duplicate_join_key(left, row, sides[0])
                seen.add(key)
            matches = right_index.get(key)
            if bounds and matches:
                matches = _matching_bounds(row, matches, bounds)

        if matches:
            left_rows.extend([row] * len(matches))
            right_rows.extend(matches)
            if how == "full":
                matched_right.update(matches)
        elif how in ("left", "full"):
            left_rows.append(row)
            right_rows.append(None)

    if how == "full":
        for row in range(right_height):
            if row not in matched_right:
                left_rows.append(None)
                right_rows.append(row)

    if maintain_order in ("right", "right_left"):
        # A stable sort preserves left order for matches to the same right row.
        def right_position(index: int) -> int:
            row = right_rows[index]
            return right_height if row is None else row

        order = sorted(range(len(right_rows)), key=right_position)
        return [left_rows[i] for i in order], [right_rows[i] for i in order]

    return left_rows, right_rows


_RANGE_COMPARISONS = ("gt", "ge", "lt", "le")
_RANGE_TYPES = (
    "Boolean",
    *_NUMBERS,
    "String",
    "Date",
    "Datetime",
    "Duration",
)


def _join_comparisons(predicate):
    pending, comparisons = [predicate], []
    while pending:
        node = pending.pop()
        if node._op == "and":
            pending.extend(node._args)
        elif node._op == "is_between":
            point, lower, upper, closed = node._args
            comparisons.extend(
                (
                    (
                        "ge" if closed in ("left", "both") else "gt",
                        point,
                        lower,
                    ),
                    (
                        "le" if closed in ("right", "both") else "lt",
                        point,
                        upper,
                    ),
                )
            )
        elif node._op == "eq" or node._op in _RANGE_COMPARISONS:
            comparisons.append((node._op, *node._args))
        else:
            return []
    return comparisons


def _range_bounds(comparisons, points, intervals, schema):
    point = None
    bounds = {}
    for op, first, second in comparisons:
        if first._op != "col" or second._op != "col":
            return None

        a, b = first._args[0], second._args[0]
        if a in points and b in intervals:
            name, bound, lower = a, b, op in ("ge", "gt")
        elif b in points and a in intervals:
            name, bound, lower = b, a, op in ("le", "lt")
        else:
            return None

        dtype = schema[name]
        if (point is not None and name != point) or (
            dtype not in _RANGE_TYPES
            or _join_key_type(dtype, schema[bound]) is None
        ):
            return None
        point = name
        bounds[lower] = (bound, op in ("ge", "le"))

    if len(bounds) == len(comparisons):
        return (
            point,
            bounds.get(True, (None, False)),
            bounds.get(False, (None, False)),
        )
    return None


def _range_pairs(points, lower, upper, left_closed, right_closed, key, swap):
    ordered = sorted(
        (key(value), i) for i, value in enumerate(points) if value is not None
    )
    keys = [value for value, _ in ordered]
    point_rows = [row for _, row in ordered]
    left_search = bisect_left if left_closed else bisect_right
    right_search = bisect_right if right_closed else bisect_left
    intervals = len(lower if lower is not None else upper)
    # Bucket by left row so a dense result never needs a tuple per pair.
    matches = [[] for _ in range(intervals if swap else len(points))]
    for j in range(intervals):
        if (lower is not None and lower[j] is None) or (
            upper is not None and upper[j] is None
        ):
            continue
        first = 0 if lower is None else left_search(keys, key(lower[j]))
        stop = (
            len(keys) if upper is None else right_search(keys, key(upper[j]))
        )
        if swap:
            matches[j] = sorted(point_rows[first:stop])
        else:
            for i in range(first, stop):
                matches[point_rows[i]].append(j)

    left_rows, right_rows = [], []
    for i, group in enumerate(matches):
        left_rows.extend([i] * len(group))
        right_rows.extend(group)
    return left_rows, right_rows


def _indexed_join_indices(predicate, left, right, schema):
    from piko._eval import _REVERSED_ORDER, _comparison

    comparisons = _join_comparisons(predicate)
    if not comparisons:
        return None
    if all(op != "eq" for op, _, _ in comparisons):
        return _range_join_indices(comparisons, left, right, schema)

    left_keys, right_keys, bounds = [], [], []
    for op, first, second in comparisons:
        if first._op != "col" or second._op != "col":
            return None
        a, b = first._args[0], second._args[0]
        if a in right:
            a, b = b, a
            op = _REVERSED_ORDER.get(op, op)
        if a not in left or b not in right:
            return None
        # A lossless widening preserves the stored keys. Mixed integer/float
        # or signed/UInt128 comparisons still need the expression evaluator.
        dtype = _join_key_type(schema[a], schema[b])
        if dtype is None:
            return None
        if dtype == "Datetime" and not _direct_datetime_order(
            (left[a], right[b])
        ):
            return None
        if op == "eq":
            left_keys.append((dtype, left[a]))
            right_keys.append((dtype, right[b]))
        elif dtype in _RANGE_TYPES:
            # Plain scalar comparisons can safely skip pairs excluded by equality.
            bounds.append((left[a], right[b], _comparison(op, dtype, dtype)))
        else:
            return None
    return _join_indices(
        left_keys,
        right_keys,
        how="inner",
        validate="m:m",
        nulls_equal=False,
        maintain_order="left",
        bounds=bounds,
    )


def _range_join_indices(comparisons, left, right, schema):
    """Index one point column against one or two cross-frame bounds."""
    points, intervals = left, right
    bounds = _range_bounds(comparisons, points, intervals, schema)
    swap = bounds is None
    if swap:
        points, intervals = right, left
        bounds = _range_bounds(comparisons, points, intervals, schema)
        if bounds is None:
            return None

    point, (lower, left_closed), (upper, right_closed) = bounds
    columns = (points[point], intervals.get(lower), intervals.get(upper))
    dtype = schema[point]
    if dtype == "Datetime" and not _direct_datetime_order(
        column for column in columns if column is not None
    ):
        # Keep the usual comparison order for mixed awareness and custom zones.
        return None

    # Float ordering matches the comparison kernel, including NaNs.
    key = _scalar_order_key if dtype in _FLOATS else lambda value: value
    return _range_pairs(
        *columns,
        left_closed,
        right_closed,
        key,
        swap,
    )


def _predicate_join_indices(
    predicate, left, right, schema, left_size, right_size
):
    from piko._eval import _compile
    from piko._vector import _broadcast, _partition_inputs, _special, evaluate

    data = dict(_partition_inputs((predicate,), {**left, **right}))
    left_inputs = tuple((name, left[name]) for name in data if name in left)
    compiled = not _special(predicate)
    if compiled:
        dtype, check = _compile(predicate, schema)
        _validate_filter_dtype(dtype)

    left_rows, right_rows = [], []
    for i in range(left_size):
        # Reuse the right columns and materialize at most one slice of pairs.
        for name, values in left_inputs:
            data[name] = [values[i]] * right_size
        if compiled:
            matches = [j for j in range(right_size) if check(data, j) is True]
        else:
            dtype, values, scalar = evaluate(
                predicate, data, schema, right_size
            )
            _validate_filter_dtype(dtype)
            mask = _broadcast(values, scalar, right_size)
            matches = [j for j, keep in enumerate(mask) if keep is True]

        left_rows.extend([i] * len(matches))
        right_rows.extend(matches)
    return left_rows, right_rows


def _asof_tolerance(dtype, tolerance):
    if tolerance is None:
        return None
    temporal = dtype in ("Date", "Datetime", "Duration")
    if isinstance(tolerance, str):
        if not temporal:
            raise TypeError("as-of duration strings require temporal keys")
        from piko._time import _Interval

        interval = _Interval(tolerance).validate(dtype)
        if interval.months:
            raise ValueError("as-of tolerance cannot contain calendar months")
        return timedelta(microseconds=abs(interval.micros))
    if isinstance(tolerance, timedelta) and temporal:
        return abs(tolerance)
    if type(tolerance) in (int, float) and isfinite(tolerance):
        value = abs(tolerance)
        if dtype == "Date":
            return timedelta(days=value)
        if temporal:
            return timedelta(microseconds=value)
        if dtype in (*_NUMBERS, "Null"):
            return value
    raise TypeError(f"invalid as-of tolerance for {dtype} keys")


def _asof_indices(
    left,
    right,
    left_groups,
    right_groups,
    strategy,
    tolerance,
    allow_exact_matches,
    check_sortedness,
):
    if strategy not in ("backward", "forward", "nearest"):
        raise ValueError(f"unknown as-of strategy {strategy!r}")
    before_key = bisect_right if allow_exact_matches else bisect_left
    after_key = bisect_left if allow_exact_matches else bisect_right
    # Separate sorted right-hand keys by partition; bisect also resolves ties.
    index = {}
    for i, group in _indexed_join_keys(right_groups, False, len(right)):
        value = right[i]
        if value is None:
            continue
        if isinstance(value, float) and isnan(value):
            raise ValueError("as-of keys cannot contain NaN")
        if group is None:
            continue
        keys, rows = index.setdefault(group, ([], []))
        if check_sortedness and keys and value < keys[-1]:
            raise ValueError(
                "right as-of keys must be sorted within each group"
            )
        keys.append(value)
        rows.append(i)

    previous = {}
    matches = []
    for i, group in _indexed_join_keys(left_groups, False, len(left)):
        value = left[i]
        match = None
        if isinstance(value, float) and isnan(value):
            raise ValueError("as-of keys cannot contain NaN")
        if value is not None and group is not None:
            if (
                check_sortedness
                and group in previous
                and value < previous[group]
            ):
                raise ValueError(
                    "left as-of keys must be sorted within each group"
                )
            previous[group] = value
            keys, rows = index.get(group, ((), ()))
            if strategy == "backward":
                position = before_key(keys, value) - 1
            elif strategy == "forward":
                position = after_key(keys, value)
            else:
                before = before_key(keys, value) - 1
                after = after_key(keys, value)
                # Equal distances favor the later key. Duplicate nearest keys
                # resolve to the last row, including when approached from below.
                if after == len(keys) or (
                    before >= 0 and value - keys[before] < keys[after] - value
                ):
                    position = before
                else:
                    position = bisect_right(keys, keys[after]) - 1
            if 0 <= position < len(keys) and (
                tolerance is None
                or value == keys[position]
                or abs(value - keys[position]) <= tolerance
            ):
                match = rows[position]
        matches.append(match)
    return matches
