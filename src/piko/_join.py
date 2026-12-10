"""Row indices for eager joins."""

from datetime import timedelta
from math import isfinite, isnan
from typing import Literal

from piko._schema import Cell, _row_key, _RowKey

JoinValidation = Literal["m:m", "1:1", "1:m", "m:1"]
JoinHow = Literal["inner", "left", "right", "full", "semi", "anti", "cross"]
JoinOrder = Literal["none", "left", "right", "left_right", "right_left"]
JoinKeys = str | list[str] | tuple[str, ...]


def _join_keys(keys: JoinKeys) -> tuple[str, ...]:
    if isinstance(keys, str):
        return (keys,)
    if not isinstance(keys, (list, tuple)):
        raise TypeError("join keys must be a name or a list or tuple of names")
    return tuple(keys)


def _join_indices(
    left: list[list[Cell]],
    right: list[list[Cell]],
    *,
    how: JoinHow,
    validate: JoinValidation,
    nulls_equal: bool,
    maintain_order: JoinOrder | None,
) -> tuple[list[int | None], list[int | None]]:
    """Pair rows, using None for an unmatched side and omitting right rows for semi/anti."""
    right_height = len(right[0])
    right_index: dict[_RowKey, list[int]] = {}
    unique_right = validate in ("1:1", "m:1")
    for row in range(right_height):
        key = _row_key(right, row)
        if not nulls_equal and None in key:
            continue
        matches = right_index.setdefault(key, [])
        if unique_right and matches:
            values = tuple(column[row] for column in right)
            raise ValueError(f"duplicate right join key {values!r}")
        matches.append(row)

    left_rows: list[int | None] = []
    right_rows: list[int | None] = []
    matched_right: set[int] = set()
    filter_only = how in ("semi", "anti")
    seen: set[_RowKey] = set()
    unique_left = validate in ("1:1", "1:m")
    for row in range(len(left[0])):
        key = _row_key(left, row)
        matches = None
        if nulls_equal or None not in key:
            if unique_left:
                if key in seen:
                    values = tuple(column[row] for column in left)
                    raise ValueError(f"duplicate left join key {values!r}")
                seen.add(key)
            matches = right_index.get(key)

        if filter_only:
            if bool(matches) == (how == "semi"):
                left_rows.append(row)
        elif matches:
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

    if not filter_only and maintain_order in ("right", "right_left"):
        # A stable sort preserves left order for matches to the same right row.
        def right_position(index: int) -> int:
            row = right_rows[index]
            return right_height if row is None else row

        order = sorted(range(len(right_rows)), key=right_position)
        return [left_rows[i] for i in order], [right_rows[i] for i in order]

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
        if dtype in ("Int64", "Float64", "Null"):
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
    from bisect import bisect_left, bisect_right

    if strategy not in ("backward", "forward", "nearest"):
        raise ValueError(f"unknown as-of strategy {strategy!r}")
    # Separate sorted right-hand keys by partition; bisect also resolves ties.
    index = {}
    for i, value in enumerate(right):
        if value is None:
            continue
        if isinstance(value, float) and isnan(value):
            raise ValueError("as-of keys cannot contain NaN")
        group = _row_key(right_groups, i)
        if None in group:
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
    for i, value in enumerate(left):
        match = None
        if isinstance(value, float) and isnan(value):
            raise ValueError("as-of keys cannot contain NaN")
        group = _row_key(left_groups, i)
        if value is not None and None not in group:
            if (
                check_sortedness
                and group in previous
                and value < previous[group]
            ):
                raise ValueError(
                    "left as-of keys must be sorted within each group"
                )
            previous[group] = value
            keys, rows = index.get(group, ([], []))
            before = (bisect_right if allow_exact_matches else bisect_left)(
                keys, value
            ) - 1
            after = (bisect_left if allow_exact_matches else bisect_right)(
                keys, value
            )
            position = before if strategy == "backward" else after
            if strategy == "nearest":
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
