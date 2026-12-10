"""Row indices for eager joins."""

from typing import Literal

from piko._schema import Cell, _row_key, _RowKey

JoinValidation = Literal["m:m", "1:1", "1:m", "m:1"]
JoinHow = Literal["inner", "left", "full", "semi", "anti"]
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
