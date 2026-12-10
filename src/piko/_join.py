"""Row indices for eager left joins."""

from typing import Literal

from piko._schema import Cell, _row_key, _RowKey

JoinValidation = Literal["m:m", "1:1", "1:m", "m:1"]


def _left_join_indices(
    left: list[list[Cell]],
    right: list[list[Cell]],
    validate: JoinValidation,
) -> tuple[list[int], list[int | None]]:
    """Return row pairs in left order, using None for unmatched right rows."""
    right_index: dict[_RowKey, list[int]] = {}
    unique_right = validate in ("1:1", "m:1")
    for row in range(len(right[0])):
        key = _row_key(right, row)
        if None in key:
            continue
        matches = right_index.setdefault(key, [])
        if unique_right and matches:
            values = tuple(column[row] for column in right)
            raise ValueError(f"duplicate right join key {values!r}")
        matches.append(row)

    left_rows: list[int] = []
    right_rows: list[int | None] = []
    seen: set[_RowKey] = set()
    unique_left = validate in ("1:1", "1:m")
    for row in range(len(left[0])):
        key = _row_key(left, row)
        matches = None
        if None not in key:
            if unique_left:
                if key in seen:
                    values = tuple(column[row] for column in left)
                    raise ValueError(f"duplicate left join key {values!r}")
                seen.add(key)
            matches = right_index.get(key)

        if matches:
            left_rows.extend([row] * len(matches))
            right_rows.extend(matches)
        else:
            left_rows.append(row)
            right_rows.append(None)
    return left_rows, right_rows
