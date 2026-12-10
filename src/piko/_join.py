"""Row indices for eager left joins."""

from math import isnan
from typing import Literal

from piko._schema import Scalar

JoinValidation = Literal["m:m", "1:1", "1:m", "m:1"]
_Key = tuple[Scalar | tuple[()], ...]


def _key(columns: list[list[Scalar]], row: int) -> _Key | None:
    key: list[Scalar | tuple[()]] = []
    for column in columns:
        value = column[row]
        if value is None:
            return None
        # A non-scalar marker makes NaNs match across frames and runtimes.
        key.append(() if isinstance(value, float) and isnan(value) else value)
    return tuple(key)


def _left_join_indices(
    left: list[list[Scalar]],
    right: list[list[Scalar]],
    validate: JoinValidation,
) -> tuple[list[int], list[int | None]]:
    """Return row pairs in left order, using None for unmatched right rows."""
    right_index: dict[_Key, list[int]] = {}
    unique_right = validate in ("1:1", "m:1")
    for row in range(len(right[0])):
        key = _key(right, row)
        if key is None:
            continue
        matches = right_index.setdefault(key, [])
        if unique_right and matches:
            values = tuple(column[row] for column in right)
            raise ValueError(f"duplicate right join key {values!r}")
        matches.append(row)

    left_rows: list[int] = []
    right_rows: list[int | None] = []
    seen: set[_Key] = set()
    unique_left = validate in ("1:1", "1:m")
    for row in range(len(left[0])):
        key = _key(left, row)
        matches = None
        if key is not None:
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
