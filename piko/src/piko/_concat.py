"""Stack and align eager frames and series."""

from typing import Iterable, Literal  # noqa: UP035

import piko
from piko._schema import Columns, _promote_cell, _relaxed_type
from piko._series import Series, _series

_ConcatHow = Literal[
    "vertical",
    "vertical_relaxed",
    "diagonal",
    "diagonal_relaxed",
    "horizontal",
    "horizontal_extend",
    "align",
    "align_full",
    "align_inner",
    "align_left",
    "align_right",
]

_ALIGN_MODES = {
    "align": "full",
    "align_full": "full",
    "align_inner": "inner",
    "align_left": "left",
    "align_right": "right",
}


def _concat_horizontal(
    items: Iterable[piko.DataFrame], *, extend: bool
) -> piko.DataFrame:
    from piko._frame import DataFrame, _frame

    columns: Columns = {}
    schema: dict[str, str] = {}
    height = None
    seen = False
    for frame in items:
        if not isinstance(frame, DataFrame):
            raise TypeError("concat expects DataFrames")
        seen = True
        if not frame._columns and frame._height == 0:
            continue
        if not extend and height is not None and height != frame._height:
            raise ValueError("horizontal concat requires equal heights")
        height = max(height or 0, frame._height)
        for name, values in frame._columns.items():
            if name in columns:
                raise ValueError(
                    f"duplicate column {name!r} in horizontal stack"
                )
            schema[name], columns[name] = frame._schema[name], values
    if not seen:
        raise ValueError("concat expects at least one DataFrame")

    height = height or 0
    if extend:
        for name, values in columns.items():
            if len(values) < height:
                columns[name] = values + [None] * (height - len(values))
    return _frame(columns, schema, height)


def _concat_series(batches, how):
    if how != "vertical":
        raise ValueError("Series only supports the 'vertical' concat strategy")

    first = batches[0]
    values = []
    for series in batches:
        if not isinstance(series, Series):
            raise TypeError("concat expects only Series or only DataFrames")
        if series.dtype != first.dtype:
            raise ValueError("Series concat requires identical dtypes")
        values.extend(series._values)
    return _series(first.name, first.dtype, values)


def _concat_align(batches, how):
    if len(batches) == 1:
        return batches[0]

    counts = {}
    for frame in batches:
        for name in frame._schema:
            counts[name] = counts.get(name, 0) + 1
    keys = [name for name, count in counts.items() if count == len(batches)]
    if not keys:
        raise ValueError("aligned concat requires at least one common column")
    for name, count in counts.items():
        if 1 < count < len(batches):
            raise ValueError(
                f"duplicate non-key column {name!r} in aligned concat"
            )

    result = batches[0]
    for frame in batches[1:]:
        result = result.join(
            frame, on=keys, how=how, coalesce=True, maintain_order="right_left"
        )
    return result.sort(keys)._take_columns(list(counts))


def concat(
    items: Iterable[piko.DataFrame] | Iterable[Series] | None = None,
    *,
    how: _ConcatHow = "vertical",
    frames: Iterable[piko.DataFrame] | Iterable[Series] | None = None,
) -> piko.DataFrame | Series:
    """Stack or align a non-empty iterable of DataFrames or Series."""
    from piko._frame import DataFrame, _frame

    if items is None:
        items = frames
    elif frames is not None:
        raise TypeError("concat accepts only one of items and frames")
    if items is None:
        raise TypeError("concat requires an iterable of DataFrames or Series")
    batches = list(items)
    if not batches:
        raise ValueError("concat expects at least one DataFrame or Series")
    if isinstance(batches[0], Series):
        return _concat_series(batches, how)
    if any(not isinstance(frame, DataFrame) for frame in batches):
        raise TypeError("concat expects DataFrames or Series of a single kind")
    if how in _ALIGN_MODES:
        return _concat_align(batches, _ALIGN_MODES[how])
    if how in ("horizontal", "horizontal_extend"):
        return _concat_horizontal(batches, extend=how == "horizontal_extend")
    if how not in (
        "vertical",
        "vertical_relaxed",
        "diagonal",
        "diagonal_relaxed",
    ):
        raise ValueError(
            "DataFrame `how` must be one of the vertical, diagonal, horizontal, or align strategies"
        )

    schema: dict[str, str] = {}
    height = 0
    relaxed = how in ("vertical_relaxed", "diagonal_relaxed")
    for index, frame in enumerate(batches):
        if how == "vertical":
            # A leading schema-less empty frame lets the next batch set the schema.
            if not schema and height == 0:
                schema.update(frame._schema)
            elif schema != frame._schema or list(schema) != list(
                frame._schema
            ):
                raise ValueError("concat requires identical ordered schemas")
        else:
            if (
                how == "vertical_relaxed"
                and index > 0
                and list(schema) != list(frame._schema)
            ):
                raise ValueError(
                    "vertical_relaxed requires identical column order"
                )
            for name, dtype in frame._schema.items():
                previous = schema.get(name, dtype)
                if dtype != previous:
                    common = (
                        _relaxed_type(previous, dtype, widen_scalars=True)
                        if relaxed
                        else None
                    )
                    if common is None:
                        raise ValueError(
                            f"concat column {name!r} has incompatible types "
                            f"{previous} and {dtype}"
                        )
                    dtype = common
                schema[name] = dtype
        height += frame._height

    # Resolve the full schema before copying so each value is converted at most once.
    columns: Columns = {name: [] for name in schema}
    for frame in batches:
        for name, dtype in schema.items():
            values = frame._columns.get(name)
            if values is None:
                columns[name].extend([None] * frame._height)
            elif frame._schema[name] == dtype:
                columns[name].extend(values)
            else:
                # Relaxed casts can null a single overflowing field while
                # retaining the rest of a list or struct.
                source = frame._schema[name]
                columns[name].extend(
                    _promote_cell(value, dtype, source=source, strict=False)
                    for value in values
                )
    return _frame(columns, schema, height)
