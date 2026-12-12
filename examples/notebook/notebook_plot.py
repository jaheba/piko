"""Build plot descriptions for the Piko example notebook."""

from math import isfinite

from piko import Boolean, DataFrame, Float64, Int64, Null, String

_NUMERIC = (Float64, Int64, Null)
_SCALAR = (*_NUMERIC, Boolean, String)


class _NotebookPlot:
    def __init__(self, kind, title, x, y, labels, values, color, groups):
        self.kind = kind
        self.title = title
        self.x = x
        self.y = y
        self.labels = labels
        self.values = values
        self.color = color
        self.groups = groups


def plot(
    frame: DataFrame,
    *,
    x: str,
    y: str,
    kind: str = "bar",
    title: str | None = None,
    color: str | None = None,
    detail: str | None = None,
) -> _NotebookPlot:
    """Build a bar, line, or scatter plot from DataFrame columns."""
    if kind not in ("bar", "line", "scatter"):
        raise ValueError("plot kind must be 'bar', 'line', or 'scatter'")
    if title is not None and not isinstance(title, str):
        raise TypeError("plot title must be a string")
    if color is not None and kind != "scatter":
        raise ValueError("plot color is supported for scatter plots only")

    # Categorical charts need room for labels. Continuous axes can show more points.
    limit = 1000 if kind == "scatter" else 60
    if frame.shape[0] > limit:
        raise ValueError(
            f"{kind} plots accept up to {limit} rows. Select or aggregate fewer rows."
        )

    x_column = frame[x]
    y_column = frame[y]
    if kind == "scatter" and x_column.dtype not in _NUMERIC:
        raise TypeError("scatter x column must be numeric")
    if x_column.dtype not in _SCALAR:
        raise TypeError("plot x column must contain scalar values")
    if y_column.dtype not in _NUMERIC:
        raise TypeError("plot y column must be numeric")

    x_values = x_column.to_list()
    # Missing and non-finite observations become gaps without changing row order.
    values = [
        value if value is not None and isfinite(value) else None
        for value in y_column.to_list()
    ]
    groups = None
    if kind == "scatter":
        group_column = frame[color] if color is not None else None
        if group_column is not None and group_column.dtype not in _SCALAR:
            raise TypeError("plot color column must contain scalar values")

        # A scatter point requires both coordinates. Filter all columns together.
        valid = [
            i
            for i, (a, b) in enumerate(zip(x_values, values))
            if a is not None and isfinite(a) and b is not None
        ]
        if not valid:
            raise ValueError("scatter plot has no finite x/y pairs")
        labels = [x_values[i] for i in valid]
        values = [values[i] for i in valid]
        if group_column is not None:
            group_values = group_column.to_list()
            groups = [group_values[i] for i in valid]
    else:
        if not any(value is not None for value in values):
            raise ValueError("plot y column has no finite values")
        labels = [
            str(value) if value is not None else "null" for value in x_values
        ]

    result = _NotebookPlot(
        kind, title or f"{y} by {x}", x, y, labels, values, color, groups
    )
    if detail is not None:
        # Keep tooltip and table rows aligned with the visible scatter points.
        extra = frame[detail].to_list()
        result.detail = detail
        result.details = (
            [extra[i] for i in valid] if kind == "scatter" else extra
        )
    return result
