"""Build plot descriptions for the Piko example notebook."""

from math import isfinite

from piko import Boolean, DataFrame, Float64, Int64, Null, String


class _NotebookPlot:
    def __init__(self, kind, title, x, y, labels, values):
        self.kind = kind
        self.title = title
        self.x = x
        self.y = y
        self.labels = labels
        self.values = values


def plot(
    frame: DataFrame,
    *,
    x: str,
    y: str,
    kind: str = "bar",
    title: str | None = None,
) -> _NotebookPlot:
    """Plot a numeric column against row labels as a bar or line chart."""
    if kind not in ("bar", "line"):
        raise ValueError("plot kind must be 'bar' or 'line'")
    if title is not None and not isinstance(title, str):
        raise TypeError("plot title must be a string")
    if frame.shape[0] > 60:
        raise ValueError(
            "plot accepts up to 60 rows. Select or aggregate fewer rows."
        )

    x_column = frame[x]
    y_column = frame[y]
    if x_column.dtype not in (Boolean, Float64, Int64, Null, String):
        raise TypeError("plot x column must contain scalar values")
    if y_column.dtype not in (Float64, Int64, Null):
        raise TypeError("plot y column must be numeric")

    labels = [
        str(value) if value is not None else "null"
        for value in x_column.to_list()
    ]
    # Missing and non-finite observations become gaps without changing row order.
    values = [
        value if value is not None and isfinite(value) else None
        for value in y_column.to_list()
    ]
    if not any(value is not None for value in values):
        raise ValueError("plot y column has no finite values")

    return _NotebookPlot(kind, title or f"{y} by {x}", x, y, labels, values)
