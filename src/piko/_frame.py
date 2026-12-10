"""Eager dataframes and grouped operations."""

from typing import cast

from piko._eval import _compile, _Reader
from piko._expr import Expr, _output_name, col
from piko._schema import Columns, Scalar, _name, _scalar_type


_DISPLAY_TYPES = {
    "Boolean": "bool",
    "Int64": "i64",
    "Float64": "f64",
    "String": "str",
    "Null": "null",
}


def _display_cell(value: Scalar) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str) and not value.isprintable():
        # Escape control characters so each value occupies one table line.
        return "".join(
            char if char.isprintable() else repr(char)[1:-1] for char in value
        )
    return str(value)


def _frame(columns: Columns, schema: dict[str, str], height: int) -> DataFrame:
    """Build a result with its computed schema, even when it has no rows."""
    frame = DataFrame({})
    frame._columns = columns
    frame._schema = schema
    frame._height = height
    return frame


class DataFrame:
    """An eager dataframe with ordered, homogeneous columns.

    Transformations return new frames and preserve the input frame.
    """

    def __init__(
        self, data: dict[str, list[Scalar] | tuple[Scalar, ...]]
    ) -> None:
        """Build a frame from a dictionary of names to equal-length lists or tuples.

        Each column accepts one type among bool, signed 64-bit int, float,
        and str, plus `None` for nulls. Empty and all-null columns have type Null.
        """
        if not isinstance(data, dict):
            raise TypeError(
                "DataFrame expects a dict of column names to lists or tuples"
            )
        self._columns: Columns = {}
        self._schema: dict[str, str] = {}
        self._height = 0
        for name, values in data.items():
            _name(name)
            if not isinstance(values, (list, tuple)):
                raise TypeError(f"column {name!r} must be a list or tuple")
            if self._columns and len(values) != self._height:
                raise ValueError("Piko columns must all have the same length")
            self._height = len(values)
            dtype = "Null"
            for value in values:
                current = _scalar_type(value)
                if current != "Null":
                    if dtype != "Null" and dtype != current:
                        raise ValueError(
                            f"column {name!r} contains mixed types"
                        )
                    dtype = current
            self._schema[name] = dtype
            self._columns[name] = list(values)

    def __repr__(self) -> str:
        """Display the shape, column types, and values as a text table."""
        shape = f"shape: ({self._height}, {len(self._columns)})"
        if not self._columns:
            return f"{shape}\n┌┐\n╞╡\n└┘"

        rows = [
            [_display_cell(name) for name in self._columns],
            ["---"] * len(self._columns),
            [_DISPLAY_TYPES[self._schema[name]] for name in self._columns],
        ]
        rows.extend(
            [_display_cell(value) for value in row]
            for row in zip(*self._columns.values())
        )
        widths = [max(len(cell) for cell in column) for column in zip(*rows)]

        lines = [
            "│ "
            + " ┆ ".join(cell.ljust(width) for cell, width in zip(row, widths))
            + " │"
            for row in rows
        ]
        spans = ["─" * (width + 2) for width in widths]
        divider = "╞" + "╪".join("═" * (width + 2) for width in widths) + "╡"
        return "\n".join(
            [
                shape,
                "┌" + "┬".join(spans) + "┐",
                *lines[:3],
                divider,
                *lines[3:],
                "└" + "┴".join(spans) + "┘",
            ]
        )

    def _keys(self, columns: tuple[str, ...]) -> None:
        """Require one or more exact column names present in the frame."""
        if not columns:
            raise ValueError("expected at least one column name")
        for name in columns:
            _name(name)
            if name not in self._schema:
                raise ValueError(
                    f"unknown column {name!r}. Available columns: {list(self._schema)}"
                )

    def _project(
        self,
        expressions: tuple[str | Expr, ...],
        columns: Columns,
        schema: dict[str, str],
    ) -> DataFrame:
        """Evaluate expressions against the original frame and update the output columns."""
        if not expressions:
            raise ValueError("expected at least one column expression")
        seen: set[str] = set()
        for expr in expressions:
            if isinstance(expr, str):
                expr = col(expr)
            if not isinstance(expr, Expr):
                raise TypeError("expected a column name or Piko expression")
            name = _output_name(expr)
            if name in seen:
                raise ValueError(f"duplicate output column {name!r}")
            seen.add(name)
            dtype, read = _compile(expr, self._schema)
            columns[name] = [
                read(self._columns, i) for i in range(self._height)
            ]
            schema[name] = dtype
        return _frame(columns, schema, self._height)

    def select(self, *columns: str | Expr) -> DataFrame:
        """Return the requested columns or expressions in the order given.

        Pass column names or expressions. Use `alias()` to give computed
        columns distinct output names.
        """
        return self._project(columns, {}, {})

    def with_columns(self, *columns: str | Expr) -> DataFrame:
        """Add or replace columns given by names or expressions.

        Every expression in a single call reads from the original frame.
        """
        return self._project(
            columns, self._columns.copy(), self._schema.copy()
        )

    def _take(self, rows: list[int] | range) -> DataFrame:
        """Gather rows in the given index order while retaining the schema."""
        columns = {
            name: [values[i] for i in rows]
            for name, values in self._columns.items()
        }
        return _frame(columns, self._schema, len(rows))

    def filter(self, predicate: Expr) -> DataFrame:
        """Keep rows where a Boolean or null expression evaluates to true."""
        if not isinstance(predicate, Expr):
            raise TypeError(
                "filter expects a Piko expression. Use eq(), gt(), or another expression method."
            )
        dtype, read = _compile(predicate, self._schema)
        if dtype not in ("Boolean", "Null"):
            raise TypeError("filter expects a Boolean expression")
        return self._take(
            [i for i in range(self._height) if read(self._columns, i) is True]
        )

    def sort(self, *columns: str, descending: bool = False) -> DataFrame:
        """Sort by the given column names, with the first name as the primary key.

        The sort is stable and uses the same direction for every key.
        Nulls sort last within each key in both directions.
        """
        self._keys(columns)
        if type(descending) is not bool:
            raise TypeError("descending must be a bool")
        rows = list(range(self._height))
        for name in reversed(columns):
            values = self._columns[name]
            present = [i for i in rows if values[i] is not None]
            missing = [i for i in rows if values[i] is None]
            # Only the non-null rows participate in the sort.
            present.sort(
                key=lambda i: cast("bool | int | float | str", values[i]),
                reverse=descending,
            )
            rows = present + missing
        return self._take(rows)

    def head(self, n: int = 5) -> DataFrame:
        """Return up to the first `n` rows, where `n` is a non-negative integer."""
        if type(n) is not int or n < 0:
            raise ValueError("head expects a non-negative integer")
        return self._take(range(min(n, self._height)))

    def group_by(self, *columns: str) -> GroupBy:
        """Group rows by one or more distinct column names for aggregation."""
        self._keys(columns)
        if len(set(columns)) != len(columns):
            raise ValueError("group_by expects distinct column names")
        return GroupBy(self, columns)

    def schema(self) -> dict[str, str]:
        """Return a copy of the mapping from column names to type names."""
        return self._schema.copy()

    def rows(
        self, *, named: bool = False
    ) -> list[tuple[Scalar, ...]] | list[dict[str, Scalar]]:
        """Return all rows as tuples, or as dictionaries with `named=True`."""
        if named:
            return self.to_dicts()
        return list(zip(*self._columns.values()))

    def to_dicts(self) -> list[dict[str, Scalar]]:
        """Return all rows as dictionaries in frame order, with nulls as `None`."""
        return [
            {name: values[i] for name, values in self._columns.items()}
            for i in range(self._height)
        ]


class GroupBy:
    """A grouped dataframe created by `DataFrame.group_by()`."""

    def __init__(self, frame: DataFrame, keys: tuple[str, ...]) -> None:
        """Store the input frame and its grouping keys for aggregation."""
        self._frame = frame
        self._keys = keys

    def agg(self, **columns: Expr) -> DataFrame:
        """Evaluate named expressions and return one row per group in first-seen order.

        The output starts with the grouping columns. Keyword names label
        the remaining columns and must be distinct from the grouping keys.
        Column references in each expression must be inside `sum()` or `mean()`.
        """
        if not columns:
            raise ValueError("expected at least one named aggregation")
        frame = self._frame
        schema = {name: frame._schema[name] for name in self._keys}
        readers: dict[str, _Reader] = {}
        for name, expr in columns.items():
            _name(name)
            if name in schema:
                raise ValueError(f"duplicate output column {name!r}")
            if not isinstance(expr, Expr):
                raise TypeError("agg expects a Piko expression")
            schema[name], readers[name] = _compile(
                expr, frame._schema, grouped=True
            )

        groups: dict[tuple[Scalar, ...], list[int]] = {}
        for i in range(frame._height):
            key = tuple(frame._columns[name][i] for name in self._keys)
            groups.setdefault(key, []).append(i)
        data: Columns = {name: [] for name in schema}
        for key, rows in groups.items():
            for name, value in zip(self._keys, key):
                data[name].append(value)
            for name, read in readers.items():
                data[name].append(read(frame._columns, rows))
        return _frame(data, schema, len(groups))
