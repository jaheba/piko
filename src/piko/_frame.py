"""Eager dataframes and grouped operations."""

from typing import Literal, cast

from piko._eval import _compile, _Reader
from piko._expr import Expr, _output_name, col, lit
from piko._join import JoinValidation, _left_join_indices
from piko._schema import (
    _DTYPES,
    Boolean,
    Columns,
    Null,
    Scalar,
    _column_type,
    _name,
)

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
    frame.schema = schema.copy()
    frame._height = height
    frame.shape = (height, len(columns))
    return frame


def from_dicts(
    records: list[dict[str, Scalar]], *, schema: dict[str, str] | None = None
) -> DataFrame:
    """Build a frame from row dictionaries, filling missing fields with null.

    Inferred columns follow first appearance. An explicit schema fixes column
    order and types, including for empty inputs, and rejects unknown fields.
    """
    if not isinstance(records, list):
        raise TypeError("from_dicts expects a list of row dictionaries")

    dtypes: dict[str, str] = {}
    if schema is not None:
        if not isinstance(schema, dict):
            raise TypeError("schema must be a dict of column names to types")
        for name, dtype in schema.items():
            _name(name)
            if dtype not in _DTYPES:
                raise ValueError(f"unknown type {dtype!r} for column {name!r}")
        dtypes = schema.copy()

    columns: Columns = {name: [] for name in dtypes}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"record {index} must be a dict")
        for name in record:
            _name(name)
            if name not in columns:
                if schema is not None:
                    raise ValueError(
                        f"unknown column {name!r} in record {index}"
                    )
                # Earlier records are missing this newly discovered field.
                columns[name] = [None] * index
        for name, values in columns.items():
            values.append(record.get(name))

    for name, values in columns.items():
        dtype = _column_type(name, values)
        if schema is None:
            dtypes[name] = dtype
        elif dtype != Null and dtype != dtypes[name]:
            raise TypeError(
                f"column {name!r} has type {dtype}, expected {dtypes[name]}"
            )
    return _frame(columns, dtypes, len(records))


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
            self._schema[name] = _column_type(name, values)
            self._columns[name] = list(values)
        # A plain attribute works in Monty. Keep it separate from expression types.
        self.schema = self._schema.copy()
        self.shape = (self._height, len(self._columns))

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

    def select(
        self, *columns: str | Expr | list[str | Expr] | tuple[str | Expr, ...]
    ) -> DataFrame:
        """Return the requested columns or expressions in the order given.

        Pass column names or expressions individually or as a list or tuple.
        An empty selection produces a frame with no rows or columns.
        """
        single = columns[0] if len(columns) == 1 else None
        if isinstance(single, (list, tuple)):
            expressions = cast("tuple[str | Expr, ...]", tuple(single))
        else:
            expressions = cast("tuple[str | Expr, ...]", columns)
        if not expressions:
            return DataFrame({})
        return self._project(expressions, {}, {})

    def with_columns(
        self, *columns: str | Expr, **named_columns: Expr | Scalar
    ) -> DataFrame:
        """Add or replace columns, with keyword arguments naming their results.

        Every expression in a single call reads from the original frame.
        """
        named = []
        for name, value in named_columns.items():
            if isinstance(value, str):
                value = col(value)
            elif not isinstance(value, Expr):
                value = lit(value)
            named.append(value.alias(name))
        return self._project(
            (*columns, *named), self._columns.copy(), self._schema.copy()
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
            raise TypeError("filter expects a Piko expression")
        dtype, read = _compile(predicate, self._schema)
        if dtype not in (Boolean, Null):
            raise TypeError("filter expects a Boolean expression")
        return self._take(
            [i for i in range(self._height) if read(self._columns, i) is True]
        )

    def sort(
        self,
        by: str | list[str] | tuple[str, ...],
        *more_by: str,
        descending: bool | list[bool] | tuple[bool, ...] = False,
        nulls_last: bool | list[bool] | tuple[bool, ...] = False,
    ) -> DataFrame:
        """Sort by the given column names, with the first name as the primary key.

        The sort is stable. Direction and null placement can vary by key.
        """
        if isinstance(by, (list, tuple)):
            if more_by:
                raise TypeError(
                    "pass sort keys as a single list or tuple, or individually"
                )
            columns = tuple(by)
        else:
            columns = (by, *more_by)
        if columns:
            self._keys(columns)
        directions = _sort_flags("descending", descending, len(columns))
        null_placements = _sort_flags("nulls_last", nulls_last, len(columns))
        rows = list(range(self._height))
        # Stable passes from the last key to the first preserve secondary order.
        for key_index in range(len(columns) - 1, -1, -1):
            values = self._columns[columns[key_index]]
            present = [row for row in rows if values[row] is not None]
            missing = [row for row in rows if values[row] is None]
            present.sort(
                key=lambda row: cast("bool | int | float | str", values[row]),
                reverse=directions[key_index],
            )
            rows = (
                present + missing
                if null_placements[key_index]
                else missing + present
            )
        return self._take(rows)

    def head(self, n: int = 5) -> DataFrame:
        """Return up to the first `n` rows, where `n` is a non-negative integer."""
        if type(n) is not int or n < 0:
            raise ValueError("head expects a non-negative integer")
        return self._take(range(min(n, self._height)))

    def reverse(self) -> DataFrame:
        """Return a frame with its rows in reverse order."""
        return self._take(range(self._height - 1, -1, -1))

    def join(
        self,
        other: DataFrame,
        on: str | list[str] | tuple[str, ...],
        how: Literal["left"] = "left",
        *,
        suffix: str = "_right",
        validate: JoinValidation = "m:m",
    ) -> DataFrame:
        """Left join on shared, equally typed column names.

        Preserve left row order and expand multiple matches in right row
        order. Null keys never match. Use `validate` to require unique keys.
        """
        if not isinstance(other, DataFrame):
            raise TypeError("join expects a DataFrame on the right")
        if how != "left":
            raise ValueError("join supports how='left'")
        if validate not in ("m:m", "1:1", "1:m", "m:1"):
            raise ValueError(f"invalid join validation {validate!r}")
        if not isinstance(suffix, str):
            raise TypeError("join suffix must be a string")
        if not isinstance(on, (str, list, tuple)):
            raise TypeError(
                "join keys must be a name or a list or tuple of names"
            )

        keys = (on,) if isinstance(on, str) else tuple(on)
        self._keys(keys)
        other._keys(keys)
        if len(set(keys)) != len(keys):
            raise ValueError("join expects distinct column names")
        for name in keys:
            left_type = self._schema[name]
            right_type = other._schema[name]
            if left_type != right_type:
                raise TypeError(
                    f"join key {name!r} has types {left_type} and {right_type}"
                )

        schema = self._schema.copy()
        right_columns: Columns = {}
        for name, values in other._columns.items():
            if name in keys:
                continue
            output = name + suffix if name in self._schema else name
            if output in schema:
                raise ValueError(f"duplicate join output column {output!r}")
            schema[output] = other._schema[name]
            right_columns[output] = values

        left_rows, right_rows = _left_join_indices(
            [self._columns[name] for name in keys],
            [other._columns[name] for name in keys],
            validate,
        )
        columns = {
            name: [values[row] for row in left_rows]
            for name, values in self._columns.items()
        }
        for name, values in right_columns.items():
            columns[name] = [
                values[row] if row is not None else None for row in right_rows
            ]
        return _frame(columns, schema, len(left_rows))

    def group_by(self, *columns: str) -> GroupBy:
        """Group rows by one or more distinct column names for aggregation."""
        self._keys(columns)
        if len(set(columns)) != len(columns):
            raise ValueError("group_by expects distinct column names")
        return GroupBy(self, columns)

    def rows(
        self, *, named: bool = False
    ) -> list[tuple[Scalar, ...]] | list[dict[str, Scalar]]:
        """Return all rows as tuples, or as dictionaries with `named=True`."""
        if named:
            return self.to_dicts()
        if not self._columns:
            return [()] * self._height
        return list(zip(*self._columns.values()))

    def to_dicts(self) -> list[dict[str, Scalar]]:
        """Return all rows as dictionaries in frame order, with nulls as `None`."""
        return [
            {name: values[i] for name, values in self._columns.items()}
            for i in range(self._height)
        ]

    def to_dict(self, *, as_series: bool = True) -> Columns:
        """Return a dictionary of copied column lists with `as_series=False`."""
        if as_series is not False:
            raise TypeError("to_dict requires as_series=False")
        return {name: values.copy() for name, values in self._columns.items()}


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
