"""Eager dataframes and grouped operations."""

# Monty exposes Callable and Iterable through typing.
from typing import Callable, Iterable, Literal, cast  # noqa: UP035

from piko._eval import (
    _compile,
    _compile_group,
    _evaluate_column,
    _filter_indices,
    _Reader,
)
from piko._expr import (
    _REDUCTIONS,
    Expr,
    _contains_op,
    _ddof_arg,
    _ignore_nulls_flag,
    _output_name,
    _quantile_args,
    _QuantileMethod,
    _Quantiles,
    col,
    lit,
)
from piko._expr import len as row_count
from piko._join import (
    JoinHow,
    JoinKeys,
    JoinOrder,
    JoinValidation,
    _join_indices,
    _join_keys,
)
from piko._schema import (
    _DTYPES,
    _LIST_DTYPES,
    Boolean,
    Cell,
    Columns,
    Float64,
    Int64,
    Null,
    Scalar,
    Value,
    _export_cell,
    _input_column,
    _key_scalar,
    _KeyScalar,
    _list_order_key,
    _ListOrderKey,
    _name,
    _row_key,
    _RowKey,
    _scalar_order_key,
)

_DISPLAY_TYPES = {
    "Boolean": "bool",
    "Int64": "i64",
    "Float64": "f64",
    "String": "str",
    "Null": "null",
}


_ColumnExpr = str | Expr
_ExpressionArg = _ColumnExpr | list[_ColumnExpr] | tuple[_ColumnExpr, ...]


def _expression(value: object) -> Expr:
    if isinstance(value, str):
        return col(value)
    if isinstance(value, Expr):
        return value
    raise TypeError("expected a column name or Piko expression")


def _expressions(args: tuple[_ExpressionArg, ...]) -> tuple[Expr, ...]:
    single = args[0] if len(args) == 1 else None
    if isinstance(single, (list, tuple)):
        return tuple(_expression(item) for item in single)
    return tuple(_expression(item) for item in args)


def _display_cell(value: Cell) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, tuple):
        return str(list(value))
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
    frame.columns = list(columns)
    frame._height = height
    frame.shape = (height, len(columns))
    return frame


def from_dicts(
    records: list[dict[str, Value]], *, schema: dict[str, str] | None = None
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
            if dtype not in _DTYPES and dtype not in _LIST_DTYPES:
                raise ValueError(f"unknown type {dtype!r} for column {name!r}")
        dtypes = schema.copy()

    values_by_name: dict[str, list[Value]] = {name: [] for name in dtypes}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"record {index} must be a dict")
        for name in record:
            _name(name)
            if name not in values_by_name:
                if schema is not None:
                    raise ValueError(
                        f"unknown column {name!r} in record {index}"
                    )
                # Earlier records are missing this newly discovered field.
                values_by_name[name] = [None] * index
        for name, values in values_by_name.items():
            values.append(record.get(name))

    columns: Columns = {}
    for name, values in values_by_name.items():
        dtype, columns[name] = _input_column(name, values)
        if schema is None:
            dtypes[name] = dtype
        elif dtype == "List(Null)" and dtypes[name] in _LIST_DTYPES:
            # Empty and all-null lists accept the declared element type.
            continue
        elif dtype != Null and dtype != dtypes[name]:
            raise TypeError(
                f"column {name!r} has type {dtype}, expected {dtypes[name]}"
            )
    return _frame(columns, dtypes, len(records))


_ConcatHow = Literal["vertical", "vertical_relaxed", "diagonal"]
_NUMERIC_TYPES = (Boolean, Int64, Float64)


def _relaxed_type(left: str, right: str) -> str | None:
    if left == right or right == Null:
        return left
    if left == Null:
        return right
    if left in _NUMERIC_TYPES and right in _NUMERIC_TYPES:
        return _NUMERIC_TYPES[
            max(_NUMERIC_TYPES.index(left), _NUMERIC_TYPES.index(right))
        ]
    if left.startswith("List(") and right.startswith("List("):
        inner = _relaxed_type(left[5:-1], right[5:-1])
        if inner is not None:
            return f"List({inner})"
    return None


def _promote_cell(value: Cell, dtype: str) -> Cell:
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(
            cast("Scalar", _promote_cell(item, dtype[5:-1])) for item in value
        )
    if dtype == Float64:
        return float(value)
    if dtype == Int64:
        return int(value)
    return value


def concat(
    items: Iterable[DataFrame] | None = None,
    *,
    how: _ConcatHow = "vertical",
    frames: Iterable[DataFrame] | None = None,
) -> DataFrame:
    """Stack a non-empty iterable, optionally promoting types or aligning columns."""
    if items is None:
        items = frames
    elif frames is not None:
        raise TypeError("concat accepts only one of items and frames")
    if items is None:
        raise TypeError("concat requires an iterable of DataFrames")
    if how not in ("vertical", "vertical_relaxed", "diagonal"):
        raise ValueError(
            "DataFrame `how` must be one of 'vertical', 'vertical_relaxed', or 'diagonal'"
        )

    batches: list[DataFrame] = []
    schema: dict[str, str] = {}
    height = 0
    for frame in items:
        if not isinstance(frame, DataFrame):
            raise TypeError("concat expects DataFrames")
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
                and batches
                and list(schema) != list(frame._schema)
            ):
                raise ValueError(
                    "vertical_relaxed requires identical column order"
                )
            for name, dtype in frame._schema.items():
                previous = schema.get(name, dtype)
                if dtype != previous:
                    common = (
                        _relaxed_type(previous, dtype)
                        if how == "vertical_relaxed"
                        else None
                    )
                    if common is None:
                        raise ValueError(
                            f"concat column {name!r} has incompatible types "
                            f"{previous} and {dtype}"
                        )
                    dtype = common
                schema[name] = dtype
        batches.append(frame)
        height += frame._height
    if not batches:
        raise ValueError("concat expects at least one DataFrame")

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
                columns[name].extend(
                    _promote_cell(value, dtype) for value in values
                )
    return _frame(columns, schema, height)


def _sort_key(
    values: list[Cell], dtype: str
) -> Callable[[int], Cell | _ListOrderKey]:
    # Top-level nulls are partitioned separately so nulls_last works in either direction.
    if dtype == Float64:
        return lambda row: _scalar_order_key(cast(float, values[row]))
    if dtype in _LIST_DTYPES:
        return lambda row: _list_order_key(
            cast("tuple[Scalar, ...]", values[row])
        )

    # Ordinary indexing works on Monty versions without a bound getter.
    return getattr(values, "__getitem__", lambda row: values[row])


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
        self,
        data: dict[str, list[Value] | tuple[Value, ...]]
        | list[Value]
        | tuple[()],
    ) -> None:
        """Build a frame from named columns or an empty sequence.

        Columns hold scalars or lists of scalars, with one non-null type.
        """
        if not isinstance(data, dict):
            if not isinstance(data, (list, tuple)) or data:
                raise TypeError(
                    "DataFrame expects a dict of column names to lists or tuples, "
                    "or an empty sequence"
                )
            data = {}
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
            self._schema[name], self._columns[name] = _input_column(
                name, values
            )
        # A plain attribute works in Monty. Keep it separate from expression types.
        self.schema = self._schema.copy()
        self.columns = list(self._columns)
        self.shape = (self._height, len(self._columns))

    def __repr__(self) -> str:
        """Display the shape, column types, and values as a text table."""
        shape = f"shape: ({self._height}, {len(self._columns)})"
        if not self._columns:
            return f"{shape}\n┌┐\n╞╡\n└┘"

        rows = [
            [_display_cell(name) for name in self._columns],
            ["---"] * len(self._columns),
            [
                _DISPLAY_TYPES.get(dtype, dtype)
                for dtype in self._schema.values()
            ],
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
        expressions: tuple[Expr, ...],
        columns: Columns,
        schema: dict[str, str],
        *,
        reduce: bool = False,
    ) -> DataFrame:
        """Evaluate expressions against the original frame and update the output columns."""
        if not expressions:
            raise ValueError("expected at least one column expression")
        seen: set[str] = set()
        for expr in expressions:
            name = _output_name(expr)
            if name in seen:
                raise ValueError(f"duplicate output column {name!r}")
            seen.add(name)

            while expr._op == "alias":
                expr = cast(Expr, expr._args[0])
            if not reduce and expr._op == "col":
                source = cast(str, expr._args[0])
                dtype = self._schema.get(source)
                if dtype is not None:
                    # Frames share columns safely because exports copy mutable values.
                    columns[name] = self._columns[source]
                    schema[name] = dtype
                    continue

            if reduce:
                dtype, read = _compile(expr, self._schema, grouped=True)
                columns[name] = [read(self._columns, range(self._height))]
            else:
                dtype, columns[name] = _evaluate_column(
                    expr, self._columns, self._schema, self._height
                )
            schema[name] = dtype
        return _frame(columns, schema, 1 if reduce else self._height)

    def select(self, *columns: _ExpressionArg) -> DataFrame:
        """Return the requested columns or expressions in the order given.

        Pass column names or expressions individually or as a list or tuple.
        An empty selection produces a frame with no rows or columns.
        """
        expressions = _expressions(columns)
        if not expressions:
            return DataFrame({})
        reduce = any(_contains_op(expr, _REDUCTIONS) for expr in expressions)
        if not reduce:
            # Scalar-only projections have one row even when the frame is empty.
            reduce = not any(
                _contains_op(expr, ("col",)) for expr in expressions
            )
        return self._project(expressions, {}, {}, reduce=reduce)

    def _reduce_columns(self, op: str) -> DataFrame:
        expressions = [Expr(op, col(name)) for name in self._columns]
        return self.select(*expressions) if expressions else _frame({}, {}, 1)

    def min(self) -> DataFrame:
        """Return one row with the smallest value in each column."""
        return self._reduce_columns("min")

    def max(self) -> DataFrame:
        """Return one row with the largest value in each column."""
        return self._reduce_columns("max")

    def _numeric_summary(self, op: str, *args: Expr | Scalar) -> DataFrame:
        types = (Int64, Float64) if op == "quantile" else _NUMERIC_TYPES
        expressions = tuple(
            Expr(op, col(name), *args)
            for name, dtype in self._schema.items()
            if dtype in types
        )
        # Preserve the input layout and types of columns without a numeric result.
        columns: Columns = {name: [None] for name in self._columns}
        schema = self._schema.copy()
        if not expressions:
            return _frame(columns, schema, 1)
        return self._project(expressions, columns, schema, reduce=True)

    def median(self) -> DataFrame:
        """Return one row with the median of each column."""
        return self._numeric_summary("median")

    def quantile(
        self,
        quantile: float | _Quantiles | None,
        interpolation: _QuantileMethod = "nearest",
    ) -> DataFrame:
        """Return one row with the requested quantile of each numeric column."""
        return self._numeric_summary(
            "quantile", *_quantile_args(quantile, interpolation)
        )

    def std(self, ddof: int = 1) -> DataFrame:
        """Return one row with the standard deviation of each numeric or Boolean column."""
        return self._numeric_summary("std", _ddof_arg(ddof))

    def var(self, ddof: int = 1) -> DataFrame:
        """Return one row with the variance of each numeric or Boolean column."""
        return self._numeric_summary("var", _ddof_arg(ddof))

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
            (*_expressions(columns), *named),
            self._columns.copy(),
            self._schema.copy(),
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
        return self._take(
            _filter_indices(
                predicate, self._columns, self._schema, self._height
            )
        )

    def sort(
        self,
        by: str | list[str] | tuple[str, ...],
        *more_by: str,
        descending: bool | list[bool] | tuple[bool, ...] = False,
        nulls_last: bool | list[bool] | tuple[bool, ...] = False,
        maintain_order: bool = False,
    ) -> DataFrame:
        """Sort by the given column names, with the first name as the primary key.

        The sort is stable. Direction and null placement can vary by key.
        """
        if not isinstance(maintain_order, bool):
            raise TypeError("maintain_order must be a bool")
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
            name = columns[key_index]
            values = self._columns[name]
            reverse = directions[key_index]
            key = _sort_key(values, self._schema[name])
            if None not in values:
                rows.sort(key=key, reverse=reverse)
                continue

            present = []
            missing = []
            for row in rows:
                if values[row] is None:
                    missing.append(row)
                else:
                    present.append(row)
            present.sort(key=key, reverse=reverse)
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

    def unique(
        self,
        subset: str | list[str] | tuple[str, ...] | None = None,
        *,
        keep: Literal["first", "last", "any", "none"] = "first",
        maintain_order: bool = False,
    ) -> DataFrame:
        """Deduplicate by key in retained input order."""
        if keep not in ("first", "last", "any", "none"):
            raise ValueError(
                "unique expects keep='first', 'last', 'any', or 'none'"
            )
        if not isinstance(maintain_order, bool):
            raise TypeError("maintain_order must be a bool")
        if subset is None:
            keys = tuple(self._columns)
        else:
            if not isinstance(subset, (str, list, tuple)):
                raise TypeError(
                    "unique subset must be a name or a list or tuple of names"
                )
            keys = (subset,) if isinstance(subset, str) else tuple(subset)
            self._keys(keys)

        columns = [self._columns[name] for name in keys]
        if keep == "none":
            # Mark repeated keys while preserving the insertion order of singletons.
            singletons: dict[_RowKey, int | None] = {}
            for row in range(self._height):
                key = _row_key(columns, row)
                singletons[key] = None if key in singletons else row
            return self._take(
                [row for row in singletons.values() if row is not None]
            )

        rows = (
            range(self._height - 1, -1, -1)
            if keep == "last"
            else range(self._height)
        )
        seen: set[_RowKey] = set()
        retained: list[int] = []
        for row in rows:
            key = _row_key(columns, row)
            if key not in seen:
                seen.add(key)
                retained.append(row)
        if keep == "last":
            # Reverse the backward scan so selected rows retain input order.
            retained.reverse()
        return self._take(retained)

    def join(
        self,
        other: DataFrame,
        on: JoinKeys | None = None,
        how: JoinHow = "inner",
        *,
        left_on: JoinKeys | None = None,
        right_on: JoinKeys | None = None,
        suffix: str = "_right",
        validate: JoinValidation = "m:m",
        nulls_equal: bool = False,
        maintain_order: JoinOrder | None = None,
    ) -> DataFrame:
        """Join two frames on one or more equally typed scalar columns.

        Use `on` for shared names or `left_on` and `right_on` for separate names.
        Null keys match only with `nulls_equal=True`.
        """
        if not isinstance(other, DataFrame):
            raise TypeError("join expects a DataFrame on the right")
        if how not in ("inner", "left", "full", "semi", "anti"):
            raise ValueError(f"unsupported join mode {how!r}")
        if validate not in ("m:m", "1:1", "1:m", "m:1"):
            raise ValueError(f"invalid join validation {validate!r}")
        if not isinstance(suffix, str):
            raise TypeError("join suffix must be a string")
        if not isinstance(nulls_equal, bool):
            raise TypeError("nulls_equal must be a bool")
        if maintain_order not in (
            None,
            "none",
            "left",
            "right",
            "left_right",
            "right_left",
        ):
            raise ValueError(f"invalid join order {maintain_order!r}")
        if how in ("semi", "anti") and validate != "m:m":
            raise ValueError(f"{how} joins require validate='m:m'")

        if on is not None:
            if left_on is not None or right_on is not None:
                raise ValueError(
                    "cannot use 'on' in conjunction with 'left_on' or 'right_on'"
                )
            left_keys = right_keys = _join_keys(on)
        else:
            if left_on is None and right_on is None:
                raise ValueError(
                    "must specify `on` OR `left_on` and `right_on`"
                )
            if left_on is None or right_on is None:
                raise ValueError("'left_on' requires corresponding 'right_on'")
            left_keys, right_keys = _join_keys(left_on), _join_keys(right_on)

        self._keys(left_keys)
        other._keys(right_keys)
        if len(left_keys) != len(right_keys):
            raise ValueError(
                "left and right join keys must have the same length"
            )
        if len(set(left_keys)) != len(left_keys) or len(
            set(right_keys)
        ) != len(right_keys):
            raise ValueError("join expects distinct column names")
        for left_key, right_key in zip(left_keys, right_keys):
            left_type = self._schema[left_key]
            right_type = other._schema[right_key]
            if left_type != right_type:
                key = (
                    repr(left_key)
                    if left_key == right_key
                    else f"{left_key!r} and {right_key!r}"
                )
                raise TypeError(
                    f"join key {key} has types {left_type} and {right_type}"
                )
            if left_type not in _DTYPES:
                raise TypeError(
                    f"join key {left_key!r} must have a scalar type"
                )

        schema = self._schema.copy()
        right_columns: Columns = {}
        if how not in ("semi", "anti"):
            for name, values in other._columns.items():
                # Full joins expose both keys, including unmatched right keys.
                if name in right_keys and how != "full":
                    continue
                output = name + suffix if name in self._schema else name
                if output in schema:
                    raise ValueError(
                        f"duplicate join output column {output!r}"
                    )
                schema[output] = other._schema[name]
                right_columns[output] = values

        left_rows, right_rows = _join_indices(
            [self._columns[name] for name in left_keys],
            [other._columns[name] for name in right_keys],
            how=how,
            validate=validate,
            nulls_equal=nulls_equal,
            maintain_order=maintain_order,
        )
        columns = {
            name: [
                values[row] if row is not None else None for row in left_rows
            ]
            for name, values in self._columns.items()
        }
        for name, values in right_columns.items():
            columns[name] = [
                values[row] if row is not None else None for row in right_rows
            ]
        return _frame(columns, schema, len(left_rows))

    def group_by(
        self,
        *columns: str | list[str] | tuple[str, ...],
        maintain_order: bool = False,
    ) -> GroupBy:
        """Group by column names, keeping groups in first-seen order."""
        if not isinstance(maintain_order, bool):
            raise TypeError("maintain_order must be a bool")
        single = columns[0] if len(columns) == 1 else None
        keys = (
            tuple(single)
            if isinstance(single, (list, tuple))
            else cast("tuple[str, ...]", columns)
        )
        self._keys(keys)
        if len(set(keys)) != len(keys):
            raise ValueError("group_by expects distinct column names")
        return GroupBy(self, keys)

    def __getitem__(self, name: str) -> _Column:
        """Return a column by name."""
        self._keys((name,))
        return _Column(name, self._schema[name], self._columns[name])

    def _export_columns(self) -> dict[str, list[Value]]:
        # Scalar columns are reused until export builds the outer containers.
        return {
            name: (
                [_export_cell(value) for value in values]
                if self._schema[name].startswith("List(")
                else cast("list[Value]", values)
            )
            for name, values in self._columns.items()
        }

    def rows(
        self, *, named: bool = False
    ) -> list[tuple[Value, ...]] | list[dict[str, Value]]:
        """Return all rows as tuples, or as dictionaries with `named=True`."""
        if named:
            return self.to_dicts()
        if not self._columns:
            return [()] * self._height
        return list(zip(*self._export_columns().values()))

    def to_dicts(self) -> list[dict[str, Value]]:
        """Return all rows as dictionaries in frame order, with nulls as `None`."""
        items = tuple(self._export_columns().items())
        return [
            {name: values[i] for name, values in items}
            for i in range(self._height)
        ]

    def to_dict(self, *, as_series: bool = True) -> dict[str, list[Value]]:
        """Return a dictionary of copied column lists with `as_series=False`."""
        if as_series is not False:
            raise TypeError("to_dict requires as_series=False")
        return {
            name: values.copy()
            for name, values in self._export_columns().items()
        }


class _Column:
    """A column view that exports values as a Python list."""

    def __init__(self, name: str, dtype: str, values: list[Cell]) -> None:
        self.name = name
        self.dtype = dtype
        self._values = values

    def to_list(self) -> list[Value]:
        """Return a copy of the column's values in row order."""
        return [_export_cell(value) for value in self._values]


class GroupBy:
    """A grouped dataframe created by `DataFrame.group_by()`."""

    def __init__(self, frame: DataFrame, keys: tuple[str, ...]) -> None:
        """Store the input frame and its grouping keys for aggregation."""
        self._frame = frame
        self._keys = keys

    def agg(
        self, *columns: _ExpressionArg, **named_columns: _ColumnExpr
    ) -> DataFrame:
        """Evaluate expressions and return one row per group in first-seen order.

        The output starts with the grouping columns. Keyword names label
        the remaining columns and must be distinct from the grouping keys.
        Row expressions collect a list of values, and reductions return scalars.
        """
        frame = self._frame
        schema = {name: frame._schema[name] for name in self._keys}
        readers: dict[str, _Reader] = {}
        positional = [
            (_output_name(expr), expr) for expr in _expressions(columns)
        ]
        named = [
            (_name(name), _expression(expr))
            for name, expr in named_columns.items()
        ]
        for name, expr in (*positional, *named):
            if name in schema:
                raise ValueError(f"duplicate output column {name!r}")
            schema[name], readers[name] = _compile_group(expr, frame._schema)

        groups: dict[_KeyScalar | _RowKey, list[int]] = {}
        keys = [frame._columns[name] for name in self._keys]
        key_dtype = schema[self._keys[0]] if len(keys) == 1 else None
        if key_dtype in _DTYPES:
            # A single scalar needs no row tuple. Float keys still normalize NaNs.
            normalize_nan = key_dtype == Float64
            for i, value in enumerate(cast("list[Scalar]", keys[0])):
                key = _key_scalar(value) if normalize_nan else value
                group = groups.get(key)
                if group is None:
                    groups[key] = [i]
                else:
                    group.append(i)
        else:
            for i in range(frame._height):
                groups.setdefault(_row_key(keys, i), []).append(i)

        data: Columns = {name: [] for name in schema}
        for rows in groups.values():
            # Use the first row's values rather than the normalized lookup key.
            for name, values in zip(self._keys, keys):
                data[name].append(values[rows[0]])
            for name, read in readers.items():
                data[name].append(read(frame._columns, rows))
        return _frame(data, schema, len(groups))

    def _reduce_columns(self, op: str, *args: Expr | Scalar) -> DataFrame:
        return self.agg(
            *(
                Expr(op, col(name), *args)
                for name in self._frame._columns
                if name not in self._keys
            )
        )

    def mean(self) -> DataFrame:
        """Return the mean of each non-key column for every group."""
        return self._reduce_columns("mean")

    def median(self) -> DataFrame:
        """Return the median of each non-key column for every group."""
        return self._reduce_columns("median")

    def quantile(
        self,
        quantile: float | Expr | None,
        interpolation: _QuantileMethod = "nearest",
    ) -> DataFrame:
        """Return the requested quantile of each non-key column per group."""
        return self._reduce_columns(
            "quantile", *_quantile_args(quantile, interpolation)
        )

    def min(self) -> DataFrame:
        """Return the smallest value in each non-key column for every group."""
        return self._reduce_columns("min")

    def max(self) -> DataFrame:
        """Return the largest value in each non-key column for every group."""
        return self._reduce_columns("max")

    def first(self, *, ignore_nulls: bool = False) -> DataFrame:
        """Return the first value in each non-key column for every group."""
        return self._reduce_columns("first", _ignore_nulls_flag(ignore_nulls))

    def last(self, *, ignore_nulls: bool = False) -> DataFrame:
        """Return the last value in each non-key column for every group."""
        return self._reduce_columns("last", _ignore_nulls_flag(ignore_nulls))

    def n_unique(self) -> DataFrame:
        """Count distinct values in each non-key column for every group."""
        return self._reduce_columns("n_unique")

    def len(self, name: str | None = None) -> DataFrame:
        """Return the number of rows in each group."""
        return self.agg(row_count().alias("len" if name is None else name))
